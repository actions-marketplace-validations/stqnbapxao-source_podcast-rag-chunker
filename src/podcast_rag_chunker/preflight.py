"""Offline Podcast RSS XML inspection and direct audio URL preflight validator."""

from __future__ import annotations

import ipaddress
import re
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Sequence
from urllib.parse import parse_qs, urlparse

from .models import (
    EpisodeMetadata,
    InputReadError,
    RssEpisodeRecord,
    RssParseError,
    RssPreflightResult,
    TranscriptParseError,
    UrlValidationResult,
    parse_timestamp,
)

_UNSAFE_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")

_AUDIO_EXTENSIONS = frozenset(
    {
        ".mp3",
        ".m4a",
        ".mp4",
        ".wav",
        ".ogg",
        ".opus",
        ".aac",
        ".flac",
        ".webm",
        ".oga",
        ".m4b",
        ".mp2",
        ".aiff",
        ".wma",
    }
)

_HTML_DOC_EXTENSIONS = frozenset(
    {
        ".html",
        ".htm",
        ".xhtml",
        ".php",
        ".asp",
        ".aspx",
        ".jsp",
        ".cfm",
        ".cgi",
        ".pdf",
        ".txt",
        ".xml",
        ".rss",
        ".atom",
        ".json",
        ".css",
        ".js",
        ".svg",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".srt",
        ".vtt",
    }
)

_NON_AUDIO_MIME_EXACT = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "application/json",
        "application/xml",
        "text/xml",
        "application/rss+xml",
        "application/atom+xml",
        "application/pdf",
        "text/vtt",
        "application/x-subrip",
    }
)

_WEBPAGE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "open.spotify.com",
        "podcasters.spotify.com",
        "podcasts.apple.com",
        "podcasts.google.com",
        "overcast.fm",
        "pocketcasts.com",
        "pca.st",
        "castbox.fm",
    }
)

_WEBPAGE_PATH_MARKERS = (
    "/watch",
    "/shorts/",
    "/episode/",
    "/episodes/",
    "/show/",
    "/podcast/",
    "/blog/",
    "/article/",
    "/p/",
)

_TRACKING_HOSTS = (
    "podtrac.com",
    "chrt.fm",
    "pdst.fm",
    "op3.dev",
    "swap.fm",
    "claritaspod.com",
)


def _local_name(tag: str) -> str:
    """Return local XML element name without namespace URI.

    Args:
        tag: Element tag string with optional ``{namespace}`` prefix.

    Returns:
        Lowercase local element name.
    """
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _child_text(element: ET.Element, *names: str) -> str:
    """Return trimmed text of the first matching direct child tag by local name.

    Args:
        element: Parent XML element.
        *names: Candidate local tag names matched case-insensitively.

    Returns:
        Trimmed text content or empty string if missing.
    """
    wanted = {name.lower() for name in names}
    for child in element:
        if _local_name(child.tag) in wanted:
            text = "".join(child.itertext()).strip()
            if text:
                return text
    return ""


def _parse_duration_seconds(raw: str) -> float | None:
    """Parse ``itunes:duration`` values into seconds, or return None if invalid.

    Args:
        raw: Raw duration text such as ``00:38:40``, ``24:15``, or ``1455``.

    Returns:
        Duration in seconds, or ``None`` if empty or unparseable.
    """
    text = raw.strip()
    if not text:
        return None
    try:
        return parse_timestamp(text)
    except TranscriptParseError:
        return None


def _is_private_host(hostname: str) -> bool:
    """Return True if hostname targets localhost, internal domains, or private IP ranges.

    Args:
        hostname: Parsed URL hostname.

    Returns:
        True when the host is private, loopback, link-local, CGNAT, or reserved.
    """
    host = hostname.strip(".").casefold()
    if not host:
        return True
    if host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".localhost", ".lan", ".home.arpa")
    ):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False

    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True
    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
        return True
    return False


class AudioUrlValidator:
    """Offline validator distinguishing direct audio enclosures from web pages and blob URLs.

    Catches common silent transcription pipeline killers before paid runs:
    ``blob:`` browser URLs, HTML episode webpages, YouTube/Spotify/Apple Podcasts
    landing pages, Google Drive/Dropbox HTML preview wrappers, non-audio MIME types,
    non-HTTP(S) schemes, and private/SSRF host targets.
    """

    def validate(
        self,
        url: str,
        *,
        declared_mime: str | None = None,
        webpage_url: str | None = None,
    ) -> UrlValidationResult:
        """Validate a candidate media enclosure URL completely offline.

        Args:
            url: Media URL from an RSS ``<enclosure>`` tag or standalone input.
            declared_mime: Optional MIME type declared in ``type="..."``.
            webpage_url: Optional episode webpage ``<link>`` to detect duplicate HTML links.

        Returns:
            :class:`UrlValidationResult` describing validity, classification, and diagnostics.
        """
        raw = (url or "").strip()
        mime_norm = (declared_mime or "").split(";", 1)[0].strip().lower() or None

        if not raw:
            return UrlValidationResult(
                url="",
                valid=False,
                classification="missing_url",
                reason="Audio URL is empty or missing.",
                mime_type=mime_norm,
            )

        lowered = raw.casefold()
        if lowered.startswith("blob:"):
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="blob_url",
                reason="Browser blob: URLs exist only in client memory and cannot be downloaded.",
                mime_type=mime_norm,
            )

        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()
        if not scheme:
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="invalid_url",
                reason="Relative or scheme-less URL cannot be fetched directly.",
                mime_type=mime_norm,
            )
        if scheme not in {"http", "https"}:
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="unsupported_scheme",
                reason=f"Unsupported URL scheme '{scheme}:'; expected http:// or https://.",
                mime_type=mime_norm,
            )

        hostname = parsed.hostname
        if not hostname:
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="invalid_url",
                reason="URL is missing a valid host name.",
                mime_type=mime_norm,
            )
        try:
            _ = parsed.port
        except ValueError:
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="invalid_url",
                reason="URL contains an invalid port specification.",
                mime_type=mime_norm,
            )

        if _is_private_host(hostname):
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="private_network",
                reason=f"Host '{hostname}' resolves to localhost, internal domain, or private/link-local IP.",
                mime_type=mime_norm,
            )

        path_lower = parsed.path.lower()
        ext = PurePosixPath(path_lower).suffix.lower()

        if mime_norm and (
            mime_norm in _NON_AUDIO_MIME_EXACT or mime_norm.startswith("image/")
        ):
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="non_audio_mime",
                reason=f"Declared enclosure MIME type '{mime_norm}' is not audio/media.",
                detected_extension=ext,
                mime_type=mime_norm,
            )

        if ext in _HTML_DOC_EXTENSIONS:
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="html_webpage",
                reason=f"URL points to a webpage or document ('{ext}'), not a direct audio file.",
                detected_extension=ext,
                mime_type=mime_norm,
            )

        host_lower = hostname.casefold()
        query = parse_qs(parsed.query)

        # Detect Google Drive / Docs / Dropbox preview pages that return HTML instead of audio bytes.
        if host_lower in {"drive.google.com", "docs.google.com"}:
            if (
                host_lower == "docs.google.com"
                or "/view" in path_lower
                or "/edit" in path_lower
                or "/preview" in path_lower
                or "/folders/" in path_lower
                or path_lower.rstrip("/") == "/open"
            ):
                return UrlValidationResult(
                    url=raw,
                    valid=False,
                    classification="share_wrapper",
                    reason="Google Drive/Docs share preview URL serves HTML, not a direct audio stream.",
                    detected_extension=ext,
                    mime_type=mime_norm,
                )

        if host_lower == "dropbox.com" or host_lower.endswith(".dropbox.com"):
            dl_vals = [val.lower() for val in query.get("dl", [])]
            raw_vals = [val.lower() for val in query.get("raw", [])]
            if "1" not in dl_vals and "1" not in raw_vals:
                return UrlValidationResult(
                    url=raw,
                    valid=False,
                    classification="share_wrapper",
                    reason="Dropbox share link without dl=1 or raw=1 serves an HTML preview page.",
                    detected_extension=ext,
                    mime_type=mime_norm,
                )

        if host_lower in _WEBPAGE_HOSTS or host_lower == "soundcloud.com" or host_lower.endswith(".soundcloud.com"):
            if ext not in _AUDIO_EXTENSIONS:
                return UrlValidationResult(
                    url=raw,
                    valid=False,
                    classification="html_webpage",
                    reason=f"Web player page on '{host_lower}' is an HTML page, not a direct audio enclosure.",
                    detected_extension=ext,
                    mime_type=mime_norm,
                )

        if webpage_url and raw.rstrip("/") == webpage_url.strip().rstrip("/") and ext not in _AUDIO_EXTENSIONS:
            return UrlValidationResult(
                url=raw,
                valid=False,
                classification="html_webpage",
                reason="Enclosure URL duplicates the episode HTML webpage link and has no audio extension.",
                detected_extension=ext,
                mime_type=mime_norm,
            )

        warnings: list[str] = []
        if scheme == "http":
            warnings.append("Uses unencrypted http:// URL instead of https://.")
        if any(host_lower == t or host_lower.endswith(f".{t}") for t in _TRACKING_HOSTS):
            warnings.append(f"Audio URL routes through redirect/analytics prefix '{host_lower}'.")

        if ext in _AUDIO_EXTENSIONS:
            return UrlValidationResult(
                url=raw,
                valid=True,
                classification="direct_audio",
                reason=f"Direct media file extension '{ext}' verified.",
                detected_extension=ext,
                mime_type=mime_norm,
                warnings=tuple(warnings),
            )

        # Extensionless URLs: accept only when backed by audio/* or video/* MIME and not a web-player path.
        looks_like_webpage_path = path_lower in {"", "/"} or any(
            marker in path_lower for marker in _WEBPAGE_PATH_MARKERS
        )
        has_audio_mime = bool(
            mime_norm
            and (
                mime_norm.startswith("audio/")
                or mime_norm in {"video/mp4", "video/webm", "video/quicktime", "video/ogg"}
            )
        )
        if has_audio_mime and not looks_like_webpage_path:
            warnings.append(
                "URL lacks explicit media file extension; validity relies on declared enclosure MIME type."
            )
            return UrlValidationResult(
                url=raw,
                valid=True,
                classification="direct_audio",
                reason=f"Declared MIME type '{mime_norm}' indicates direct media stream.",
                detected_extension=ext,
                mime_type=mime_norm,
                warnings=tuple(warnings),
            )

        return UrlValidationResult(
            url=raw,
            valid=False,
            classification="html_webpage",
            reason="URL lacks an audio file extension or audio MIME type and resembles a webpage.",
            detected_extension=ext,
            mime_type=mime_norm,
        )


class PodcastRssInspector:
    """Offline RSS 2.0 and Atom 1.0 feed inspector for podcast RAG preflight.

    Args:
        validator: Optional :class:`AudioUrlValidator` instance.
    """

    def __init__(self, validator: AudioUrlValidator | None = None) -> None:
        """Initialize inspector with an audio URL validator.

        Args:
            validator: Custom or default :class:`AudioUrlValidator`.
        """
        self.validator = validator or AudioUrlValidator()

    @staticmethod
    def read_xml_file(path: Path) -> str:
        """Read a local RSS or Atom XML file safely as UTF-8.

        Args:
            path: Local XML file path.

        Returns:
            Decoded XML payload.

        Raises:
            InputReadError: If the file cannot be read or decoded as UTF-8.
            RssParseError: If the file is empty.
        """
        try:
            if not path.exists():
                raise InputReadError(f"RSS feed file not found: {path}")
            if not path.is_file():
                raise InputReadError(f"RSS feed path is not a regular file: {path}")
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise InputReadError(f"Cannot read RSS feed file {path}: {exc}") from exc

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InputReadError(
                f"RSS feed file {path} is not valid UTF-8 text: {exc}"
            ) from exc

        if not text.strip():
            raise RssParseError(f"RSS feed file is empty: {path}")
        return text

    @staticmethod
    def _parse_xml_root(xml_text: str, source_name: str) -> ET.Element:
        """Safely parse RSS/Atom XML while rejecting DOCTYPE and ENTITY declarations.

        Args:
            xml_text: Raw XML document string.
            source_name: Label used in error diagnostics.

        Returns:
            Parsed root :class:`xml.etree.ElementTree.Element`.

        Raises:
            RssParseError: If unsafe DTD declarations exist or XML syntax is invalid.
        """
        if _UNSAFE_XML_RE.search(xml_text):
            raise RssParseError(
                f"Unsafe XML rejected in {source_name}: DOCTYPE and ENTITY declarations are disallowed."
            )
        try:
            return ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise RssParseError(f"Malformed XML in {source_name}: {exc}") from exc

    def inspect_file(
        self,
        path: Path,
        *,
        extra_urls: Sequence[str] = (),
        max_episodes: int | None = None,
    ) -> RssPreflightResult:
        """Inspect a local Podcast RSS 2.0 or Atom 1.0 XML file offline.

        Args:
            path: Local XML path.
            extra_urls: Additional standalone URLs to validate alongside feed episodes.
            max_episodes: Optional positive limit on feed episodes to inspect.

        Returns:
            :class:`RssPreflightResult` summarizing valid and failing audio URLs.

        Raises:
            InputReadError: File missing or unreadable.
            RssParseError: Invalid XML, non-feed root, or invalid ``max_episodes``.
        """
        xml_text = self.read_xml_file(path)
        return self.inspect_xml(
            xml_text,
            extra_urls=extra_urls,
            max_episodes=max_episodes,
            source_name=path.name,
        )

    def inspect_urls(self, urls: Sequence[str]) -> RssPreflightResult:
        """Validate standalone audio URLs without an RSS XML file.

        Args:
            urls: Sequence of candidate media URLs.

        Returns:
            :class:`RssPreflightResult` containing validation results for each URL.

        Raises:
            RssParseError: If zero URLs are provided.
        """
        if not urls:
            raise RssParseError("No feed file or --url inputs provided for preflight.")
        direct_results = tuple(self.validator.validate(url) for url in urls)
        valid_count = sum(1 for item in direct_results if item.valid)
        invalid_count = len(direct_results) - valid_count
        return RssPreflightResult(
            feed_title="",
            feed_format="URL_LIST",
            feed_link="",
            total_episodes=0,
            inspected_episodes=0,
            valid_audio_count=valid_count,
            invalid_audio_count=invalid_count,
            episodes_with_transcript_tag=0,
            episodes=(),
            direct_urls=direct_results,
            warnings=(),
        )

    def inspect_xml(
        self,
        xml_text: str,
        *,
        extra_urls: Sequence[str] = (),
        max_episodes: int | None = None,
        source_name: str = "<xml>",
    ) -> RssPreflightResult:
        """Parse and preflight-validate a Podcast RSS 2.0 or Atom 1.0 payload.

        Args:
            xml_text: UTF-8 XML payload.
            extra_urls: Additional standalone URLs to validate.
            max_episodes: Optional positive limit on feed items inspected.
            source_name: Diagnostic source name.

        Returns:
            :class:`RssPreflightResult` with per-episode and feed summaries.

        Raises:
            RssParseError: Unsafe/malformed XML, unrecognized feed root, or empty feed.
        """
        if max_episodes is not None and max_episodes <= 0:
            raise RssParseError(f"max_episodes must be >= 1, got {max_episodes}")

        root = self._parse_xml_root(xml_text, source_name)
        root_name = _local_name(root.tag)

        feed_warnings: list[str] = []
        if root_name == "rss":
            channel = next(
                (child for child in root if _local_name(child.tag) == "channel"), None
            )
            if channel is None:
                raise RssParseError(f"RSS 2.0 root lacks <channel> element in {source_name}")
            feed_format = "RSS_2_0"
            feed_title = _child_text(channel, "title")
            feed_link = _child_text(channel, "link")
            raw_items = [child for child in channel if _local_name(child.tag) == "item"]
        elif root_name == "feed":
            feed_format = "ATOM_1_0"
            feed_title = _child_text(root, "title")
            feed_link = self._extract_atom_webpage_link(root)
            raw_items = [child for child in root if _local_name(child.tag) == "entry"]
        else:
            raise RssParseError(
                f"Unsupported XML root <{root_name}> in {source_name}; expected RSS 2.0 <rss> or Atom <feed>."
            )

        if not raw_items and not extra_urls:
            raise RssParseError(f"Feed {source_name} contains zero episode items.")

        total_episodes = len(raw_items)
        selected_items = raw_items[:max_episodes] if max_episodes is not None else raw_items

        seen_guids: set[str] = set()
        episodes: list[RssEpisodeRecord] = []
        for idx, item in enumerate(selected_items, start=1):
            record = self._inspect_episode(item, idx=idx, feed_format=feed_format)
            if record.guid in seen_guids:
                feed_warnings.append(
                    f"Duplicate episode GUID detected: '{record.guid}'."
                )
            seen_guids.add(record.guid)
            episodes.append(record)

        direct_results = tuple(self.validator.validate(url) for url in extra_urls)
        valid_count = sum(1 for ep in episodes if ep.url_validation.valid) + sum(
            1 for item in direct_results if item.valid
        )
        invalid_count = sum(1 for ep in episodes if not ep.url_validation.valid) + sum(
            1 for item in direct_results if not item.valid
        )
        transcript_tag_count = sum(1 for ep in episodes if ep.has_transcript_tag)

        return RssPreflightResult(
            feed_title=feed_title,
            feed_format=feed_format,
            feed_link=feed_link,
            total_episodes=total_episodes,
            inspected_episodes=len(episodes),
            valid_audio_count=valid_count,
            invalid_audio_count=invalid_count,
            episodes_with_transcript_tag=transcript_tag_count,
            episodes=tuple(episodes),
            direct_urls=direct_results,
            warnings=tuple(feed_warnings),
        )

    @staticmethod
    def _extract_atom_webpage_link(node: ET.Element) -> str:
        """Extract alternate or default HTML link from an Atom feed or entry.

        Args:
            node: Atom ``<feed>`` or ``<entry>`` XML element.

        Returns:
            Extracted webpage URL, or empty string if absent.
        """
        fallback = ""
        for child in node:
            if _local_name(child.tag) != "link":
                continue
            rel = (child.attrib.get("rel") or "alternate").lower()
            href = (child.attrib.get("href") or "").strip()
            if not href:
                continue
            if rel == "alternate":
                return href
            if rel != "enclosure" and not fallback:
                fallback = href
        return fallback

    def _inspect_episode(
        self, item: ET.Element, *, idx: int, feed_format: str
    ) -> RssEpisodeRecord:
        """Inspect one RSS ``<item>`` or Atom ``<entry>``.

        Args:
            item: Episode XML element.
            idx: One-based sequential index within the feed.
            feed_format: Detected feed format (``RSS_2_0`` or ``ATOM_1_0``).

        Returns:
            Populated :class:`RssEpisodeRecord` with enclosure URL validation.
        """
        ep_warnings: list[str] = []
        title = _child_text(item, "title") or f"Episode #{idx}"
        published_at = _child_text(item, "pubdate", "published", "updated")
        duration_text = _child_text(item, "duration")
        duration_seconds = _parse_duration_seconds(duration_text)
        if duration_text and duration_seconds is None:
            ep_warnings.append(f"Unparseable duration value '{duration_text}'.")

        if feed_format == "ATOM_1_0":
            webpage_url = self._extract_atom_webpage_link(item)
            raw_guid = _child_text(item, "id")
            enclosures = [
                child
                for child in item
                if _local_name(child.tag) == "link"
                and (child.attrib.get("rel") or "").lower() == "enclosure"
            ]
        else:
            webpage_url = _child_text(item, "link")
            raw_guid = _child_text(item, "guid")
            enclosures = [child for child in item if _local_name(child.tag) == "enclosure"]

        guid = raw_guid or webpage_url or f"episode-{idx}"
        if not raw_guid:
            ep_warnings.append("Missing <guid>/<id>; synthesized fallback identifier.")

        transcript_urls: list[str] = []
        for child in item:
            if _local_name(child.tag) == "transcript":
                t_url = (child.attrib.get("url") or child.attrib.get("href") or "").strip()
                if t_url:
                    transcript_urls.append(t_url)

        if len(enclosures) > 1:
            ep_warnings.append(
                f"Episode declares {len(enclosures)} enclosures; inspected the first enclosure."
            )

        if not enclosures:
            validation = UrlValidationResult(
                url="",
                valid=False,
                classification="missing_enclosure",
                reason="Episode lacks an <enclosure> (RSS) or <link rel='enclosure'> (Atom) audio tag.",
            )
            return RssEpisodeRecord(
                index=idx,
                guid=guid,
                title=title,
                published_at=published_at,
                webpage_url=webpage_url,
                audio_url="",
                enclosure_type="",
                enclosure_length=None,
                duration_text=duration_text,
                duration_seconds=duration_seconds,
                has_transcript_tag=bool(transcript_urls),
                transcript_urls=tuple(transcript_urls),
                url_validation=validation,
                warnings=tuple(ep_warnings),
            )

        enc = enclosures[0]
        audio_url = (enc.attrib.get("url") or enc.attrib.get("href") or "").strip()
        enc_type = (enc.attrib.get("type") or "").strip()
        raw_len = (enc.attrib.get("length") or "").strip()
        enc_length: int | None = None
        if raw_len:
            try:
                parsed_len = int(raw_len)
                if parsed_len < 0:
                    ep_warnings.append(f"Negative enclosure length '{raw_len}'.")
                else:
                    enc_length = parsed_len
                    if parsed_len == 0:
                        ep_warnings.append("Enclosure length is 0 bytes.")
            except ValueError:
                ep_warnings.append(f"Non-numeric enclosure length '{raw_len}'.")

        validation = self.validator.validate(
            audio_url,
            declared_mime=enc_type or None,
            webpage_url=webpage_url or None,
        )
        return RssEpisodeRecord(
            index=idx,
            guid=guid,
            title=title,
            published_at=published_at,
            webpage_url=webpage_url,
            audio_url=audio_url,
            enclosure_type=enc_type,
            enclosure_length=enc_length,
            duration_text=duration_text,
            duration_seconds=duration_seconds,
            has_transcript_tag=bool(transcript_urls),
            transcript_urls=tuple(transcript_urls),
            url_validation=validation,
            warnings=tuple(ep_warnings),
        )

    @staticmethod
    def find_episode_metadata(
        result: RssPreflightResult,
        *,
        guid: str | None = None,
        title: str | None = None,
        index: int | None = None,
    ) -> EpisodeMetadata:
        """Select one episode from an RSS preflight result for chunk metadata enrichment.

        Args:
            result: Parsed :class:`RssPreflightResult`.
            guid: Exact episode GUID/ID match.
            title: Case-insensitive title or substring match.
            index: One-based episode index in the feed.

        Returns:
            Populated :class:`EpisodeMetadata`.

        Raises:
            RssParseError: If no episode matches or selection is ambiguous.
        """
        if not result.episodes:
            raise RssParseError("RSS feed contains no episodes to match metadata from.")

        if index is not None:
            for ep in result.episodes:
                if ep.index == index:
                    return ep.to_episode_metadata(podcast_title=result.feed_title)
            raise RssParseError(
                f"Episode index {index} out of range (1..{len(result.episodes)})."
            )

        if guid:
            matches = [ep for ep in result.episodes if ep.guid == guid]
            if len(matches) == 1:
                return matches[0].to_episode_metadata(podcast_title=result.feed_title)
            if not matches:
                raise RssParseError(f"No episode found with GUID {guid!r}.")
            raise RssParseError(f"Multiple episodes match GUID {guid!r}.")

        if title:
            needle = title.casefold().strip()
            exact = [ep for ep in result.episodes if ep.title.casefold().strip() == needle]
            if len(exact) == 1:
                return exact[0].to_episode_metadata(podcast_title=result.feed_title)
            partial = [ep for ep in result.episodes if needle in ep.title.casefold()]
            if len(partial) == 1:
                return partial[0].to_episode_metadata(podcast_title=result.feed_title)
            if not partial:
                raise RssParseError(f"No episode found matching title {title!r}.")
            raise RssParseError(
                f"Ambiguous episode title {title!r} matched {len(partial)} episodes; pass --episode-guid or --episode-index."
            )

        if len(result.episodes) == 1:
            return result.episodes[0].to_episode_metadata(podcast_title=result.feed_title)

        raise RssParseError(
            "Feed contains multiple episodes; specify --episode-guid, --episode-title, or --episode-index."
        )
