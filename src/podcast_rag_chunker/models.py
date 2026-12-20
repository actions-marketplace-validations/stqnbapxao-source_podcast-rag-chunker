"""Domain models, timestamp utilities, and explicit exceptions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any

_HMS_PATTERN = re.compile(
    r"^\s*(?P<hours>\d+):(?P<minutes>[0-5]?\d):(?P<seconds>[0-5]?\d)"
    r"(?:[.,](?P<fraction>\d{1,6}))?\s*$"
)
_MS_PATTERN = re.compile(
    r"^\s*(?P<minutes>\d+):(?P<seconds>[0-5]?\d)(?:[.,](?P<fraction>\d{1,6}))?\s*$"
)


class PodcastRagChunkerError(Exception):
    """Base domain exception for podcast-rag-chunker failures."""


class InputReadError(PodcastRagChunkerError):
    """Raised when a local transcript or RSS XML file cannot be safely read."""


class TranscriptParseError(PodcastRagChunkerError):
    """Raised when transcript syntax, timestamps, or format detection fails."""


class ChunkConfigError(PodcastRagChunkerError):
    """Raised when chunking token budgets or constraints are invalid."""


class RssParseError(PodcastRagChunkerError):
    """Raised when Podcast RSS/Atom XML is unsafe, malformed, or lacks matches."""


class OutputOverwriteError(PodcastRagChunkerError, OSError):
    """Raised when an output destination resolves to a protected input file."""


def format_hhmmss(seconds: float) -> str:
    """Format non-negative seconds as zero-padded ``HH:MM:SS``.

    Args:
        seconds: Elapsed playback offset in seconds.

    Returns:
        Deterministic ``HH:MM:SS`` timestamp string.

    Raises:
        ValueError: If ``seconds`` is NaN, infinite, or negative.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Timestamp seconds must be finite and >= 0, got {seconds!r}")
    whole_seconds = int(math.floor(seconds + 1e-9))
    hours, rem = divmod(whole_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timestamp(value: str | int | float, *, milliseconds: bool = False) -> float:
    """Parse numeric offsets or ``HH:MM:SS[.mmm]`` / ``MM:SS[.mmm]`` timestamps.

    Args:
        value: Raw timestamp value from SRT, VTT, JSON, Markdown, or RSS tags.
        milliseconds: Treat numeric values as milliseconds instead of seconds.

    Returns:
        Timestamp offset in seconds as a non-negative float.

    Raises:
        TranscriptParseError: If the value cannot be parsed as a valid timestamp.
    """
    if isinstance(value, bool):
        raise TranscriptParseError(f"Boolean is not a valid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        numeric = float(value) / 1000.0 if milliseconds else float(value)
        if not math.isfinite(numeric) or numeric < 0:
            raise TranscriptParseError(f"Timestamp must be finite and non-negative, got {value!r}")
        return round(numeric, 3)

    text = str(value).strip()
    if not text:
        raise TranscriptParseError("Empty timestamp string")

    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        numeric = float(text) / 1000.0 if milliseconds else float(text)
        if not math.isfinite(numeric) or numeric < 0:
            raise TranscriptParseError(f"Timestamp must be finite and non-negative, got {value!r}")
        return round(numeric, 3)

    match = _HMS_PATTERN.match(text)
    if match:
        hours = int(match.group("hours"))
        minutes = int(match.group("minutes"))
        seconds = int(match.group("seconds"))
        frac_str = match.group("fraction") or "0"
        fraction = int(frac_str) / (10 ** len(frac_str))
        return round(hours * 3600 + minutes * 60 + seconds + fraction, 3)

    match = _MS_PATTERN.match(text)
    if match:
        minutes = int(match.group("minutes"))
        seconds = int(match.group("seconds"))
        frac_str = match.group("fraction") or "0"
        fraction = int(frac_str) / (10 ** len(frac_str))
        return round(minutes * 60 + seconds + fraction, 3)

    raise TranscriptParseError(f"Unrecognized timestamp format: {value!r}")


@dataclass(frozen=True, slots=True)
class EpisodeMetadata:
    """Source episode and feed metadata attached to transcripts and RAG chunks.

    Args:
        episode_title: Human-readable title of the podcast episode.
        podcast_title: Name of the podcast show or feed.
        episode_id: Stable episode GUID or slug identifier.
        published_at: Raw or ISO-like publication timestamp from source metadata.
        audio_url: Direct enclosure audio URL if known.
        episode_url: Episode web link if known.
        duration_seconds: Total episode duration in seconds when declared.
        transcript_url: Declared ``podcast:transcript`` URL if present in RSS.
        source_file: Local transcript filename or path label.
        source_format: Normalized transcript format (``srt``, ``vtt``, ``json``, ``markdown``).
    """

    episode_title: str = ""
    podcast_title: str = ""
    episode_id: str = ""
    published_at: str = ""
    audio_url: str = ""
    episode_url: str = ""
    duration_seconds: float | None = None
    transcript_url: str = ""
    source_file: str = ""
    source_format: str = ""

    def merge(self, override: EpisodeMetadata | None) -> EpisodeMetadata:
        """Return metadata with non-empty fields from ``override`` taking precedence.

        Args:
            override: Higher-priority metadata values such as CLI flags or RSS matches.

        Returns:
            New immutable :class:`EpisodeMetadata` instance.
        """
        if override is None:
            return self
        return EpisodeMetadata(
            episode_title=override.episode_title or self.episode_title,
            podcast_title=override.podcast_title or self.podcast_title,
            episode_id=override.episode_id or self.episode_id,
            published_at=override.published_at or self.published_at,
            audio_url=override.audio_url or self.audio_url,
            episode_url=override.episode_url or self.episode_url,
            duration_seconds=(
                override.duration_seconds
                if override.duration_seconds is not None
                else self.duration_seconds
            ),
            transcript_url=override.transcript_url or self.transcript_url,
            source_file=override.source_file or self.source_file,
            source_format=override.source_format or self.source_format,
        )

    def with_source(self, *, source_file: str | None = None, source_format: str | None = None) -> EpisodeMetadata:
        """Return a copy updated with source file and format context.

        Args:
            source_file: Local transcript path label.
            source_format: Detected transcript format identifier.

        Returns:
            Updated immutable :class:`EpisodeMetadata`.
        """
        return replace(
            self,
            source_file=source_file if source_file is not None else self.source_file,
            source_format=source_format if source_format is not None else self.source_format,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-empty episode metadata fields to a JSON-ready dictionary.

        Returns:
            Dictionary containing populated metadata keys.
        """
        data: dict[str, Any] = {}
        for key in (
            "episode_title",
            "podcast_title",
            "episode_id",
            "published_at",
            "audio_url",
            "episode_url",
            "transcript_url",
            "source_file",
            "source_format",
        ):
            val = getattr(self, key)
            if val:
                data[key] = val
        if self.duration_seconds is not None:
            data["duration_seconds"] = self.duration_seconds
        return data


@dataclass(frozen=True, slots=True)
class TranscriptCue:
    """Single parsed subtitle or transcript segment with monotonic timestamps.

    Args:
        index: One-based sequential cue index after ordering.
        start_seconds: Cue start time in seconds.
        end_seconds: Cue end time in seconds.
        text: Cleaned spoken text content.
        speaker: Optional speaker label if identified.
        cue_id: Optional original cue identifier from SRT or WebVTT.
    """

    index: int
    start_seconds: float
    end_seconds: float
    text: str
    speaker: str | None = None
    cue_id: str | None = None

    @property
    def start_timestamp(self) -> str:
        """Return cue start formatted as ``HH:MM:SS``."""
        return format_hhmmss(self.start_seconds)

    @property
    def end_timestamp(self) -> str:
        """Return cue end formatted as ``HH:MM:SS``."""
        return format_hhmmss(self.end_seconds)

    @property
    def duration_seconds(self) -> float:
        """Return cue duration in seconds."""
        return round(max(0.0, self.end_seconds - self.start_seconds), 3)


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    """Contiguous speaker turn assembled from one or more transcript cues.

    Args:
        turn_index: Zero-based sequential turn index.
        speaker: Normalized speaker label, or ``None`` if unattributed.
        start_seconds: Start offset of the first cue in the turn.
        end_seconds: End offset of the last cue in the turn.
        cues: Constituent transcript cues in chronological order.
        text: Joined spoken text for the turn without redundant speaker prefixes.
    """

    turn_index: int
    speaker: str | None
    start_seconds: float
    end_seconds: float
    cues: tuple[TranscriptCue, ...]
    text: str

    @property
    def start_timestamp(self) -> str:
        """Return turn start formatted as ``HH:MM:SS``."""
        return format_hhmmss(self.start_seconds)

    @property
    def end_timestamp(self) -> str:
        """Return turn end formatted as ``HH:MM:SS``."""
        return format_hhmmss(self.end_seconds)


@dataclass(frozen=True, slots=True)
class ParsedTranscript:
    """Normalized representation of a parsed local transcript file.

    Args:
        source_format: Detected or requested transcript format.
        cues: Ordered transcript cues.
        metadata: Metadata discovered inside the transcript if any.
        warnings: Non-fatal parse diagnostics (such as skipped empty cues).
    """

    source_format: str
    cues: tuple[TranscriptCue, ...]
    metadata: EpisodeMetadata = EpisodeMetadata()
    warnings: tuple[str, ...] = ()

    @property
    def cue_count(self) -> int:
        """Return total parsed cue count."""
        return len(self.cues)

    @property
    def duration_seconds(self) -> float:
        """Return transcript end timestamp in seconds."""
        if not self.cues:
            return 0.0
        return max(cue.end_seconds for cue in self.cues)

    @property
    def speakers(self) -> tuple[str, ...]:
        """Return distinct speaker labels in first-appearance order."""
        seen: dict[str, None] = {}
        for cue in self.cues:
            if cue.speaker:
                seen.setdefault(cue.speaker, None)
        return tuple(seen.keys())


@dataclass(frozen=True, slots=True)
class RagChunk:
    """Token-bounded, speaker-turn-safe RAG chunk with timestamp citations.

    Args:
        chunk_id: Deterministic chunk identifier.
        chunk_index: Zero-based sequential chunk index.
        start_seconds: Earliest timestamp covered by the chunk.
        end_seconds: Latest timestamp covered by the chunk.
        start_timestamp: Start offset formatted as ``HH:MM:SS``.
        end_timestamp: End offset formatted as ``HH:MM:SS``.
        citation: Bracketed range citation ``[HH:MM:SS - HH:MM:SS]``.
        speakers: Distinct speakers present in this chunk.
        speaker_turns: Count of speaker turns included in this chunk.
        token_count: Estimated token count of ``text``.
        char_count: Character length of ``text``.
        overlap_tokens: Estimated tokens carried over from the previous chunk.
        text: Speaker-labeled chunk body text.
        cited_text: Citation-headed text including episode title and timestamp span.
        metadata: Episode metadata associated with the chunk.
    """

    chunk_id: str
    chunk_index: int
    start_seconds: float
    end_seconds: float
    start_timestamp: str
    end_timestamp: str
    citation: str
    speakers: tuple[str, ...]
    speaker_turns: int
    token_count: int
    char_count: int
    overlap_tokens: int
    text: str
    cited_text: str
    metadata: EpisodeMetadata

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk into a JSON/JSONL-ready dictionary.

        Returns:
            Dictionary suitable for vector stores and RAG pipelines.
        """
        return {
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "citation": self.citation,
            "speakers": list(self.speakers),
            "speaker_turns": self.speaker_turns,
            "token_count": self.token_count,
            "char_count": self.char_count,
            "overlap_tokens": self.overlap_tokens,
            "text": self.text,
            "cited_text": self.cited_text,
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    """Complete output of semantic transcript chunking.

    Args:
        chunks: Ordered RAG chunks.
        source_format: Input transcript format.
        total_cues: Parsed cue count from input transcript.
        total_turns: Assembled speaker turn count before chunk packing.
        total_tokens: Sum of ``token_count`` across output chunks.
        duration_seconds: Transcript duration in seconds.
        speakers: All distinct speakers across the transcript.
        max_tokens: Configured chunk token cap.
        overlap_tokens: Configured chunk overlap budget.
        metadata: Merged episode metadata applied to chunks.
        warnings: Non-fatal parse or chunking notices.
    """

    chunks: tuple[RagChunk, ...]
    source_format: str
    total_cues: int
    total_turns: int
    total_tokens: int
    duration_seconds: float
    speakers: tuple[str, ...]
    max_tokens: int
    overlap_tokens: int
    metadata: EpisodeMetadata
    warnings: tuple[str, ...] = ()

    @property
    def chunk_count(self) -> int:
        """Return number of produced RAG chunks."""
        return len(self.chunks)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary and chunks to a JSON-compatible dictionary.

        Returns:
            Dictionary containing summary metrics, episode metadata, and chunks.
        """
        return {
            "summary": {
                "chunk_count": self.chunk_count,
                "total_cues": self.total_cues,
                "total_turns": self.total_turns,
                "total_tokens": self.total_tokens,
                "duration_seconds": self.duration_seconds,
                "duration_hhmmss": format_hhmmss(self.duration_seconds),
                "speakers": list(self.speakers),
                "max_tokens": self.max_tokens,
                "overlap_tokens": self.overlap_tokens,
                "source_format": self.source_format,
            },
            "metadata": self.metadata.to_dict(),
            "warnings": list(self.warnings),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }


@dataclass(frozen=True, slots=True)
class UrlValidationResult:
    """Offline preflight classification of an episode or standalone media URL.

    Args:
        url: Original URL inspected.
        valid: True when URL looks like a direct public audio/media URL.
        classification: Machine-readable classification code.
        reason: Concise explanation of pass/failure for logs and reports.
        detected_extension: Lowercase file extension extracted from the URL path.
        mime_type: Optional declared enclosure MIME type.
        warnings: Non-fatal hygiene notices (such as plain HTTP or tracking redirects).
    """

    url: str
    valid: bool
    classification: str
    reason: str
    detected_extension: str = ""
    mime_type: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation result into JSON-compatible dict.

        Returns:
            Dictionary containing validation flags and diagnostics.
        """
        return {
            "url": self.url,
            "valid": self.valid,
            "classification": self.classification,
            "reason": self.reason,
            "detected_extension": self.detected_extension,
            "mime_type": self.mime_type,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class RssEpisodeRecord:
    """Offline inspection result for one episode entry in an RSS or Atom feed.

    Args:
        index: One-based item index in feed document order.
        guid: Episode GUID or Atom entry ID.
        title: Episode title.
        published_at: Raw publication timestamp string from the feed.
        webpage_url: Episode HTML link if present.
        audio_url: Extracted enclosure audio URL (empty if missing).
        enclosure_type: Declared enclosure MIME type.
        enclosure_length: Declared enclosure byte length if valid integer.
        duration_text: Raw ``itunes:duration`` string if declared.
        duration_seconds: Parsed episode duration in seconds when available.
        has_transcript_tag: True if ``podcast:transcript`` tag was found.
        transcript_urls: Any declared ``podcast:transcript`` URLs.
        url_validation: Validation outcome for ``audio_url``.
        warnings: Episode-level non-fatal warnings.
    """

    index: int
    guid: str
    title: str
    published_at: str
    webpage_url: str
    audio_url: str
    enclosure_type: str
    enclosure_length: int | None
    duration_text: str
    duration_seconds: float | None
    has_transcript_tag: bool
    transcript_urls: tuple[str, ...]
    url_validation: UrlValidationResult
    warnings: tuple[str, ...] = ()

    def to_episode_metadata(self, *, podcast_title: str = "") -> EpisodeMetadata:
        """Convert this RSS episode record into :class:`EpisodeMetadata`.

        Args:
            podcast_title: Parent channel title from the feed.

        Returns:
            Episode metadata ready to attach to RAG chunks.
        """
        return EpisodeMetadata(
            episode_title=self.title,
            podcast_title=podcast_title,
            episode_id=self.guid,
            published_at=self.published_at,
            audio_url=self.audio_url if self.url_validation.valid else "",
            episode_url=self.webpage_url,
            duration_seconds=self.duration_seconds,
            transcript_url=self.transcript_urls[0] if self.transcript_urls else "",
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize episode inspection record into JSON-compatible dict.

        Returns:
            Dictionary describing episode metadata and enclosure URL validation.
        """
        return {
            "index": self.index,
            "guid": self.guid,
            "title": self.title,
            "published_at": self.published_at,
            "webpage_url": self.webpage_url,
            "audio_url": self.audio_url,
            "enclosure_type": self.enclosure_type,
            "enclosure_length": self.enclosure_length,
            "duration_text": self.duration_text,
            "duration_seconds": self.duration_seconds,
            "has_transcript_tag": self.has_transcript_tag,
            "transcript_urls": list(self.transcript_urls),
            "url_validation": self.url_validation.to_dict(),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class RssPreflightResult:
    """Summary and episode-level findings of offline RSS & URL preflight checks.

    Args:
        feed_title: Feed channel title (empty if URL-only preflight).
        feed_format: Detected feed format (``RSS_2_0``, ``ATOM_1_0``, or ``URL_LIST``).
        feed_link: Channel webpage URL if declared.
        total_episodes: Total episode nodes found in XML before any ``max_episodes`` cap.
        inspected_episodes: Number of feed episodes inspected.
        valid_audio_count: Count of episodes + standalone URLs passing direct audio validation.
        invalid_audio_count: Count of episodes + standalone URLs failing validation.
        episodes_with_transcript_tag: Count of episodes exposing ``podcast:transcript``.
        episodes: Detailed records for inspected feed items.
        direct_urls: Detailed records for standalone ``--url`` checks.
        warnings: Feed-level warnings.
    """

    feed_title: str
    feed_format: str
    feed_link: str
    total_episodes: int
    inspected_episodes: int
    valid_audio_count: int
    invalid_audio_count: int
    episodes_with_transcript_tag: int
    episodes: tuple[RssEpisodeRecord, ...]
    direct_urls: tuple[UrlValidationResult, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def has_failures(self) -> bool:
        """Return True if any inspected episode or standalone URL failed validation."""
        return self.invalid_audio_count > 0

    @property
    def has_warnings(self) -> bool:
        """Return True if any feed, episode, or standalone URL warning exists."""
        return bool(
            self.warnings
            or any(ep.warnings or ep.url_validation.warnings for ep in self.episodes)
            or any(item.warnings for item in self.direct_urls)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete preflight report to a JSON-compatible dictionary.

        Returns:
            Dictionary with summary counters, feed info, episodes, and direct URLs.
        """
        return {
            "summary": {
                "feed_title": self.feed_title,
                "feed_format": self.feed_format,
                "feed_link": self.feed_link,
                "total_episodes": self.total_episodes,
                "inspected_episodes": self.inspected_episodes,
                "standalone_urls": len(self.direct_urls),
                "valid_audio_count": self.valid_audio_count,
                "invalid_audio_count": self.invalid_audio_count,
                "episodes_with_transcript_tag": self.episodes_with_transcript_tag,
                "has_failures": self.has_failures,
            },
            "warnings": list(self.warnings),
            "episodes": [ep.to_dict() for ep in self.episodes],
            "direct_urls": [item.to_dict() for item in self.direct_urls],
        }
