"""Offline parsers for SRT, WebVTT, JSON, and timestamped Markdown transcripts."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .models import (
    EpisodeMetadata,
    InputReadError,
    ParsedTranscript,
    TranscriptCue,
    TranscriptParseError,
    parse_timestamp,
)

SUPPORTED_INPUT_FORMATS = ("auto", "srt", "vtt", "json", "markdown")

_SRT_ARROW_RE = re.compile(
    r"^\s*(?P<start>\d{1,3}:[0-5]\d:[0-5]\d(?:[.,]\d{1,6})?)\s*-->\s*"
    r"(?P<end>\d{1,3}:[0-5]\d:[0-5]\d(?:[.,]\d{1,6})?)(?:\s+.*)?$"
)
_VTT_ARROW_RE = re.compile(
    r"^\s*(?P<start>(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?)\s*-->\s*"
    r"(?P<end>(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?)(?:\s+.*)?$"
)
_VTT_VOICE_RE = re.compile(r"^<v(?:\.[^\s>]+)?\s+([^>]+)>", re.IGNORECASE)
_TAG_RE = re.compile(
    r"</?(?:v|c|i|b|u|s|lang|font|ruby|rt|span)\b[^>]*>|"
    r"<\d{1,3}:[0-5]\d:[0-5]\d(?:[.,]\d{1,6})?>|"
    r"<[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?>",
    re.IGNORECASE,
)
_INLINE_SPEAKER_RE = re.compile(
    r"^\s*(?:"
    r"\[(?P<bracket>[^\]]{1,45})\]\s*:"
    r"|\*{1,2}(?P<bold_in>[^*:]{1,45}?):\*{1,2}"
    r"|\*{1,2}(?P<bold_out>[^*:]{1,45}?)\*{1,2}\s*:"
    r"|(?P<plain>[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9 .,'_-]{0,40})\s*:"
    r")\s+(?P<body>.+)$"
)
_MD_TIMESTAMP_MARKER_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|[-*+]\s+)?"
    r"(?:\*{1,2})?"
    r"(?:\[(?P<start_b>(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?)"
    r"(?:\s*(?:-->|->|[-–—])\s*(?P<end_b>(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?))?\]"
    r"|(?P<start_p>(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?)"
    r"(?:\s*(?:-->|->|[-–—])\s*(?P<end_p>(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:[.,]\d{1,6})?))?)"
    r"(?:\*{1,2})?"
    r"(?:\s*[-–—:]\s*|\s+|$)(?P<rest>.*)$"
)
_MD_META_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*{1,2})?(?P<key>podcast|show|episode|title|guid|id|published|date|audio|audio_url|url|episode_url)"
    r"(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(?P<val>.+?)\s*$",
    re.IGNORECASE,
)
_RESERVED_NON_SPEAKERS = {
    "note",
    "warning",
    "summary",
    "link",
    "url",
    "audio",
    "audio_url",
    "episode",
    "episode_url",
    "podcast",
    "date",
    "published",
    "transcript",
    "source",
    "citation",
    "http",
    "https",
}


def _clean_caption_text(raw: str) -> str:
    """Strip WebVTT/SRT markup tags and normalize internal whitespace.

    Args:
        raw: Raw cue payload lines joined together.

    Returns:
        Clean single-line or space-normalized spoken text.
    """
    no_tags = _TAG_RE.sub("", raw)
    unescaped = html.unescape(no_tags)
    return " ".join(unescaped.split()).strip()


def _extract_speaker_and_text(
    raw_text: str, explicit_speaker: str | None = None
) -> tuple[str | None, str]:
    """Separate speaker attribution from spoken body text when safely identifiable.

    Args:
        raw_text: Raw cue text before inline tag stripping.
        explicit_speaker: Speaker already parsed from JSON fields or ``<v>`` tags.

    Returns:
        Tuple of ``(normalized_speaker, cleaned_text)``.
    """
    speaker = " ".join(explicit_speaker.split()).strip() if explicit_speaker else None
    working = raw_text.strip()

    voice_match = _VTT_VOICE_RE.match(working)
    if voice_match:
        tag_speaker = " ".join(html.unescape(voice_match.group(1)).split()).strip()
        if tag_speaker and not speaker:
            speaker = tag_speaker
        working = working[voice_match.end():].strip()

    cleaned = _clean_caption_text(working)
    if not cleaned:
        return speaker, ""

    if speaker:
        return speaker, cleaned

    inline = _INLINE_SPEAKER_RE.match(cleaned)
    if inline:
        candidate = (
            inline.group("bracket")
            or inline.group("bold_in")
            or inline.group("bold_out")
            or inline.group("plain")
            or ""
        )
        candidate = " ".join(candidate.split()).strip()
        body = inline.group("body").strip()
        lowered = candidate.casefold()
        if (
            candidate
            and body
            and any(ch.isalpha() for ch in candidate)
            and "/" not in candidate
            and lowered not in _RESERVED_NON_SPEAKERS
            and not lowered.startswith("http")
        ):
            return candidate, body

    return None, cleaned


def _finalize_cues(
    cues: list[TranscriptCue], warnings: list[str], source_name: str
) -> tuple[tuple[TranscriptCue, ...], tuple[str, ...]]:
    """Sort cues chronologically and enforce non-empty, monotonic cue boundaries.

    Args:
        cues: Parsed raw cues before final indexing.
        warnings: Mutable warning accumulator.
        source_name: Label used in error diagnostics.

    Returns:
        Tuple of ``(ordered_cues, warnings)``.

    Raises:
        TranscriptParseError: If zero valid cues remain after filtering empty items.
    """
    if not cues:
        raise TranscriptParseError(f"No valid timestamped cues found in {source_name}")

    indexed_input = list(enumerate(cues))
    indexed_input.sort(key=lambda pair: (pair[1].start_seconds, pair[0]))

    ordered: list[TranscriptCue] = []
    out_of_order = any(idx != pos for pos, (idx, _) in enumerate(indexed_input))
    if out_of_order:
        warnings.append("Out-of-order cues were sorted chronologically by start timestamp.")

    for seq, (_, cue) in enumerate(indexed_input, start=1):
        end_seconds = cue.end_seconds
        if end_seconds < cue.start_seconds:
            warnings.append(
                f"Cue {seq} had end_seconds ({end_seconds}) < start_seconds ({cue.start_seconds}); clamped end to start."
            )
            end_seconds = cue.start_seconds
        ordered.append(
            TranscriptCue(
                index=seq,
                start_seconds=round(cue.start_seconds, 3),
                end_seconds=round(end_seconds, 3),
                text=cue.text,
                speaker=cue.speaker,
                cue_id=cue.cue_id,
            )
        )
    return tuple(ordered), tuple(warnings)


class TranscriptParser:
    """Deterministic parser for local SRT, WebVTT, JSON, and Markdown transcripts.

    Args:
        default_wpm: Assumed words-per-minute used only to estimate end timestamps
            for the final cue when a Markdown or JSON transcript omits end times.
    """

    def __init__(self, *, default_wpm: float = 150.0) -> None:
        """Initialize parser settings.

        Args:
            default_wpm: Positive speaking rate fallback for open-ended final cues.

        Raises:
            ValueError: If ``default_wpm`` is not positive.
        """
        if default_wpm <= 0:
            raise ValueError(f"default_wpm must be > 0, got {default_wpm}")
        self._default_wpm = default_wpm

    @staticmethod
    def read_utf8_text(path: Path) -> str:
        """Read a local file strictly as UTF-8 text.

        Args:
            path: Local transcript file path.

        Returns:
            Decoded text content with leading UTF-8 BOM stripped.

        Raises:
            InputReadError: If file does not exist, is a directory, or fails UTF-8 decoding.
        """
        try:
            if not path.exists():
                raise InputReadError(f"Transcript file not found: {path}")
            if not path.is_file():
                raise InputReadError(f"Transcript path is not a regular file: {path}")
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise InputReadError(f"Cannot read transcript file {path}: {exc}") from exc

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InputReadError(
                f"Transcript file {path} is not valid UTF-8 text: {exc}"
            ) from exc

        if not text.strip():
            raise TranscriptParseError(f"Transcript file is empty: {path}")
        return text

    @staticmethod
    def detect_format(
        content: str, *, source_path: Path | None = None, explicit_format: str = "auto"
    ) -> str:
        """Resolve transcript format from explicit flag, file extension, or content.

        Args:
            content: Decoded UTF-8 transcript text.
            source_path: Optional source path for extension hints.
            explicit_format: User-specified format or ``"auto"``.

        Returns:
            Canonical format name (``"srt"``, ``"vtt"``, ``"json"``, or ``"markdown"``).

        Raises:
            TranscriptParseError: If format is unsupported or cannot be identified.
        """
        fmt = explicit_format.strip().lower()
        if fmt not in SUPPORTED_INPUT_FORMATS:
            raise TranscriptParseError(
                f"Unsupported input format {explicit_format!r}; expected one of {SUPPORTED_INPUT_FORMATS}."
            )
        if fmt != "auto":
            return fmt

        if source_path is not None:
            ext = source_path.suffix.lower()
            ext_map = {
                ".srt": "srt",
                ".vtt": "vtt",
                ".json": "json",
                ".md": "markdown",
                ".markdown": "markdown",
            }
            if ext in ext_map:
                return ext_map[ext]

        stripped = content.lstrip()
        first_line = stripped.splitlines()[0].strip() if stripped.splitlines() else ""
        if first_line.upper().startswith("WEBVTT"):
            return "vtt"
        if stripped.startswith("{") or stripped.startswith("["):
            return "json"
        if any(_SRT_ARROW_RE.match(line) for line in stripped.splitlines()[:25]):
            return "srt"
        if any(_MD_TIMESTAMP_MARKER_RE.match(line) for line in stripped.splitlines()[:50]):
            return "markdown"

        raise TranscriptParseError(
            "Unable to auto-detect transcript format; pass --input-format {srt,vtt,json,markdown}."
        )

    def parse_file(
        self, path: Path, *, input_format: str = "auto"
    ) -> ParsedTranscript:
        """Read and parse a local transcript file.

        Args:
            path: Local path to ``.srt``, ``.vtt``, ``.json``, or ``.md`` file.
            input_format: Explicit format or ``"auto"``.

        Returns:
            Normalized :class:`ParsedTranscript`.

        Raises:
            InputReadError: File missing or unreadable.
            TranscriptParseError: Invalid syntax or unsupported transcript layout.
        """
        content = self.read_utf8_text(path)
        resolved = self.detect_format(
            content, source_path=path, explicit_format=input_format
        )
        parsed = self.parse_text(content, input_format=resolved, source_name=path.name)
        return ParsedTranscript(
            source_format=parsed.source_format,
            cues=parsed.cues,
            metadata=parsed.metadata.with_source(
                source_file=path.name, source_format=parsed.source_format
            ),
            warnings=parsed.warnings,
        )

    def parse_text(
        self, content: str, *, input_format: str, source_name: str = "<memory>"
    ) -> ParsedTranscript:
        """Parse transcript text using the resolved format parser.

        Args:
            content: UTF-8 transcript content.
            input_format: Format name (``srt``, ``vtt``, ``json``, ``markdown``, or ``auto``).
            source_name: Diagnostic source label.

        Returns:
            Normalized :class:`ParsedTranscript`.

        Raises:
            TranscriptParseError: If content is empty or malformed for the target format.
        """
        clean = content.lstrip("\ufeff")
        if not clean.strip():
            raise TranscriptParseError(f"Transcript content is empty: {source_name}")
        fmt = self.detect_format(clean, explicit_format=input_format)

        if fmt == "srt":
            return self._parse_srt(clean, source_name)
        if fmt == "vtt":
            return self._parse_vtt(clean, source_name)
        if fmt == "json":
            return self._parse_json(clean, source_name)
        if fmt == "markdown":
            return self._parse_markdown(clean, source_name)
        raise TranscriptParseError(f"Unsupported transcript format: {fmt}")

    def _parse_srt(self, content: str, source_name: str) -> ParsedTranscript:
        """Parse SubRip (``.srt``) caption blocks.

        Args:
            content: Normalized UTF-8 SRT payload without BOM.
            source_name: Label used in diagnostics and error messages.

        Returns:
            Normalized :class:`ParsedTranscript`.

        Raises:
            TranscriptParseError: If cue blocks lack valid timestamps or no cues remain.
        """
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        blocks = re.split(r"\n\s*\n+", normalized.strip())
        cues: list[TranscriptCue] = []
        warnings: list[str] = []

        for block_idx, block in enumerate(blocks, start=1):
            lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
            if not lines:
                continue
            cue_id: str | None = None
            arrow_line_idx = 0
            match = _SRT_ARROW_RE.match(lines[0])
            if not match:
                if len(lines) >= 2 and _SRT_ARROW_RE.match(lines[1]):
                    cue_id = lines[0].strip()
                    arrow_line_idx = 1
                    match = _SRT_ARROW_RE.match(lines[1])
                else:
                    raise TranscriptParseError(
                        f"Malformed SRT block #{block_idx} in {source_name}: missing timestamp line"
                    )

            start_sec = parse_timestamp(match.group("start"))
            end_sec = parse_timestamp(match.group("end"))
            body_raw = " ".join(line.strip() for line in lines[arrow_line_idx + 1 :])
            speaker, text = _extract_speaker_and_text(body_raw)
            if not text:
                warnings.append(f"Skipped empty SRT cue block #{block_idx}.")
                continue
            cues.append(
                TranscriptCue(
                    index=len(cues) + 1,
                    start_seconds=start_sec,
                    end_seconds=end_sec,
                    text=text,
                    speaker=speaker,
                    cue_id=cue_id,
                )
            )

        ordered_cues, final_warnings = _finalize_cues(cues, warnings, source_name)
        return ParsedTranscript(
            source_format="srt",
            cues=ordered_cues,
            metadata=EpisodeMetadata(source_file=source_name, source_format="srt"),
            warnings=final_warnings,
        )

    def _parse_vtt(self, content: str, source_name: str) -> ParsedTranscript:
        """Parse WebVTT (``.vtt``) caption blocks, voice tags, and comments.

        Args:
            content: Normalized UTF-8 WebVTT payload without BOM.
            source_name: Label used in diagnostics and error messages.

        Returns:
            Normalized :class:`ParsedTranscript`.

        Raises:
            TranscriptParseError: If the ``WEBVTT`` header is missing or cues fail to parse.
        """
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        blocks = re.split(r"\n\s*\n+", normalized.strip())
        if not blocks:
            raise TranscriptParseError(f"Empty WebVTT file: {source_name}")

        header_lines = [line.strip() for line in blocks[0].split("\n") if line.strip()]
        if not header_lines or not re.match(r"^WEBVTT(?:\s|$)", header_lines[0]):
            raise TranscriptParseError(
                f"Invalid WebVTT header in {source_name}: expected 'WEBVTT' on first line"
            )

        cues: list[TranscriptCue] = []
        warnings: list[str] = []

        for block_idx, block in enumerate(blocks[1:], start=2):
            lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
            if not lines:
                continue
            head_upper = lines[0].strip().upper()
            if (
                head_upper == "NOTE"
                or head_upper.startswith("NOTE ")
                or head_upper.startswith("NOTE\t")
                or head_upper.startswith("STYLE")
                or head_upper.startswith("REGION")
            ):
                continue

            cue_id: str | None = None
            arrow_line_idx = 0
            match = _VTT_ARROW_RE.match(lines[0])
            if not match:
                if len(lines) >= 2 and _VTT_ARROW_RE.match(lines[1]):
                    cue_id = lines[0].strip()
                    arrow_line_idx = 1
                    match = _VTT_ARROW_RE.match(lines[1])
                else:
                    raise TranscriptParseError(
                        f"Malformed WebVTT block #{block_idx} in {source_name}: missing timestamp line"
                    )

            start_sec = parse_timestamp(match.group("start"))
            end_sec = parse_timestamp(match.group("end"))
            body_raw = " ".join(line.strip() for line in lines[arrow_line_idx + 1 :])
            speaker, text = _extract_speaker_and_text(body_raw)
            if not text:
                warnings.append(f"Skipped empty WebVTT cue block #{block_idx}.")
                continue
            cues.append(
                TranscriptCue(
                    index=len(cues) + 1,
                    start_seconds=start_sec,
                    end_seconds=end_sec,
                    text=text,
                    speaker=speaker,
                    cue_id=cue_id,
                )
            )

        ordered_cues, final_warnings = _finalize_cues(cues, warnings, source_name)
        return ParsedTranscript(
            source_format="vtt",
            cues=ordered_cues,
            metadata=EpisodeMetadata(source_file=source_name, source_format="vtt"),
            warnings=final_warnings,
        )

    def _estimate_duration(self, text: str) -> float:
        """Estimate speaking duration for an open-ended final cue.

        Args:
            text: Spoken words of the final cue.

        Returns:
            Estimated duration in seconds (minimum ``1.0``).
        """
        words = len(text.split())
        seconds = words / (self._default_wpm / 60.0)
        return round(max(1.0, seconds), 2)

    def _parse_json(self, content: str, source_name: str) -> ParsedTranscript:
        """Parse timestamped JSON transcript arrays or structured episode objects.

        Args:
            content: Decoded JSON payload string.
            source_name: Label used in diagnostics and error messages.

        Returns:
            Normalized :class:`ParsedTranscript` with extracted metadata if present.

        Raises:
            TranscriptParseError: If JSON syntax or segment structure is invalid.
        """
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise TranscriptParseError(f"Invalid JSON in {source_name}: {exc}") from exc

        metadata_dict: dict[str, Any] = {}
        raw_items: Any = None
        if isinstance(payload, list):
            raw_items = payload
        elif isinstance(payload, dict):
            nested_meta = payload.get("metadata") or payload.get("episode")
            if isinstance(nested_meta, dict):
                metadata_dict.update(nested_meta)
            metadata_dict.update({k: v for k, v in payload.items() if isinstance(v, (str, int, float))})
            for key in ("segments", "utterances", "cues", "items", "chunks", "transcript"):
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    raw_items = candidate
                    break
        else:
            raise TranscriptParseError(
                f"JSON transcript in {source_name} must be a list or object with segments."
            )

        if not isinstance(raw_items, list):
            raise TranscriptParseError(
                f"JSON transcript in {source_name} lacks a segment list ('segments', 'utterances', 'cues', or top-level array)."
            )

        parsed_rows: list[tuple[float, float | None, str, str | None, str | None]] = []
        warnings: list[str] = []

        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                raise TranscriptParseError(
                    f"JSON segment #{idx} in {source_name} must be an object."
                )
            start_sec, end_sec = self._extract_json_times(item, idx, source_name)
            raw_text = (
                item.get("text")
                or item.get("content")
                or item.get("utterance")
                or item.get("transcript")
                or ""
            )
            if not isinstance(raw_text, str):
                raise TranscriptParseError(
                    f"JSON segment #{idx} text in {source_name} must be a string."
                )
            explicit_speaker = (
                item.get("speaker")
                or item.get("speaker_name")
                or item.get("voice")
                or item.get("author")
            )
            if explicit_speaker is not None and not isinstance(explicit_speaker, str):
                explicit_speaker = str(explicit_speaker)
            speaker, clean_text = _extract_speaker_and_text(raw_text, explicit_speaker)
            if not clean_text:
                warnings.append(f"Skipped empty JSON segment #{idx}.")
                continue
            cue_id = str(item["id"]) if "id" in item and item["id"] is not None else None
            parsed_rows.append((start_sec, end_sec, clean_text, speaker, cue_id))

        cues = self._resolve_open_end_times(parsed_rows)
        ordered_cues, final_warnings = _finalize_cues(cues, warnings, source_name)

        meta = EpisodeMetadata(
            episode_title=str(
                metadata_dict.get("episode_title")
                or metadata_dict.get("title")
                or ""
            ).strip(),
            podcast_title=str(
                metadata_dict.get("podcast_title")
                or metadata_dict.get("show_title")
                or ""
            ).strip(),
            episode_id=str(
                metadata_dict.get("episode_id")
                or metadata_dict.get("guid")
                or metadata_dict.get("id")
                or ""
            ).strip(),
            published_at=str(
                metadata_dict.get("published_at")
                or metadata_dict.get("pub_date")
                or ""
            ).strip(),
            audio_url=str(metadata_dict.get("audio_url") or "").strip(),
            episode_url=str(
                metadata_dict.get("episode_url") or metadata_dict.get("url") or ""
            ).strip(),
            source_file=source_name,
            source_format="json",
        )
        return ParsedTranscript(
            source_format="json",
            cues=ordered_cues,
            metadata=meta,
            warnings=final_warnings,
        )

    @staticmethod
    def _extract_json_times(
        item: dict[str, Any], idx: int, source_name: str
    ) -> tuple[float, float | None]:
        """Extract start and optional end timestamps from flexible JSON segment keys.

        Args:
            item: JSON segment mapping.
            idx: One-based segment index for error messages.
            source_name: Label used in error diagnostics.

        Returns:
            Tuple of ``(start_seconds, optional_end_seconds)``.

        Raises:
            TranscriptParseError: If no valid start timestamp field is found.
        """
        ms_start_keys = ("start_ms", "startMs")
        sec_start_keys = ("start", "start_seconds", "start_time", "from", "offset")
        ms_end_keys = ("end_ms", "endMs")
        sec_end_keys = ("end", "end_seconds", "end_time", "to")

        start_sec: float | None = None
        end_sec: float | None = None

        for key in ms_start_keys:
            if item.get(key) is not None:
                start_sec = parse_timestamp(item[key], milliseconds=True)
                break
        if start_sec is None:
            for key in sec_start_keys:
                if item.get(key) is not None:
                    start_sec = parse_timestamp(item[key], milliseconds=False)
                    break

        for key in ms_end_keys:
            if item.get(key) is not None:
                end_sec = parse_timestamp(item[key], milliseconds=True)
                break
        if end_sec is None:
            for key in sec_end_keys:
                if item.get(key) is not None:
                    end_sec = parse_timestamp(item[key], milliseconds=False)
                    break

        if start_sec is None and isinstance(item.get("timestamp"), str):
            ts_text = item["timestamp"].strip()
            parts = re.split(r"\s*(?:-->|->|[-–—])\s*", ts_text, maxsplit=1)
            start_sec = parse_timestamp(parts[0])
            if len(parts) == 2 and parts[1]:
                end_sec = parse_timestamp(parts[1])

        if start_sec is None:
            raise TranscriptParseError(
                f"JSON segment #{idx} in {source_name} is missing a start timestamp."
            )
        return start_sec, end_sec

    def _parse_markdown(self, content: str, source_name: str) -> ParsedTranscript:
        """Parse timestamped Markdown transcripts with optional metadata headers.

        Args:
            content: Decoded UTF-8 Markdown payload.
            source_name: Label used in diagnostics and error messages.

        Returns:
            Normalized :class:`ParsedTranscript`.

        Raises:
            TranscriptParseError: If zero timestamped turns are discovered.
        """
        lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        meta_fields: dict[str, str] = {}
        parsed_rows: list[tuple[float, float | None, str, str | None, str | None]] = []
        warnings: list[str] = []

        active_start: float | None = None
        active_end: float | None = None
        active_lines: list[str] = []

        def flush_active() -> None:
            """Persist the currently accumulated Markdown timestamp block as a cue row.

            Returns:
                None.
            """
            if active_start is None:
                return
            combined = " ".join(part.strip() for part in active_lines if part.strip())
            speaker, text = _extract_speaker_and_text(combined)
            if not text:
                warnings.append(
                    f"Skipped empty Markdown timestamp block at {active_start}s."
                )
                return
            parsed_rows.append((active_start, active_end, text, speaker, None))

        for line in lines:
            stripped = line.strip()
            marker = _MD_TIMESTAMP_MARKER_RE.match(line)
            if marker:
                start_raw = marker.group("start_b") or marker.group("start_p")
                end_raw = marker.group("end_b") or marker.group("end_p")
                flush_active()
                active_start = parse_timestamp(start_raw)
                active_end = parse_timestamp(end_raw) if end_raw else None
                rest = (marker.group("rest") or "").strip()
                active_lines = [rest] if rest else []
                continue

            if active_start is None:
                if stripped.startswith("# "):
                    meta_fields.setdefault("episode_title", stripped[2:].strip())
                    continue
                meta_match = _MD_META_RE.match(line)
                if meta_match:
                    key = meta_match.group("key").lower()
                    val = meta_match.group("val").strip()
                    if key in ("podcast", "show"):
                        meta_fields["podcast_title"] = val
                    elif key in ("episode", "title"):
                        meta_fields["episode_title"] = val
                    elif key in ("guid", "id"):
                        meta_fields["episode_id"] = val
                    elif key in ("published", "date"):
                        meta_fields["published_at"] = val
                    elif key in ("audio", "audio_url"):
                        meta_fields["audio_url"] = val
                    elif key in ("url", "episode_url"):
                        meta_fields["episode_url"] = val
                continue

            if stripped in ("---", "***", "___"):
                continue
            if stripped:
                active_lines.append(stripped)

        flush_active()
        cues = self._resolve_open_end_times(parsed_rows)
        ordered_cues, final_warnings = _finalize_cues(cues, warnings, source_name)
        meta = EpisodeMetadata(
            episode_title=meta_fields.get("episode_title", ""),
            podcast_title=meta_fields.get("podcast_title", ""),
            episode_id=meta_fields.get("episode_id", ""),
            published_at=meta_fields.get("published_at", ""),
            audio_url=meta_fields.get("audio_url", ""),
            episode_url=meta_fields.get("episode_url", ""),
            source_file=source_name,
            source_format="markdown",
        )
        return ParsedTranscript(
            source_format="markdown",
            cues=ordered_cues,
            metadata=meta,
            warnings=final_warnings,
        )

    def _resolve_open_end_times(
        self,
        rows: list[tuple[float, float | None, str, str | None, str | None]],
    ) -> list[TranscriptCue]:
        """Fill missing end timestamps using the following cue start or speaking rate.

        Args:
            rows: Parsed raw tuples ``(start, end, text, speaker, cue_id)``.

        Returns:
            List of :class:`TranscriptCue` objects with resolved end times.
        """
        if not rows:
            return []
        rows_sorted = sorted(rows, key=lambda row: row[0])
        cues: list[TranscriptCue] = []
        for idx, (start_sec, end_sec, text, speaker, cue_id) in enumerate(rows_sorted):
            resolved_end = end_sec
            if resolved_end is None:
                if idx + 1 < len(rows_sorted) and rows_sorted[idx + 1][0] >= start_sec:
                    resolved_end = rows_sorted[idx + 1][0]
                else:
                    resolved_end = round(start_sec + self._estimate_duration(text), 3)
            cues.append(
                TranscriptCue(
                    index=idx + 1,
                    start_seconds=start_sec,
                    end_seconds=resolved_end,
                    text=text,
                    speaker=speaker,
                    cue_id=cue_id,
                )
            )
        return cues
