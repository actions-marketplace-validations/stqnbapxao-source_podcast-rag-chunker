"""Command-line interface and deterministic renderers for podcast-rag-chunker."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .chunker import SemanticRagChunker
from .models import (
    ChunkConfigError,
    ChunkingResult,
    EpisodeMetadata,
    InputReadError,
    OutputOverwriteError,
    ParsedTranscript,
    PodcastRagChunkerError,
    RssParseError,
    RssPreflightResult,
    TranscriptParseError,
    format_hhmmss,
)
from .parsers import SUPPORTED_INPUT_FORMATS, TranscriptParser
from .preflight import PodcastRssInspector

_MCP_ENDPOINT = "https://structmint-mcp.denkiz-aurora-web.workers.dev/mcp"
_REMOTE_URL_PREFIXES = ("http://", "https://", "http:/", "https:/")
_AUDIO_VIDEO_SUFFIXES = frozenset(
    {".mp3", ".mp4", ".m4a", ".wav", ".ogg", ".opus", ".flac", ".aac", ".webm", ".mkv"}
)


def _wants_json_mode(argv: Sequence[str] | None, parsed_format: str | None = None) -> bool:
    """Return True when ``--format json`` or ``--json`` was passed to the CLI.

    Args:
        argv: Explicit CLI argument sequence, or None to inspect ``sys.argv[1:]``.
        parsed_format: Parsed ``--format`` option value if available.

    Returns:
        True if JSON output formatting was selected.
    """
    if parsed_format == "json":
        return True
    tokens = list(sys.argv[1:] if argv is None else argv)
    for idx, token in enumerate(tokens):
        if token == "--json" or token == "--format=json":
            return True
        if token == "--format" and idx + 1 < len(tokens) and tokens[idx + 1] == "json":
            return True
    return False


def _find_remote_url(paths: Sequence[Path | None]) -> str | None:
    """Return the first CLI path argument that begins with an HTTP(S) URL scheme.

    Args:
        paths: Path options or positional arguments supplied to the subcommand.

    Returns:
        Remote URL string if found, otherwise None.
    """
    for path in paths:
        if path is None:
            continue
        raw = str(path)
        if raw.casefold().startswith(_REMOTE_URL_PREFIXES):
            return raw
    return None


def _is_raw_media_input(paths: Sequence[Path | None], message: str) -> bool:
    """Detect binary audio/video files passed to offline transcript commands.

    Args:
        paths: Input file paths passed to ``chunk`` or ``inspect``.
        message: Exception text produced during reading or parsing.

    Returns:
        True if an input carries an audio/video suffix or binary UTF-8 decode failure.
    """
    for path in paths:
        if path is not None and path.suffix.casefold() in _AUDIO_VIDEO_SUFFIXES:
            return True
    lowered = message.casefold()
    return any(
        marker in lowered
        for marker in ("binary audio", "not valid utf-8", "raw audio", "null bytes")
    )


def _error_payload(
    exc: Exception,
    source_paths: Sequence[Path | None],
) -> dict[str, object]:
    """Build a structured JSON error payload for exit code 2 failures.

    Args:
        exc: Captured domain or filesystem exception.
        source_paths: Positional/option input paths from the failed command.

    Returns:
        JSON-serializable error object with honest local-vs-cloud routing.
    """
    message = str(exc)
    remote = _find_remote_url(source_paths)

    if remote is not None:
        code = "REMOTE_FEED_OR_AUDIO_UNSUPPORTED"
        local_viable = False
        reason = (
            "podcast-rag-chunker validates local XML feeds and chunks local transcript files "
            "offline; fetching remote feeds or transcribing uncaptioned remote audio URLs "
            "requires hosted execution."
        )
        next_step: dict[str, object] | None = {
            "type": "optional_cloud_mcp",
            "mcp_tool": "structmint_transcribe_audio_podcast",
            "apify_actor": "structmint/audio-podcast-transcriber",
            "mcp_endpoint": _MCP_ENDPOINT,
            "estimated_cost_usd": 0.0055,
            "maxTotalChargeUsd": 0.01,
            "free_allowance_note": (
                "Whisper INT8 $0.0045-$0.0055/min (or BYOK $0.0020-$0.0025/min), $0 on "
                "silent/failed/unchanged Watch Mode episodes; covered by Apify $5/mo free credit."
            ),
            "docs": "docs/CLOUD_APIFY.md",
        }
    elif _is_raw_media_input(source_paths, message):
        code = "RAW_AUDIO_TRANSCRIPTION_REQUIRED"
        local_viable = False
        reason = (
            "podcast-rag-chunker chunks existing text transcripts (.srt/.vtt/.json/.md) "
            "locally and bundles zero ASR/Whisper weights; transcribing raw MP3/MP4/WAV "
            "media requires hosted Whisper ASR."
        )
        next_step = {
            "type": "optional_cloud_mcp",
            "mcp_tool": "structmint_transcribe_audio_podcast",
            "apify_actor": "structmint/audio-podcast-transcriber",
            "mcp_endpoint": _MCP_ENDPOINT,
            "estimated_cost_usd": 0.0055,
            "maxTotalChargeUsd": 0.01,
            "free_allowance_note": (
                "Whisper INT8 $0.0045-$0.0055/min (or BYOK $0.0020-$0.0025/min), $0 on "
                "silent/failed/unchanged Watch Mode episodes; covered by Apify $5/mo free credit."
            ),
            "docs": "docs/CLOUD_APIFY.md",
        }
    elif isinstance(exc, OutputOverwriteError):
        code = "OUTPUT_OVERWRITE_ERROR"
        local_viable = True
        reason = "Refused to overwrite a protected input file; pass a distinct --output path."
        next_step = None
    elif isinstance(exc, ChunkConfigError):
        code = "CHUNK_CONFIG_ERROR"
        local_viable = True
        reason = "Invalid token budget configuration (check --max-tokens, --overlap-tokens, --min-tokens)."
        next_step = None
    elif isinstance(exc, RssParseError):
        code = "RSS_PARSE_ERROR"
        local_viable = True
        reason = "Local RSS/Atom XML feed could not be parsed or lacks episodes."
        next_step = None
    elif isinstance(exc, TranscriptParseError):
        code = "TRANSCRIPT_PARSE_ERROR"
        local_viable = True
        reason = "Local transcript file is malformed or lacks recognizable SRT/VTT/JSON/Markdown cues."
        next_step = None
    elif isinstance(exc, InputReadError):
        code = "INPUT_READ_ERROR"
        local_viable = True
        reason = "Local feed or transcript file is missing or unreadable."
        next_step = None
    else:
        code = "IO_ERROR"
        local_viable = True
        reason = "Local filesystem read/write failure."
        next_step = None

    return {
        "ok": False,
        "tool": "podcast-rag-chunker",
        "exit_code": 2,
        "error": {
            "code": code,
            "message": message,
            "boundary_reason": reason,
            "local_workaround_viable": local_viable,
            "next_step": next_step,
        },
    }


def _render_chunk_jsonl(result: ChunkingResult) -> str:
    """Serialize chunks as newline-delimited JSON objects (JSONL).

    Args:
        result: Completed chunking result.

    Returns:
        Newline-delimited JSON string ending with a newline.
    """
    lines = [json.dumps(chunk.to_dict(), ensure_ascii=False) for chunk in result.chunks]
    return "\n".join(lines) + "\n"


def _render_chunk_json(result: ChunkingResult) -> str:
    """Serialize complete chunking summary and chunk list as formatted JSON.

    Args:
        result: Completed chunking result.

    Returns:
        Pretty-printed JSON document string.
    """
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n"


def _render_chunk_markdown(result: ChunkingResult) -> str:
    """Render chunks as Markdown sections with ``[HH:MM:SS]`` citations and metadata.

    Args:
        result: Completed chunking result.

    Returns:
        Markdown document string ending with a newline.
    """
    lines = [
        "## Podcast RAG chunks",
        "",
        f"- source_format = {result.source_format}",
        f"- chunk_count = {result.chunk_count}",
        f"- total_cues = {result.total_cues}",
        f"- total_turns = {result.total_turns}",
        f"- total_tokens = {result.total_tokens}",
        f"- duration = {format_hhmmss(result.duration_seconds)}",
        f"- speakers = {', '.join(result.speakers) if result.speakers else 'unattributed'}",
    ]
    meta = result.metadata.to_dict()
    if meta:
        for key in (
            "podcast_title",
            "episode_title",
            "episode_id",
            "published_at",
            "audio_url",
            "episode_url",
            "transcript_url",
        ):
            if key in meta:
                lines.append(f"- {key} = {meta[key]}")

    for warning in result.warnings:
        lines.append(f"- warning = {warning}")

    for chunk in result.chunks:
        speaker_label = ", ".join(chunk.speakers) if chunk.speakers else "unattributed"
        lines.extend(
            [
                "",
                f"### {chunk.chunk_id} {chunk.citation} ({chunk.token_count} tokens | {speaker_label})",
                "",
                chunk.text,
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _render_preflight_report(result: RssPreflightResult, *, markdown: bool) -> str:
    """Render human-readable text or Markdown report for RSS & audio URL preflight.

    Args:
        result: Completed preflight inspection result.
        markdown: Emit Markdown headings and table syntax when True.

    Returns:
        Formatted preflight report string ending with a newline.
    """
    prefix = "- " if markdown else ""
    lines = [
        "## Podcast RSS preflight" if markdown else "Podcast RSS preflight",
        "",
        f"{prefix}feed_format = {result.feed_format}",
    ]
    if result.feed_title:
        lines.append(f"{prefix}feed_title = {result.feed_title}")
    if result.feed_link:
        lines.append(f"{prefix}feed_link = {result.feed_link}")
    lines.extend(
        [
            f"{prefix}total_episodes = {result.total_episodes}",
            f"{prefix}inspected_episodes = {result.inspected_episodes}",
            f"{prefix}standalone_urls = {len(result.direct_urls)}",
            f"{prefix}valid_audio_count = {result.valid_audio_count}",
            f"{prefix}invalid_audio_count = {result.invalid_audio_count}",
            f"{prefix}episodes_with_transcript_tag = {result.episodes_with_transcript_tag}",
        ]
    )

    if result.episodes:
        lines.append("")
        if markdown:
            lines.extend(
                [
                    "| # | Episode | Status | Classification | Transcript Tag | Audio URL / Reason |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
        for ep in result.episodes:
            status = "PASS" if ep.url_validation.valid else "FAIL"
            t_flag = "yes" if ep.has_transcript_tag else "no"
            detail = (
                ep.audio_url
                if ep.url_validation.valid
                else f"{ep.url_validation.reason} ({ep.audio_url or 'empty'})"
            )
            if markdown:
                safe_title = ep.title.replace("|", r"\|")
                safe_detail = detail.replace("|", r"\|")
                lines.append(
                    f"| {ep.index} | {safe_title} | {status} | {ep.url_validation.classification} | {t_flag} | {safe_detail} |"
                )
            else:
                lines.append(
                    f"[{status}] #{ep.index} {ep.title} | {ep.url_validation.classification} | transcript={t_flag} | {detail}"
                )

    if result.direct_urls:
        lines.append("")
        for item in result.direct_urls:
            status = "PASS" if item.valid else "FAIL"
            lines.append(
                f"{prefix}[{status}] {item.url or '(empty)'} -> {item.classification}: {item.reason}"
            )

    for warning in result.warnings:
        lines.append(f"{prefix}Warning: {warning}")
    for ep in result.episodes:
        for warn in (*ep.warnings, *ep.url_validation.warnings):
            lines.append(f"{prefix}Warning (#{ep.index} {ep.title}): {warn}")
    for item in result.direct_urls:
        for warn in item.warnings:
            lines.append(f"{prefix}Warning ({item.url}): {warn}")

    return "\n".join(lines).rstrip() + "\n"


def _render_inspect_report(
    parsed: ParsedTranscript,
    chunk_preview: ChunkingResult,
    *,
    fmt: str,
) -> str:
    """Render transcript summary statistics and chunk estimate.

    Args:
        parsed: Parsed local transcript object.
        chunk_preview: Dry-run chunking output for token and chunk estimates.
        fmt: Desired output format (``text``, ``json``, or ``markdown``).

    Returns:
        Rendered summary string ending with a newline.
    """
    payload = {
        "source_file": parsed.metadata.source_file,
        "source_format": parsed.source_format,
        "cue_count": parsed.cue_count,
        "speaker_turns": chunk_preview.total_turns,
        "duration_seconds": parsed.duration_seconds,
        "duration_hhmmss": format_hhmmss(parsed.duration_seconds),
        "speakers": list(parsed.speakers),
        "estimated_chunks": chunk_preview.chunk_count,
        "estimated_tokens": chunk_preview.total_tokens,
        "max_tokens": chunk_preview.max_tokens,
        "overlap_tokens": chunk_preview.overlap_tokens,
        "warnings": list(parsed.warnings),
    }
    if fmt == "json":
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    markdown = fmt == "markdown"
    prefix = "- " if markdown else ""
    lines = [
        "## Transcript inspection" if markdown else "Transcript inspection",
        "",
        f"{prefix}source_format = {payload['source_format']}",
        f"{prefix}cue_count = {payload['cue_count']}",
        f"{prefix}speaker_turns = {payload['speaker_turns']}",
        f"{prefix}duration = {payload['duration_hhmmss']}",
        f"{prefix}speakers = {', '.join(parsed.speakers) if parsed.speakers else 'unattributed'}",
        f"{prefix}estimated_chunks = {payload['estimated_chunks']}",
        f"{prefix}estimated_tokens = {payload['estimated_tokens']}",
    ]
    for warn in parsed.warnings:
        lines.append(f"{prefix}warning = {warn}")
    return "\n".join(lines).rstrip() + "\n"


class PodcastRagCli:
    """Coordinate argument parsing, offline RSS preflight, RAG chunking, and safe file output."""

    @staticmethod
    def _parser() -> argparse.ArgumentParser:
        """Build the CLI argument parser with ``preflight``, ``chunk``, and ``inspect`` subcommands.

        Returns:
            Configured :class:`argparse.ArgumentParser`.
        """
        parser = argparse.ArgumentParser(
            prog="podcast-rag-chunker",
            description=(
                "Offline Podcast RSS audio-URL preflight & speaker-turn-safe "
                "SRT/VTT/JSON/Markdown RAG chunker."
            ),
        )
        commands = parser.add_subparsers(dest="command", required=True)

        preflight = commands.add_parser(
            "preflight",
            help="Validate Podcast RSS XML enclosures and media URLs offline",
        )
        preflight.add_argument(
            "feed",
            nargs="?",
            type=Path,
            help="Optional path to local RSS 2.0 or Atom 1.0 XML feed",
        )
        preflight.add_argument(
            "--url",
            dest="urls",
            action="append",
            default=[],
            help="Standalone audio/media URL to validate (repeatable)",
        )
        preflight.add_argument(
            "--max-episodes",
            type=int,
            default=None,
            help="Optional maximum number of episodes to inspect from the feed",
        )
        preflight.add_argument(
            "--format",
            choices=("text", "json", "markdown"),
            default="text",
        )
        preflight.add_argument(
            "--json",
            dest="format",
            action="store_const",
            const="json",
            help="Alias for --format json",
        )
        preflight.add_argument(
            "--fail-on-warning",
            action="store_true",
            help="Also exit 1 when non-fatal hygiene warnings are found",
        )
        preflight.add_argument(
            "--output",
            type=Path,
            help="Write preflight report to a local file instead of stdout",
        )

        chunk = commands.add_parser(
            "chunk",
            help="Parse SRT/VTT/JSON/Markdown transcript into speaker-turn-safe RAG chunks",
        )
        chunk.add_argument("transcript", type=Path, help="Path to local transcript file")
        chunk.add_argument(
            "--input-format",
            choices=SUPPORTED_INPUT_FORMATS,
            default="auto",
            help="Transcript format override (default: auto)",
        )
        chunk.add_argument(
            "--format",
            choices=("jsonl", "json", "markdown"),
            default="jsonl",
            help="Output format (default: jsonl)",
        )
        chunk.add_argument(
            "--json",
            dest="format",
            action="store_const",
            const="json",
            help="Alias for --format json",
        )
        chunk.add_argument("--max-tokens", type=int, default=350)
        chunk.add_argument("--overlap-tokens", type=int, default=40)
        chunk.add_argument("--min-tokens", type=int, default=40)
        chunk.add_argument(
            "--split-on-speaker",
            action="store_true",
            help="Never merge two distinct speakers into one chunk",
        )
        chunk.add_argument(
            "--speaker-timestamps",
            action="store_true",
            help="Prefix each speaker turn line with [HH:MM:SS]",
        )
        chunk.add_argument("--rss", type=Path, help="Optional RSS/Atom XML for episode metadata")
        chunk.add_argument("--episode-guid", default="", help="Match episode GUID in --rss")
        chunk.add_argument("--episode-title", default="", help="Match episode title in --rss or set title")
        chunk.add_argument("--episode-index", type=int, default=None, help="1-based episode index in --rss")
        chunk.add_argument("--podcast-title", default="", help="Override podcast show title")
        chunk.add_argument("--episode-url", default="", help="Override episode webpage URL")
        chunk.add_argument("--audio-url", default="", help="Override episode audio URL")
        chunk.add_argument("--published-at", default="", help="Override episode publication date")
        chunk.add_argument(
            "--output",
            type=Path,
            help="Write chunks to a local file instead of stdout",
        )

        inspect = commands.add_parser(
            "inspect",
            help="Inspect transcript cues, speaker turns, duration, and token estimates",
        )
        inspect.add_argument("transcript", type=Path, help="Path to local transcript file")
        inspect.add_argument(
            "--input-format",
            choices=SUPPORTED_INPUT_FORMATS,
            default="auto",
        )
        inspect.add_argument("--max-tokens", type=int, default=350)
        inspect.add_argument("--overlap-tokens", type=int, default=40)
        inspect.add_argument(
            "--format",
            choices=("text", "json", "markdown"),
            default="text",
        )
        inspect.add_argument(
            "--json",
            dest="format",
            action="store_const",
            const="json",
            help="Alias for --format json",
        )
        inspect.add_argument(
            "--output",
            type=Path,
            help="Write inspection report to a local file instead of stdout",
        )

        return parser

    @staticmethod
    def _write_output(
        text: str,
        output: Path | None = None,
        protected: Sequence[Path | None] = (),
    ) -> None:
        """Write rendered output safely while guarding against overwriting input files.

        Args:
            text: Rendered report or chunk payload.
            output: Destination path, or ``None`` for stdout.
            protected: Local input file paths that must never be overwritten.

        Returns:
            None.

        Raises:
            OutputOverwriteError: If ``output`` points to the same file as a protected input.
            OSError: If writing to stdout or ``output`` fails.
        """
        if output is None:
            sys.stdout.write(text)
            return

        try:
            target_real = os.path.realpath(output)
            for src in protected:
                if src is None:
                    continue
                same_existing = output.exists() and src.exists() and output.samefile(src)
                same_resolved = target_real == os.path.realpath(src)
                if same_existing or same_resolved:
                    raise OutputOverwriteError(
                        f"Refusing to overwrite protected input file: {output}"
                    )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8", newline="")
        except OutputOverwriteError:
            raise
        except (OSError, UnicodeError) as exc:
            raise OSError(f"Cannot write {output} ({exc})") from exc

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Execute a CLI subcommand and return deterministic process exit code.

        Args:
            argv: Optional argument list excluding program name.

        Returns:
            ``0`` on clean pass, ``1`` when preflight detects invalid/non-audio URLs,
            or ``2`` on invalid arguments, parse errors, or I/O overwrite protection.
        """
        args: argparse.Namespace | None = None
        source_paths: list[Path | None] = []
        try:
            args = self._parser().parse_args(argv)

            if args.command == "preflight":
                source_paths = [args.feed]
                remote = _find_remote_url(source_paths)
                if remote is not None:
                    raise InputReadError(
                        f"Remote feed or audio URL is outside offline local file parsing: {remote}"
                    )
                inspector = PodcastRssInspector()
                if args.feed is not None:
                    result = inspector.inspect_file(
                        args.feed,
                        extra_urls=args.urls,
                        max_episodes=args.max_episodes,
                    )
                else:
                    result = inspector.inspect_urls(args.urls)
                rendered = (
                    json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n"
                    if args.format == "json"
                    else _render_preflight_report(
                        result, markdown=args.format == "markdown"
                    )
                )
                self._write_output(rendered, args.output, (args.feed,))
                failed = result.has_failures or (
                    args.fail_on_warning and result.has_warnings
                )
                return 1 if failed else 0

            if args.command == "chunk":
                source_paths = [args.transcript, args.rss]
                remote = _find_remote_url(source_paths)
                if remote is not None:
                    raise InputReadError(
                        f"Remote feed or audio URL is outside offline local file parsing: {remote}"
                    )
                if args.transcript.suffix.casefold() in _AUDIO_VIDEO_SUFFIXES:
                    raise InputReadError(
                        f"Binary audio/video file '{args.transcript.name}' requires ASR transcription before chunking"
                    )
                parser = TranscriptParser()
                parsed = parser.parse_file(
                    args.transcript, input_format=args.input_format
                )
                rss_meta: EpisodeMetadata | None = None
                if args.rss is not None:
                    inspector = PodcastRssInspector()
                    rss_res = inspector.inspect_file(args.rss)
                    rss_meta = inspector.find_episode_metadata(
                        rss_res,
                        guid=args.episode_guid or None,
                        title=args.episode_title or None,
                        index=args.episode_index,
                    )
                cli_override = EpisodeMetadata(
                    episode_title=args.episode_title.strip(),
                    podcast_title=args.podcast_title.strip(),
                    episode_id=args.episode_guid.strip(),
                    published_at=args.published_at.strip(),
                    audio_url=args.audio_url.strip(),
                    episode_url=args.episode_url.strip(),
                )
                effective_meta = (
                    rss_meta.merge(cli_override) if rss_meta is not None else cli_override
                )
                chunker = SemanticRagChunker(
                    max_tokens=args.max_tokens,
                    overlap_tokens=args.overlap_tokens,
                    min_tokens=args.min_tokens,
                    split_on_speaker=args.split_on_speaker,
                    include_speaker_timestamps=args.speaker_timestamps,
                )
                chunk_result = chunker.chunk(parsed, metadata=effective_meta)
                if args.format == "jsonl":
                    rendered = _render_chunk_jsonl(chunk_result)
                elif args.format == "json":
                    rendered = _render_chunk_json(chunk_result)
                else:
                    rendered = _render_chunk_markdown(chunk_result)
                self._write_output(
                    rendered, args.output, (args.transcript, args.rss)
                )
                return 0

            if args.command == "inspect":
                source_paths = [args.transcript]
                remote = _find_remote_url(source_paths)
                if remote is not None:
                    raise InputReadError(
                        f"Remote audio or transcript URL is outside offline local file parsing: {remote}"
                    )
                if args.transcript.suffix.casefold() in _AUDIO_VIDEO_SUFFIXES:
                    raise InputReadError(
                        f"Binary audio/video file '{args.transcript.name}' requires ASR transcription before inspection"
                    )
                parser = TranscriptParser()
                parsed = parser.parse_file(
                    args.transcript, input_format=args.input_format
                )
                chunker = SemanticRagChunker(
                    max_tokens=args.max_tokens,
                    overlap_tokens=args.overlap_tokens,
                    min_tokens=min(40, args.max_tokens),
                )
                preview = chunker.chunk(parsed)
                rendered = _render_inspect_report(
                    parsed, preview, fmt=args.format
                )
                self._write_output(rendered, args.output, (args.transcript,))
                return 0

            return 2
        except SystemExit as exc:
            if exc.code is None:
                return 0
            if isinstance(exc.code, int):
                return exc.code
            return 2
        except (PodcastRagChunkerError, OSError) as exc:
            parsed_fmt = getattr(args, "format", None) if args is not None else None
            if _wants_json_mode(argv, parsed_fmt):
                payload = _error_payload(exc, source_paths)
                sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            else:
                print(f"podcast-rag-chunker error — {exc}", file=sys.stderr)
            return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``podcast-rag-chunker`` console script.

    Args:
        argv: Optional CLI argument sequence excluding the executable name.

    Returns:
        Exit code ``0`` (success), ``1`` (preflight audio URL issues), or ``2`` (error).
    """
    return PodcastRagCli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
