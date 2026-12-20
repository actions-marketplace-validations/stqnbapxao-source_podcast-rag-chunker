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
    ChunkingResult,
    EpisodeMetadata,
    OutputOverwriteError,
    ParsedTranscript,
    PodcastRagChunkerError,
    RssPreflightResult,
    format_hhmmss,
)
from .parsers import SUPPORTED_INPUT_FORMATS, TranscriptParser
from .preflight import PodcastRssInspector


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
        try:
            args = self._parser().parse_args(argv)

            if args.command == "preflight":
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
