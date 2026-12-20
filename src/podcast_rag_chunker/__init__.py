"""Offline Podcast RSS preflight and speaker-turn-safe RAG transcript chunker."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .chunker import SemanticRagChunker, TokenEstimator
from .models import (
    ChunkConfigError,
    ChunkingResult,
    EpisodeMetadata,
    InputReadError,
    OutputOverwriteError,
    ParsedTranscript,
    PodcastRagChunkerError,
    RagChunk,
    RssEpisodeRecord,
    RssParseError,
    RssPreflightResult,
    SpeakerTurn,
    TranscriptCue,
    TranscriptParseError,
    UrlValidationResult,
    format_hhmmss,
    parse_timestamp,
)
from .parsers import TranscriptParser
from .preflight import AudioUrlValidator, PodcastRssInspector

if TYPE_CHECKING:
    from .cli import PodcastRagCli, main

__version__ = "0.1.1"


def __getattr__(name: str) -> Any:
    """Lazily expose CLI entry points so ``python -m podcast_rag_chunker.cli`` avoids runpy warnings.

    Args:
        name: Attribute requested from package namespace.

    Returns:
        Exported CLI class or entry function matching ``name``.

    Raises:
        AttributeError: If ``name`` is not exported by ``podcast_rag_chunker``.
    """
    if name in {"PodcastRagCli", "main"}:
        from .cli import PodcastRagCli, main

        return PodcastRagCli if name == "PodcastRagCli" else main
    raise AttributeError(f"module 'podcast_rag_chunker' has no attribute {name!r}")


__all__ = [
    "__version__",
    "AudioUrlValidator",
    "ChunkConfigError",
    "ChunkingResult",
    "EpisodeMetadata",
    "InputReadError",
    "OutputOverwriteError",
    "ParsedTranscript",
    "PodcastRagChunkerError",
    "PodcastRagCli",
    "PodcastRssInspector",
    "RagChunk",
    "RssEpisodeRecord",
    "RssParseError",
    "RssPreflightResult",
    "SemanticRagChunker",
    "SpeakerTurn",
    "TokenEstimator",
    "TranscriptCue",
    "TranscriptParseError",
    "TranscriptParser",
    "UrlValidationResult",
    "format_hhmmss",
    "main",
    "parse_timestamp",
]
