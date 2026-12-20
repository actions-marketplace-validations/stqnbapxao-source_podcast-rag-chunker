"""Offline Podcast RSS preflight and speaker-turn-safe RAG transcript chunker."""

from __future__ import annotations

from .chunker import SemanticRagChunker, TokenEstimator
from .cli import PodcastRagCli, main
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

__version__ = "0.1.0"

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
