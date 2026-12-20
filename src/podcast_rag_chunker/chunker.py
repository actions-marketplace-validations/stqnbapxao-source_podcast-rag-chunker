"""Token-bounded, speaker-turn-safe semantic RAG chunking engine."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .models import (
    ChunkConfigError,
    ChunkingResult,
    EpisodeMetadata,
    ParsedTranscript,
    RagChunk,
    SpeakerTurn,
    TranscriptCue,
    format_hhmmss,
)

_TOKEN_UNIT_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[A-Za-z0-9_]+|[^\s\w]"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _slugify(value: str) -> str:
    """Create a deterministic filesystem- and vector-DB-safe identifier prefix.

    Args:
        value: Raw episode ID, title, or source filename.

    Returns:
        Lowercase ASCII slug capped at 48 characters.
    """
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return cleaned[:48] or "episode"


class TokenEstimator:
    """Zero-dependency deterministic BPE-like token estimator for RAG budgets.

    Counts CJK characters as 1 token, punctuation symbols as 1 token, and ASCII
    alphanumeric words as ``ceil(len(word) / 6)`` tokens so chunk sizes stay
    well-bounded without requiring external tokenizer downloads.
    """

    @staticmethod
    def count_tokens(text: str) -> int:
        """Estimate token count for rendered text.

        Args:
            text: Any UTF-8 string.

        Returns:
            Non-negative estimated token count.
        """
        if not text or not text.strip():
            return 0
        total = 0
        for token in _TOKEN_UNIT_RE.findall(text):
            if len(token) == 1 or not token.isascii():
                total += 1
            else:
                total += max(1, math.ceil(len(token) / 6))
        return total


@dataclass(frozen=True, slots=True)
class _SegmentUnit:
    """Internal atomic piece belonging to a single speaker turn.

    Args:
        turn_index: Sequential index of the originating :class:`SpeakerTurn`.
        speaker: Speaker label or ``None``.
        start_seconds: Start offset in seconds.
        end_seconds: End offset in seconds.
        text: Clean spoken text slice.
    """

    turn_index: int
    speaker: str | None
    start_seconds: float
    end_seconds: float
    text: str


class SemanticRagChunker:
    """Group transcript cues into speaker turns and pack token-bounded RAG chunks.

    Args:
        max_tokens: Maximum estimated tokens allowed in any output chunk's ``text``.
        overlap_tokens: Target token overlap carried from the tail of the prior chunk.
        min_tokens: Preferred minimum size before flushing at turn boundaries (never overrides ``max_tokens``).
        split_on_speaker: If True, never combine multiple distinct speakers in one chunk.
        include_speaker_timestamps: If True, prepend ``[HH:MM:SS]`` before each turn line.
        turn_gap_seconds: Maximum pause between consecutive same-speaker cues before starting a new turn.
        estimator: Optional custom :class:`TokenEstimator` instance.
    """

    def __init__(
        self,
        *,
        max_tokens: int = 350,
        overlap_tokens: int = 40,
        min_tokens: int = 40,
        split_on_speaker: bool = False,
        include_speaker_timestamps: bool = False,
        turn_gap_seconds: float = 8.0,
        estimator: TokenEstimator | None = None,
    ) -> None:
        """Validate chunking hyperparameters and initialize the chunker.

        Args:
            max_tokens: Must be ``>= 1``.
            overlap_tokens: Must satisfy ``0 <= overlap_tokens < max_tokens``.
            min_tokens: Must satisfy ``0 <= min_tokens <= max_tokens``.
            split_on_speaker: Keep each chunk limited to at most one speaker.
            include_speaker_timestamps: Prefix each speaker line with ``[HH:MM:SS]``.
            turn_gap_seconds: Pause threshold separating unattributed turns.
            estimator: Optional token estimator instance.

        Raises:
            ChunkConfigError: If token budgets violate required invariants.
        """
        if max_tokens <= 0:
            raise ChunkConfigError(f"max_tokens must be > 0, got {max_tokens}")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ChunkConfigError(
                f"overlap_tokens ({overlap_tokens}) must be >= 0 and < max_tokens ({max_tokens})"
            )
        if min_tokens < 0 or min_tokens > max_tokens:
            raise ChunkConfigError(
                f"min_tokens ({min_tokens}) must be >= 0 and <= max_tokens ({max_tokens})"
            )
        if turn_gap_seconds < 0:
            raise ChunkConfigError(
                f"turn_gap_seconds must be >= 0, got {turn_gap_seconds}"
            )
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self.split_on_speaker = split_on_speaker
        self.include_speaker_timestamps = include_speaker_timestamps
        self.turn_gap_seconds = turn_gap_seconds
        self.estimator = estimator or TokenEstimator()

    def assemble_turns(self, cues: Sequence[TranscriptCue]) -> tuple[SpeakerTurn, ...]:
        """Group sequential transcript cues into speaker-consistent turns.

        Args:
            cues: Chronologically ordered transcript cues.

        Returns:
            Tuple of assembled :class:`SpeakerTurn` objects.
        """
        if not cues:
            return ()

        turns: list[SpeakerTurn] = []
        bucket: list[TranscriptCue] = [cues[0]]

        def flush_bucket() -> None:
            """Finalize accumulated cues into an immutable SpeakerTurn.

            Returns:
                None.
            """
            joined = " ".join(c.text for c in bucket).strip()
            speaker = bucket[0].speaker
            turns.append(
                SpeakerTurn(
                    turn_index=len(turns),
                    speaker=speaker,
                    start_seconds=bucket[0].start_seconds,
                    end_seconds=bucket[-1].end_seconds,
                    cues=tuple(bucket),
                    text=joined,
                )
            )

        for cue in cues[1:]:
            prev = bucket[-1]
            same_speaker = (
                (cue.speaker or "").casefold() == (prev.speaker or "").casefold()
            )
            gap = max(0.0, cue.start_seconds - prev.end_seconds)
            max_allowed_gap = (
                self.turn_gap_seconds
                if cue.speaker is not None
                else min(self.turn_gap_seconds, 4.0)
            )
            if same_speaker and gap <= max_allowed_gap:
                bucket.append(cue)
            else:
                flush_bucket()
                bucket = [cue]

        flush_bucket()
        return tuple(turns)

    def _render_units(self, units: Sequence[_SegmentUnit]) -> str:
        """Render units into clean, speaker-attributed body text.

        Adjacent units sharing the same ``turn_index`` and ``speaker`` merge onto
        one speaker paragraph without repeating the speaker prefix.

        Args:
            units: Ordered segment units to format.

        Returns:
            Formatted chunk text with speaker labels preserved.
        """
        if not units:
            return ""
        grouped: list[tuple[int, str | None, float, list[str]]] = []
        for unit in units:
            if (
                grouped
                and grouped[-1][0] == unit.turn_index
                and grouped[-1][1] == unit.speaker
            ):
                grouped[-1][3].append(unit.text)
            else:
                grouped.append(
                    (unit.turn_index, unit.speaker, unit.start_seconds, [unit.text])
                )

        lines: list[str] = []
        for _, speaker, start_sec, parts in grouped:
            body = " ".join(parts).strip()
            ts_prefix = f"[{format_hhmmss(start_sec)}] " if self.include_speaker_timestamps else ""
            if speaker:
                lines.append(f"{ts_prefix}{speaker}: {body}")
            else:
                lines.append(f"{ts_prefix}{body}")
        return "\n".join(lines)

    def _prefix_budget_for(self, speaker: str | None) -> int:
        """Compute worst-case token overhead added by speaker/timestamp prefix.

        Args:
            speaker: Optional speaker attribution for the turn.

        Returns:
            Estimated token count of the turn's line prefix.
        """
        prefix = "[00:00:00] " if self.include_speaker_timestamps else ""
        if speaker:
            prefix += f"{speaker}: "
        return self.estimator.count_tokens(prefix)

    def _split_oversized_text(
        self,
        *,
        turn_index: int,
        speaker: str | None,
        start_seconds: float,
        end_seconds: float,
        text: str,
        budget: int,
    ) -> list[_SegmentUnit]:
        """Split a single cue or monologue along sentence then word boundaries.

        Args:
            turn_index: Sequential index of the owning turn.
            speaker: Optional speaker attribution.
            start_seconds: Cue start time in seconds.
            end_seconds: Cue end time in seconds.
            text: Spoken body text to split.
            budget: Maximum body token count per emitted unit.

        Returns:
            List of bounded :class:`_SegmentUnit` pieces with interpolated timings.
        """
        sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]
        if not sentences:
            sentences = [text.strip()]

        piece_texts: list[str] = []
        current_parts: list[str] = []
        for sentence in sentences:
            candidate = " ".join([*current_parts, sentence]).strip()
            if self.estimator.count_tokens(candidate) <= budget:
                current_parts.append(sentence)
                continue

            if current_parts:
                piece_texts.append(" ".join(current_parts))
                current_parts = []

            if self.estimator.count_tokens(sentence) <= budget:
                current_parts = [sentence]
                continue

            # Split long sentence along word boundaries.
            words = sentence.split()
            word_buf: list[str] = []
            for word in words:
                cand_word = " ".join([*word_buf, word]).strip()
                if self.estimator.count_tokens(cand_word) <= budget:
                    word_buf.append(word)
                    continue
                if word_buf:
                    piece_texts.append(" ".join(word_buf))
                    word_buf = []
                if self.estimator.count_tokens(word) <= budget:
                    word_buf = [word]
                else:
                    # Extremely long unbroken token fallback.
                    step = max(1, budget * 4)
                    for i in range(0, len(word), step):
                        piece_texts.append(word[i : i + step])
            if word_buf:
                piece_texts.append(" ".join(word_buf))

        if current_parts:
            piece_texts.append(" ".join(current_parts))

        if len(piece_texts) <= 1:
            return [
                _SegmentUnit(
                    turn_index=turn_index,
                    speaker=speaker,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    text=text.strip(),
                )
            ]

        total_chars = sum(len(part) for part in piece_texts) or 1
        span = max(0.0, end_seconds - start_seconds)
        elapsed_chars = 0
        units: list[_SegmentUnit] = []
        for idx, part in enumerate(piece_texts):
            frac_start = elapsed_chars / total_chars
            elapsed_chars += len(part)
            frac_end = elapsed_chars / total_chars
            seg_start = round(start_seconds + span * frac_start, 3)
            seg_end = (
                end_seconds
                if idx == len(piece_texts) - 1
                else round(start_seconds + span * frac_end, 3)
            )
            units.append(
                _SegmentUnit(
                    turn_index=turn_index,
                    speaker=speaker,
                    start_seconds=seg_start,
                    end_seconds=max(seg_start, seg_end),
                    text=part,
                )
            )
        return units

    def _turn_to_units(self, turn: SpeakerTurn) -> list[_SegmentUnit]:
        """Decompose a speaker turn into units guaranteed to fit inside ``max_tokens``.

        Args:
            turn: Assembled speaker turn.

        Returns:
            List of segment units ready for chunk packing.
        """
        prefix_overhead = self._prefix_budget_for(turn.speaker)
        unit_budget = max(1, self.max_tokens - prefix_overhead)

        raw_units: list[_SegmentUnit] = []
        for cue in turn.cues:
            if self.estimator.count_tokens(cue.text) <= unit_budget:
                raw_units.append(
                    _SegmentUnit(
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        start_seconds=cue.start_seconds,
                        end_seconds=cue.end_seconds,
                        text=cue.text,
                    )
                )
            else:
                raw_units.extend(
                    self._split_oversized_text(
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        start_seconds=cue.start_seconds,
                        end_seconds=cue.end_seconds,
                        text=cue.text,
                        budget=unit_budget,
                    )
                )
        return raw_units

    def _select_overlap_tail(
        self,
        flushed_units: Sequence[_SegmentUnit],
        next_units: Sequence[_SegmentUnit],
    ) -> list[_SegmentUnit]:
        """Select trailing complete units within ``overlap_tokens`` without splitting the next turn.

        Args:
            flushed_units: Units belonging to the chunk just flushed.
            next_units: Units belonging to the upcoming speaker turn or segment.

        Returns:
            Trailing subset of ``flushed_units`` carried forward as overlap.
        """
        if self.overlap_tokens <= 0 or not flushed_units:
            return []

        if self.split_on_speaker and next_units:
            next_speaker = (next_units[0].speaker or "").casefold()
            if (flushed_units[-1].speaker or "").casefold() != next_speaker:
                return []

        selected: list[_SegmentUnit] = []
        for unit in reversed(flushed_units):
            if self.split_on_speaker and next_units:
                if (unit.speaker or "").casefold() != (next_units[0].speaker or "").casefold():
                    break
            candidate = [unit, *selected]
            rendered = self._render_units(candidate)
            if self.estimator.count_tokens(rendered) > self.overlap_tokens:
                break
            selected = candidate

        # Never allow overlap to force an otherwise intact turn over max_tokens.
        if next_units:
            next_only = self._render_units(next_units)
            if self.estimator.count_tokens(next_only) <= self.max_tokens:
                while selected:
                    combined = self._render_units([*selected, *next_units])
                    if self.estimator.count_tokens(combined) <= self.max_tokens:
                        break
                    selected.pop(0)

        return selected

    def chunk(
        self,
        transcript: ParsedTranscript,
        *,
        metadata: EpisodeMetadata | None = None,
    ) -> ChunkingResult:
        """Chunk a parsed transcript into speaker-turn-safe RAG chunks.

        Args:
            transcript: Normalized transcript returned by :class:`TranscriptParser`.
            metadata: Optional higher-priority episode metadata (CLI flags or RSS match).

        Returns:
            :class:`ChunkingResult` containing bounded chunks, citations, and summary stats.

        Raises:
            ChunkConfigError: If the transcript contains zero cues.
        """
        if not transcript.cues:
            raise ChunkConfigError("Cannot chunk an empty transcript with zero cues")

        merged_meta = transcript.metadata.merge(metadata).with_source(
            source_format=transcript.source_format
        )
        turns = self.assemble_turns(transcript.cues)
        turn_unit_groups = [self._turn_to_units(turn) for turn in turns]

        raw_chunks: list[tuple[list[_SegmentUnit], int]] = []
        current_units: list[_SegmentUnit] = []
        current_overlap_tokens = 0

        def flush_current(next_group: Sequence[_SegmentUnit] | None) -> list[_SegmentUnit]:
            """Commit active chunk units and compute safe trailing overlap for next turn.

            Args:
                next_group: Upcoming units after the flush, or ``None`` at end of stream.

            Returns:
                Overlap units seeded into the next active chunk.
            """
            nonlocal current_units, current_overlap_tokens
            if not current_units:
                return []
            raw_chunks.append((list(current_units), current_overlap_tokens))
            if next_group is None:
                current_units = []
                current_overlap_tokens = 0
                return []
            overlap = self._select_overlap_tail(current_units, next_group)
            current_units = list(overlap)
            current_overlap_tokens = (
                self.estimator.count_tokens(self._render_units(overlap))
                if overlap
                else 0
            )
            return overlap

        for group in turn_unit_groups:
            if current_units and self.split_on_speaker:
                curr_speaker = (current_units[-1].speaker or "").casefold()
                next_speaker = (group[0].speaker or "").casefold()
                if curr_speaker != next_speaker:
                    flush_current(group)

            candidate = [*current_units, *group]
            if self.estimator.count_tokens(self._render_units(candidate)) <= self.max_tokens:
                current_units = candidate
                continue

            # Whole turn fits cleanly on its own -> flush current chunk first so turn stays intact.
            if self.estimator.count_tokens(self._render_units(group)) <= self.max_tokens:
                if current_units:
                    flush_current(group)
                candidate_after_flush = [*current_units, *group]
                if (
                    self.estimator.count_tokens(self._render_units(candidate_after_flush))
                    <= self.max_tokens
                ):
                    current_units = candidate_after_flush
                else:
                    current_units = list(group)
                    current_overlap_tokens = 0
                continue

            # Oversized monologue turn (> max_tokens): stream unit-by-unit cleanly.
            for unit_idx, unit in enumerate(group):
                rem = group[unit_idx:]
                test_units = [*current_units, unit]
                if self.estimator.count_tokens(self._render_units(test_units)) <= self.max_tokens:
                    current_units = test_units
                else:
                    if current_units:
                        flush_current(rem)
                    if (
                        current_units
                        and self.estimator.count_tokens(
                            self._render_units([*current_units, unit])
                        )
                        <= self.max_tokens
                    ):
                        current_units = [*current_units, unit]
                    else:
                        current_units = [unit]
                        current_overlap_tokens = 0

        flush_current(None)

        slug_source = (
            merged_meta.episode_id
            or merged_meta.episode_title
            or merged_meta.source_file
            or "episode"
        )
        slug = _slugify(slug_source)

        chunks: list[RagChunk] = []
        total_tokens = 0
        for idx, (units, overlap_toks) in enumerate(raw_chunks):
            text = self._render_units(units)
            tok_count = self.estimator.count_tokens(text)
            total_tokens += tok_count
            start_sec = min(u.start_seconds for u in units)
            end_sec = max(u.end_seconds for u in units)
            start_ts = format_hhmmss(start_sec)
            end_ts = format_hhmmss(end_sec)
            citation = f"[{start_ts} - {end_ts}]"

            seen_speakers: dict[str, None] = {}
            seen_turns: set[int] = set()
            for u in units:
                seen_turns.add(u.turn_index)
                if u.speaker:
                    seen_speakers.setdefault(u.speaker, None)
            speakers = tuple(seen_speakers.keys())

            header_parts = [citation]
            if merged_meta.podcast_title:
                header_parts.append(merged_meta.podcast_title)
            if merged_meta.episode_title:
                header_parts.append(merged_meta.episode_title)
            if speakers:
                header_parts.append(f"Speakers: {', '.join(speakers)}")
            cited_text = f"{' | '.join(header_parts)}\n{text}"

            chunks.append(
                RagChunk(
                    chunk_id=f"{slug}-chunk-{idx + 1:04d}",
                    chunk_index=idx,
                    start_seconds=round(start_sec, 3),
                    end_seconds=round(end_sec, 3),
                    start_timestamp=start_ts,
                    end_timestamp=end_ts,
                    citation=citation,
                    speakers=speakers,
                    speaker_turns=len(seen_turns),
                    token_count=tok_count,
                    char_count=len(text),
                    overlap_tokens=overlap_toks,
                    text=text,
                    cited_text=cited_text,
                    metadata=merged_meta,
                )
            )

        return ChunkingResult(
            chunks=tuple(chunks),
            source_format=transcript.source_format,
            total_cues=transcript.cue_count,
            total_turns=len(turns),
            total_tokens=total_tokens,
            duration_seconds=transcript.duration_seconds,
            speakers=transcript.speakers,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap_tokens,
            metadata=merged_meta,
            warnings=transcript.warnings,
        )
