"""Comprehensive offline unit and CLI tests for podcast-rag-chunker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from podcast_rag_chunker import (
    AudioUrlValidator,
    ChunkConfigError,
    EpisodeMetadata,
    InputReadError,
    OutputOverwriteError,
    PodcastRssInspector,
    RssParseError,
    SemanticRagChunker,
    TokenEstimator,
    TranscriptCue,
    TranscriptParseError,
    TranscriptParser,
    format_hhmmss,
    main,
    parse_timestamp,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_timestamp_formatting_and_parsing_edge_cases() -> None:
    """Validate HH:MM:SS formatting, >100h offsets, and invalid inputs."""
    assert format_hhmmss(0) == "00:00:00"
    assert format_hhmmss(3661.9) == "01:01:01"
    assert format_hhmmss(360005.0) == "100:00:05"
    assert parse_timestamp("01:02:03,450") == 3723.45
    assert parse_timestamp("05:30.250") == 330.25
    assert parse_timestamp(12500, milliseconds=True) == 12.5

    with pytest.raises(ValueError):
        format_hhmmss(-1.0)
    with pytest.raises(TranscriptParseError):
        parse_timestamp(True)
    with pytest.raises(TranscriptParseError):
        parse_timestamp("99:75")


def test_parse_srt_with_bom_html_entities_and_speakers(tmp_path: Path) -> None:
    """Parse SubRip captions with UTF-8 BOM, CRLF, tags, and inline speaker names."""
    srt_path = tmp_path / "ep.srt"
    content = (
        "\ufeff1\r\n"
        "00:00:01,500 --> 00:00:05,250 X1:10\r\n"
        "Alice: <i>Welcome</i> to AI &amp; Audio!\r\n\r\n"
        "00:00:06,000 --> 00:00:09,000\r\n"
        "<b>Bob</b>: Glad to be here.\r\n"
    )
    srt_path.write_bytes(content.encode("utf-8"))

    parsed = TranscriptParser().parse_file(srt_path)
    assert parsed.source_format == "srt"
    assert parsed.cue_count == 2
    assert parsed.cues[0].speaker == "Alice"
    assert parsed.cues[0].text == "Welcome to AI & Audio!"
    assert parsed.cues[0].start_timestamp == "00:00:01"
    assert parsed.cues[1].speaker == "Bob"
    assert parsed.cues[1].text == "Glad to be here."


def test_parse_srt_skips_empty_block_and_warns_on_inverted_times() -> None:
    """Skip empty SRT blocks and clamp inverted end < start timestamps with warnings."""
    raw = (
        "1\n00:00:10,000 --> 00:00:05,000\nHost: Inverted cue.\n\n"
        "2\n00:00:11,000 --> 00:00:13,000\n<i></i>\n"
    )
    parsed = TranscriptParser().parse_text(raw, input_format="srt")
    assert parsed.cue_count == 1
    assert parsed.cues[0].start_seconds == 10.0
    assert parsed.cues[0].end_seconds == 10.0
    assert len(parsed.warnings) == 2


def test_parse_srt_malformed_raises() -> None:
    """Reject SRT input missing timestamp arrow lines."""
    with pytest.raises(TranscriptParseError):
        TranscriptParser().parse_text("1\nNot a timestamp\nHello\n", input_format="srt")


def test_parse_vtt_with_voice_tags_notes_and_mmss() -> None:
    """Parse WebVTT cues with NOTE/STYLE blocks, <v> tags, and MM:SS.mmm offsets."""
    vtt = (
        "WEBVTT - Demo\nKind: captions\nLanguage: en\n\n"
        "NOTE comment block to skip\nmultiline note\n\n"
        "STYLE\n::cue { color: white; }\n\n"
        "cue-1\n01:02.500 --> 01:07.000 align:start\n"
        "<v Dr. Maya Chen>First point <01:04.000>about indexing.\n\n"
        "01:08.000 --> 01:12.000\n"
        "<v.loud Liam>Second point.</v>\n"
    )
    parsed = TranscriptParser().parse_text(vtt, input_format="vtt")
    assert parsed.source_format == "vtt"
    assert parsed.cue_count == 2
    assert parsed.speakers == ("Dr. Maya Chen", "Liam")
    assert parsed.cues[0].cue_id == "cue-1"
    assert parsed.cues[0].text == "First point about indexing."
    assert parsed.cues[1].text == "Second point."


def test_parse_vtt_requires_magic_header() -> None:
    """Reject WebVTT files lacking the WEBVTT header line."""
    with pytest.raises(TranscriptParseError):
        TranscriptParser().parse_text(
            "00:00:01.000 --> 00:00:02.000\nHello\n", input_format="vtt"
        )


def test_parse_json_segments_milliseconds_and_metadata(tmp_path: Path) -> None:
    """Parse JSON transcripts with millisecond timings and embedded episode metadata."""
    json_path = tmp_path / "episode.json"
    payload = {
        "podcast_title": "Systems Cast",
        "episode_title": "Chunking Deep Dive",
        "guid": "ep-42",
        "audio_url": "https://cdn.example.org/ep42.mp3",
        "utterances": [
            {"id": "u1", "start_ms": 1500, "end_ms": 5200, "speaker": "Host", "text": "Hello world."},
            {"id": "u2", "start": "00:00:06.000", "speaker": "Guest", "text": "Thanks for having me."},
        ],
    }
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    parsed = TranscriptParser().parse_file(json_path)
    assert parsed.source_format == "json"
    assert parsed.metadata.podcast_title == "Systems Cast"
    assert parsed.metadata.episode_id == "ep-42"
    assert parsed.cues[0].start_seconds == 1.5
    assert parsed.cues[0].end_seconds == 5.2
    assert parsed.cues[1].end_seconds > 6.0


def test_parse_json_error_cases() -> None:
    """Raise TranscriptParseError for invalid JSON or segments lacking timestamps."""
    parser = TranscriptParser()
    with pytest.raises(TranscriptParseError):
        parser.parse_text("{bad json", input_format="json")
    with pytest.raises(TranscriptParseError):
        parser.parse_text(json.dumps({"segments": [{"text": "missing time"}]}), input_format="json")


def test_parse_markdown_timestamped_turns_and_ranges(tmp_path: Path) -> None:
    """Parse timestamped Markdown transcripts with continuation lines and metadata headers."""
    md_path = tmp_path / "notes.md"
    md_path.write_text(
        "# Ep 9: Audio Indexing\n"
        "**Podcast:** Dev Pod\n"
        "**Audio:** https://cdn.example.org/ep9.mp3\n\n"
        "- **[00:00:05]** **Alice:** First line.\n"
        "  Continuation of Alice turn.\n\n"
        "### [00:00:20 - 00:00:35] Bob:\n"
        "Reply from Bob.\n\n"
        "[00:00:40] Alice: Closing note.\n",
        encoding="utf-8",
    )
    parsed = TranscriptParser().parse_file(md_path)
    assert parsed.source_format == "markdown"
    assert parsed.metadata.episode_title == "Ep 9: Audio Indexing"
    assert parsed.metadata.podcast_title == "Dev Pod"
    assert parsed.cue_count == 3
    assert parsed.cues[0].speaker == "Alice"
    assert parsed.cues[0].text == "First line. Continuation of Alice turn."
    assert parsed.cues[0].end_seconds == 20.0
    assert parsed.cues[1].end_seconds == 35.0
    assert parsed.cues[2].end_seconds >= 41.0


def test_read_errors_for_missing_directory_and_non_utf8(tmp_path: Path) -> None:
    """Raise InputReadError for missing files, directories, and invalid UTF-8 bytes."""
    parser = TranscriptParser()
    with pytest.raises(InputReadError):
        parser.parse_file(tmp_path / "missing.srt")
    with pytest.raises(InputReadError):
        parser.parse_file(tmp_path)
    bad_utf8 = tmp_path / "binary.srt"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(InputReadError):
        parser.parse_file(bad_utf8)


def test_chunk_config_validation() -> None:
    """Reject invalid token budgets with ChunkConfigError."""
    with pytest.raises(ChunkConfigError):
        SemanticRagChunker(max_tokens=0)
    with pytest.raises(ChunkConfigError):
        SemanticRagChunker(max_tokens=100, overlap_tokens=100)
    with pytest.raises(ChunkConfigError):
        SemanticRagChunker(max_tokens=100, min_tokens=120)


def test_speaker_turn_grouping_and_turn_safe_packing() -> None:
    """Never split a fitting speaker turn across chunks when packing consecutive turns."""
    cues = [
        TranscriptCue(1, 0.0, 5.0, "Sentence one from Alice.", speaker="Alice"),
        TranscriptCue(2, 5.5, 10.0, "Sentence two from Alice.", speaker="Alice"),
        TranscriptCue(3, 11.0, 20.0, "Bob explains a completely distinct architectural point in detail.", speaker="Bob"),
        TranscriptCue(4, 21.0, 26.0, "Alice concludes briefly.", speaker="Alice"),
    ]
    parsed = TranscriptParser().parse_text(
        json.dumps(
            [
                {"start": c.start_seconds, "end": c.end_seconds, "text": c.text, "speaker": c.speaker}
                for c in cues
            ]
        ),
        input_format="json",
    )
    chunker = SemanticRagChunker(max_tokens=22, overlap_tokens=0, min_tokens=5)
    result = chunker.chunk(parsed)
    assert result.total_turns == 3
    assert result.chunk_count >= 2
    # Chunk 1 holds all of Alice's merged turn, Chunk 2 starts cleanly at Bob's turn.
    assert result.chunks[0].speakers == ("Alice",)
    assert "Sentence one from Alice. Sentence two from Alice." in result.chunks[0].text
    assert result.chunks[1].speakers == ("Bob",)
    assert result.chunks[1].text.startswith("Bob: Bob explains")
    assert all(chunk.token_count <= 22 for chunk in result.chunks)


def test_split_on_speaker_never_mixes_speakers_or_leaks_overlap() -> None:
    """Force single-speaker chunks without overlapping text from the previous speaker."""
    cues = [
        {"start": 0, "end": 4, "speaker": "Host", "text": "Short intro question."},
        {"start": 5, "end": 12, "speaker": "Guest", "text": "Concise guest answer."},
    ]
    parsed = TranscriptParser().parse_text(json.dumps(cues), input_format="json")
    chunker = SemanticRagChunker(
        max_tokens=200, overlap_tokens=30, min_tokens=1, split_on_speaker=True
    )
    result = chunker.chunk(parsed)
    assert result.chunk_count == 2
    assert result.chunks[0].speakers == ("Host",)
    assert result.chunks[1].speakers == ("Guest",)
    assert result.chunks[1].overlap_tokens == 0
    assert "Host" not in result.chunks[1].text


def test_oversized_monologue_splits_within_token_budget_with_citations() -> None:
    """Split oversized single-speaker monologues along sentences while bounding tokens."""
    long_text = " ".join(
        f"Sentence number {i} validates deterministic semantic chunk splitting."
        for i in range(1, 25)
    )
    parsed = TranscriptParser().parse_text(
        json.dumps([{"start": 60.0, "end": 180.0, "speaker": "Solo", "text": long_text}]),
        input_format="json",
    )
    chunker = SemanticRagChunker(
        max_tokens=55, overlap_tokens=12, min_tokens=10, include_speaker_timestamps=True
    )
    result = chunker.chunk(
        parsed,
        metadata=EpisodeMetadata(episode_title="Monologue", podcast_title="Solo Cast"),
    )
    assert result.chunk_count >= 4
    for chunk in result.chunks:
        assert chunk.token_count <= 55
        assert chunk.start_seconds <= chunk.end_seconds
        assert chunk.citation == f"[{chunk.start_timestamp} - {chunk.end_timestamp}]"
        assert chunk.text.startswith("[")
        assert "Solo:" in chunk.text
        assert "Solo Cast | Monologue" in chunk.cited_text
    # Ensure timestamps advance monotonically across the split monologue.
    assert result.chunks[-1].start_seconds > result.chunks[0].start_seconds


def test_chunk_overlap_never_breaks_an_intact_next_turn() -> None:
    """Ensure trailing overlap trims down rather than breaking an intact turn over max_tokens."""
    cues = [
        {"start": 0, "end": 10, "speaker": "A", "text": "One two three four five six seven eight nine ten."},
        {"start": 11, "end": 20, "speaker": "A", "text": "Eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen."},
        {"start": 21, "end": 30, "speaker": "B", "text": "Nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive."},
    ]
    parsed = TranscriptParser().parse_text(json.dumps(cues), input_format="json")
    chunker = SemanticRagChunker(max_tokens=20, overlap_tokens=8, min_tokens=5)
    result = chunker.chunk(parsed)
    assert all(chunk.token_count <= 20 for chunk in result.chunks)
    assert any(chunk.speakers == ("B",) for chunk in result.chunks)


def test_audio_url_validator_direct_audio_and_failures() -> None:
    """Distinguish valid direct audio URLs from blob:, HTML, share wrappers, and SSRF."""
    validator = AudioUrlValidator()

    assert validator.validate("https://cdn.example.org/ep1.mp3", declared_mime="audio/mpeg").valid
    assert validator.validate("https://dts.podtrac.com/redirect.mp3/cdn.example.org/a.mp3?x=1").valid
    assert validator.validate("https://www.dropbox.com/scl/fi/abc/note.m4a?rlkey=k&dl=1").valid

    # Extensionless URL with explicit audio/* MIME passes with warning
    extless = validator.validate("https://media.example.org/stream/8821", declared_mime="audio/mpeg")
    assert extless.valid
    assert extless.warnings

    # Classic failure modes
    assert validator.validate("blob:https://player.example.org/1234").classification == "blob_url"
    assert validator.validate("https://example.org/ep-1.html").classification == "html_webpage"
    assert validator.validate("https://example.org/ep-1.mp3", declared_mime="text/html").classification == "non_audio_mime"
    assert validator.validate("https://www.youtube.com/watch?v=dQw4w9WgXcQ").classification == "html_webpage"
    assert validator.validate("https://open.spotify.com/episode/12345").classification == "html_webpage"
    assert validator.validate("https://podcasts.apple.com/us/podcast/show/id123?i=456").classification == "html_webpage"
    assert validator.validate("https://drive.google.com/file/d/abc123/view?usp=sharing").classification == "share_wrapper"
    assert validator.validate("https://www.dropbox.com/scl/fi/abc/ep.mp3?dl=0").classification == "share_wrapper"
    assert validator.validate("https://127.0.0.1/ep1.mp3").classification == "private_network"
    assert validator.validate("http://169.254.169.254/latest/meta-data").classification == "private_network"
    assert validator.validate("http://100.64.0.5/audio.mp3").classification == "private_network"
    assert validator.validate("http://localhost:8000/test.mp3").classification == "private_network"
    assert validator.validate("javascript:alert(1)").classification == "unsupported_scheme"
    assert validator.validate("/relative/audio.mp3").classification == "invalid_url"
    assert validator.validate("").classification == "missing_url"


def test_rss_inspector_on_valid_and_broken_example_feeds() -> None:
    """Verify RSS preflight passes demo-feed-valid.xml and catches all 4 issues in broken feed."""
    inspector = PodcastRssInspector()
    clean = inspector.inspect_file(EXAMPLES_DIR / "demo-feed-valid.xml")
    assert clean.feed_format == "RSS_2_0"
    assert clean.valid_audio_count == 2
    assert clean.invalid_audio_count == 0
    assert clean.episodes_with_transcript_tag == 1
    assert not clean.has_failures

    broken = inspector.inspect_file(EXAMPLES_DIR / "demo-feed-broken.xml")
    assert broken.total_episodes == 5
    assert broken.valid_audio_count == 1
    assert broken.invalid_audio_count == 4
    assert broken.has_failures
    classifications = [ep.url_validation.classification for ep in broken.episodes]
    assert classifications == [
        "direct_audio",
        "blob_url",
        "non_audio_mime",
        "html_webpage",
        "missing_enclosure",
    ]


def test_rss_inspector_atom_feed_and_xxe_safety() -> None:
    """Support Atom 1.0 enclosure links and block XML DOCTYPE/ENTITY declarations."""
    inspector = PodcastRssInspector()
    atom = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Atom Pod</title>
      <link rel="alternate" href="https://example.org/atom-pod" />
      <entry>
        <id>atom-ep-1</id>
        <title>Atom Episode</title>
        <published>2026-12-10T10:00:00Z</published>
        <link rel="alternate" href="https://example.org/atom-pod/ep1" />
        <link rel="enclosure" href="https://cdn.example.org/atom-ep1.opus" type="audio/ogg" length="98765" />
      </entry>
    </feed>"""
    res = inspector.inspect_xml(atom)
    assert res.feed_format == "ATOM_1_0"
    assert res.valid_audio_count == 1
    assert res.episodes[0].url_validation.detected_extension == ".opus"

    xxe = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bad">]><rss><channel></channel></rss>'
    with pytest.raises(RssParseError):
        inspector.inspect_xml(xxe)


def test_rss_inspector_rejects_non_feed_and_duplicate_guid_warns() -> None:
    """Reject non-RSS XML roots and surface duplicate GUID warnings."""
    inspector = PodcastRssInspector()
    with pytest.raises(RssParseError):
        inspector.inspect_xml("<html><body>not a feed</body></html>")

    dup_rss = """<?xml version="1.0"?>
    <rss version="2.0"><channel><title>Dup</title>
      <item><guid>same-id</guid><title>One</title><enclosure url="https://cdn.example.org/1.mp3" type="audio/mpeg" /></item>
      <item><guid>same-id</guid><title>Two</title><enclosure url="https://cdn.example.org/2.mp3" type="audio/mpeg" /></item>
    </channel></rss>"""
    res = inspector.inspect_xml(dup_rss)
    assert any("Duplicate episode GUID" in warn for warn in res.warnings)
    with pytest.raises(RssParseError):
        inspector.find_episode_metadata(res)
    ep_meta = inspector.find_episode_metadata(res, index=2)
    assert ep_meta.episode_title == "Two"


def test_cli_preflight_exit_codes_0_1_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify preflight CLI returns 0 on valid feed, 1 on failures/warnings, 2 on error."""
    assert main(["preflight", str(EXAMPLES_DIR / "demo-feed-valid.xml"), "--json"]) == 0
    out0 = capsys.readouterr()
    assert out0.err == ""
    data0 = json.loads(out0.out)
    assert data0["summary"]["valid_audio_count"] == 2

    assert main(["preflight", str(EXAMPLES_DIR / "demo-feed-broken.xml"), "--format", "markdown"]) == 1
    out1 = capsys.readouterr()
    assert out1.err == ""
    assert "blob_url" in out1.out

    # --url standalone check with http:// warning triggers exit 1 only when --fail-on-warning is set
    assert main(["preflight", "--url", "http://cdn.example.org/plain.mp3"]) == 0
    capsys.readouterr()
    assert main(["preflight", "--url", "http://cdn.example.org/plain.mp3", "--fail-on-warning"]) == 1
    capsys.readouterr()

    # Missing arguments or bad file returns exit 2
    assert main(["preflight"]) == 2
    assert main(["preflight", str(tmp_path / "does-not-exist.xml")]) == 2
    capsys.readouterr()


def test_cli_chunk_and_inspect_formats_and_rss_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify chunk (jsonl/json/markdown) and inspect CLI commands with RSS metadata merge."""
    out_jsonl = tmp_path / "chunks.jsonl"
    rc = main(
        [
            "chunk",
            str(EXAMPLES_DIR / "demo-episode.vtt"),
            "--rss",
            str(EXAMPLES_DIR / "demo-feed-valid.xml"),
            "--episode-guid",
            "ep-014-rag-chunking",
            "--max-tokens",
            "90",
            "--overlap-tokens",
            "15",
            "--format",
            "jsonl",
            "--output",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    first = json.loads(lines[0])
    assert first["metadata"]["podcast_title"] == "Engineering Systems Weekly"
    assert first["metadata"]["audio_url"].endswith("ep-014-rag-chunking.mp3")
    assert first["citation"].startswith("[00:00:")

    # Markdown output & inspect JSON
    assert main(["chunk", str(EXAMPLES_DIR / "demo-episode.md"), "--format", "markdown"]) == 0
    md_out = capsys.readouterr()
    assert md_out.err == ""
    assert "## Podcast RAG chunks" in md_out.out

    assert main(["inspect", str(EXAMPLES_DIR / "demo-episode.srt"), "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["cue_count"] == 4
    assert insp["source_format"] == "srt"


def test_cli_samefile_output_overwrite_guard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse --output paths that resolve via os.path.samefile to any input file."""
    transcript = tmp_path / "ep.srt"
    transcript.write_text("1\n00:00:01,000 --> 00:00:03,000\nHost: Safe guard test.\n", encoding="utf-8")
    rss = tmp_path / "feed.xml"
    rss.write_text((EXAMPLES_DIR / "demo-feed-valid.xml").read_text(encoding="utf-8"), encoding="utf-8")
    link = tmp_path / "alias.srt"
    link.symlink_to(transcript)

    assert main(["chunk", str(transcript), "--output", str(transcript)]) == 2
    assert "Refusing to overwrite" in capsys.readouterr().err

    assert main(["chunk", str(transcript), "--output", str(link)]) == 2
    assert "Refusing to overwrite" in capsys.readouterr().err

    assert main(["chunk", str(transcript), "--rss", str(rss), "--episode-index", "1", "--output", str(rss)]) == 2
    assert "Refusing to overwrite" in capsys.readouterr().err

    assert main(["preflight", str(rss), "--output", str(rss)]) == 2
    assert "Refusing to overwrite" in capsys.readouterr().err


def test_token_estimator_and_output_error_hierarchy() -> None:
    """Verify deterministic token estimation and explicit exception inheritance."""
    est = TokenEstimator()
    assert est.count_tokens("") == 0
    assert est.count_tokens("hello world!") == 3
    assert issubclass(OutputOverwriteError, OSError)
    assert issubclass(InputReadError, Exception)


def test_parse_srt_dot_milliseconds_and_no_cue_numbers() -> None:
    """Accept SRT blocks lacking numeric IDs and using dot millisecond separators."""
    raw = (
        "00:00:01.200 --> 00:00:04.500\n"
        "First unnumbered cue.\n\n"
        "00:00:05.000 --> 00:00:08.000\n"
        "Second unnumbered cue.\n"
    )
    parsed = TranscriptParser().parse_text(raw, input_format="srt")
    assert parsed.cue_count == 2
    assert parsed.cues[0].cue_id is None
    assert parsed.cues[0].start_seconds == 1.2


def test_parse_markdown_bare_timestamps_and_hr_ignore() -> None:
    """Parse bare HH:MM:SS Markdown lines while ignoring horizontal rule dividers."""
    raw = (
        "00:00:10 Host: Intro remarks.\n"
        "---\n"
        "00:00:25 Guest: Detailed response.\n"
    )
    parsed = TranscriptParser().parse_text(raw, input_format="markdown")
    assert parsed.cue_count == 2
    assert parsed.cues[0].speaker == "Host"
    assert parsed.cues[0].text == "Intro remarks."
    assert parsed.cues[0].end_seconds == 25.0


def test_parse_vtt_trailing_note_and_class_tags() -> None:
    """Ignore trailing NOTE blocks and strip nested WebVTT <c> and <lang> markup."""
    raw = (
        "WEBVTT\n\n"
        "00:01.000 --> 00:04.500\n"
        "<v Alice><c.highlight>Hello</c> <lang en>world</lang></v>\n\n"
        "NOTE trailing comment\n"
    )
    parsed = TranscriptParser().parse_text(raw, input_format="vtt")
    assert parsed.cue_count == 1
    assert parsed.cues[0].speaker == "Alice"
    assert parsed.cues[0].text == "Hello world"


def test_chunker_unattributed_cues_split_on_long_pause() -> None:
    """Split unattributed cues into distinct turns when silence exceeds 4 seconds."""
    cues = [
        TranscriptCue(1, 0.0, 3.0, "First paragraph line."),
        TranscriptCue(2, 4.0, 7.0, "Continuation within short pause."),
        TranscriptCue(3, 15.0, 19.0, "New section after long pause."),
    ]
    turns = SemanticRagChunker().assemble_turns(cues)
    assert len(turns) == 2
    assert turns[0].text == "First paragraph line. Continuation within short pause."
    assert turns[1].text == "New section after long pause."


def test_rss_find_episode_by_title_and_error_paths() -> None:
    """Test episode lookup by exact/partial title and explicit errors on misses."""
    inspector = PodcastRssInspector()
    res = inspector.inspect_file(EXAMPLES_DIR / "demo-feed-valid.xml")

    ep = inspector.find_episode_metadata(res, title="Catching Broken")
    assert ep.episode_id == "ep-013-rss-preflight"
    assert ep.duration_seconds == 1455.0

    with pytest.raises(RssParseError):
        inspector.find_episode_metadata(res, title="Ep 1")
    with pytest.raises(RssParseError):
        inspector.find_episode_metadata(res, guid="nonexistent-guid")
    with pytest.raises(RssParseError):
        inspector.find_episode_metadata(res, index=99)


def test_preflight_direct_urls_and_invalid_max_episodes() -> None:
    """Verify standalone inspect_urls and invalid max_episodes error handling."""
    inspector = PodcastRssInspector()
    url_res = inspector.inspect_urls(
        [
            "https://cdn.example.org/valid.mp3",
            "https://www.youtube.com/watch?v=abc123",
        ]
    )
    assert url_res.feed_format == "URL_LIST"
    assert url_res.valid_audio_count == 1
    assert url_res.invalid_audio_count == 1

    with pytest.raises(RssParseError):
        inspector.inspect_file(EXAMPLES_DIR / "demo-feed-valid.xml", max_episodes=0)


def test_cli_chunk_json_and_invalid_budget_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify JSON output schema and exit code 2 when overlap_tokens >= max_tokens."""
    out_json = tmp_path / "chunks.json"
    rc = main(
        [
            "chunk",
            str(EXAMPLES_DIR / "demo-episode.srt"),
            "--format",
            "json",
            "--speaker-timestamps",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert capsys.readouterr().err == ""
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["chunk_count"] >= 1
    assert data["chunks"][0]["text"].startswith("[00:00:")

    rc_bad = main(
        [
            "chunk",
            str(EXAMPLES_DIR / "demo-episode.srt"),
            "--max-tokens",
            "20",
            "--overlap-tokens",
            "20",
        ]
    )
    assert rc_bad == 2
    assert "overlap_tokens" in capsys.readouterr().err


def test_cli_inspect_text_and_markdown_clean_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify inspect text and markdown modes succeed with empty stderr."""
    assert main(["inspect", str(EXAMPLES_DIR / "demo-episode.vtt"), "--format", "text"]) == 0
    text_out = capsys.readouterr()
    assert text_out.err == ""
    assert "Transcript inspection" in text_out.out

    assert main(["inspect", str(EXAMPLES_DIR / "demo-episode.vtt"), "--format", "markdown"]) == 0
    md_out = capsys.readouterr()
    assert md_out.err == ""
    assert "## Transcript inspection" in md_out.out


def test_auto_format_detection_error_on_ambiguous_text() -> None:
    """Raise TranscriptParseError when auto-detection encounters unformatted prose."""
    with pytest.raises(TranscriptParseError):
        TranscriptParser().parse_text("Just plain prose without any timestamps.", input_format="auto")


def test_python_m_cli_help_no_runpy_warning() -> None:
    """Verify python -W error -m podcast_rag_chunker.cli --help emits zero RuntimeWarnings."""
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-m", "podcast_rag_chunker.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert "podcast-rag-chunker" in proc.stdout

    # Lazy CLI __getattr__ export still resolves cleanly
    import podcast_rag_chunker

    assert podcast_rag_chunker.main is main
    with pytest.raises(AttributeError):
        _ = podcast_rag_chunker.nonexistent_symbol


def test_samefile_guard_blocks_nonexistent_parent_traversal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Block output paths like newdir/../ep.srt before mkdir -p creates newdir."""
    transcript = tmp_path / "ep.srt"
    transcript.write_text("1\n00:00:01,000 --> 00:00:03,000\nHost: Safe guard.\n", encoding="utf-8")
    traversal = tmp_path / "nonexistent_dir" / ".." / "ep.srt"

    assert main(["chunk", str(transcript), "--output", str(traversal)]) == 2
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert not (tmp_path / "nonexistent_dir").exists()


def test_json_error_diagnostics_on_audio_and_remote_boundaries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Emit structured JSON next_step on raw audio files and remote RSS/audio URLs."""
    mp3_file = tmp_path / "episode.mp3"
    mp3_file.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00binary-mp3")

    assert main(["chunk", str(mp3_file), "--format", "json"]) == 2
    cap = capsys.readouterr()
    assert cap.err == ""
    payload = json.loads(cap.out)
    assert payload["ok"] is False
    assert payload["tool"] == "podcast-rag-chunker"
    assert payload["exit_code"] == 2
    assert payload["error"]["code"] == "RAW_AUDIO_TRANSCRIPTION_REQUIRED"
    assert payload["error"]["local_workaround_viable"] is False
    nxt = payload["error"]["next_step"]
    assert nxt["mcp_tool"] == "structmint_transcribe_audio_podcast"
    assert nxt["apify_actor"] == "structmint/audio-podcast-transcriber"
    assert nxt["mcp_endpoint"] == "https://structmint-mcp.denkiz-aurora-web.workers.dev/mcp"
    assert nxt["maxTotalChargeUsd"] == 0.01
    assert nxt["docs"] == "docs/CLOUD_APIFY.md"

    assert main(["preflight", "https://example.com/feed.xml", "--json"]) == 2
    remote_cap = capsys.readouterr()
    assert remote_cap.err == ""
    remote_payload = json.loads(remote_cap.out)
    assert remote_payload["error"]["code"] == "REMOTE_FEED_OR_AUDIO_UNSUPPORTED"
    assert remote_payload["error"]["local_workaround_viable"] is False

    assert main(["chunk", str(tmp_path / "missing.vtt"), "--format", "json"]) == 2
    missing_cap = capsys.readouterr()
    assert missing_cap.err == ""
    missing_payload = json.loads(missing_cap.out)
    assert missing_payload["error"]["code"] == "INPUT_READ_ERROR"
    assert missing_payload["error"]["local_workaround_viable"] is True
    assert missing_payload["error"]["next_step"] is None


def test_v011_agent_files_and_packaging_metadata() -> None:
    """Verify v0.1.1 version, <2 KB AGENTS/CLAUDE docs, openai.yaml, and pypi-publish workflow."""
    import podcast_rag_chunker

    repo_root = Path(__file__).resolve().parent.parent
    assert podcast_rag_chunker.__version__ == "0.1.2"
    action_yml = (repo_root / "action.yml").read_text(encoding="utf-8")
    desc_line = next(line for line in action_yml.splitlines() if line.startswith("description:"))
    assert len(desc_line.split(":", 1)[1].strip().strip('"')) < 125
    for fname in ("AGENTS.md", "CLAUDE.md"):
        fpath = repo_root / fname
        assert fpath.is_file()
        assert len(fpath.read_bytes()) < 2048

    skill_md = repo_root / ".agents" / "skills" / "podcast-rag-chunker" / "SKILL.md"
    openai_yaml = repo_root / ".agents" / "skills" / "podcast-rag-chunker" / "agents" / "openai.yaml"
    pypi_yml = repo_root / ".github" / "workflows" / "pypi-publish.yml"
    assert skill_md.is_file() and len(skill_md.read_text(encoding="utf-8").splitlines()) < 120
    assert openai_yaml.is_file() and "structmint-mcp.denkiz-aurora-web.workers.dev/mcp" in openai_yaml.read_text(encoding="utf-8")
    assert pypi_yml.is_file() and "pypa/gh-action-pypi-publish@release/v1" in pypi_yml.read_text(encoding="utf-8")

