# podcast-rag-chunker

**Catch `blob:` and HTML audio URLs before Whisper runs. Keep every speaker turn intact with `[HH:MM:SS]` citations.**

Offline, stdlib-first Python `>=3.11` CLI and GitHub Action (zero heavy ML dependencies) for two jobs every podcast RAG pipeline breaks on:
1. **Offline Podcast RSS & Audio URL Preflight (`preflight`)**: Inspects local RSS 2.0 / Atom 1.0 XML feeds (and standalone URLs) before paid transcription runs — catching `blob:` browser URLs, HTML episode webpages, Apple Podcasts/Spotify/YouTube watch pages, Google Drive/Dropbox HTML preview wrappers, non-audio MIME types, missing `<enclosure>` tags, and private-network SSRF URLs, while surfacing existing `<podcast:transcript>` links you can ingest for `$0`.
2. **Speaker-Turn-Safe Semantic RAG Chunking (`chunk`)**: Parses local `.srt`, `.vtt`, `.json`, and timestamped `.md` transcripts into token-bounded RAG JSONL, JSON, or Markdown chunks with `[HH:MM:SS - HH:MM:SS]` citations, preserved speaker turns, configurable overlap, and optional source episode metadata merged directly from `--rss`.

```text
$ podcast-rag-chunker preflight examples/demo-feed-broken.xml
Podcast RSS preflight

feed_format = RSS_2_0
feed_title = Broken Feed Preflight Demo
...
valid_audio_count = 1
invalid_audio_count = 4

[PASS] #1 Episode 1: Direct MP3 Enclosure | direct_audio | transcript=no | https://cdn.example.org/audio/ep-1.mp3
[FAIL] #2 Episode 2: Browser Blob URL Leak | blob_url | transcript=no | Browser blob: URLs exist only in client memory and cannot be downloaded. (...)
[FAIL] #3 Episode 3: HTML Webpage Instead of MP3 | non_audio_mime | transcript=no | Declared enclosure MIME type 'text/html' is not audio/media. (...)
[FAIL] #4 Episode 4: Web Player Page URL | html_webpage | transcript=no | Web player page on 'podcasts.apple.com' is an HTML page, not a direct audio enclosure. (...)
[FAIL] #5 Episode 5: Missing Enclosure Tag | missing_enclosure | transcript=no | Episode lacks an <enclosure> (RSS) or <link rel='enclosure'> (Atom) audio tag. (empty)
```

```json
$ podcast-rag-chunker chunk examples/demo-episode.vtt --rss examples/demo-feed-valid.xml --episode-guid ep-014-rag-chunking --max-tokens 90 --overlap-tokens 15 --format jsonl | head -n 1
{"chunk_id": "ep-014-rag-chunking-chunk-0001", "chunk_index": 0, "start_seconds": 2.0, "end_seconds": 18.2, "start_timestamp": "00:00:02", "end_timestamp": "00:00:18", "citation": "[00:00:02 - 00:00:18]", "speakers": ["Maya Chen"], "speaker_turns": 1, "token_count": 57, "char_count": 244, "overlap_tokens": 0, ...}
```

---

## Quick Start (Zero Dependencies)

Run directly with [`uvx`](https://docs.astral.sh/uv/guides/tools/) or `pip` (Python `>= 3.11`, pure standard library at runtime, zero network calls):

```bash
# 1. Preflight a Podcast RSS XML feed offline (exits 1 if non-audio URLs are caught)
uvx --from git+https://github.com/stqnbapxao-source/podcast-rag-chunker@v0.1.0 \
  podcast-rag-chunker preflight examples/demo-feed-valid.xml

# 2. Chunk a .vtt / .srt / .json / .md transcript with RSS metadata & [HH:MM:SS] citations
uvx --from git+https://github.com/stqnbapxao-source/podcast-rag-chunker@v0.1.0 \
  podcast-rag-chunker chunk examples/demo-episode.vtt \
    --rss examples/demo-feed-valid.xml \
    --episode-guid ep-014-rag-chunking \
    --max-tokens 350 \
    --overlap-tokens 40 \
    --format jsonl \
    --output chunks.jsonl

# 3. Inspect cues, speakers, duration, and estimated chunk count
uvx --from git+https://github.com/stqnbapxao-source/podcast-rag-chunker@v0.1.0 \
  podcast-rag-chunker inspect examples/demo-episode.srt --format markdown
```

Or install locally:

```bash
pip install git+https://github.com/stqnbapxao-source/podcast-rag-chunker@v0.1.0
```

### Exit Codes & Safety Guarantees

| Exit Code | Meaning |
| :--- | :--- |
| `0` | `chunk` / `inspect` succeeded, or `preflight` verified all audio enclosure URLs cleanly |
| `1` | `preflight` caught invalid/non-audio URLs (`blob:`, HTML webpages, share wrappers, private IPs, or missing `<enclosure>`) |
| `2` | Invalid arguments, unreadable/non-UTF-8 file, malformed/unsafe XML (`DOCTYPE`/`ENTITY`), parse failure, invalid token budget, or `samefile` output overwrite guard |

- **Speaker-turn-safe packing**: Whole speaker turns fitting within `--max-tokens` are never split across chunks; giant monologues split cleanly along cue, sentence, and word boundaries while preserving `[HH:MM:SS]` start/end timestamps.
- **XXE & `samefile` protection**: Rejects XML `<!DOCTYPE` / `<!ENTITY` declarations and refuses `--output` paths resolving via `os.path.samefile` to any input transcript or RSS feed.

---

## Use in GitHub Actions

Validate Podcast RSS feeds and build RAG JSONL artifacts inside CI with automatic Job Summaries (no secrets required):

```yaml
- name: Preflight podcast RSS & build RAG chunks
  id: podcast_rag
  uses: stqnbapxao-source/podcast-rag-chunker@v0.1.0
  with:
    rss_path: feeds/podcast.xml
    transcript_path: transcripts/ep-014.vtt
    episode_guid: ep-014-rag-chunking
    output_path: artifacts/ep-014.jsonl
    output_format: jsonl
    max_tokens: "350"
    overlap_tokens: "40"
    fail_on_invalid_urls: "true"
```

Outputs available on `steps.podcast_rag.outputs`: `preflight_exit_code`, `valid_audio_urls`, `invalid_audio_urls`, `chunk_count`, `total_tokens`, `output_path`.

---

## Supported Scope & Optional Cloud Workflows

`podcast-rag-chunker` focuses strictly on **offline RSS preflight** and **chunking existing local transcripts** (`.srt`, `.vtt`, `.json`, `.md`) without bundling multi-hundred-megabyte speech-to-text models.

When your team only has raw MP3/MP4/Podcast RSS feeds without captions yet — or needs recurring Watch Mode transcription and live feed normalization via Apify or remote MCP — see the transparent optional cloud bridge in [`docs/CLOUD_APIFY.md`](docs/CLOUD_APIFY.md).

---

## Local Development & Verification

```bash
python3.11 -m venv /tmp/venv-rag-chunker
/tmp/venv-rag-chunker/bin/pip install --no-deps .
/tmp/venv-rag-chunker/bin/pip install pytest
/tmp/venv-rag-chunker/bin/pytest -q
```

MIT Licensed — see [LICENSE](LICENSE).
