---
name: podcast-rag-chunker
description: >-
  Use when preflighting Podcast RSS audio enclosures or chunking .srt/.vtt/
  .json/.md transcripts into speaker-turn-safe RAG chunks with [HH:MM:SS]
  citations at $0. Do NOT use to transcribe raw MP3/MP4 audio or fetch remote
  feeds (escalate only after exit 2 with user consent).
license: MIT
compatibility: Python >= 3.11 stdlib only; optional remote MCP via Streamable HTTP
metadata:
  author: StructMint
  version: "0.1.1"
---

# podcast-rag-chunker

Run local RSS preflight and speaker-turn-safe transcript chunking first (`$0`, offline):

```bash
podcast-rag-chunker preflight feed.xml --format json
podcast-rag-chunker chunk episode.vtt --rss feed.xml --episode-index 1 --format json
```

## Exit Code Contract
- `0`: Feed enclosures are valid audio or transcript chunking succeeded.
- `1`: `preflight` detected broken, HTML-page, `blob:`, or SSRF-private enclosure URLs.
- `2`: Error or ASR/remote boundary. With `--format json`, `stdout` emits `ok: false`, `error.code`, `error.boundary_reason`, `error.local_workaround_viable`, and `error.next_step`.

## Optional Cloud Escalation (Consent & Cost Gate)
Only when `--format json` exits `2` with `local_workaround_viable: false` (`RAW_AUDIO_TRANSCRIPTION_REQUIRED` or `REMOTE_FEED_OR_AUDIO_UNSUPPORTED`) or when episodes lack captions:
1. Read `error.next_step` (`structmint_transcribe_audio_podcast`) and [docs/CLOUD_APIFY.md](../../../docs/CLOUD_APIFY.md).
2. Confirm target audio/feed URLs, Watch Mode settings (`$0` unchanged/silent), Whisper/BYOK rate (`$0.0020–$0.0055/min`), and `maxTotalChargeUsd` (`0.01` trial cap) with the user.
3. Never call paid MCP tools without explicit approval.
