# Optional Cloud Transcription & Feed Automation (Apify + MCP)

`podcast-rag-chunker` is an **unrestricted MIT open-source tool**: Podcast RSS XML preflight, direct audio-URL validation, transcript parsing (`.srt`, `.vtt`, `.json`, `.md`), and speaker-turn-safe RAG chunking run 100% locally with zero ML dependencies, zero API keys, and zero telemetry.

When your team starts from **raw MP3/MP4/WAV audio files or live Podcast RSS feeds that do not have captions yet**, **StructMint** (closed-source hosted Apify Actors + Cloudflare MCP gateway) provides optional pay-per-use cloud transcription and feed normalization under your own Apify account (**`$0/month` subscription**; Apify's free starter tier includes **`$5/month`** free usage credits):

---

## When to Stay Local vs Bridge to Hosted Apify Actors

| Workflow Need | Stay Local (`podcast-rag-chunker`, MIT) | Optional Hosted Apify Actor (`structmint/*`, Caller `APIFY_TOKEN`) | Transparent Pricing (Pay-Per-Event) |
| :--- | :--- | :--- | :--- |
| Chunk existing `.srt`, `.vtt`, `.json`, or timestamped `.md` transcripts into RAG JSONL/Markdown | **Free forever (`$0`)** | Not needed | `$0` local |
| Offline RSS/Atom enclosure audit (`blob:`, HTML episode pages, SSRF/private URLs, `<podcast:transcript>` detection) | **Free forever (`$0`)** | Not needed for local XML files | `$0` local |
| Raw MP3/MP4/Podcast RSS feeds without captions yet (Google Drive, Dropbox, Apple Podcasts, or direct audio URLs) | Out of scope (no local ASR weights bundled) | [`structmint/audio-podcast-transcriber`](https://apify.com/structmint/audio-podcast-transcriber) | Local Whisper INT8 **`$0.0045–$0.0055/min`** (`$0.0045` GOLD+ / `$0.0055` FREE–BRONZE), or BYOK (`groq` / `openai` / `deepgram`) **`$0.0020–$0.0025/min`** (`$0.0020` GOLD+ / `$0.0025` FREE–BRONZE); **`$0`** for failed downloads, silent files (`0` words), and unchanged Watch Mode episodes |
| Live multi-feed RSS 2.0 / Atom / JSON Feed / iTunes / Apple Reviews normalization into deduplicated JSON | Local single-file XML preflight only | [`structmint/rss-podcast-appstore-feed-json`](https://apify.com/structmint/rss-podcast-appstore-feed-json) | `$0.0010` Actor start + `$0.00080/feed item` parsed & deduplicated |

---

## Recommended Hybrid Flow (Zero Wasted Transcription Budget)

1. Run `podcast-rag-chunker preflight feed.xml` locally first to catch `blob:` links, HTML webpage URLs, missing enclosures, and episodes that already publish `<podcast:transcript>` links (`$0`).
2. For episodes without transcripts yet, pass only verified audio feeds/URLs to `structmint/audio-podcast-transcriber` with Watch Mode (`watchMode: true`, `onlyNew: true`) so unchanged or silent episodes cost `$0` and downloadable `.srt`/`.vtt`/`.md` artifacts are generated automatically.
3. Run `podcast-rag-chunker chunk episode.vtt --rss feed.xml --episode-guid ...` locally to produce deterministic speaker-turn-safe RAG chunks with `[HH:MM:SS]` start/end citations.

---

## Connect via Remote MCP

Discovery (`initialize`, `tools/list`, and the zero-auth `structmint_catalog_preview` CSV tool) requires no API token; invoking Apify Actor tools uses your own `APIFY_TOKEN` with explicit `maxTotalChargeUsd` run caps (no interactive confirmation prompt exists on the Worker gateway, so configure client-side approval before spending credits):

```json
{
  "mcpServers": {
    "structmint": {
      "url": "https://structmint-mcp.denkiz-aurora-web.workers.dev/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_APIFY_TOKEN"
      }
    }
  }
}
```

- **Catalog & Benchmarks:** [StructMint Blue-Ocean Benchmarks & Live Playground](https://stqnbapxao-source.github.io/structmint-blue-ocean-benchmarks/)
- **Automation SDK & Workflows (MIT):** [`structmint-b2b-automation-kit`](https://github.com/stqnbapxao-source/structmint-b2b-automation-kit)
