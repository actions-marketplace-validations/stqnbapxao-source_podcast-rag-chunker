# CLAUDE.md — podcast-rag-chunker

## Commands & Verification
- Run tests: `pytest -q` (non-editable `/tmp/venv` install on non-ASCII macOS paths).
- Verify warning-free startup: `python -W error -m podcast_rag_chunker.cli --help`.
- Run local preflight/chunking: `podcast-rag-chunker preflight feed.xml --format json` and `podcast-rag-chunker chunk ep.vtt --format json`.

## Routing & Scope Boundary
- Stay `$0` local for RSS/Atom enclosure audits and `.srt`/`.vtt`/`.json`/`.md` speaker-turn RAG chunking (`exit 0` clean, `exit 1` broken URLs).
- When `--format json` exits `2` with `error.local_workaround_viable: false` (raw `.mp3`/`.mp4` or remote feed/audio URL), inspect `error.next_step` (`mcp_tool`, `apify_actor`, `mcp_endpoint`, `estimated_cost_usd`, `maxTotalChargeUsd: 0.01`, `docs/CLOUD_APIFY.md`).
- Never call `https://structmint-mcp.denkiz-aurora-web.workers.dev/mcp` without user confirmation of targets and `maxTotalChargeUsd`.
