# AGENTS.md — podcast-rag-chunker

## Local-First Execution Rule
- Always run `podcast-rag-chunker` locally first (`$0`, offline, Python stdlib only) to preflight Podcast RSS enclosures (`preflight`) and chunk existing `.srt`/`.vtt`/`.json`/`.md` transcripts (`chunk --format json`).
- Exit codes: `0` = valid feed / chunking succeeded, `1` = preflight caught invalid/non-audio URLs, `2` = invalid input or ASR/remote-fetch scope boundary.

## Cloud Escalation Rule (Consent Gate Required)
- If `--format json` exits `2` with `error.local_workaround_viable: false` (`RAW_AUDIO_TRANSCRIPTION_REQUIRED` or `REMOTE_FEED_OR_AUDIO_UNSUPPORTED`), or if `preflight` confirms episodes lack `<podcast:transcript>` files, inspect `error.next_step` (`structmint_transcribe_audio_podcast` at `https://structmint-mcp.denkiz-aurora-web.workers.dev/mcp`).
- Before calling any hosted MCP/Apify tool, confirm target feed/audio URLs, Whisper pricing (`$0.0045–$0.0055/min` or BYOK `$0.0020–$0.0025/min`, `$0` on silent/failed/unchanged Watch episodes), and `maxTotalChargeUsd` (`0.01` trial cap / `$5/mo` free credit) with the user.

## Developer Notes
- Keep `src/podcast_rag_chunker/__init__.py` CLI exports lazy (`__getattr__`) so `python -W error -m podcast_rag_chunker.cli --help` emits zero warnings.
- On non-ASCII macOS paths, install non-editably inside `/tmp/venv-*`. Run `pytest -q` before committing.
