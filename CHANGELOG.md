# Changelog

## v2.9.1-v2u

- Web console chat input now supports `/status`, `/LastReply` and `/help`.
  `/LastReply` reports previous-turn total/prompt/generated tokens, generation
  time and output rate in tok/s.
- Local ONNX backend records prompt tokens, total tokens and generation time.
- QQ service prints reasoning, final answer and (when available) token count and
  output rate to the terminal while keeping the QQ reply itself clean.

## v2.9.0-v2u

- QQ bot now strips `<think>` / reasoning content and sends only the final answer
  by default; an optional `mark` mode wraps reasoning in `【思考】...【/思考】`
  before the body.
- Add `think_mode` to QQ config (`hide` / `mark`), saved in `configs/qq.json` and
  selectable in the QQ console.
- QQ prompts now explicitly ask the local model for a final reply only, reducing
  meta-analysis being posted as the answer.

## v2.8.2-v2u

- Web console now logs model warmup start/completion/failure and reports
  `engine.warmup_state` in `/api/status`.
- While a heavy local model is loading (or failed to load), chat answers through
  the lightweight local instruction layer immediately and labels the engine
  instead of hanging silently.
- Add `python3 moonshadow.py web --light` to ignore the configured local model.
- Suppress BrokenPipe/ConnectionReset errors when the browser closes a request.
- Add Termux/Android troubleshooting: onnxruntime is unsupported there and can
  be extremely slow; use `--light`, proot Ubuntu, or a remote API.

## v2.8.1-v2u

- `install.py --download-weights` now downloads weights directly without
  launching the Textual TUI, installs the ONNX runtime dependencies, verifies
  the weight file and updates `config/MainConfig.json`.
- Add `--weights-format original|onnx`, `--weights-dir` (supports `@` project
  root), `--mirror`, `--no-deps`, and `--installer` options.
- The Textual installer also writes MainConfig after a successful weight
  download. `--dry-run` never installs packages or writes files.

## v2.8.0-v2u

- Add `python3 moonshadow.py config` for editing `config/MainConfig.json`.
  The config records the model weights path and backend; `@` resolves to the
  project root and plain relative paths also resolve there.
- Web/chat/tui entry points apply MainConfig automatically; CLI flags and
  environment variables still take precedence.
- Add the `moonshadow.harness/1` JSON event protocol for future Harness
  clients: every chat event is one JSON object, and `done` carries a complete
  `output` object.
- Stream reasoning/think blocks live to the web console via `reasoning` events;
  answers and reasoning are chunked NDJSON, not one delayed JSON response.

## v2.7.0-v2u

- Add a Torch-free DeepSeek backend using ONNX Runtime (`onnxruntime` +
  `tokenizers` + NumPy), preferred automatically when an ONNX export is present.
- Use the exported KV cache for one-token decoding; keep a full-context fallback
  for the `q4f16` export whose cache reshape is broken.
- Default to a direct answer (empty `<think>` block) so the 1.5B model does not
  spend minutes on reasoning; `MOONSHADOW_LLM_THINK=1` restores full reasoning.
- Keep the original safetensors + PyTorch backend and add an explicitly enabled
  pure-NumPy fallback (`MOONSHADOW_LLM_BACKEND=numpy`).
- Installer/TUI/`--download-weights` now fetch the 4-bit ONNX export and install
  its dependencies; `scripts/download_deepseek_weights.py --onnx` does the same
  directly. All new dependencies remain optional.

## v2.5.1-api

- Clarify QQ group delivery: in sandbox mode only groups listed under
  QQ Open Platform "sandbox groups" receive group @ events; private chat working
  does not prove group permission.
- Show an inline warning on the QQ page when sandbox is enabled, connected, and
  no group event has arrived yet.

## v2.5.0-api

- Add a self-hosted API platform: email-code registration, login, sessions,
  API key generation/revocation, balance, usage and ledger.
- Add OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions`
  (non-streaming and SSE streaming).
- Add prepaid billing: new accounts get 10 CNY (1,000,000,000 tokens), priced at
  0.00000001 CNY/token (0.01 CNY per million tokens at the written per-token price). Only the HTTP API is billed.
- Add `/platform` portal and `/docs` API documentation with SMTP setup.
- Add SQLite storage (`data/api.sqlite3`, gitignored), PBKDF2 password hashes and
  hashed session/API-key tokens.
- Improve QQ diagnostics: log gateway readiness, received events and reply errors;
  document group @, sandbox-group and group-bot setup requirements.

## v2.4.1-qqbot

- Fix multi-chunk QQ group replies by assigning a unique `msg_seq` per chunk.
- Log incoming QQ messages and reply failures to the console (`[QQ] ...`) so
  platform permission/at-mention issues are visible.
- Document that QQ official group bots only receive @ messages.

## v2.4.0-qqbot

- Replace the NapCat/OneBot bridge with the QQ official bot SDK (`qq-botpy`).
- Add a QQ official-bot console at the same web port (`/qq` and the QQ tab);
  configure AppID/AppSecret, sandbox and start/stop live.
- Persist QQ official-bot settings in `configs/qq.json` with 0600 permissions;
  the web API never returns the AppSecret.
- Remove the OneBot HTTP adapter, `/onebot/event`, NapCat WebUI wizard, and
  related CLI options/env vars.
- Make NumPy optional in the installer (pure-Python backend by default).
- Add optional `qq-botpy` installer dependency and `qq` extra in pyproject.
- Add QQ bot config/message/web tests.

## v2.3.0-qq-login

- Add a web QQ login wizard: open the NapCat WebUI QR login page from the
  console, then save OneBot settings from the same page.
- Add `/api/qq/config` (GET/POST) to persist QQ settings and hot-start/stop the
  bridge without restarting the console.
- Store QQ settings in `configs/qq.json` with 0600 permissions; tokens are never
  returned by the web API.
- Add `--qq-webui` and `--qq-config` CLI options.
- Add web configuration and persistence tests.

## v2.2.0-qq

- Add a zero-dependency OneBot 11 HTTP adapter for NapCat / LLOneBot.
- Support group mention/prefix triggers, group allowlists, private replies, rate
  limiting and long-reply splitting.
- Add `/help`, `/status` and `/story` QQ commands.
- Add `/onebot/event` webhook and `/api/qq/status` API to the web console.
- Add a QQ dashboard panel with connection/config/event/error details.
- Add QQ adapter and webhook integration tests.
- Show a clear, actionable message when the web port is already in use instead of an OSError traceback.

## v2.1.0-webui

- Add a dependency-free web console: chat, model details, corpus stats and local API.
- Stream chat replies as NDJSON; support assistant and story modes from the browser.
- Add `web` CLI (default http://127.0.0.1:6185), optional token auth for remote binding.
- Remove the vendored AstrBot runtime, plugin and command entirely.
- Replace the AstrBot-specific installer copy with the self-hosted console.
- Add web console tests for assets, auth, streaming chat and corpus API.

## v2.0.0-astrbot (removed in v2.1.0-webui)

- Vendor the official AstrBot 4.30.3 wheel (AGPL-3.0) under `vendor/astrbot/`.
- Add `astrbot` CLI to install an isolated runtime and launch the web console.
- Auto-copy the MoonShadow AstrBot corpus plugin into the runtime.
- Document the web console at http://127.0.0.1:6185.

## 2.0.0 (v2 branch)

- Scale the in-house GRU from 103,200 to 575,232 parameters.
- Expand training data to ~1.21M characters: full public-domain Journey to the West,
  a Tang/Song poetry subset, and the original sample story.
- Add a Textual installation/deployment wizard with PyPI mirror selection
  (Tsinghua / official / custom), dependency installation, corpus build and config write.
- Add an opt-in AstrBot/QQ corpus ingestion service with token auth, consent checks,
  deduplication, privacy filtering and hashed platform IDs.
- Add the AstrBot plugin and corpus builder.
- Add installer, ingest and TUI tests.
- Keep instruction mode and the tiny-model fallback; open-ended QA is still limited.

## 1.2.0

- TUI and `chat` now default to instruction mode; `/mode story` opts into GRU continuation.
- Add a local instruction layer for time, arithmetic, text transforms, help and jokes.
- Add optional OpenAI-compatible backend via `MOONSHADOW_API_*` environment variables.
- Add Chat / Debug tabs with checkpoint, runtime, last-operation and event details.
- Fix the TUI input being invisible by replacing the compressed horizontal composer with a full-height Input.
- Add assistant and HTTP backend tests.

## 1.1.0

- Add checkpoint resume / fine-tuning: `train --resume CHECKPOINT`.
- Reuse the checkpoint tokenizer, reset the optimizer, and keep the baseline
  validation checkpoint unless fine-tuning improves it.
- Add inverted dropout on the GRU output layer (`--dropout`, default 0.1).
- Add top-p / nucleus sampling (`--top-p`, TUI `/topp`).
- Add `eval` command for validation loss, perplexity, OOV ratio and samples.
- Add tests for dropout gradients, top-p sampling and resume training.
- Update the Textual TUI with top-p controls and status.

## 1.0.0

- Initial tiny GRU character language model.
- Pure Python and optional NumPy backends.
- Training, generation, chat and Textual TUI.
