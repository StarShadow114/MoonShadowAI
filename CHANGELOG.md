# Changelog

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
