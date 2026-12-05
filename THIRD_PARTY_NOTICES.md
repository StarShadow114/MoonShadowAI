# Third-party notices

MoonShadowAI code is MIT licensed (see LICENSE).

Bundled training corpora:

- 《西游记》 full text, public domain; transcription from
  https://github.com/gazhikaba/xiyouji_txt
- Tang poems and Song ci subset from `chinese-poetry`, MIT License:
  https://github.com/chinese-poetry/chinese-poetry
- `sample_moon.txt`: original text for this project.

Optional dependencies:

- NumPy (BSD-3-Clause), used for accelerated training/inference.
- Textual (MIT), used for the TUI and installer; Rich is installed as its
  dependency.

Vendored optional runtime:

- **AstrBot 4.30.3** (AGPL-3.0) wheel in `vendor/astrbot/`, upstream
  https://github.com/AstrBotDevs/AstrBot. It is a separate AGPL component;
  MoonShadowAI's own code remains MIT. See `vendor/astrbot/LICENSE`.

QQ/AstrBot integration is optional. The AstrBot plugin only forwards text when
the user explicitly enables it and confirms consent; no raw platform IDs are
stored by the ingestion server.
