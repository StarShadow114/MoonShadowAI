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
- qq-botpy (Tencent license), optional QQ official bot SDK:
  https://github.com/tencent-connect/botpy . Its dependencies (aiohttp,
  APScheduler, PyYAML) are installed only when the QQ option is selected.

MoonShadowAI no longer vendors AstrBot. The web console is part of
MoonShadowAI and uses only the Python standard library plus its own static assets.
