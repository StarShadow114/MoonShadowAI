"""Managed AstrBot runtime for MoonShadowAI v2.0.0-astrbot."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENDORED_WHEEL = PROJECT_ROOT / "vendor" / "astrbot" / "astrbot-4.30.3-py3-none-any.whl"
ASTRBOT_VERSION = "4.30.3"
DEFAULT_PORT = 6185
TSINGHUA = "https://pypi.tuna.tsinghua.edu.cn/simple"
OFFICIAL = "https://pypi.org/simple"


def runtime_home() -> Path:
    env = os.environ.get("MOONSHADOW_ASTRBOT_HOME", "")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "moonshadow" / "astrbot"


def site_dir() -> Path:
    return runtime_home() / "site-packages"


def installed() -> bool:
    return (site_dir() / "astrbot").is_dir() and (runtime_home() / ".astrbot").is_file()


def _astrbot_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(site_dir()) + os.pathsep + env.get("PYTHONPATH", "")
    env["ASTRBOT_ROOT"] = str(runtime_home())
    env.setdefault("ASTRBOT_DASHBOARD_HOST", "127.0.0.1")
    return env


def check_python() -> None:
    if sys.version_info < (3, 12):
        raise RuntimeError("AstrBot 4.30.3 需要 Python 3.12 或更高版本。")


def _run(command, cwd=None, env=None) -> None:
    subprocess.run(command, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_install(mirror: str = "tsinghua") -> None:
    check_python()
    if not VENDORED_WHEEL.is_file():
        raise FileNotFoundError("缺少 vendor/astrbot 的 AstrBot wheel。")
    home = runtime_home()
    home.mkdir(parents=True, exist_ok=True)
    if not (site_dir() / "astrbot").is_dir():
        index = TSINGHUA if mirror == "tsinghua" else OFFICIAL
        print("安装 AstrBot 4.30.3 及其依赖到独立目录，使用源: %s" % index)
        _run([
            sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
            "--target", str(site_dir()), "--upgrade",
            "--index-url", index, str(VENDORED_WHEEL),
        ])
    if not (home / ".astrbot").is_file():
        print("初始化 AstrBot 数据目录...")
        _run([sys.executable, "-m", "astrbot.cli", "init", "-y"],
             cwd=home, env=_astrbot_env())
    plugins = home / "data" / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    source = PROJECT_ROOT / "integrations" / "astrbot" / "astrbot_plugin_moonshadow_collect"
    target = plugins / source.name
    if source.is_dir() and not target.exists():
        shutil.copytree(source, target)
        print("已复制 MoonShadow 语料采集插件到:", target)
    print("AstrBot 已安装:", home)


def initial_credentials():
    import json

    path = runtime_home() / "data" / "cmd_config.json"
    try:
        with path.open("r", encoding="utf-8-sig") as file:
            config = json.load(file)
        dashboard = config.get("dashboard", {})
        if dashboard.get("password_change_required"):
            return dashboard.get("username", "astrbot"), dashboard.get("password", "")
    except (OSError, ValueError):
        pass
    return None


def launch(port: int = DEFAULT_PORT) -> int:
    if not installed():
        raise RuntimeError("AstrBot 尚未安装，请先运行: python3 moonshadow.py astrbot --install")
    env = _astrbot_env()
    print("")
    print("AstrBot Web 控制台: http://127.0.0.1:%d" % port)
    credentials = initial_credentials()
    if credentials:
        print("初始用户名: %s" % credentials[0])
        print("初始密码: %s" % credentials[1])
        print("首次登录后请立即修改密码。")
    else:
        print("登录信息请查看 AstrBot 数据目录中的 cmd_config.json。")
    print("按 Ctrl+C 停止。")
    command = [sys.executable, "-m", "astrbot.cli", "run", "--port", str(port)]
    return subprocess.run(command, cwd=str(runtime_home()), env=env).returncode
