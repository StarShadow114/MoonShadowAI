"""Textual installation and deployment wizard."""

from __future__ import annotations

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Header,
    Input,
    Label,
    LoadingIndicator,
    RichLog,
    Select,
    Static,
)

from .install import (
    PROJECT_ROOT,
    InstallOptions,
    InstallResult,
    build_plan,
    new_ingest_token,
    run_install,
)


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "cancel", "取消")]

    def __init__(self, summary: str):
        super().__init__()
        self.summary = summary

    def compose(self) -> ComposeResult:
        with Container(id="confirm-dialog"):
            yield Static("确认安装", id="confirm-title")
            yield Static(self.summary, id="confirm-summary")
            with Horizontal(id="confirm-buttons"):
                yield Button("开始安装", id="confirm-yes", variant="success")
                yield Button("返回修改", id="confirm-no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "confirm-yes")

    def action_cancel(self) -> None:
        self.dismiss(False)


class InstallerApp(App):
    TITLE = "MoonShadowAI v2 安装器"
    SUB_TITLE = "安装依赖 · 配置语料服务 · 部署训练环境"
    CSS = """
    Screen { background: #070b14; color: #dbe7ff; }
    Header { background: #0d1730; color: #e2ecff; }
    Footer { background: #0a1222; color: #8fa5c9; }
    #body { height: 1fr; padding: 0 1; }
    #form { height: 1fr; padding: 0 1; }
    .hint { color: #7f93b8; margin: 1 0 0 0; }
    .section { color: #93c5fd; text-style: bold; margin: 1 0 0 0; }
    Input, Select { margin: 0 0 1 0; }
    Checkbox { margin: 0 0 0 0; }
    #custom-index { display: none; }
    #log {
        height: 10; margin: 1 0 0 0; border: round #243653;
        background: #080e1a; color: #c9d8ef;
    }
    #status { height: 1; padding: 0 1; color: #7f93b8; }
    #buttons { height: 3; margin: 1 0 0 0; }
    #buttons Button { margin-right: 2; }
    #loading { height: 1; color: #fbbf24; }
    #confirm-dialog {
        width: 74; height: auto; padding: 1 2;
        border: round #7c3aed; background: #0d1222;
        margin: 4 8;
    }
    #confirm-title { color: #c4b5fd; text-style: bold; margin-bottom: 1; }
    #confirm-summary { margin-bottom: 1; }
    #confirm-buttons { height: 3; align-horizontal: right; }
    """
    BINDINGS = [
        Binding("ctrl+q", "quit", "退出"),
        Binding("f1", "help", "帮助"),
    ]

    def __init__(self, dry_run: bool = False, download_weights: bool = False):
        super().__init__()
        self.dry_run = dry_run
        self.download_weights = download_weights
        self._installing = False
        self._pending_options = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(id="body"):
            with VerticalScroll(id="form"):
                yield Static(
                    "本向导会安装 Python 依赖、构建训练语料、写入部署配置，并给出训练命令。\n"
                    "不会自动上传任何数据，也不会自动启动外部服务。",
                    classes="hint",
                )
                yield Label("PyPI 源", classes="section")
                yield Select(
                    [
                        ("清华大学 PyPI 镜像（推荐）", "tsinghua"),
                        ("官方 PyPI", "official"),
                        ("自定义镜像", "custom"),
                    ],
                    value="tsinghua",
                    id="mirror",
                    allow_blank=False,
                )
                yield Input(
                    placeholder="自定义 PyPI index URL",
                    id="custom-index",
                )
                yield Label("模型档位", classes="section")
                yield Select(
                    [
                        ("nano · 0.10M 参数（最快）", "nano"),
                        ("v2 · 0.58M 参数（推荐）", "v2"),
                        ("v2-large · 约 1.2M 参数（较慢）", "v2-large"),
                    ],
                    value="v2",
                    id="profile",
                    allow_blank=False,
                )
                yield Label("安装项", classes="section")
                yield Checkbox("NumPy 加速（可选；不勾选则用纯 Python，较慢）", value=False, id="numpy")
                yield Checkbox("Textual 终端界面", value=True, id="textual")
                yield Checkbox("QQ 官方机器人（qq-botpy，可选）", value=True, id="qqbot")
                yield Checkbox("构建训练语料", value=True, id="build-corpus")
                yield Checkbox(
                    "下载 DeepSeek ONNX 权重（约 2.0 GiB；无 Torch，默认关闭）",
                    value=self.download_weights,
                    id="weights",
                )
                yield Label("语料采集（可选）", classes="section")
                yield Checkbox(
                    "生成 QQ 语料采集配置（默认关闭采集，需手动启动服务）",
                    value=True,
                    id="ingest",
                )
                yield Input(value="8765", placeholder="接收端口", id="port")
                yield Input(
                    value=new_ingest_token(),
                    placeholder="Bearer Token",
                    password=True,
                    id="token",
                )
                yield Input(
                    value=str(PROJECT_ROOT / "data" / "collected"),
                    placeholder="语料目录",
                    id="collected",
                )
                yield Static(
                    "隐私提示：QQ 采集默认关闭，只写入本机。必须获得群成员同意，"
                    "并在聊天适配器里填写白名单。",
                    classes="hint",
                )
            yield RichLog(id="log", wrap=True, markup=False)
            yield LoadingIndicator(id="loading")
            yield Static("准备就绪。", id="status")
            with Horizontal(id="buttons"):
                yield Button("开始安装", id="install", variant="primary")
                yield Button("退出", id="quit")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#loading", LoadingIndicator).display = False

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "mirror":
            custom = self.query_one("#custom-index", Input)
            custom.display = event.value == "custom"
            if event.value == "custom":
                custom.focus()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "ingest":
            enabled = bool(event.value)
            for widget_id in ("#port", "#token", "#collected"):
                self.query_one(widget_id).disabled = not enabled

    def action_help(self) -> None:
        self.query_one("#log", RichLog).write(
            "选择 PyPI 源和模型档位，确认后会自动执行 pip / 构建语料 / 写配置。\n"
            "采集服务只生成配置，不会自动开始收集；需要你另外启动 ingest。"
        )

    def _read_options(self) -> InstallOptions:
        mirror = str(self.query_one("#mirror", Select).value)
        custom = self.query_one("#custom-index", Input).value.strip()
        if mirror == "custom" and not custom:
            raise ValueError("选择了自定义镜像，但 URL 为空。")
        enabled = bool(self.query_one("#ingest", Checkbox).value)
        try:
            port = int(self.query_one("#port", Input).value.strip() or "8765")
        except ValueError:
            raise ValueError("端口必须是整数。")
        if not (1 <= port <= 65535):
            raise ValueError("端口必须在 1–65535 之间。")
        return InstallOptions(
            profile=str(self.query_one("#profile", Select).value),
            mirror=mirror,
            custom_index=custom,
            install_numpy=bool(self.query_one("#numpy", Checkbox).value),
            install_textual=bool(self.query_one("#textual", Checkbox).value),
            install_qqbot=bool(self.query_one("#qqbot", Checkbox).value),
            build_corpus=bool(self.query_one("#build-corpus", Checkbox).value),
            download_weights=bool(self.query_one("#weights", Checkbox).value),
            enable_ingest=enabled,
            ingest_port=port,
            ingest_token=self.query_one("#token", Input).value.strip(),
            collected_dir=self.query_one("#collected", Input).value.strip(),
            dry_run=self.dry_run,
        )

    def _summary(self, options: InstallOptions) -> str:
        commands, plan = build_plan(options)
        lines = [
            "模型：%s" % plan["profile_label"],
            "PyPI：%s" % plan["index_url"],
            "语料采集：%s" % ("生成配置（端口 %d）" % options.ingest_port if options.enable_ingest else "不启用"),
            "",
            "将执行：",
        ]
        for label, _ in commands:
            lines.append("  · " + label)
        lines.append("  · 写入 install.json / ingest.env")
        lines.append("")
        lines.append("训练命令：")
        lines.append("  " + plan["train_command"])
        return "\n".join(lines)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "quit":
            self.exit()
            return
        if button_id != "install" or self._installing:
            return
        try:
            options = self._read_options()
        except ValueError as exc:
            self.query_one("#status", Static).update("[red]%s[/red]" % exc)
            return
        self._pending_options = options
        self.push_screen(
            ConfirmScreen(self._summary(options)),
            callback=self._on_confirm,
        )

    def _on_confirm(self, confirmed: bool) -> None:
        if confirmed and self._pending_options is not None:
            options = self._pending_options
            self._pending_options = None
            self._start_install(options)

    def _start_install(self, options: InstallOptions) -> None:
        self._installing = True
        self.query_one("#install", Button).disabled = True
        self.query_one("#loading", LoadingIndicator).display = True
        self.query_one("#status", Static).update("安装中，请稍候…")
        log = self.query_one("#log", RichLog)
        log.clear()
        log.write("开始安装 / 部署")
        log.write("日志会实时显示；请勿关闭窗口。")
        self._install_worker(options)

    def _append_log(self, line: str) -> None:
        self.query_one("#log", RichLog).write(line)
        self.query_one("#log", RichLog).scroll_end()

    @work(thread=True, exclusive=True, group="install")
    def _install_worker(self, options: InstallOptions) -> None:
        try:
            result = run_install(options, lambda line: self.call_from_thread(self._append_log, line))
        except Exception as exc:
            self.call_from_thread(self._install_failed, exc)
            return
        self.call_from_thread(self._install_finished, result)

    def _install_finished(self, result: InstallResult) -> None:
        self._installing = False
        self.query_one("#install", Button).disabled = False
        self.query_one("#loading", LoadingIndicator).display = False
        if result.ok:
            self.query_one("#status", Static).update("部署完成。可以按 Ctrl+Q 退出。")
            self._append_log("")
            self._append_log("下一步：")
            for step in result.next_steps:
                self._append_log("  " + step)
            self._append_log("")
            self._append_log("配置：" + result.config_path)
            if result.ingest_env_path:
                self._append_log("采集配置：" + result.ingest_env_path)
        else:
            self.query_one("#status", Static).update("部署未完成，请查看日志。")
            for error in result.errors:
                self._append_log("ERROR: " + error)

    def _install_failed(self, exc: Exception) -> None:
        self._installing = False
        self.query_one("#install", Button).disabled = False
        self.query_one("#loading", LoadingIndicator).display = False
        self.query_one("#status", Static).update("安装异常。")
        self._append_log("异常: %s: %s" % (type(exc).__name__, exc))


def run_installer(dry_run: bool = False, download_weights: bool = False) -> None:
    InstallerApp(dry_run=dry_run, download_weights=download_weights).run()
