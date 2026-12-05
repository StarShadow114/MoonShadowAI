"""Textual terminal UI for MoonShadowAI-v1-fast.

The default mode is **instruction mode**, not story continuation:

* a local instruction layer handles a limited, explicit set of commands;
* an optional OpenAI-compatible API can be configured for real open-ended
  question answering;
* ``/mode story`` explicitly switches back to the bundled GRU continuation.

The debug tab shows checkpoint/config/engine details and recent events.
"""

from __future__ import annotations

import time
from typing import Optional

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, VerticalScroll
from textual.widgets import (
    Footer,
    Header,
    Input,
    Static,
    TabbedContent,
    TabPane,
)

from . import backend
from .assistant import (
    CAPABILITIES,
    LocalInstructionAssistant,
    create_assistant,
)
from .generate import generate
from .model import NeuralLM


class MoonShadowTUI(App):
    TITLE = "MoonShadowAI-v1-fast"
    SUB_TITLE = "v2 · instruction mode · debug tab"

    CSS = """
    Screen {
        background: #070b14;
        color: #dbe7ff;
    }

    Header {
        background: #0d1730;
        color: #e2ecff;
    }

    Footer {
        background: #0a1222;
        color: #8fa5c9;
    }

    Tabs {
        background: #0b1222;
    }

    Tab {
        color: #8fa5c9;
    }

    Tab.-active {
        color: #e2ecff;
        background: #17233d;
    }

    #tabs {
        height: 1fr;
    }

    #tab-chat, #tab-debug {
        height: 1fr;
        padding: 0;
    }

    #chat-panel {
        height: 1fr;
        margin: 1 1 0 1;
        border: round #243653;
        background: #080e1a;
    }

    #chat {
        height: 1fr;
        padding: 1;
        scrollbar-color: #35558a;
    }

    .msg {
        width: 100%;
        height: auto;
        margin: 0 0 1 0;
        padding: 0 1;
        border: round #22304b;
        background: #0b1220;
    }

    .user {
        border: round #2563eb;
        background: #0a1830;
    }

    .assistant {
        border: round #7c3aed;
        background: #130f26;
    }

    .system {
        border: round #334155;
        background: #0b1220;
        color: #9fb2cf;
    }

    #debug-scroll {
        height: 1fr;
        margin: 1 1 0 1;
        padding: 1;
        border: round #243653;
        background: #080e1a;
        scrollbar-color: #35558a;
    }

    .debug-block {
        width: 100%;
        height: auto;
        margin: 0 0 1 0;
        padding: 0 1;
        border: round #22304b;
        background: #0b1220;
    }

    #prompt {
        height: 3;
        margin: 0 1;
        padding: 0 1;
        border: round #2c4166;
        background: #0b1424;
        color: #e8f1ff;
    }

    #prompt:focus {
        border: round #38bdf8;
        background: #0d1930;
    }

    #status {
        height: 1;
        padding: 0 2;
        color: #7890b5;
        background: #070b14;
    }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "退出"),
        Binding("ctrl+l", "clear_chat", "清屏"),
        Binding("f1", "help", "帮助"),
        Binding("f2", "show_debug", "调试"),
        Binding("escape", "focus_input", "输入"),
    ]

    def __init__(
        self,
        model: NeuralLM,
        model_path: str = "",
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = 1.0,
        max_tokens: int = 120,
        seed: int = 7,
        mode: str = "assistant",
    ):
        super().__init__()
        if mode not in ("assistant", "story"):
            raise ValueError("mode must be 'assistant' or 'story'")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        self.model = model
        self.model_path = model_path
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.seed = int(seed)
        self.mode = mode
        self.assistant = create_assistant()
        self._busy = False
        self._turn = 0
        self._last_operation = "尚未执行"
        self._debug_events = []
        self._assistant_widget: Optional[Static] = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent(initial="tab-chat", id="tabs"):
            with TabPane("对话", id="tab-chat"):
                with Container(id="chat-panel"):
                    yield VerticalScroll(id="chat")
            with TabPane("调试", id="tab-debug"):
                with VerticalScroll(id="debug-scroll"):
                    yield Static("", id="debug-info", classes="debug-block")
                    yield Static("", id="debug-settings", classes="debug-block")
                    yield Static("", id="debug-last", classes="debug-block")
                    yield Static("", id="debug-events", classes="debug-block")
        yield Input(
            placeholder="输入指令，Enter 发送；/help 查看能力；/mode story 切换续写",
            id="prompt",
        )
        yield Static("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        if isinstance(self.assistant, LocalInstructionAssistant):
            intro = (
                "指令模式已启用。我不会自动讲故事：请给明确指令，输入 /help 查看范围。"
                "开放问答需要配置外部模型。"
            )
        else:
            intro = (
                "指令模式已启用，外部模型：%s。直接输入问题即可；"
                "输入 /mode story 可切换回本地续写。" % self.assistant.describe()
            )
        self._write_system(intro)
        self._refresh_status()
        self._refresh_debug()
        self._log_event("TUI 启动 · 模式=%s · 引擎=%s" % (self.mode, self.assistant.name))
        self.query_one("#prompt", Input).focus()

    # ------------------------------------------------------------------
    # Chat rendering
    # ------------------------------------------------------------------

    @staticmethod
    def _role_line(prefix: str, body: str, prefix_style: str, body_style: str) -> Text:
        text = Text()
        text.append(prefix, style=prefix_style)
        text.append(body, style=body_style)
        return text

    def _add_message(self, role: str, prefix: str, body: str) -> Static:
        styles = {
            "user": ("bold #7dd3fc", "#e6f2ff"),
            "assistant": ("bold #c4b5fd", "#f1edff"),
            "system": ("bold #94a3b8", "#a9b8cf"),
        }
        prefix_style, body_style = styles.get(role, styles["system"])
        widget = Static(
            self._role_line(prefix, body, prefix_style, body_style),
            classes="msg " + role,
            markup=False,
        )
        chat = self.query_one("#chat", VerticalScroll)
        chat.mount(widget)
        self.call_after_refresh(self._scroll_to_end)
        return widget

    def _write_system(self, body: str) -> None:
        self._add_message("system", "ℹ ", body)

    def _write_user(self, body: str) -> None:
        self._add_message("user", "你 ▸ ", body)

    def _new_assistant_message(self) -> Static:
        widget = self._add_message("assistant", "影 ▸ ", "…")
        self._assistant_widget = widget
        return widget

    def _render_assistant(self, widget: Static, body: str) -> None:
        widget.update(self._role_line("影 ▸ ", body, "bold #c4b5fd", "#f1edff"))

    def _scroll_to_end(self) -> None:
        try:
            self.query_one("#chat", VerticalScroll).scroll_end(animate=False)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Status and debug
    # ------------------------------------------------------------------

    def _refresh_status(self, extra: str = "") -> None:
        status = self.query_one("#status", Static)
        backend_label = "numpy" if backend.using_numpy() else "pure"
        mode_label = "指令" if self.mode == "assistant" else "续写"
        engine = "local" if isinstance(self.assistant, LocalInstructionAssistant) else "api"
        parts = [
            mode_label,
            engine,
            backend_label,
            "%dk 参数" % round(self.model.param_count / 1000.0),
            "T%.2f" % self.temperature,
            "k%d" % self.top_k,
            "p%.2f" % self.top_p,
            "n%d" % self.max_tokens,
        ]
        if extra:
            parts.append(extra)
        status.update(Text(" · ".join(parts), style="#7890b5"))

    def _debug_block(self, title: str, lines) -> Text:
        text = Text()
        text.append(title + "\n", style="bold #93c5fd")
        for label, value in lines:
            text.append("  %-13s" % label, style="#6f86aa")
            text.append(str(value) + "\n", style="#dbe7ff")
        return text

    def _refresh_debug(self) -> None:
        try:
            info = self.model.model_info
            meta = self.model.training_meta or {}
            self.query_one("#debug-info", Static).update(self._debug_block(
                "CHECKPOINT",
                [
                    ("file", self.model_path or "(in-memory)"),
                    ("architecture", info["architecture"]),
                    ("parameters", "{:,}".format(info["parameters"])),
                    ("vocab", info["vocab_size"]),
                    ("emb / hidden", "%d / %d" % (info["emb_dim"], info["hidden_dim"])),
                    ("config dropout", info.get("dropout", 0.0)),
                    ("best val", meta.get("best_val_loss", "?")),
                    ("train steps", meta.get("steps", "?")),
                    ("resumed from", meta.get("resumed_from", "—")),
                ],
            ))
            engine_info = self.assistant.describe()
            if getattr(self.assistant, "is_remote", False):
                engine_info += " (API key hidden)"
            self.query_one("#debug-settings", Static).update(self._debug_block(
                "RUNTIME",
                [
                    ("mode", self.mode),
                    ("assistant", engine_info),
                    ("backend", backend.backend_name()),
                    ("temperature", "%.2f" % self.temperature),
                    ("top-k / top-p", "%d / %.2f" % (self.top_k, self.top_p)),
                    ("max tokens", self.max_tokens),
                    ("seed", self.seed),
                    ("terminal", "%dx%d" % (self.size.width, self.size.height)),
                ],
            ))
            self.query_one("#debug-last", Static).update(self._debug_block(
                "LAST OPERATION",
                [("result", self._last_operation)],
            ))
            events = self._debug_events[-12:]
            self.query_one("#debug-events", Static).update(self._debug_block(
                "RECENT EVENTS",
                [(str(i + 1), line) for i, line in enumerate(events)] or [("—", "暂无")],
            ))
        except Exception:
            # Debug rendering must never take the app down.
            pass

    def _log_event(self, message: str) -> None:
        self._debug_events.append(time.strftime("%H:%M:%S ") + message)
        self._debug_events = self._debug_events[-30:]
        self._refresh_debug()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        try:
            composer_input = self.query_one("#prompt", Input)
            composer_input.disabled = busy
            if not busy:
                composer_input.focus()
        except Exception:
            pass

    def _post_ui(self, callback, *args) -> None:
        try:
            self.call_from_thread(callback, *args)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Input / commands
    # ------------------------------------------------------------------

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        value = event.value.strip()
        event.input.value = ""
        if not value:
            return
        if value.startswith("/"):
            await self._handle_command(value)
            return
        if self._busy:
            self._write_system("上一条还在处理，请稍等一下。")
            return

        self._turn += 1
        self._write_user(value)
        assistant = self._new_assistant_message()
        self._set_busy(True)
        self._log_event("用户输入 %d 字 · %s" % (len(value), self.mode))
        if self.mode == "assistant":
            self._refresh_status("思考中…")
            self._run_assistant(value, assistant)
        else:
            self._refresh_status("续写中…")
            self._run_story(value, assistant)

    async def _handle_command(self, raw: str) -> None:
        parts = raw.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        self._log_event("命令 %s" % raw[:40])

        if command in ("/exit", "/quit"):
            self.exit()
            return
        if command == "/help":
            self._write_system(CAPABILITIES)
            return
        if command == "/debug":
            self.action_show_debug()
            return
        if command == "/clear":
            if self._busy:
                self._write_system("处理过程中不能清屏，请稍后再试。")
                return
            chat = self.query_one("#chat", VerticalScroll)
            await chat.remove_children()
            self._write_system("对话已清空。输入 /help 查看指令。")
            return
        if command == "/mode":
            if not argument:
                self._write_system("当前模式：%s。用法：/mode assistant 或 /mode story" % self.mode)
                return
            if argument not in ("assistant", "story"):
                self._write_system("模式必须是 assistant 或 story。")
                return
            self.mode = argument
            if argument == "story":
                self._write_system("已切换到续写模式。现在模型会把输入当作故事开头继续写。")
            else:
                self._write_system("已切换到指令模式。只有明确的本地指令才会被处理。")
            self._refresh_status()
            self._refresh_debug()
            return
        if command == "/stats":
            info = self.model.model_info
            self._write_system(
                "模型 %s · 架构 %s · %d 参数 · 词表 %d · 后端 %s · 模式 %s · 引擎 %s"
                % (
                    info["model"], info["architecture"], info["parameters"],
                    info["vocab_size"], info["backend"], self.mode,
                    self.assistant.describe(),
                )
            )
            return
        if command in ("/temp", "/topk", "/topp", "/tokens", "/seed"):
            if not argument:
                self._write_system("用法：%s <数值>" % command)
                return
            try:
                if command == "/temp":
                    self.temperature = float(argument)
                    if self.temperature < 0:
                        raise ValueError
                elif command == "/topk":
                    self.top_k = int(argument)
                    if self.top_k < 0:
                        raise ValueError
                elif command == "/topp":
                    self.top_p = float(argument)
                    if self.top_p <= 0.0 or self.top_p > 1.0:
                        raise ValueError
                elif command == "/tokens":
                    self.max_tokens = int(argument)
                    if self.max_tokens < 1:
                        raise ValueError
                else:
                    self.seed = int(argument)
            except ValueError:
                self._write_system("参数格式不对，请检查后重试。")
                return
            self._refresh_status()
            self._refresh_debug()
            self._write_system("%s 已设置为 %s" % (command[1:], argument))
            return
        self._write_system("未知命令：" + command + "。输入 /help 查看命令。")

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------

    @work(thread=True, exclusive=True, group="generation")
    def _run_assistant(self, prompt: str, widget: Static) -> None:
        started = time.perf_counter()
        try:
            reply = self.assistant.respond(prompt)
            elapsed = time.perf_counter() - started
            self._post_ui(self._finish_reply, widget, reply, elapsed, None)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            self._post_ui(
                self._finish_reply, widget, "", elapsed,
                "%s: %s" % (type(exc).__name__, exc),
            )

    @work(thread=True, exclusive=True, group="generation")
    def _run_story(self, prompt: str, widget: Static) -> None:
        started = time.perf_counter()
        last_update = [0.0]

        def on_stream(text: str) -> None:
            now = time.monotonic()
            if now - last_update[0] >= 0.05:
                last_update[0] = now
                self._post_ui(self._render_stream, widget, text)

        try:
            reply = generate(
                self.model,
                self.model.tokenizer,
                prompt=prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                repetition_penalty=1.05,
                seed=self.seed + self._turn,
                stream=on_stream,
            )
            elapsed = time.perf_counter() - started
            self._post_ui(self._finish_reply, widget, reply, elapsed, None)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            self._post_ui(
                self._finish_reply, widget, "", elapsed,
                "%s: %s" % (type(exc).__name__, exc),
            )

    def _render_stream(self, widget: Static, text: str) -> None:
        if widget is None or not widget.is_mounted:
            return
        self._render_assistant(widget, text or "…")
        self._scroll_to_end()

    def _finish_reply(
        self,
        widget: Static,
        reply: str,
        elapsed: float,
        error: Optional[str],
    ) -> None:
        if widget is not None and widget.is_mounted:
            if error:
                widget.update(
                    self._role_line("影 ▸ ", "出错了：" + error,
                                    "bold #fca5a5", "#fecaca")
                )
            else:
                self._render_assistant(widget, reply or "（空）")
        self._set_busy(False)
        if error:
            self._refresh_status("失败")
            self._last_operation = "错误 · " + error
            self._log_event("失败 · " + error)
        else:
            if self.mode == "story":
                speed = len(reply) / max(elapsed, 1e-9)
                self._last_operation = "续写 %d 字 · %.2fs · %.1f 字/s" % (
                    len(reply), elapsed, speed)
            else:
                self._last_operation = "%s · %d 字 · %.2fs" % (
                    self.assistant.name, len(reply), elapsed)
            self._refresh_status("上次 %.2fs" % elapsed)
            self._log_event(self._last_operation)
        self._refresh_debug()
        self._scroll_to_end()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_focus_input(self) -> None:
        if not self._busy:
            self.query_one("#prompt", Input).focus()

    async def action_clear_chat(self) -> None:
        await self._handle_command("/clear")

    def action_help(self) -> None:
        self._write_system(CAPABILITIES)
        self._log_event("打开帮助")

    def action_show_debug(self) -> None:
        try:
            tabs = self.query_one(TabbedContent)
            if tabs.active == "tab-debug":
                tabs.active = "tab-chat"
            else:
                tabs.active = "tab-debug"
            self._refresh_debug()
            self.query_one("#prompt", Input).focus()
        except Exception:
            pass


def run_tui(
    model_path: str,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 1.0,
    max_tokens: int = 120,
    seed: int = 7,
    mode: str = "assistant",
) -> None:
    """Load a checkpoint and start the Textual app (blocking)."""
    model = NeuralLM.load(model_path)
    app = MoonShadowTUI(
        model,
        model_path=model_path,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        mode=mode,
    )
    app.run()
