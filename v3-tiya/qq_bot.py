# -*- coding: utf-8 -*-
"""QQ 测试群接入层：qq-botpy（导入名 botpy）。

只做传输层，不参与推理：群内 @消息 -> MoonShadowAI.ask -> message.reply。
启动：QQBOT_APP_ID=xxx QQBOT_APP_SECRET=yyy python qq_bot.py
API v2 可换装 qq-botpy-v2，接口名兼容，本文件无需改动。
"""
from __future__ import annotations

import os
import sys

try:
    import botpy
    from botpy.message import GroupMessage, C2CMessage, Message
except ImportError:
    print("缺少 QQBotSDK：pip install qq-botpy  （API v2 可选 qq-botpy-v2）")
    sys.exit(1)

from moon.corpus import clean_text
from moon.engine import MoonShadowAI

MAX_REPLY = 600  # QQ 群单条消息长度预算
_AI = MoonShadowAI()
_HELP = (
    "MoonShadowAI V3 Tiya · FatFishHarness\n"
    "直接 @ 我提问即可，我会调工具解题并给出处。\n"
    "多步题用「再/然后」连：1GB是多少MB，再除以 4\n"
    "/help 帮助 · /tools 工具 · /stats 指标 · /facts 活事实 · /bench 回归看板 · /trace <问题> 看调用轨迹"
)


def _clip(text: str) -> str:
    return text if len(text) <= MAX_REPLY else text[:MAX_REPLY - 3] + "…"


class TiyaClient(botpy.Client):
    async def on_ready(self):
        print(f"[qq] 机器人 {self.robot.name} 已连接 · {_AI.stats()}")

    async def on_group_at_message_create(self, message: GroupMessage):
        await self._handle(message)

    async def on_c2c_message_create(self, message: C2CMessage):
        await self._handle(message)

    async def on_at_message_create(self, message: Message):  # 频道场景兼容
        await self._handle(message)

    async def _handle(self, message) -> None:
        text = clean_text(getattr(message, "content", "") or "")
        if not text:
            return
        if text.startswith("/"):
            cmd, _, rest = text.partition(" ")
            cmd = cmd.lower()
            if cmd in ("/help", "/帮助"):
                reply = _HELP
            elif cmd == "/tools":
                reply = "已注册工具：\n" + "\n".join(_AI.tools())
            elif cmd == "/stats":
                reply = "运行指标：" + str(_AI.stats())
            elif cmd == "/facts":
                facts = _AI.ctx.live_facts
                st = _AI.stats()
                reply = ("运行时活事实（由索引/工具表派生，不写死）：\n"
                         + "\n".join(f"  {k} = {v}" for k, v in facts.items())
                         + f"\n档位 {st['effective_profile']} · 缓存 {st['index_cache']}")
            elif cmd == "/bench":
                from moon.bench import FatFishBench
                report = FatFishBench(_AI).run()
                failed = [r.case.id for r in report["results"] if not r.passed]
                reply = FatFishBench.summary(report) + f"\n失败: {failed or '无'}"
            elif cmd == "/trace":
                if not rest.strip():
                    reply = "用法：/trace 3公里等于多少米"
                else:
                    out = _AI.ask(rest)
                    reply = out["answer"] + "\n" + _clip(out["trace_text"])
            else:
                reply = _HELP
        else:
            out = _AI.ask(text)
            reply = out["answer"]
        await message.reply(content=_clip(reply))


def main() -> None:
    appid = os.environ.get("QQBOT_APP_ID", "")
    secret = os.environ.get("QQBOT_APP_SECRET") or os.environ.get("QQBOT_TOKEN", "")
    if not appid or not secret:
        print("请设置 QQBOT_APP_ID 与 QQBOT_APP_SECRET（开放平台开发设置页）")
        sys.exit(1)
    intents = botpy.Intents(public_messages=True)  # 群聊/单聊公域消息事件
    client = TiyaClient(intents=intents)
    client.run(appid=appid, secret=secret)


if __name__ == "__main__":
    main()
