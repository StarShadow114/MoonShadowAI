# -*- coding: utf-8 -*-
"""对话层：多轮会话状态、追问继承与指代消解。

设计立场：聊天不靠生成模型，靠"会话状态 + 可溯源应答 + 措辞模板"。
措辞可以自然，但事实必须有出处 —— 这与"不编造"的硬约束不冲突。
对话层与 Harness 是接力关系：resolve 把上一轮的数值结果交给 Harness 的
$prev 起点，于是"聊着聊着算一题、算完接着追问"在同一条链上完成。
"""
from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field

# 追问动作：只说半句也要能接上上一轮结果
_ACTION = re.compile(
    r"(?:加上去|加上|加|减去|减|乘以|乘|除以|平方|乘方|取余|模|转成|换算成|换成|变成)"
    r"\s*(?:\d+(?:\.\d+)?|二进制|八进制|十六进制|十进制|摄氏度|华氏度)")
_REPEAT = re.compile(r"再算一次|再来一遍|重新算|重算|重来|继续算|接着算")
_DEICTIC = re.compile(r"它|这个|那个|刚才|上一步|上面|这题|那个结果|前面那个")
_SOLVE_HINT = re.compile(r"多少|几|等于|算|求|转成|换成|换算|相差|几倍|占比|速度|星期")
_CHAT_PAT = re.compile(
    r"你好|您好|嗨|哈喽|在吗|早上好|晚上好|你是谁|叫什么|介绍一下|你能干什么|"
    r"会什么|有什么能力|会聊天|陪我聊|聊会儿|说说话|闲聊|谢谢|多谢|感谢|辛苦|"
    r"再见|拜拜|回头聊|晚安|好累|心情不好|难过|好烦|压力|不开心|加油|鼓励|"
    r"聊点什么|随便聊|说点什么|讲两句|讲个笑话|说个段子|逗我|会不会瞎编|"
    r"幻觉|靠谱吗|还记得|上一轮|你记得|怎么实现|怎么做到的|原理|架构|离线|隐私|"
    r"断网|手机能跑|档位|学习|训练|做不到|局限|缺点|边界|FatFish|Harness|"
    r"怎么追问|接着算|继续算|再算一次|hi\b|hello|thanks|bye", re.I)
# 去掉口头前缀，不动"再/然后"（留给 Harness 拆步）
_FILLER = re.compile(r"^(?:那|那么|嗯|呃|额|对了|话说|对了哈|咳|好吧|就直接|帮我|请)+")
_TAIL = re.compile(r"(?:呢|吧|呀|嘛|啊|哦|哈)$")


@dataclass
class Session:
    id: str
    history: deque = field(default_factory=lambda: deque(maxlen=20))
    turn: int = 0
    last_query: str = ""
    last_answer: str = ""
    last_value: float | None = None
    last_tools: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)

    def record(self, query: str, answer: str, value: float | None,
               tools: list[str]) -> None:
        self.history.append(("user", query))
        self.history.append(("tiya", answer.splitlines()[0][:120]))
        self.turn += 1
        self.last_query, self.last_answer = query, answer
        self.last_value = value
        self.last_tools = list(tools)

    def brief(self) -> str:
        return "\n".join(f"{'你' if r == 'user' else 'Tiya'}: {t}" for r, t in self.history)


@dataclass
class Resolved:
    """resolve 的产物：改写后的 query 与交给 Harness 的起始 $prev。"""
    query: str
    initial_prev: float | None = None
    mode: str = "solve"            # solve / chat / followup
    hints: list[str] = field(default_factory=list)


class DialogManager:
    """按会话 id 管状态。手机端上限有限，超量时淘汰最旧会话。"""

    def __init__(self, max_sessions: int = 256):
        self.max_sessions = max_sessions
        self.sessions: dict[str, Session] = {}

    def get(self, sid: str) -> Session:
        if sid not in self.sessions:
            if len(self.sessions) >= self.max_sessions:
                oldest = min(self.sessions.values(), key=lambda s: s.created)
                del self.sessions[oldest.id]
            self.sessions[sid] = Session(sid)
        return self.sessions[sid]

    def reset(self, sid: str) -> None:
        self.sessions.pop(sid, None)

    def resolve(self, sid: str, raw: str) -> Resolved:
        s = self.get(sid)
        q = raw.strip()
        hints: list[str] = []

        # 1) 口头语清理
        q = _FILLER.sub("", q).strip()
        q = _TAIL.sub("", q).strip() or raw.strip()

        # 2) 重复上一条问题的请求（不带新动作）
        if _REPEAT.search(q) and not _ACTION.search(q):
            if s.last_query:
                hints.append(f"重算上轮问题: {s.last_query}")
                return Resolved(s.last_query, None, "followup", hints)

        # 3) 指代消解：把"它/刚才那个"还原成上一轮的数值或问题
        if _DEICTIC.search(q):
            if _ACTION.search(q) and s.last_value is not None:
                hints.append(f"指代还原为上轮结果 {s.last_value}")
            elif _SOLVE_HINT.search(q) and s.last_query:
                hints.append(f"指代还原为上轮问题: {s.last_query}")
                return Resolved(s.last_query, None, "followup", hints)

        # 4) 追问继承：半句动作 + 上轮数值 → 作为 Harness 的起始 $prev
        initial_prev = None
        if s.last_value is not None and (_ACTION.search(q) or
                                         (_DEICTIC.search(q) and _SOLVE_HINT.search(q))):
            initial_prev = s.last_value
            hints.append(f"跨轮 $prev <- 上轮结果 {s.last_value}")
            q = re.sub(r"^(?:这|那|它|刚才|上面|上一步|这个结果|那个结果|前面那个)+", "", q).strip() or q

        if _CHAT_PAT.search(q) and initial_prev is None:
            mode = "chat"
        elif initial_prev is not None:
            mode = "followup"
        else:
            mode = "solve"
        return Resolved(q, initial_prev, mode, hints)
