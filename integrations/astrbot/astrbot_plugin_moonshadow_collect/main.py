"""AstrBot plugin: forward explicitly opted-in QQ group text to MoonShadow.

This plugin is disabled by default. It only sends group messages from an explicit
allowlist, requires consent_confirmed, and stores no raw QQ identifiers on the
MoonShadow side (the ingest server hashes them and strips private patterns).
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request

from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star


def _parse_allowlist(value) -> set:
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip() for item in value if str(item).strip()}
    return {part.strip() for part in str(value or "").split(",") if part.strip()}


class MoonShadowCollect(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context)
        self.config = config or {}

    def _setting(self, key, default=None):
        try:
            return self.config.get(key, default)
        except AttributeError:
            return default

    def _post(self, endpoint: str, token: str, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "AstrBot/MoonShadowCollect"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                response.read(256)
        except Exception:
            # Never log message contents or tokens here.
            pass

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def collect_group_message(self, event: AstrMessageEvent):
        if not bool(self._setting("enabled", False)):
            return
        if not bool(self._setting("consent_confirmed", False)):
            return

        group_id = str(event.get_group_id() or "").strip()
        if not group_id:
            return  # no private chats
        allowlist = _parse_allowlist(self._setting("group_allowlist", ""))
        if not allowlist or group_id not in allowlist:
            return

        sender_id = str(event.get_sender_id() or "")
        self_id = str(getattr(event.message_obj, "self_id", "") or "")
        if sender_id and sender_id == self_id:
            return

        text = (event.message_str or "").strip()
        try:
            min_chars = max(1, int(self._setting("min_chars", 8)))
            max_chars = max(min_chars, int(self._setting("max_chars", 500)))
        except (TypeError, ValueError):
            min_chars, max_chars = 8, 500
        if not text or len(text) < min_chars or len(text) > max_chars:
            return
        if text.startswith("/"):
            return

        endpoint = str(self._setting("endpoint", "http://127.0.0.1:8765/v1/ingest")).strip()
        token = str(self._setting("token", "") or "")
        if not endpoint:
            return
        payload = {
            "text": text,
            "source": "astrbot-qq",
            "group_id": group_id,
            "sender_id": sender_id,
            "consent": True,
        }
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._post, endpoint, token, payload)
