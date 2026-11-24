"""原生代理会话的追加日志：顺序、调用关联和写入前脱敏。"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path


def redact(value, secret: str):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, dict):
        return {k: "[REDACTED]" if str(k).lower() in {"api_key", "authorization", "password"}
                else redact(v, secret) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v, secret) for v in value]
    return value


class NativeSessionLog:
    def __init__(self, path: Path, session_id: str, secret: str):
        if path.exists() or not session_id:
            raise ValueError("session_log_exists_or_identity_missing")
        self.path, self.session_id, self.secret, self.sequence = path, session_id, secret, 0

    def append(self, kind: str, data) -> None:
        item = {"schema_version": "2.0", "session_id": self.session_id,
                "seq": self.sequence, "event_id": "{}-E{:06d}".format(self.session_id, self.sequence),
                "at": datetime.now(timezone.utc).isoformat(), "kind": kind, "data": data}
        line = json.dumps(redact(item, self.secret), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.sequence += 1

    def events(self) -> list[dict]:
        """读回已落盘事件；用于会话结束时的采集层产物。"""
        if not self.path.is_file():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events
