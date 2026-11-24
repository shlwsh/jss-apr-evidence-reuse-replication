"""可执行证据存储（EES）——类型化证据元组的存取与有效性判定。

本模块实现 ``SKILL.md`` §4 的证据准入条件与 ``contracts/workflow.yaml``
的强制守卫 I2 / I3 / I6。所有记录严格符合
``experiments/schemas/evidence_record.schema.json``。

三条不可让渡的规则
------------------
1. **I2（补丁维度）**：``h_patch != current_patch_hash`` 的证据不得支持新候选。
2. **I3（环境维度）**：``h_env != current_env_hash`` 的证据不得支持新候选。
3. **I6（复用维度）**：复用证据必须同 ``command_sha256``、同 ``h_patch``、
   同 ``h_env`` 三者相等，缺一不可。

为什么把这三条集中在存储层
--------------------------
若散落在各调用点，极易出现「某处只比了 h_patch 就放行」这类漏检。
集中在 :meth:`EvidenceStore.is_reusable` 与 :func:`evaluate_predicate`，
并让 ``rule_engine`` 的 R03 / R07 调用同一套判定，就不会出现两套口径。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

#: 证据状态取值域。与 evidence_record.schema.json 的 status 同枚举。
PASS = "PASS"
ASSERT_FAIL = "ASSERT_FAIL"
COLLECT_FAIL = "COLLECT_FAIL"
ENV_ERROR = "ENV_ERROR"
TIMEOUT = "TIMEOUT"
CRASH = "CRASH"

STATUSES = (PASS, ASSERT_FAIL, COLLECT_FAIL, ENV_ERROR, TIMEOUT, CRASH)

#: 证据来源种类。``model_narration`` 刻意不在此列：
#: 证据必须来自执行器，模型自述不算证据（schema 层同样以 enum 拒绝）。
SOURCE_KINDS = ("executor_log", "structured_stdout", "container_exit")

EVIDENCE_ID_RE = re.compile(r"^EV-\d{8}T\d{6}Z-\d{5}$")


def utc_now() -> str:
    """UTC ISO 8601（秒精度，Z 结尾）。与 schema 的 pattern 一致。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_command(command: Iterable[str]) -> list[str]:
    """规范化 argv。

    schema 明确要求「shell 字符串一律拒绝」：命令必须是参数数组。
    这里额外做两件事：去空白、统一成 str，避免 ``["python", 3]`` 这类
    混装在后续哈希时产生不稳定结果。
    """
    return [str(part).strip() for part in command if str(part).strip()]


def command_sha256(command: Iterable[str]) -> str:
    """命令哈希。

    对规范化后的 argv 用 ``\\x00`` 分隔再取 SHA-256。用 NUL 而非空格，
    是因为空格在参数值内部合法（``"a b"``），用空格分隔会让
    ``["a b"]`` 与 ``["a", "b"]`` 撞成同一个哈希。
    """
    parts = normalize_command(command)
    if not parts:
        raise ValueError("command 不能为空")
    payload = "\x00".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def scope_of(path: str) -> str:
    """由文件路径推导 scope。

    scope 决定证据的失效半径（schema：``^(module|file|test|package):.+``）。
    规则 R08 据此判断「本次改动是否命中该证据覆盖的范围」。
    """
    if not path:
        raise ValueError("scope 目标不能为空")
    if path.startswith("test") or "/test" in path or "tests/" in path:
        return "file:{}".format(path)
    if path.endswith(".py"):
        module = path[:-3].replace("/", ".")
        return "module:{}".format(module.rstrip("."))
    return "file:{}".format(path)


@dataclass(frozen=True)
class EvidenceStore:
    """证据存储。不可变记录 + 内存索引。

    存储本身是 append-only 的：证据一旦写入就不修改，只在新一轮验证时
    追加新记录。旧记录失效靠 ``h_patch`` / ``h_env`` 不匹配来表达，
    不靠删除 —— 删除会毁掉「曾经验证过什么」的审计链。
    """

    records: tuple[dict[str, Any], ...] = ()

    # -- 写入 ---------------------------------------------------------------

    def add(self, record: dict[str, Any]) -> "EvidenceStore":
        """追加一条证据，返回**新的**存储。

        刻意不做原地修改：本类是 frozen dataclass，``add`` 返回新实例
        才能让「写入即产生新状态」这件事在类型层面成立。若沿用
        ``add`` 后原地改 ``records`` 的写法，调用方极易写出
        ``store.add(ev)`` 却把返回值丢掉、以为已经写进去了 —— 这类
        「看起来写了其实没写」的缺陷不会抛异常，只会让证据凭空消失。

        重复的 ``evidence_id`` 直接拒绝：append-only 存储里同一个 ID
        出现两次，意味着有人想改写历史证据。
        """
        self._validate(record)
        if self.by_id(str(record["evidence_id"])) is not None:
            raise ValueError(
                "evidence_id 重复：{}（append-only 存储禁止改写既有证据）".format(
                    record["evidence_id"]
                )
            )
        return EvidenceStore(records=self.records + (record,))

    def extend(self, records: Iterable[dict[str, Any]]) -> "EvidenceStore":
        """批量追加，逐条走 :meth:`add` 的校验。"""
        out = self
        for rec in records:
            out = out.add(rec)
        return out

    # -- 查询 ---------------------------------------------------------------

    def by_id(self, evidence_id: str) -> dict[str, Any] | None:
        for rec in self.records:
            if rec.get("evidence_id") == evidence_id:
                return rec
        return None

    def for_scope(self, scope: str) -> list[dict[str, Any]]:
        return [r for r in self.records if r.get("scope") == scope]

    def latest(self, scope: str | None = None) -> dict[str, Any] | None:
        """取最近一条证据（按 executed_at 排序后取末条）。

        「最近」按 ``executed_at`` 字符串比较即可：格式是固定宽度的
        UTC ISO 8601，字典序即时间序。
        """
        pool = self.records if scope is None else self.for_scope(scope)
        if not pool:
            return None
        return max(pool, key=lambda r: str(r.get("executed_at") or ""))

    # -- 有效性判定 ---------------------------------------------------------

    def is_reusable(
        self,
        command: Iterable[str],
        current_patch_hash: str,
        current_env_hash: str,
        *,
        current_base_commit: str | None = None,
        scope: str | None = None,
        verification_plan_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        """R07：查找可复用的有效证据。

        复用必须同时满足（同 command、同 h_patch、同 h_env），
        缺一不可 —— 只有 command 相同不足以复用：同一命令在不同的
        代码状态下结论可能完全不同。
        """
        want = command_sha256(command)
        # Backward-compatible local callers retain the original R07 triple
        # identity. New B5 callers provide base_commit and scope and therefore
        # use the stricter six-field identity below.
        if (current_base_commit is None and scope is None
                and verification_plan_sha256 is None):
            return next((rec for rec in self.records
                         if rec.get("command_sha256") == want
                         and rec.get("status") == PASS
                         and rec.get("h_patch") == current_patch_hash
                         and rec.get("h_env") == current_env_hash
                         and (rec.get("valid_until") or {}).get("h_patch") == current_patch_hash
                         and (rec.get("valid_until") or {}).get("h_env") == current_env_hash), None)
        identity = {
            "command_sha256": want,
            "h_patch": current_patch_hash,
            "h_env": current_env_hash,
        }
        if current_base_commit is not None:
            identity["base_commit"] = current_base_commit
        if scope is not None:
            identity["scope"] = scope
        if verification_plan_sha256 is not None:
            identity["verification_plan_sha256"] = verification_plan_sha256
        return next((rec for rec in self.valid_records_for(identity)
                     if rec.get("status") == PASS), None)

    def valid_records_for(self, identity: dict[str, Any]) -> list[dict[str, Any]]:
        """返回与完整调用身份匹配且未失效的 PASS/ASSERT_FAIL 记录。"""
        required = ("base_commit", "h_patch", "h_env", "command_sha256", "scope")
        if any(not identity.get(key) for key in required):
            return []
        if "verification_plan_sha256" in identity and not identity.get(
                "verification_plan_sha256"):
            return []
        valid = []
        for record in self.records:
            if record.get("status") not in (PASS, ASSERT_FAIL):
                continue
            if any(record.get(key) != identity.get(key) for key in required):
                continue
            if ("verification_plan_sha256" in identity
                    and record.get("verification_plan_sha256")
                    != identity["verification_plan_sha256"]):
                continue
            until = record.get("valid_until") or {}
            if until.get("h_patch") != identity["h_patch"] or until.get(
                    "h_env") != identity["h_env"]:
                continue
            valid.append(record)
        return valid

    def conflicts_for(self, identity: dict[str, Any]) -> list[dict[str, Any]]:
        """同一完整身份同时存在 PASS 与 ASSERT_FAIL 时返回冲突证据。"""
        records = self.valid_records_for(identity)
        statuses = {record.get("status") for record in records}
        return records if {PASS, ASSERT_FAIL}.issubset(statuses) else []

    def stale_evidence(
        self, current_patch_hash: str, current_env_hash: str
    ) -> list[dict[str, Any]]:
        """R03：找出因补丁/环境指纹变化而失效的证据。"""
        stale = []
        for rec in self.records:
            if rec.get("h_patch") != current_patch_hash or rec.get(
                "h_env"
            ) != current_env_hash:
                stale.append(rec)
        return stale

    def has_conflict(
        self, scope: str | None = None, identity: dict[str, Any] | None = None
    ) -> bool:
        """检查当前证据身份冲突；无身份时按完整历史身份分组。"""
        if identity is not None:
            if scope is not None and identity.get("scope") != scope:
                return False
            return bool(self.conflicts_for(identity))
        pool = self.records if scope is None else self.for_scope(scope)
        by_identity: dict[tuple[Any, ...], set[str]] = {}
        for rec in pool:
            status = str(rec.get("status") or "")
            if status in (PASS, ASSERT_FAIL):
                until = rec.get("valid_until") or {}
                key = tuple(rec.get(field) for field in (
                    "base_commit", "h_patch", "h_env", "command_sha256",
                    "scope", "verification_plan_sha256")) + (
                    until.get("h_patch"), until.get("h_env"))
                by_identity.setdefault(key, set()).add(status)
        return any({PASS, ASSERT_FAIL}.issubset(v) for v in by_identity.values())

    # -- 序列化 -------------------------------------------------------------

    def to_jsonl(self) -> str:
        """导出为 JSONL 文本（每行一条）。"""
        return "".join(
            json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
            for rec in self.records
        )

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_jsonl(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "EvidenceStore":
        records = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        return cls(records=tuple(records))

    # -- 内部校验 -----------------------------------------------------------

    @staticmethod
    def _validate(record: dict[str, Any]) -> None:
        """写入前的结构自检（schema 之外的快速反馈）。

        完整校验由 ``datactl schema validate`` 负责；这里只拦明显会在
        运行时炸掉的问题，并给出可读的错误信息。
        """
        required = (
            "evidence_id", "task_id", "base_commit", "h_patch", "h_env",
            "command", "command_sha256", "scope", "exit_code", "status",
            "executed_at", "source", "valid_until",
        )
        missing = [k for k in required if k not in record]
        if missing:
            raise ValueError("证据缺字段：{}".format(", ".join(missing)))

        if not EVIDENCE_ID_RE.match(str(record["evidence_id"])):
            raise ValueError(
                "非法 evidence_id：{!r}（应形如 EV-20260728T101530Z-00071）".format(
                    record["evidence_id"]
                )
            )
        status = record["status"]
        if status not in STATUSES:
            raise ValueError("非法 status：{!r}".format(status))
        source_kind = (record.get("source") or {}).get("kind")
        if source_kind not in SOURCE_KINDS:
            raise ValueError(
                "非法 source.kind：{!r}（证据必须来自执行器，不接受模型自述）".format(
                    source_kind
                )
            )
        if not re.match(r"^(module|file|test|package):.+", str(record["scope"])):
            raise ValueError("非法 scope：{!r}".format(record["scope"]))


def build_evidence(
    *,
    evidence_id: str,
    task_id: str,
    base_commit: str,
    h_patch: str,
    h_env: str,
    command: Iterable[str],
    scope: str,
    exit_code: int,
    status: str,
    executed_at: str,
    source: dict[str, Any],
    valid_until: dict[str, str],
    tests_collected: int | None = None,
    tests_passed: int | None = None,
    tests_failed: int | None = None,
    tests_skipped: int | None = None,
    tests_expected: int | None = None,
    tests_observed: int | None = None,
    failure_domain: str | None = None,
    duration_seconds: float | None = None,
    assertion_extracted: str | None = None,
    reused_from: str | None = None,
    arm: str | None = None,
    run_id: str | None = None,
    evidence_kind: str = "test_result",
    fact_key: str | None = None,
    expected_parser: str | None = None,
    verification_plan_sha256: str | None = None,
    scope_preflight_sha256: str | None = None,
) -> dict[str, Any]:
    """构造一条证据记录（字段顺序与 schema 对齐）。

    三条业务规则在此落地，避免散落：

    * 退出码非 0 不得记 PASS（schema allOf 已强制，此处提前拦）；
    * 退出码 0 但零收集不得记 PASS（R05）—— 改记 COLLECT_FAIL；
    * PASS 必须给出 collected / passed 计数（schema allOf 要求）。
    """
    if status not in STATUSES:
        raise ValueError("非法 status：{!r}".format(status))
    if exit_code != 0 and status == PASS:
        raise ValueError("退出码非 0 不得记为 PASS（exit_code={}）".format(exit_code))
    if (
        status == PASS
        and exit_code == 0
        and tests_collected == 0
    ):
        status = COLLECT_FAIL

    record: dict[str, Any] = {
        "schema_version": "2.0",
        "evidence_kind": evidence_kind,
        "evidence_id": evidence_id,
        "task_id": task_id,
        "base_commit": base_commit,
        "h_patch": h_patch,
        "h_env": h_env,
        "command": normalize_command(command),
        "command_sha256": command_sha256(command),
        "scope": scope,
        "exit_code": int(exit_code),
        "status": status,
        "executed_at": executed_at,
        "source": source,
        "valid_until": valid_until,
    }
    if tests_collected is not None:
        record["tests_collected"] = tests_collected
    if tests_passed is not None:
        record["tests_passed"] = tests_passed
    if tests_failed is not None:
        record["tests_failed"] = tests_failed
    if tests_skipped is not None:
        record["tests_skipped"] = tests_skipped
    if tests_expected is not None:
        record["tests_expected"] = tests_expected
    if tests_observed is not None:
        record["tests_observed"] = tests_observed
    if failure_domain is not None:
        record["failure_domain"] = failure_domain
    if duration_seconds is not None:
        record["duration_seconds"] = duration_seconds
    if assertion_extracted is not None:
        record["assertion_extracted"] = assertion_extracted
    if reused_from is not None:
        record["reused_from"] = reused_from
    if arm is not None:
        record["arm"] = arm
    if run_id is not None:
        record["run_id"] = run_id
    if fact_key is not None:
        record["fact_key"] = fact_key
    if expected_parser is not None:
        record["expected_parser"] = expected_parser
    if verification_plan_sha256 is not None:
        record["verification_plan_sha256"] = verification_plan_sha256
    if scope_preflight_sha256 is not None:
        record["scope_preflight_sha256"] = scope_preflight_sha256
    return record


def next_evidence_id(existing: Iterable[str], now: datetime | None = None) -> str:
    """生成下一个 evidence_id（同秒内自增）。

    序号部分用 5 位十进制，与 schema 的 ``\\d{5}`` 一致。
    """
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    prefix = "EV-{}-".format(stamp)
    seq = 0
    for eid in existing:
        if eid.startswith(prefix):
            try:
                seq = max(seq, int(eid.rsplit("-", 1)[1]) + 1)
            except (IndexError, ValueError):
                continue
    return "{}{:05d}".format(prefix, seq)
