"""``datactl preflight --contract ... --gates G0,G1,...``。

分级门禁（G0–G5），每条对应 ``tier_policy.yaml`` 的 ``gates`` 段：

=== ========================================================== ================
G0   git commit 匹配 / 干净工作区 / 授权 / tier 策略存在           blocking
G1   compose / workload / derivation SHA + 镜像 digest 齐备      blocking
G2   host profile 已声明且允许本 tier                            blocking
G3   镜像按 digest 就绪（不联网，只查本地 daemon 状态）             blocking
G4   模型版本冻结 / 温度 / 预算 / 轮数上限已声明                    blocking
G5   划分与实例清单自洽（instances ⊆ 冻结清单，split 匹配）          blocking
=== ========================================================== ================

三条贯穿全部分级的原则：

1. **不联网。** G3 只查本地 ``docker images --digests`` 的输出，
   镜像缺失一律阻塞并提示 ``fetch_images.sh --explicit``，
   绝不自动 ``docker pull``（D-05）。
2. **tier 感知。** 本项目三个 tier 的 ``dirty_tree.action`` 均为 BLOCK，
   但 ``exploratory`` 的 ``git_commit_match`` 为 RANGE，允许在授权范围内推进。
3. **不代签。** 授权文件缺失时报告阻塞并说明由谁签，
   绝不代为生成 ``_session_authorization.json``。
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .config import Config, load, resolve_under, sha256_file
from .exitcodes import UsageError
from .report import Report

ALL_GATES = ("G0", "G1", "G2", "G3", "G4", "G5")

GATE_TITLES = {
    "G0": "源码基线与授权",
    "G1": "配置哈希与镜像 digest",
    "G2": "主机剖面",
    "G3": "镜像就绪（离线）",
    "G4": "工作负载参数",
    "G5": "数据集划分自洽",
}

def _scope_mismatches(
    grant: dict[str, Any], contract: dict[str, Any], contract_sha256: str,
    tier: str,
) -> list[str]:
    """Compare an authorization grant with the exact contract execution scope."""
    scope = grant.get("scope")
    if not isinstance(scope, dict):
        return ["授权未提供结构化 scope"]
    expected = {
        "experiment_id": contract.get("experiment_id"),
        "phase": contract.get("phase"),
        "source_git_commit": (contract.get("source") or {}).get("git_commit"),
        "contract_sha256": contract_sha256,
        "tier": tier,
    }
    workload = contract.get("workload") or {}
    arm = contract.get("arm") or workload.get("arm")
    if arm is not None or str(contract.get("phase", "")).upper() == "P1":
        expected["arm"] = arm
    return [
        f"scope.{key} 不匹配或缺失"
        for key, value in expected.items()
        if value is None or scope.get(key) != value
    ]


def _authorization_expired(grant: dict[str, Any], auth: dict[str, Any]) -> bool:
    expires_at = grant.get("expires_at", auth.get("expires_at"))
    if expires_at is None:
        return False
    if not isinstance(expires_at, str):
        return True
    try:
        expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except ValueError:
        return True
    if expiry.tzinfo is None:
        return True
    return expiry.astimezone(timezone.utc) <= datetime.now(timezone.utc)


def _authorization_approval_error(auth: dict[str, Any]) -> str | None:
    if not isinstance(auth.get("approved_by"), str) or not auth["approved_by"].strip():
        return "缺少 approved_by 人工授权主体"
    approved_at = auth.get("approved_at")
    if not isinstance(approved_at, str):
        return "缺少 approved_at 人工授权时间"
    try:
        approved = datetime.fromisoformat(approved_at.replace("Z", "+00:00"))
    except ValueError:
        return "approved_at 时间格式无效"
    if approved.tzinfo is None:
        return "approved_at 必须包含时区"
    if approved.astimezone(timezone.utc) > datetime.now(timezone.utc):
        return "approved_at 位于未来"
    return None


def _git(args: list[str], cwd: Path) -> tuple[int, str]:
    if shutil.which("git") is None:
        return 127, ""
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, (proc.stdout or "").strip()


def load_contract(cfg: Config, rel_or_path: str) -> tuple[Path, dict[str, Any]]:
    path = resolve_under(cfg, Path(rel_or_path))
    if not path.is_file():
        raise UsageError(f"合同不存在：{rel_or_path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# G0
# ---------------------------------------------------------------------------
def gate_g0(
    report: Report, cfg: Config, path: Path, c: dict[str, Any], *, execution: bool = True,
) -> None:
    before = len(report.findings)
    tier = c.get("purpose", "")
    src = c.get("source", {})
    declared_commit = src.get("git_commit", "")
    require_clean = bool(src.get("require_clean_tree"))

    lifecycle = c.get("lifecycle")
    if lifecycle not in ("draft", "frozen", "superseded"):
        report.block(
            "REPRO-G0-005",
            f"合同 lifecycle 缺失或未知：{lifecycle!r}",
            cfg.rel(path),
            "仅允许 draft / frozen / superseded 生命周期值",
        )
    elif lifecycle == "draft":
        if execution:
            report.block(
                "REPRO-G0-005",
                "draft 合同不得进入执行预检",
                cfg.rel(path),
                "先冻结合同并重新校验全部字段",
            )
        else:
            report.advise(
                "REPRO-G0-005",
                "draft 合同仅用于离线准备诊断",
                "不能启动 RUN",
            )
    elif lifecycle == "superseded":
        report.block(
            "REPRO-G0-005",
            "superseded 合同不得启动新 RUN",
            cfg.rel(path),
        )

    rc, head = _git(["rev-parse", "HEAD"], cfg.workspace_root)
    if rc != 0:
        report.block(
            "REPRO-G0-001",
            "无法读取 git HEAD（可能不在 git 仓库内）",
            cfg.rel(cfg.workspace_root),
            "正式 RUN 必须在 git 仓库内执行",
        )
    elif declared_commit and head and declared_commit != head:
        report.block(
            "REPRO-G0-001",
            f"合同声明的 git_commit 与 HEAD 不一致"
            f"（声明 {declared_commit[:12]}… / HEAD {head[:12]}…）",
            cfg.rel(path),
            "代码变更后须新建合同；禁止就地改 git_commit 让门禁「对上」",
        )
    else:
        report.note(f"G0 git_commit 匹配 {head[:12]}…")

    rc, status = _git(["status", "--porcelain"], cfg.workspace_root)
    dirty = [ln for ln in status.splitlines() if ln.strip()] if rc == 0 else []
    try:
        policy = yaml.safe_load(cfg.tier_policy.read_text(encoding="utf-8")) or {}
        tier_rule = (policy.get("tiers") or {}).get(tier) or {}
        dirty_action = ((tier_rule.get("dirty_tree") or {}).get("action") or "BLOCK").upper()
    except (OSError, yaml.YAMLError):
        policy = {}
        dirty_action = "BLOCK"
        tier_rule = {}
    if not tier_rule:
        report.block(
            "REPRO-G0-006",
            f"tier_policy 未定义 tier={tier!r}",
            cfg.rel(cfg.tier_policy),
        )
    if dirty and (dirty_action == "BLOCK" or require_clean):
        report.block(
            "REPRO-G0-002",
            f"工作区不干净（{len(dirty)} 处变更），tier={tier}",
            cfg.rel(cfg.workspace_root),
            "本项目三个 tier 均禁用 AUTO_COMMIT；请人工提交后重跑",
        )
    elif dirty:
        report.block(
            "REPRO-G0-002",
            f"tier_policy 未明确允许 dirty tree（{len(dirty)} 处变更），tier={tier}",
            cfg.rel(cfg.tier_policy),
            "未知 tier 策略按 BLOCK 处理",
        )

    auth_ref = c.get("authorization_ref")
    auth_path = cfg.session_authorization
    if not auth_path.is_file():
        report.block(
            "REPRO-G0-003",
            f"缺授权文件 {cfg.rel(auth_path)}",
            cfg.rel(path),
            "由 project_owner 签署；Agent 禁止创建",
        )
    else:
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        grants = auth.get("tier_grants") or {}
        grant = grants.get(tier) or {}
        expected_ref = auth_path.resolve().relative_to(cfg.project_root.resolve()).as_posix()
        if not isinstance(auth_ref, str) or Path(auth_ref).as_posix() != expected_ref:
            report.block(
                "REPRO-G0-003",
                f"合同 authorization_ref 未精确指向 {expected_ref}",
                cfg.rel(path),
            )
        elif grant.get("granted") is not True:
            report.block(
                "REPRO-G0-003",
                f"tier={tier} 未获明确授权",
                cfg.rel(auth_path),
                "须由 owner 在 tier_grants 中显式授权",
            )
        else:
            approval_error = _authorization_approval_error(auth)
            if approval_error:
                report.block(
                    "REPRO-G0-003",
                    f"授权记录无效：{approval_error}",
                    cfg.rel(auth_path),
                )
            contract_arm = c.get("arm") or (c.get("workload") or {}).get("arm")
            arm_policy = policy.get("arms_to_tier") or {}
            if contract_arm and arm_policy.get(contract_arm) != tier:
                report.block(
                    "REPRO-G0-007",
                    f"实验臂 {contract_arm} 与合同 tier={tier} 不符合 tier_policy",
                    cfg.rel(cfg.tier_policy),
                )
            if str(c.get("phase", "")).upper() == "P1" and not contract_arm:
                report.block(
                    "REPRO-G0-007",
                    "P1 合同必须声明唯一实验臂，禁止用单一 exploratory 合同跨臂执行",
                    cfg.rel(path),
                )
            mismatches = _scope_mismatches(grant, c, sha256_file(path), tier)
            if mismatches:
                report.block(
                    "REPRO-G0-003",
                    "授权 scope 与合同不一致：" + "；".join(mismatches),
                    cfg.rel(auth_path),
                    "owner 必须为冻结合同、源码提交、阶段和实验范围签发精确授权",
                )
            elif _authorization_expired(grant, auth):
                report.block(
                    "REPRO-G0-003",
                    "实验授权已过期或 expires_at 格式无效",
                    cfg.rel(auth_path),
                )
            else:
                report.note(f"G0 精确授权通过：{cfg.rel(auth_path)} (tier={tier})")

    if not cfg.tier_policy.is_file():
        report.block("REPRO-G0-004", f"tier_policy 缺失：{cfg.rel(cfg.tier_policy)}")

    if len(report.findings) == before:
        report.note(f"G0 通过（tier={tier}，git_commit={head[:12] or 'n/a'}…）")


# ---------------------------------------------------------------------------
# G1
# ---------------------------------------------------------------------------
def gate_g1(report: Report, cfg: Config, path: Path, c: dict[str, Any]) -> None:
    before = len(report.findings)
    rt = c.get("runtime", {})
    compose_path = rt.get("compose_path")
    if not rt.get("compose_sha256"):
        report.block(
            "REPRO-G1-001",
            "runtime.compose_sha256 缺失",
            cfg.rel(path),
            "compose 文件须纳入版本控制并按内容哈希引用",
        )
    elif set(rt["compose_sha256"]) == {"0"}:
        report.block(
            "REPRO-G1-001",
            "runtime.compose_sha256 是占位全零，不是真实哈希",
            cfg.rel(path),
            "P0 尚无 compose 文件时不得占位；创建 compose 后按内容计算 SHA-256",
        )
    elif not compose_path:
        report.advise(
            "REPRO-G1-001",
            "runtime.compose_path 未声明，无法核对 compose_sha256",
            "声明后本门禁会实际重算并比对 compose 内容哈希",
        )
    else:
        compose_file = resolve_under(cfg, Path(compose_path))
        if not compose_file.is_file():
            report.block(
                "REPRO-G1-001",
                f"runtime.compose_path 指向的文件不存在：{compose_path}",
                cfg.rel(path),
            )
        else:
            actual_compose = sha256_file(compose_file)
            if actual_compose != rt["compose_sha256"]:
                report.block(
                    "REPRO-G1-001",
                    f"compose_sha256 与文件内容不符"
                    f"（合同 {rt['compose_sha256'][:12]}… / 实际 {actual_compose[:12]}…）",
                    cfg.rel(path),
                    "compose 变更后须新建合同；禁止就地改哈希让门禁「对上」",
                )
            else:
                report.note(f"G1 compose_sha256 与文件一致（{actual_compose[:12]}…）")

    # workload / derivation 的 SHA 必须与实际文件一致，否则门禁形同虚设：
    # 「字段存在」不等于「内容没变」。这里做真实核对。
    for section, field in (("workload", "sha256"), ("derivation", "sha256")):
        body = c.get(section) or {}
        declared = body.get(field)
        target = body.get("path")
        if not declared:
            report.block("REPRO-G1-002", f"{section}.sha256 缺失", cfg.rel(path))
            continue
        if not target:
            report.advise(
                "REPRO-G1-002",
                f"{section} 未声明 path，无法核对 {section}.sha256",
                "声明 path 后本门禁会实际重算并比对内容哈希",
            )
            continue
        resolved = resolve_under(cfg, Path(target))
        if not resolved.is_file():
            report.block(
                "REPRO-G1-002",
                f"{section}.path 指向的文件不存在：{target}",
                cfg.rel(path),
            )
            continue
        actual = sha256_file(resolved)
        if actual != declared:
            report.block(
                "REPRO-G1-002",
                f"{section}.sha256 与文件内容不符"
                f"（合同 {declared[:12]}… / 实际 {actual[:12]}…）",
                cfg.rel(path),
                "内容变更后须新建合同；禁止就地改 sha256 让门禁「对上」",
            )
        else:
            report.note(f"G1 {section}.sha256 与文件一致（{actual[:12]}…）")

    # baseline 的 SHA 必须与实际文件一致，否则「基线」只是声明而不是证据：
    # 基线一旦被换掉，infra_valid 的判定基准就跟着变，而门禁看不出来。
    baseline = c.get("baseline") or {}
    if baseline:
        declared_bl = baseline.get("sha256")
        target_bl = baseline.get("path")
        if not declared_bl or not target_bl:
            report.block(
                "REPRO-G1-003",
                "baseline 段缺少 sha256 或 path",
                cfg.rel(path),
                "基线须按内容哈希引用，并声明其在 code_root 内的路径",
            )
        else:
            resolved_bl = resolve_under(cfg, Path(target_bl))
            if not resolved_bl.is_file():
                report.block(
                    "REPRO-G1-003",
                    f"baseline.path 指向的文件不存在：{target_bl}",
                    cfg.rel(path),
                )
            else:
                actual_bl = sha256_file(resolved_bl)
                if actual_bl != declared_bl:
                    report.block(
                        "REPRO-G1-003",
                        f"baseline.sha256 与文件内容不符"
                        f"（合同 {declared_bl[:12]}… / 实际 {actual_bl[:12]}…）",
                        cfg.rel(path),
                        "基线变更须新建合同；禁止就地改哈希",
                    )
                else:
                    report.note(f"G1 baseline.sha256 与文件一致（{actual_bl[:12]}…）")

    declared_catalog = c.get("rule_catalog_sha256")
    actual_catalog = cfg.rule_catalog_sha256()
    if declared_catalog and declared_catalog != actual_catalog:
        report.block(
            "DQ-GATE-RULECAT-001",
            f"rule_catalog_sha256 与 rules/*.yaml 实际合并哈希不符"
            f"（合同 {declared_catalog[:12]}… / 实际 {actual_catalog[:12]}…）",
            cfg.rel(path),
            "规则变更须新建合同；禁止就地改哈希",
        )

    images = c.get("images") or {}
    if not images:
        report.block(
            "REPRO-G1-004",
            "images 为空",
            cfg.rel(path),
            "按 digest 引用镜像；digest 由 scripts/build_p0_contract_images.py "
            "从本地缓存解析，不手写",
        )
    workload_instances = {
        str(instance)
        for instance in ((c.get("workload") or {}).get("instances") or [])
    }
    image_instances = {str(instance) for instance in images}
    missing_images = sorted(workload_instances - image_instances)
    extra_images = sorted(image_instances - workload_instances)
    if missing_images:
        report.block(
            "REPRO-G1-004",
            "workload.instances 中有 {} 个实例没有对应的镜像 digest（示例 {}）".format(
                len(missing_images), missing_images[:5]
            ),
            cfg.rel(path),
            "每个执行实例必须恰好绑定一个按 digest 锁定的镜像",
        )
    if extra_images:
        report.block(
            "REPRO-G1-004",
            "images 中有 {} 个实例不属于 workload.instances（示例 {}）".format(
                len(extra_images), extra_images[:5]
            ),
            cfg.rel(path),
            "镜像映射必须与 workload.instances 一一对应",
        )
    for name, spec in images.items():
        digest = str(spec.get("digest", ""))
        if not digest.startswith("sha256:") or len(digest) != 71:
            report.block(
                "REPRO-G1-004",
                f"镜像 {name} 缺 digest 或格式非法：{digest!r}",
                cfg.rel(path),
                "禁止 :latest 等可变 tag，必须按 digest 引用",
            )
    if len(report.findings) == before:
        report.note(f"G1 通过（哈希齐备，{len(images)} 个镜像）")


# ---------------------------------------------------------------------------
# G2
# ---------------------------------------------------------------------------
def gate_g2(report: Report, cfg: Config, path: Path, c: dict[str, Any]) -> None:
    before = len(report.findings)
    host_id = (c.get("runtime") or {}).get("host_profile")
    if not host_id:
        report.block(
            "REPRO-G2-001",
            "runtime.host_profile 未声明",
            cfg.rel(path),
            "正式 RUN 必须在 Linux 容器内执行，宿主剖面不得省略",
        )
        return
    catalog_path = cfg.catalog_dir / "host_profiles.yaml"
    if not catalog_path.is_file():
        report.block("REPRO-G2-001", f"host_profiles.yaml 缺失：{cfg.rel(catalog_path)}")
        return
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    profile = next(
        (p for p in catalog.get("profiles", []) if p["host_id"] == host_id), None
    )
    if profile is None:
        report.block("REPRO-G2-001", f"未知 host_profile：{host_id}", cfg.rel(path))
        return
    tier = c.get("purpose")
    if tier in (profile.get("forbidden_for") or []):
        report.block(
            "REPRO-G2-001",
            f"host_profile {host_id} 明确禁止用于 {tier}",
            cfg.rel(path),
            "换用 formal_runs_only 的 Linux 容器剖面",
        )
    elif len(report.findings) == before:
        report.note(f"G2 主机剖面 {host_id} 允许 tier={tier}")


# ---------------------------------------------------------------------------
# G3
# ---------------------------------------------------------------------------
def gate_g3(report: Report, cfg: Config, path: Path, c: dict[str, Any]) -> None:
    before = len(report.findings)
    images = c.get("images") or {}
    if shutil.which("docker") is None:
        report.block(
            "REPRO-G3-001",
            "本机无 docker 命令，无法确认镜像就绪",
            cfg.rel(path),
            "在具备容器的 Linux 宿主上复核；本命令不联网不拉取",
        )
        return
    proc = subprocess.run(
        ["docker", "images", "--digests", "--format", "{{.Repository}} {{.Digest}}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        report.block("REPRO-G3-001", f"docker images 失败：{proc.stderr.strip()[:200]}")
        return
    available = {ln.split()[1] for ln in proc.stdout.splitlines() if " " in ln}
    for name, spec in images.items():
        digest = str(spec.get("digest", ""))
        if digest and digest not in available:
            report.block(
                "REPRO-G3-001",
                f"镜像 {name} 的 digest 未在本地就绪：{digest}",
                cfg.rel(path),
                "执行 scripts/fetch_images.sh --explicit 显式预取（本命令不联网）",
            )
    if len(report.findings) == before and images:
        report.note(f"G3 镜像就绪（{len(images)} 个）")


# ---------------------------------------------------------------------------
# G4
# ---------------------------------------------------------------------------
def gate_g4(report: Report, cfg: Config, path: Path, c: dict[str, Any]) -> None:
    rt = c.get("runtime") or {}
    if not cfg.model_pricing.is_file():
        report.block(
            "DQ-GATE-PRICING-002",
            f"model_pricing 缺失：{cfg.rel(cfg.model_pricing)}",
            cfg.rel(path),
        )
        return
    pricing = yaml.safe_load(cfg.model_pricing.read_text(encoding="utf-8"))

    model = rt.get("model")
    version = rt.get("model_version")
    if model:
        registered = next(
            (m for m in pricing.get("models", []) if m.get("model_id") == model), None
        )
        if registered is None:
            report.block(
                "DQ-GATE-PRICING-001",
                f"模型 {model} 未登记于 model_pricing.yaml",
                cfg.rel(path),
                "禁止 latest / 浮动别名；须先登记并冻结计价",
            )
        elif version and version != registered.get("model_version"):
            report.block(
                "DQ-GATE-PRICING-003",
                f"model_version 漂移：合同 {version} / 登记 "
                f"{registered.get('model_version')}",
                cfg.rel(path),
                "模型版本漂移须新建合同；禁止就地改 runtime.model_version",
            )
        elif pricing.get("frozen") is not True:
            report.block(
                "DQ-GATE-PRICING-002",
                "model_pricing 未冻结，成本类 result 不可用",
                cfg.rel(cfg.model_pricing),
            )
        else:
            report.note(f"G4 模型冻结：{model} @ {registered.get('model_version')}")
    elif c.get("purpose") in ("paper_primary", "paper_supporting"):
        report.block(
            "DQ-GATE-PRICING-001",
            f"tier={c.get('purpose')} 必须声明 runtime.model",
            cfg.rel(path),
        )

    defaults = pricing.get("sampling_defaults", {})
    for key in ("temperature", "max_output_tokens", "max_turns"):
        if rt.get(key) is None:
            report.advise(
                "REPRO-G4-001",
                f"runtime.{key} 未声明",
                f"合同须显式声明；catalog 默认 {key}={defaults.get(key)}",
            )
    if rt.get("budget_usd") is None:
        report.advise(
            "REPRO-G4-001",
            "runtime.budget_usd 未声明",
            "无预算上限的 RUN 不得支撑成本类结论",
        )


# ---------------------------------------------------------------------------
# G5
# ---------------------------------------------------------------------------
def gate_g5(report: Report, cfg: Config, path: Path, c: dict[str, Any]) -> None:
    before = len(report.findings)
    workload = c.get("workload") or {}
    instances = workload.get("instances") or []
    split = workload.get("split")

    policy = yaml.safe_load(cfg.dataset_policy.read_text(encoding="utf-8"))
    if (policy.get("freeze") or {}).get("frozen_at") is None:
        report.block(
            "DQ-SCHEMA-DATASET-001",
            "dataset_policy 划分未冻结",
            cfg.rel(cfg.dataset_policy),
            "P1 规则调优前必须冻结并签署",
        )

    manifest_path = cfg.dataset_manifest
    if not manifest_path.is_file():
        report.block(
            "DQ-SCHEMA-DATASET-001", f"划分清单缺失：{cfg.rel(manifest_path)}"
        )
        return

    with manifest_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["instance_id"]: r for r in rows}

    # P0 creates the infrastructure evidence; P1+ consumes it. Requiring valid
    # status at P0 preflight would make the verification run impossible, while
    # accepting pending/invalid rows at P1 would contradict dataset_policy.
    if c.get("phase") != "P0":
        for layer in policy.get("layers", []):
            if not (layer.get("governance") or {}).get("infra_valid_required"):
                continue
            layer_id = layer.get("layer_id")
            unqualified = [
                instance for instance in instances
                if instance in by_id
                and by_id[instance].get("layer_id") == layer_id
                and by_id[instance].get("infra_valid") != "valid"
            ]
            if unqualified:
                states = sorted({by_id[i].get("infra_valid") or "missing" for i in unqualified})
                report.block(
                    "DQ-GATE-DATASET-INFRA-001",
                    "P1+ 合同中 {} 个 {} 实例尚未通过 P0（状态 {}；示例 {}）".format(
                        len(unqualified), layer_id, states, unqualified[:5]
                    ),
                    cfg.rel(path),
                    "先取得并审核该实例的 P0 observed 证据；禁止手工把 manifest 的 pending 改成 valid",
                )

    unknown = [i for i in instances if i not in by_id]
    if unknown:
        report.block(
            "REPRO-G5-001",
            f"合同引用了 {len(unknown)} 个不在冻结清单中的 instance（示例 {unknown[:3]}）",
            cfg.rel(path),
            "实例集必须是 datasets_manifest.csv 的子集",
        )

    mismatched = [
        i for i in instances if i in by_id and split and by_id[i]["split"] != split
    ]
    if mismatched:
        report.block(
            "REPRO-G5-002",
            f"{len(mismatched)} 个实例的 split 与合同声明不符"
            f"（合同={split}，清单={sorted({by_id[i]['split'] for i in mismatched})}）",
            cfg.rel(path),
            "不得跨划分取实例；这正是 DQ-GATE-LEAK-001 的前置防线",
        )

    for layer in policy.get("layers", []):
        allowed = set(layer.get("allowed_splits", []))
        lid = layer.get("layer_id")
        bad = [
            i
            for i in instances
            if i in by_id and by_id[i].get("layer_id") == lid and split not in allowed
        ]
        if bad:
            report.block(
                "REPRO-G5-003",
                f"层 {lid} 不允许使用 {split} 划分（{len(bad)} 个实例）",
                cfg.rel(path),
                f"{lid} 的 allowed_splits={sorted(allowed)}",
            )

    if len(report.findings) == before:
        report.note(
            f"G5 划分自洽：{len(instances)} 实例 / split={split or '未声明'}"
        )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def run(
    cfg: Config | None = None,
    contract: str = "",
    gates: str = "G0",
    *,
    execution: bool = True,
) -> Report:
    cfg = cfg or load()
    if not contract:
        raise UsageError("preflight 需要 --contract")

    requested = [g.strip().upper() for g in gates.split(",") if g.strip()]
    unknown = [g for g in requested if g not in ALL_GATES]
    if unknown:
        raise UsageError(f"未知门禁 {unknown}；可选 {list(ALL_GATES)}")

    path, c = load_contract(cfg, contract)
    report = Report(f"preflight {c.get('experiment_id')} [{','.join(requested)}]")

    handlers = {
        "G0": gate_g0,
        "G1": gate_g1,
        "G2": gate_g2,
        "G3": gate_g3,
        "G4": gate_g4,
        "G5": gate_g5,
    }
    for g in requested:
        if g == "G0":
            gate_g0(report, cfg, path, c, execution=execution)
        else:
            handlers[g](report, cfg, path, c)

    report.stats.update(
        {
            "contract": cfg.rel(path),
            "experiment_id": c.get("experiment_id"),
            "purpose": c.get("purpose"),
            "execution_preflight": execution,
            "gates_run": requested,
            "gate_titles": {g: GATE_TITLES[g] for g in requested},
        }
    )
    return report


__all__ = ["run", "ALL_GATES", "GATE_TITLES"]
