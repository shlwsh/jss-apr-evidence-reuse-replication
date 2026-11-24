"""``datactl provenance verify``。

职责边界（方案 §T 层）：sidecar 的**存在性与一致性**。

明确不做的事：不推断生成过程，不重建 provenance，不补写缺失的 sidecar。
sidecar 必须在生成图形/表格的同一次脚本调用里写出（artifact-provenance 规则）。
本命令只做三件事：

1. 每个 ``*.pdf`` 在 ``paper/figures/`` 下必须有同名 ``*_provenance.json``；
2. ``artifact_sha256`` 必须与磁盘上的文件一致（抓出「改了图没改 sidecar」）；
3. ``inputs[].result_id`` 必须能在注册表里找到（抓出「引用了不存在的结论」）。

「缺失就失败」是本命令的核心立场。历史经验表明，事后补 provenance
等价于允许伪造证据链，因此不存在「补写」这条修复路径。
"""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from .config import Config, load
from .exitcodes import ToolError
from .report import Report


def load_registry_ids(cfg: Config) -> set[str]:
    if not cfg.registry_path.is_file():
        return set()
    ids: set[str] = set()
    for line in cfg.registry_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rid = json.loads(line).get("result_id")
        if rid:
            ids.add(str(rid))
    return ids


def _find_artifacts(cfg: Config) -> list[Path]:
    """受管产物：figures/ 下的矢量文件，以及派生宏。"""
    if not cfg.figures_dir.is_dir():
        return []
    return sorted(cfg.figures_dir.glob("*.pdf"))


def run(cfg: Config | None = None) -> Report:
    cfg = cfg or load()
    report = Report("provenance verify")

    schema_path = cfg.schema_dir / "artifact_provenance.schema.json"
    if not schema_path.is_file():
        raise ToolError(
            "DQ-PROV-MISS-001", f"artifact_provenance schema 缺失：{cfg.rel(schema_path)}"
        )
    validator = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))

    registry_ids = load_registry_ids(cfg)
    artifacts = _find_artifacts(cfg)

    if not artifacts:
        report.advise(
            "DQ-PROV-MISS-001",
            f"{cfg.rel(cfg.figures_dir)} 下没有矢量产物",
            "尚无图表产出；本门禁在 W16 生成图表后才生效",
        )
        report.stats["artifacts"] = 0
        return report

    for artifact in artifacts:
        loc = cfg.rel(artifact)
        sidecar = artifact.with_name(artifact.stem + "_provenance.json")

        # 1. 存在性
        if not sidecar.is_file():
            report.block(
                "DQ-PROV-MISS-001",
                f"{artifact.name} 缺少同名 _provenance.json",
                loc,
                "sidecar 必须在生成产物的同一次脚本调用中写出，事后补写视同伪造",
            )
            continue

        try:
            side = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.block("DQ-PROV-HASH-001", f"sidecar 不是合法 JSON：{exc}", cfg.rel(sidecar))
            continue

        # 2. schema 合规
        for err in sorted(validator.iter_errors(side), key=lambda e: list(e.path)):
            pointer = "/" + "/".join(str(p) for p in err.path) if err.path else ""
            report.block("DQ-PROV-INPUT-001", f"sidecar schema 不匹配 {pointer}：{err.message}",
                         cfg.rel(sidecar))

        # 3. 哈希一致
        import hashlib

        actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
        declared = str(side.get("artifact_sha256", ""))
        if declared != actual:
            report.block(
                "DQ-PROV-HASH-001",
                f"{artifact.name}: sidecar 记录的哈希与文件不符"
                f"（sidecar {declared[:16]}… / 实际 {actual[:16]}…）",
                cfg.rel(sidecar),
                "产物被改动后必须重新生成并重写 sidecar",
            )

        # 4. inputs 可解析
        for item in side.get("inputs", []) or []:
            rid = item.get("result_id")
            if registry_ids and rid and rid not in registry_ids:
                report.block(
                    "DQ-PROV-INPUT-001",
                    f"{artifact.name}: inputs 引用了注册表中不存在的 result_id：{rid}",
                    cfg.rel(sidecar),
                    "先 registry build，再生成图表",
                )
            # latest 禁止（可变来源）
            reg_sha = str(item.get("registry_sha256", ""))
            if "latest" in reg_sha.lower():
                report.block(
                    "DQ-PROV-INPUT-001",
                    f"{artifact.name}: inputs 的 registry_sha256 使用了 latest",
                    cfg.rel(sidecar),
                )

    report.stats.update({
        "artifacts": len(artifacts),
        "registry_ids": len(registry_ids),
    })
    if not report.blocked and artifacts:
        report.note(f"provenance verified for {len(artifacts)} artifacts")
    return report


__all__ = ["run"]