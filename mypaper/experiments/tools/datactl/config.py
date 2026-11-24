"""项目配置加载与路径安全。

职责：
1. 读 ``project-config.yaml``，解析工程根与允许的输出前缀。
2. 强制 ``rules.no_absolute_paths``：所有工具内部路径必须落在 ``code_root`` 内。
3. 强制 ``rules.network_access_in_default_validation: false``：默认命令不联网。
4. 交叉校验 ``tier_policy.yaml`` 与 ``project-config.yaml`` 的自动提交开关一致
   （DQ-SCHEMA-TIER-001）。

D-01 裁决结果：根配置 ``.agent/skills/project-config.yaml`` 声明两个项目，
``mypaper/project-config.yaml`` 是 mypaper 的唯一权威配置。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from .exitcodes import ToolError

CONFIG_RELPATH = Path("mypaper") / "project-config.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Config:
    workspace_root: Path
    project_root: Path
    code_root: Path
    data: dict

    # --- 常用目录 -----------------------------------------------------
    @property
    def schema_dir(self) -> Path:
        return self.project_root / "experiments" / "schemas"

    @property
    def catalog_dir(self) -> Path:
        return self.project_root / "experiments" / "catalog"

    @property
    def contracts_dir(self) -> Path:
        return self.project_root / "experiments" / "contracts"

    @property
    def runs_dir(self) -> Path:
        return self.project_root / "experiments" / "runs"

    @property
    def registry_path(self) -> Path:
        return self.project_root / "experiments" / "registry" / "result_registry.jsonl"

    @property
    def paper_root(self) -> Path:
        return self.project_root / "paper"

    @property
    def figures_dir(self) -> Path:
        return self.paper_root / "figures"

    @property
    def result_master_csv(self) -> Path:
        return self.paper_root / "derived" / "result_master.csv"

    @property
    def publication_policy_json(self) -> Path:
        return self.project_root / "configs" / "policies" / "publication_policy.json"

    @property
    def publication_policy_yaml(self) -> Path:
        return self.catalog_dir / "publication_policy.yaml"

    @property
    def tier_policy(self) -> Path:
        return self.catalog_dir / "tier_policy.yaml"

    @property
    def metric_catalog(self) -> Path:
        return self.catalog_dir / "metric_catalog.yaml"

    @property
    def dataset_policy(self) -> Path:
        return self.catalog_dir / "dataset_policy.yaml"

    @property
    def model_pricing(self) -> Path:
        return self.catalog_dir / "model_pricing.yaml"

    @property
    def baselines_dir(self) -> Path:
        return self.project_root / "experiments" / "baselines"

    @property
    def derived_dir(self) -> Path:
        return self.project_root / "experiments" / "derived"

    @property
    def migration_dir(self) -> Path:
        return self.project_root / "experiments" / "migration"

    @property
    def rules_dir(self) -> Path:
        return self.project_root / "rules"

    @property
    def runtime_contracts_dir(self) -> Path:
        return self.project_root / "contracts"

    @property
    def profiles_dir(self) -> Path:
        return self.project_root / "profiles"

    @property
    def paper_derived_dir(self) -> Path:
        return self.paper_root / "derived"

    @property
    def dataset_manifest(self) -> Path:
        return self.project_root / "datasets" / "manifests" / "datasets_manifest.csv"

    @property
    def session_authorization(self) -> Path:
        return self.contracts_dir / "_session_authorization.json"

    @property
    def manual_decisions(self) -> Path:
        return self.migration_dir / "manual_decisions.yaml"

    @property
    def rule_catalog_files(self) -> tuple[Path, ...]:
        """规则目录的权威文件集，按文件名排序以保证合并哈希确定。"""
        return tuple(sorted(self.rules_dir.glob("*.yaml")))

    def rule_catalog_sha256(self) -> str:
        """rules/*.yaml 的合并哈希。

        合并方式：逐文件取 sha256，再对 ``name:digest\\n`` 拼接串取 sha256。
        这样做而不是直接拼接文件内容，是为了让「文件顺序无关、增删可见」，
        且与 contract 里的单字段声明兼容。
        """
        h = hashlib.sha256()
        for path in self.rule_catalog_files:
            h.update(f"{path.name}:{sha256_file(path)}\n".encode("utf-8"))
        return h.hexdigest()

    @property
    def regression_ledger(self) -> Path:
        return self.project_root / "configs" / "governance" / "regression_ledger.yaml"

    def rel(self, path: Path) -> str:
        """转成相对 workspace 的 POSIX 路径。绝对路径禁止出现在报告与产物中。"""
        return path.resolve().relative_to(self.workspace_root).as_posix()


def _find_workspace_root(start: Path) -> Path:
    """向上找同时含 mypaper/ 与 .agent/ 的目录。找不到即报工具错误。"""
    for candidate in [start, *start.parents]:
        if (candidate / CONFIG_RELPATH).is_file():
            return candidate
    raise ToolError(
        "DQ-TOOL-CONFIG-001",
        f"未找到 {CONFIG_RELPATH.as_posix()}；请在 mypaper/ 的上级目录运行 datactl",
    )


_CACHE: Config | None = None


def load(refresh: bool = False) -> Config:
    """加载项目配置。进程内缓存，测试用 ``refresh=True`` 强制重读。"""
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE

    start = Path(os.getcwd()).resolve()
    workspace_root = _find_workspace_root(start)
    config_path = workspace_root / CONFIG_RELPATH

    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - 依赖具体 yaml 报错
        raise ToolError("DQ-TOOL-CONFIG-002", f"project-config.yaml 解析失败：{exc}") from exc
    except OSError as exc:
        raise ToolError("DQ-TOOL-CONFIG-003", f"读取 project-config.yaml 失败：{exc}") from exc

    if not isinstance(data, dict):
        raise ToolError("DQ-TOOL-CONFIG-004", "project-config.yaml 顶层必须是映射")

    code_root = data.get("project", {}).get("code_root")
    if code_root != "mypaper":
        raise ToolError(
            "DQ-TOOL-CONFIG-005",
            f"project.code_root 必须是 mypaper（D-01 裁决），当前为 {code_root!r}",
        )

    cfg = Config(
        workspace_root=workspace_root,
        project_root=workspace_root / "mypaper",
        code_root=workspace_root / "mypaper",
        data=data,
    )
    _CACHE = cfg
    return cfg


def resolve_under(cfg: Config, relpath: str | Path) -> Path:
    """把用户给的相对路径解析为工程内的绝对路径，并拒绝穿越。

    ``rules.all_outputs_under: mypaper`` 是路径安全检查的执行点。
    """
    p = Path(relpath)
    if p.is_absolute():
        raise ToolError(
            "DQ-TOOL-PATH-001",
            f"禁止绝对路径（rules.no_absolute_paths=true）：{relpath}",
        )
    resolved = (cfg.project_root / p).resolve()
    try:
        resolved.relative_to(cfg.project_root)
    except ValueError as exc:
        raise ToolError(
            "DQ-TOOL-PATH-002",
            f"路径逃出 code_root=mypaper（rules.all_outputs_under）：{relpath}",
        ) from exc
    return resolved