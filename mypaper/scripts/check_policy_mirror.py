# 策略镜像一致性检查（只读）
#
# 唯一权威：configs/policies/publication_policy.json
# 只读镜像：experiments/catalog/publication_policy.yaml
#
# 二者不一致时退出 2（DQ-SCHEMA-POLICY-001）。
# 修复方式：重新生成镜像，而不是手工对齐——手工对齐会让两份都失去权威。

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.tools.datactl.config import load  # noqa: E402
from experiments.tools.datactl.exitcodes import (  # noqa: E402
    EXIT_BLOCKED,
    EXIT_OK,
    EXIT_TOOL_ERROR,
    ToolError,
)

MIRRORED_FIELDS = ("enums", "cap_order", "cap_resolution", "required_report_metrics", "conditional_report_metrics")


def render_mirror(authoritative: dict) -> str:
    rules_order = []
    for r in authoritative.get("rules", []):
        then = r.get("then", {})
        if "claim_status" in then:
            effect = f"claim_status={then['claim_status']}"
        else:
            effect = f"claim_status_cap={then.get('claim_status_cap')}"
        rules_order.append({
            "rule_id": r["rule_id"],
            "priority": r["priority"],
            "effect": effect,
        })
    catch_all_primary = any(
        r.get("when") == {} and r.get("then", {}).get("claim_status") == "primary"
        for r in authoritative.get("rules", [])
    )
    mirror_obj = {
        "schema_version": authoritative.get("schema_version", "2.0"),
        "mirror_of": "mypaper/configs/policies/publication_policy.json",
        "generated_by": "scripts/check_policy_mirror.py",
        "authoritative": False,
        "enums": authoritative.get("enums"),
        "cap_order": authoritative.get("cap_order"),
        "cap_resolution": authoritative.get("cap_resolution"),
        "rules_priority_order": rules_order,
        "no_catch_all_primary": True,
        "catch_all_primary_present": catch_all_primary,
        "derived_claim_rules": authoritative.get("derived_claim_rules"),
        "required_report_metrics": authoritative.get("required_report_metrics"),
        "conditional_report_metrics": authoritative.get("conditional_report_metrics"),
    }
    header = (
        "# 只读镜像：configs/policies/publication_policy.json\n"
        "#\n"
        "# 存在理由：让评审者能在不读 JSON 的情况下审阅策略。\n"
        "# 唯一权威：configs/policies/publication_policy.json。compute_claim_status 只读 JSON。\n"
        "# 若二者不一致，datactl schema validate 报 DQ-SCHEMA-POLICY-001 并退出 2。\n"
        "#\n"
        "# 本文件由 scripts/check_policy_mirror.py 生成，禁止手工编辑。\n\n"
    )
    return header + yaml.safe_dump(mirror_obj, sort_keys=False, allow_unicode=True)


def compare(cfg) -> list[str]:
    if not cfg.publication_policy_json.is_file():
        raise ToolError("DQ-SCHEMA-POLICY-001", "权威策略 JSON 缺失")
    if not cfg.publication_policy_yaml.is_file():
        raise ToolError("DQ-SCHEMA-POLICY-001", "只读镜像 YAML 缺失")

    authoritative = json.loads(cfg.publication_policy_json.read_text(encoding="utf-8"))
    mirror = yaml.safe_load(cfg.publication_policy_yaml.read_text(encoding="utf-8")) or {}

    diffs: list[str] = []
    for field in MIRRORED_FIELDS:
        if authoritative.get(field) != mirror.get(field):
            diffs.append(field)

    auth_order = [r["rule_id"] for r in authoritative.get("rules", [])]
    mirror_order = [r["rule_id"] for r in mirror.get("rules_priority_order", [])]
    if auth_order != mirror_order:
        diffs.append("rules_priority_order")

    return diffs


def main() -> int:
    try:
        cfg = load()
        if "--sync" in sys.argv[1:]:
            authoritative = json.loads(cfg.publication_policy_json.read_text(encoding="utf-8"))
            cfg.publication_policy_yaml.write_text(render_mirror(authoritative), encoding="utf-8")
            print(f"policy mirror regenerated: {cfg.rel(cfg.publication_policy_yaml)}")
            return EXIT_OK
        diffs = compare(cfg)
    except (ToolError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"[DQ-SCHEMA-POLICY-001] {exc}", file=sys.stderr)
        return EXIT_TOOL_ERROR

    if not diffs:
        print(f"policy mirror consistent: {cfg.rel(cfg.publication_policy_yaml)}")
        return EXIT_OK

    print("policy mirror drift detected:", file=sys.stderr)
    for field in diffs:
        print(f"  - {field}", file=sys.stderr)
    print(
        "  重新生成镜像而非手工对齐（手工对齐会让两份文件都失去权威性）",
        file=sys.stderr,
    )
    return EXIT_BLOCKED


if __name__ == "__main__":
    sys.exit(main())