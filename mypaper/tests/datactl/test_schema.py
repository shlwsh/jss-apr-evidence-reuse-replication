"""schema 与 catalog 的正向单测。

与 :mod:`tests.datactl.test_tamper` 的分工：这里断言「合规输入通过」，
那里断言「违规输入被拦截」。两侧缺一不可——只有正向测试的门禁等于没有门禁。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, ValidationError

from experiments.tools.datactl import schema_cmd
from experiments.tools.datactl.config import load, sha256_file

#: schema 数量必须由权威清单 ``schema_cmd.REQUIRED_SCHEMAS`` 派生，
#: 不得在这里写死字面量。W6 新增 ``public_scope_preflight`` 与
#: ``public_signal_policy`` 两个 schema 时，写死的 12 与实际 14 发生漂移，
#: 导致 ``make check`` 在治理门禁全绿的情况下仍然失败。
#: 同一事实只保留一个来源：权威清单在 ``schema_cmd``，此处只做集合全等断言。
EXPECTED_SCHEMA_COUNT = len(schema_cmd.REQUIRED_SCHEMAS)
EXPECTED_METRIC_COUNT = 23


class SchemaFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load(refresh=True)

    def test_schema_set_matches_required_list(self) -> None:
        """schema 集合必须与权威清单完全一致（不多、不少、不改名）。

        断言的是**集合全等**而非数量：数量相等但名单不同同样是漂移，
        只比数量会漏掉「删一个旧 schema 同时加一个新 schema」的情况。
        """
        files = sorted(p.name for p in self.cfg.schema_dir.glob("*.schema.json"))
        self.assertEqual(len(files), EXPECTED_SCHEMA_COUNT, f"实际 schema：{files}")
        self.assertEqual(files, sorted(schema_cmd.REQUIRED_SCHEMAS))

    def test_every_schema_is_valid_and_versioned(self) -> None:
        for path in sorted(self.cfg.schema_dir.glob("*.schema.json")):
            with self.subTest(schema=path.name):
                doc = json.loads(path.read_text(encoding="utf-8"))
                Draft202012Validator.check_schema(doc)
                self.assertEqual(doc["properties"]["schema_version"]["const"], "2.0")

    def test_every_schema_uses_additional_properties_false(self) -> None:
        """`additionalProperties: false` 是首选，防止字段拼错被静默吞掉。"""
        loose: list[str] = []
        for path in sorted(self.cfg.schema_dir.glob("*.schema.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("additionalProperties") is not False:
                loose.append(path.name)
        self.assertEqual(loose, [], f"以下 schema 未禁用额外属性：{loose}")

    def test_every_schema_declares_hash_or_date_patterns(self) -> None:
        """含 sha 字段的 schema 必须给出 64 位十六进制约束。"""
        for path in sorted(self.cfg.schema_dir.glob("*.schema.json")):
            text = path.read_text(encoding="utf-8")
            with self.subTest(schema=path.name):
                if '"sha256"' in text:
                    self.assertIn("[0-9a-f]{64}", text)

    def test_common_module_matches_schema_patterns(self) -> None:
        """共享片段与实际 schema 不得漂移。"""
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from experiments.schemas import _common  # noqa: PLC0415

        self.assertEqual(_common.SCHEMA_VERSION, "2.0")
        self.assertEqual(_common.RESULT_ID_PATTERN, r"^RQ\d+_[A-Z][A-Z0-9_]*$")
        self.assertEqual(_common.RUN_ID_PATTERN, r"^RUN-\d{8}T\d{6}Z-[0-9a-f]{6}$")

    def test_conditional_branches_guard_their_fields(self) -> None:
        """``allOf`` 里的 ``if`` 不得出现「字段缺失也判条件成立」。

        JSON Schema 的 ``properties`` 只约束**已存在**的字段：
        ``if: {properties: {predicate: {...}}}`` 在 ``predicate`` 缺失时
        依然成立，于是 ``then`` 会被套用到所有实例上。历史上
        ``routing_event.schema.json`` 就因此要求「每条事件的 action
        必须是 eval_rules / acquire_fact / report_blocked」，
        使正常事件一律无法通过校验。

        合法写法二选一：

        1. ``if`` 自带 ``required``（显式守住被条件字段）；
        2. 被条件字段本就在 schema 顶层 ``required`` 里（必然存在，
           条件按实际取值判定）。
        """
        problems: list[str] = []
        for path in sorted(self.cfg.schema_dir.glob("*.schema.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            top_required = set(doc.get("required") or [])
            for index, branch in enumerate(doc.get("allOf") or []):
                cond = branch.get("if")
                if not isinstance(cond, dict):
                    continue
                if "required" in cond:
                    continue
                referenced = set((cond.get("properties") or {}).keys())
                if not referenced:
                    problems.append(
                        "{}#allOf[{}]: if 未守住任何字段".format(path.name, index)
                    )
                    continue
                unguarded = sorted(referenced - top_required)
                if unguarded:
                    problems.append(
                        "{}#allOf[{}]: if 依赖可选字段 {}，"
                        "字段缺失时条件仍成立".format(path.name, index, unguarded)
                    )
        self.assertEqual(problems, [], "\n".join(problems))

    def test_routing_event_schema_accepts_known_runner_decisions_strictly(self) -> None:
        schema_path = self.cfg.schema_dir / "routing_event.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        event = {
            "schema_version": "2.0",
            "event_id": "RUN-20261025T000000Z-abcdef-E0000",
            "run_id": "RUN-20261025T000000Z-abcdef",
            "seq": 0,
            "state": "INIT",
            "action": "prepare_env",
            "at": "2026-10-25T00:00:00Z",
            "actor": "system",
            "arm": "B5",
            "decision": {
                "arm": "B5",
                "h_env": "a" * 64,
                "use_state_machine": True,
            },
        }
        validator = Draft202012Validator(schema)
        validator.validate(event)

        event["decision"]["unknown_key"] = "must_fail"
        with self.assertRaises(ValidationError):
            validator.validate(event)

    def test_p1_contract_requires_one_known_arm(self) -> None:
        """P1 合同必须显式绑定实验臂，未知臂不能借额外字段绕过。"""
        schema_path = self.cfg.schema_dir / "experiment_contract.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        contract_path = (
            Path(__file__).resolve().parents[2]
            / "experiments" / "contracts" / "EXP-ENV-P0-DJANGO-V9.json"
        )
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        contract["phase"] = "P1"
        contract["purpose"] = "paper_supporting"

        validator = Draft202012Validator(schema)
        missing_arm = list(validator.iter_errors(contract))
        self.assertTrue(any(
            error.validator == "required" and "arm" in error.message
            for error in missing_arm
        ))

        contract["arm"] = "B1"
        self.assertFalse(list(validator.iter_errors(contract)))

        contract["arm"] = "B6"
        unknown_arm = list(validator.iter_errors(contract))
        self.assertTrue(any(
            error.validator == "enum" and list(error.path) == ["arm"]
            for error in unknown_arm
        ))


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load(refresh=True)
        cls.metrics = yaml.safe_load(cls.cfg.metric_catalog.read_text(encoding="utf-8"))
        cls.tier = yaml.safe_load(cls.cfg.tier_policy.read_text(encoding="utf-8"))
        cls.dataset = yaml.safe_load(cls.cfg.dataset_policy.read_text(encoding="utf-8"))
        cls.pricing = yaml.safe_load(cls.cfg.model_pricing.read_text(encoding="utf-8"))
        cls.redaction = yaml.safe_load(
            (cls.cfg.catalog_dir / "redaction_policy.yaml").read_text(encoding="utf-8")
        )
        cls.hosts = yaml.safe_load(
            (cls.cfg.catalog_dir / "host_profiles.yaml").read_text(encoding="utf-8")
        )

    def test_twenty_three_metrics(self) -> None:
        self.assertEqual(len(self.metrics["metrics"]), EXPECTED_METRIC_COUNT)

    def test_metric_ids_match_plan_appendix_d(self) -> None:
        """指标集合必须与方案附录 D 的 23 项完全一致。"""
        expected = {
            "resolved_rate", "paired_delta_resolved_rate", "mean_cost_per_task",
            "cost_per_resolved", "cost_ratio_b5_over_b4", "llm_calls_per_task",
            "input_tokens_per_task", "output_tokens_per_task", "cached_tokens_per_task",
            "tool_cost_per_task", "runtime_cost_per_task", "wall_time_p50",
            "wall_time_p95", "test_executions_per_task", "wrong_route_rate",
            "abstain_rate", "invalid_evidence_reuse", "stale_evidence_detected",
            "no_progress_loop_count", "probe_decision_coverage", "probe_cost_share",
            "infra_valid_rate", "compile_cost_amortized",
        }
        actual = {m["metric_id"] for m in self.metrics["metrics"]}
        self.assertEqual(actual, expected)
        self.assertEqual(len(expected), EXPECTED_METRIC_COUNT)

    def test_every_metric_declares_analysis_profile(self) -> None:
        for m in self.metrics["metrics"]:
            with self.subTest(metric=m["metric_id"]):
                self.assertIn("analysis_profile", m)
                self.assertIn(m["analysis_profile"], self.metrics["analysis_profiles"])

    def test_invalid_evidence_reuse_must_be_zero_for_primary(self) -> None:
        entry = next(
            m for m in self.metrics["metrics"] if m["metric_id"] == "invalid_evidence_reuse"
        )
        self.assertTrue(entry["must_equal_zero_for_primary"])
        self.assertEqual(entry["claim_guidance"], "primary")

    def test_cost_per_resolved_forbids_zero_substitution(self) -> None:
        entry = next(
            m for m in self.metrics["metrics"] if m["metric_id"] == "cost_per_resolved"
        )
        self.assertTrue(entry["forbid_zero_substitution"])
        self.assertEqual(entry["analysis_profile"], "null_informative")

    def test_required_report_metrics_all_exist(self) -> None:
        declared = set(self.metrics["metrics"][i]["metric_id"]
                        for i in range(len(self.metrics["metrics"])))
        for required in ("resolved_rate", "mean_cost_per_task", "cost_per_resolved",
                         "wall_time_p95", "wrong_route_rate"):
            self.assertIn(required, declared)

    def test_tier_disables_all_auto_fixes(self) -> None:
        self.assertFalse(self.tier["global"]["auto_commit_enabled"])
        self.assertFalse(self.tier["global"]["auto_refresh_contract_sha"])
        self.assertFalse(self.tier["global"]["recompute_checksum_to_pass_gate"])
        self.assertFalse(self.tier["global"]["backfill_observed_after_the_fact"])
        for name, body in self.tier["tiers"].items():
            with self.subTest(tier=name):
                self.assertEqual(body["dirty_tree"]["action"], "BLOCK")
                self.assertFalse(body["dirty_tree"]["auto_commit"])

    def test_b4_and_b5_are_paper_primary(self) -> None:
        self.assertEqual(self.tier["arms_to_tier"]["B4"], "paper_primary")
        self.assertEqual(self.tier["arms_to_tier"]["B5"], "paper_primary")

    def test_authorization_boundary_forbids_automation(self) -> None:
        forbidden = " ".join(self.tier["agent_authorization_boundary"]["forbidden"])
        for phrase in ("session_authorization", "自动 git commit", "manual_decisions"):
            self.assertIn(phrase, forbidden)

    def test_dataset_split_leakage_rules(self) -> None:
        rule = self.dataset["probe_stats_rule"]
        self.assertEqual(rule["allowed_source_splits"], ["train", "dev"])
        self.assertEqual(rule["forbidden_source_splits"], ["final"])
        self.assertFalse(self.dataset["splits"]["final"]["probe_stats_derivable_from"])

    def test_pricing_frozen_state_is_self_consistent(self):
        """计价冻结后必须给出完整单价；未冻结时不得填任何推测价格。

        两种状态各自有硬约束：填了价却没冻结（值不可追溯）、
        冻结了却缺价（成本类 result 无法派生），都必须被拦下。
        """
        if self.pricing["frozen"]:
            self.assertFalse(self.pricing["owner_action_required"])
            self.assertTrue(self.pricing.get("frozen_at"))
            self.assertTrue(self.pricing.get("frozen_by"))
            src = self.pricing["pricing_source"]
            self.assertTrue(src.get("doc_url"))
            self.assertTrue(src.get("retrieved_at"))
            for model in self.pricing["models"]:
                for key in ("input_per_mtok_usd", "output_per_mtok_usd",
                            "cached_input_per_mtok_usd"):
                    with self.subTest(model=model["model_id"], field=key):
                        self.assertIsInstance(model["pricing"][key], (int, float))
                        self.assertGreater(model["pricing"][key], 0)
        else:
            self.assertTrue(self.pricing["owner_action_required"])
            for model in self.pricing["models"]:
                for key in ("input_per_mtok_usd", "output_per_mtok_usd"):
                    self.assertIsNone(model["pricing"][key])

    def test_pricing_peak_tier_is_upper_bound_of_offpeak(self):
        """本项目统一取 peak 作上界，必须验证 peak >= off-peak。"""
        for model in self.pricing["models"]:
            p = model["pricing"]
            off = p["offpeak_reference"]
            for key in ("input_per_mtok_usd", "output_per_mtok_usd",
                        "cached_input_per_mtok_usd"):
                with self.subTest(model=model["model_id"], field=key):
                    self.assertGreaterEqual(p[key], off[key])

    def test_pricing_forbids_floating_model_alias(self):
        """浮动别名会破坏模型版本冻结，禁止出现在已登记模型中。"""
        aliases = {"latest", "default", "deepseek-chat", "deepseek-reasoner"}
        for model in self.pricing["models"]:
            self.assertNotIn(model["model_id"].lower(), aliases)
            self.assertTrue(model["model_version"], model["model_id"])

    def test_cost_composition_requires_end_to_end(self) -> None:
        comp = {c["key"] for c in self.pricing["cost_composition"]["components"]}
        self.assertEqual(comp, {"C_LLM", "C_tool", "C_runtime"})

    def test_redaction_covers_common_secret_keys(self) -> None:
        patterns = " ".join(p["pattern"].lower() for p in self.redaction["key_patterns"])
        for token in ("secret", "token", "password", "api", "credential"):
            self.assertIn(token, patterns)

    def test_laptop_profile_is_exploratory_only(self) -> None:
        laptop = next(p for p in self.hosts["profiles"] if p["host_id"] == "REF-CPU-LAPTOP")
        self.assertEqual(laptop["tier"], "exploratory_only")
        self.assertIn("paper_primary", laptop["forbidden_for"])


class PolicyEngineTests(unittest.TestCase):
    """policy 引擎的结构性约束。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load(refresh=True)
        cls.policy = json.loads(cls.cfg.publication_policy_json.read_text(encoding="utf-8"))

    def test_no_catch_all_primary(self) -> None:
        for rule in self.policy["rules"]:
            if rule.get("when") == {}:
                self.assertNotEqual(rule["then"].get("claim_status"), "primary")

    def test_rules_ordered_by_priority(self) -> None:
        priorities = [r["priority"] for r in self.policy["rules"]]
        self.assertEqual(priorities, sorted(priorities))

    def test_rule_ids_unique(self) -> None:
        ids = [r["rule_id"] for r in self.policy["rules"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_rule_has_reason(self) -> None:
        for rule in self.policy["rules"]:
            self.assertTrue(rule["then"].get("reason"), rule["rule_id"])

    def test_enum_values_match_plan(self) -> None:
        self.assertEqual(
            self.policy["enums"]["claim_status"],
            ["primary", "supporting", "context_only", "blocked"],
        )
        self.assertEqual(
            self.policy["enums"]["integrity_status"],
            ["verified", "reconstructed", "incomplete", "invalid"],
        )

    def test_leakage_rules_present(self) -> None:
        ids = {r["rule_id"] for r in self.policy["rules"]}
        for required in ("PUB-EVALLEAK-001", "PUB-PROBESTATLEAK-001",
                         "PUB-ARMATTR-001", "PUB-SIMULATED-001",
                         "PUB-RECONSTRUCTED-001", "PUB-CONFLICT-001"):
            self.assertIn(required, ids)


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load(refresh=True)

    def test_code_root_is_mypaper(self) -> None:
        self.assertEqual(self.cfg.data["project"]["code_root"], "mypaper")

    def test_no_absolute_paths_rule(self) -> None:
        self.assertTrue(self.cfg.data["rules"]["no_absolute_paths"])

    def test_network_disabled_by_default(self) -> None:
        self.assertFalse(
            self.cfg.data["rules"]["network_access_in_default_validation"]
        )

    def test_manual_only_files_declared(self) -> None:
        manual = self.cfg.data["rules"]["manual_only_files"]
        self.assertTrue(any("manual_decisions" in m for m in manual))
        self.assertTrue(any("regression_ledger" in m for m in manual))
        self.assertTrue(any("session_authorization" in m for m in manual))

    def test_policy_sha256_is_full_64(self) -> None:
        digest = sha256_file(self.cfg.publication_policy_json)
        self.assertEqual(len(digest), 64)


class RootConfigTests(unittest.TestCase):
    """根登记层：workspace/project 路由必须与实际工程一致。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load(refresh=True)
        root = cls.cfg.workspace_root / ".agent" / "skills" / "project-config.yaml"
        cls.data = yaml.safe_load(root.read_text(encoding="utf-8"))

    def test_root_declares_single_active_project(self) -> None:
        """2026-10-23 改判后 acm 已迁出，declared 只剩 mypaper。"""
        self.assertIn("workspace", self.data)
        declared = {p["id"] for p in self.data["workspace"]["declared"]}
        self.assertEqual(declared, {"mypaper"})
        self.assertEqual(self.data["workspace"]["active"], "mypaper")

    def test_retired_acm_is_marked_absent(self) -> None:
        """acm 必须在 retired 中且 present=false，不得再被当作可用工程。"""
        retired = {p["id"]: p for p in self.data["workspace"]["retired"]}
        self.assertIn("acm", retired)
        self.assertFalse(retired["acm"]["present"])

    def test_root_project_block_points_at_mypaper(self) -> None:
        self.assertEqual(self.data["project"]["id"], "mypaper")
        self.assertEqual(self.data["project"]["code_root"], "mypaper")

    def test_declared_project_config_exists(self) -> None:
        for entry in self.data["workspace"]["declared"]:
            with self.subTest(project=entry["id"]):
                if not entry.get("present"):
                    continue
                self.assertTrue(
                    (self.cfg.workspace_root / entry["config"]).is_file(),
                    f"{entry['config']} 不存在",
                )

    def test_evidence_paths_resolve_under_code_root(self) -> None:
        """evidence.* 里登记的文件路径必须真实存在。

        这条断言的价值在于它能抓住「登记路径与实际目录不符」这类
        不影响退出码、却会让工具读错文件的静默缺陷（W1 曾把
        registry 误登记为 experiments/result_registry.jsonl）。
        """
        for key, rel in self.data["evidence"].items():
            if key.endswith("_dir") or not rel.endswith((".json", ".jsonl", ".csv", ".tex", ".yaml", ".bib")):
                continue
            with self.subTest(key=key):
                target = self.cfg.workspace_root / rel
                # 允许「已登记但尚未生成」的生成物与人工签署文件
                if any(marker in rel for marker in (
                    "result_registry", "result_master_csv", "result_macros",
                    "session_authorization", "manual_decisions",
                )):
                    continue
                self.assertTrue(target.exists(), f"evidence.{key} 指向不存在的路径：{rel}")


if __name__ == "__main__":
    unittest.main()
