"""G04 学术主张强阳性统计推断、功效模拟与联合裁决引擎。

严格遵循《B5 学术主张强阳性实施方案 v1.1》§2–§3 与 publication_policy.json：
- 按独立任务 ID 聚类（先合并同任务重复，再在任务层面 bootstrap）；
- 缺失费用、B4 费用 <= 0、零分母、评测身份无效一律 fail-closed，绝不置零或伪造阳性；
- cost_per_resolved 在 sum(Y) == 0 时记 None（null），禁止写 0；
- 严格区分质量非劣（单侧 95% 下界 > -0.05）、实质降费（双侧 95% 下界 > 0.05 且点估计 >= 0.10）、
  固定顺序强对照增量（双侧 95% 下界 > 0 且点估计 >= 0.05）、机制可审计归因（>= 25% 且绑定率 100%）
  与安全零回归红线。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Sequence


@dataclass(frozen=True)
class TaskPairRecord:
    """单次配对尝试（task_id × repeat）的最小可核对记录。"""
    task_id: str
    repeat: int
    control_resolved: int | None
    treatment_resolved: int | None
    control_cost_usd: float | None
    treatment_cost_usd: float | None
    control_model_calls: int = 0
    treatment_model_calls: int = 0
    attributed_omitted_model_calls: int = 0
    bound_omitted_model_calls: int = 0
    early_submit_or_abort_bound: bool = False
    identity_valid: bool = True
    regressed_tests: int = 0
    control_regressed_tests: int = 0
    treatment_regressed_tests: int = 0
    missing_tests: int = 0
    skipped_tests: int = 0
    duplicate_tests: int = 0
    invalid_evidence_reuse: int = 0
    stale_evidence_detected: int = 0


def _is_valid_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty_sequence")
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def task_cluster_bootstrap_ci(
    task_values: Sequence[float],
    *,
    resamples: int = 2000,
    seed: int = 20261121,
    alpha_two_sided: float = 0.05,
) -> dict[str, Any]:
    """在独立任务层面上做非参数聚类 bootstrap，同时输出双侧 95% CI 与单侧 95% 下界。"""
    vals = [float(v) for v in task_values if _is_valid_number(v)]
    n = len(vals)
    if n == 0:
        return {
            "n_tasks": 0,
            "point": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "one_sided_95_low": None,
        }
    point = sum(vals) / n
    if n == 1:
        return {
            "n_tasks": 1,
            "point": point,
            "ci_95_low": point,
            "ci_95_high": point,
            "one_sided_95_low": point,
        }
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    return {
        "n_tasks": n,
        "point": point,
        "ci_95_low": _quantile(boot, alpha_two_sided / 2.0),
        "ci_95_high": _quantile(boot, 1.0 - alpha_two_sided / 2.0),
        "one_sided_95_low": _quantile(boot, alpha_two_sided),
    }


def task_cluster_ratio_reduction_ci(
    task_cost_pairs: Sequence[tuple[float, float]],
    *,
    resamples: int = 2000,
    seed: int = 20261121,
    alpha_two_sided: float = 0.05,
) -> dict[str, Any]:
    """抗重尾的聚合总费用降幅 1 - sum(trt)/sum(ctrl) 的任务聚类 bootstrap 区间。"""
    pairs = [(float(c), float(t)) for c, t in task_cost_pairs if _is_valid_number(c) and _is_valid_number(t) and float(c) > 0]
    n = len(pairs)
    if n == 0:
        return {"n_tasks": 0, "point": None, "ci_95_low": None, "ci_95_high": None, "one_sided_95_low": None}
    sum_c = sum(c for c, _ in pairs)
    sum_t = sum(t for _, t in pairs)
    point = 1.0 - (sum_t / sum_c) if sum_c > 0 else None
    if n == 1:
        return {"n_tasks": 1, "point": point, "ci_95_low": point, "ci_95_high": point, "one_sided_95_low": point}
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        sc = 0.0
        st = 0.0
        for _ in range(n):
            c, t = pairs[rng.randrange(n)]
            sc += c
            st += t
        if sc > 0:
            boot.append(1.0 - st / sc)
    boot.sort()
    return {
        "n_tasks": n,
        "point": point,
        "ci_95_low": _quantile(boot, alpha_two_sided / 2.0),
        "ci_95_high": _quantile(boot, 1.0 - alpha_two_sided / 2.0),
        "one_sided_95_low": _quantile(boot, alpha_two_sided),
    }


def evaluate_arm_pair_claim(
    records: Sequence[TaskPairRecord],
    *,
    min_independent_tasks: int = 30,
    non_inferiority_margin: float = -0.05,
    cost_ci_low_threshold: float = 0.05,
    cost_point_threshold: float = 0.10,
    require_mechanism_gate: bool = True,
    min_attributed_model_call_omissions: int = 6,
    min_auditable_share: float = 0.25,
    cost_estimand: str = "mean_relative",
    use_net_regression_gate: bool = False,
    use_tail_auditable_share: bool = False,
    resamples: int = 2000,
    seed: int = 20261121,
) -> dict[str, Any]:
    """对一组双臂配对记录执行严格 fail-closed 的统计与门禁裁决。"""
    if not records:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "reason_codes": ["EMPTY_RECORDS"],
            "n_records": 0,
            "n_independent_tasks": 0,
        }

    # 按独立任务 ID 聚合
    by_task: dict[str, list[TaskPairRecord]] = {}
    for rec in records:
        by_task.setdefault(rec.task_id, []).append(rec)

    n_tasks = len(by_task)
    # 安全与完整性统计
    identity_invalid_total = sum(1 for r in records if not r.identity_valid)
    regressed_total = sum(int(r.regressed_tests) for r in records)
    ctrl_regressed_total = sum(int(r.control_regressed_tests) for r in records)
    trt_regressed_total = sum(int(r.treatment_regressed_tests) for r in records)
    net_regressed = trt_regressed_total - ctrl_regressed_total
    missing_tests_total = sum(int(r.missing_tests) for r in records)
    skipped_tests_total = sum(int(r.skipped_tests) for r in records)
    duplicate_tests_total = sum(int(r.duplicate_tests) for r in records)
    invalid_reuse_total = sum(int(r.invalid_evidence_reuse) for r in records)
    stale_evidence_total = sum(int(r.stale_evidence_detected) for r in records)

    safety_reasons: list[str] = []
    if identity_invalid_total > 0:
        safety_reasons.append("IDENTITY_INVALID_PRESENT")
    if use_net_regression_gate:
        if net_regressed > 0:
            safety_reasons.append("TREATMENT_NET_REGRESSION_PRESENT")
    else:
        if regressed_total > 0:
            safety_reasons.append("REGRESSION_PRESENT")
    if missing_tests_total > 0:
        safety_reasons.append("MISSING_TESTS_PRESENT")
    if skipped_tests_total > 0:
        safety_reasons.append("SKIPPED_TESTS_PRESENT")
    if duplicate_tests_total > 0:
        safety_reasons.append("DUPLICATE_TESTS_PRESENT")
    if invalid_reuse_total > 0:
        safety_reasons.append("INVALID_EVIDENCE_REUSE")
    if stale_evidence_total > 0:
        safety_reasons.append("STALE_EVIDENCE_DETECTED")
    safety_pass = not safety_reasons

    # 质量按任务聚类 ΔR（未确认成功视为 0，但缺失评测单独计数）
    unresolved_eval_missing = sum(
        1 for r in records if r.control_resolved is None or r.treatment_resolved is None
    )
    task_delta_r: list[float] = []
    discordant_b = 0  # control=1, treatment=0
    discordant_c = 0  # control=0, treatment=1
    total_ctrl_resolved = 0
    total_trt_resolved = 0
    for tid in sorted(by_task):
        grp = by_task[tid]
        diffs = []
        for r in grp:
            c_y = 1 if r.control_resolved == 1 else 0
            t_y = 1 if r.treatment_resolved == 1 else 0
            total_ctrl_resolved += c_y
            total_trt_resolved += t_y
            if c_y == 1 and t_y == 0:
                discordant_b += 1
            elif c_y == 0 and t_y == 1:
                discordant_c += 1
            diffs.append(float(t_y - c_y))
        task_delta_r.append(sum(diffs) / len(diffs))

    quality_stats = task_cluster_bootstrap_ci(task_delta_r, resamples=resamples, seed=seed)
    quality_stats["discordant_b_ctrl_only"] = discordant_b
    quality_stats["discordant_c_trt_only"] = discordant_c
    quality_stats["zero_discordant_pairs"] = (discordant_b == 0 and discordant_c == 0)
    quality_stats["eval_missing_records"] = unresolved_eval_missing

    # 费用统计（严禁把缺失或 <=0 置零）
    cost_missing_or_invalid = 0
    task_rel_reductions: list[float] = []
    task_abs_deltas: list[float] = []
    task_cost_pairs: list[tuple[float, float]] = []
    total_ctrl_cost = 0.0
    total_trt_cost = 0.0
    for tid in sorted(by_task):
        grp = by_task[tid]
        rel_list = []
        abs_list = []
        c_list = []
        t_list = []
        for r in grp:
            if (
                not _is_valid_number(r.control_cost_usd)
                or not _is_valid_number(r.treatment_cost_usd)
                or float(r.control_cost_usd) <= 0.0
                or float(r.treatment_cost_usd) < 0.0
            ):
                cost_missing_or_invalid += 1
                continue
            cc = float(r.control_cost_usd)
            tc = float(r.treatment_cost_usd)
            total_ctrl_cost += cc
            total_trt_cost += tc
            rel_list.append((cc - tc) / cc)
            abs_list.append(tc - cc)
            c_list.append(cc)
            t_list.append(tc)
        if rel_list:
            task_rel_reductions.append(sum(rel_list) / len(rel_list))
            task_abs_deltas.append(sum(abs_list) / len(abs_list))
            task_cost_pairs.append((sum(c_list) / len(c_list), sum(t_list) / len(t_list)))

    cost_stats = task_cluster_bootstrap_ci(task_rel_reductions, resamples=resamples, seed=seed + 1)
    agg_red_stats = task_cluster_ratio_reduction_ci(task_cost_pairs, resamples=resamples, seed=seed + 3)
    abs_stats = task_cluster_bootstrap_ci(task_abs_deltas, resamples=resamples, seed=seed + 2)
    cost_stats["aggregate_cost_reduction"] = agg_red_stats
    cost_stats["abs_delta_point"] = abs_stats["point"]
    cost_stats["cost_missing_or_invalid_records"] = cost_missing_or_invalid
    cost_stats["aggregate_cost_ratio"] = (
        (total_trt_cost / total_ctrl_cost) if total_ctrl_cost > 0 else None
    )
    # 遵循 publication_policy.json：sum(Y)==0 时 cost_per_resolved 必须记 None，禁止置 0
    cost_stats["cost_per_resolved_control"] = (
        (total_ctrl_cost / total_ctrl_resolved)
        if total_ctrl_resolved > 0 and cost_missing_or_invalid == 0
        else None
    )
    cost_stats["cost_per_resolved_treatment"] = (
        (total_trt_cost / total_trt_resolved)
        if total_trt_resolved > 0 and cost_missing_or_invalid == 0
        else None
    )

    # 机制归因（配对级正向模型调用减少作为分母；每对上限封顶在正向减少数内）
    paired_call_reduction_total = sum(
        max(0, int(r.control_model_calls) - int(r.treatment_model_calls)) for r in records
    )
    raw_omitted = sum(max(0, int(r.attributed_omitted_model_calls)) for r in records)
    raw_bound = sum(max(0, int(r.bound_omitted_model_calls)) for r in records)
    capped_omitted = sum(
        min(
            max(0, int(r.bound_omitted_model_calls)),
            max(0, int(r.control_model_calls) - int(r.treatment_model_calls)),
        )
        for r in records
    )
    paired_tail_saved_calls = sum(
        max(0, int(r.control_model_calls) - int(r.treatment_model_calls))
        for r in records
        if r.early_submit_or_abort_bound and r.bound_omitted_model_calls > 0
    )
    binding_rate = (raw_bound / raw_omitted) if raw_omitted > 0 else None
    auditable_share = (
        (capped_omitted / paired_call_reduction_total)
        if paired_call_reduction_total > 0
        else None
    )
    paired_tail_auditable_share = (
        (paired_tail_saved_calls / paired_call_reduction_total)
        if paired_call_reduction_total > 0
        else None
    )

    mechanism_reasons: list[str] = []
    active_share = paired_tail_auditable_share if use_tail_auditable_share else auditable_share
    if require_mechanism_gate:
        if raw_omitted < min_attributed_model_call_omissions:
            mechanism_reasons.append("INSUFFICIENT_ATTRIBUTED_OMISSIONS")
        if binding_rate is None or binding_rate < 1.0:
            mechanism_reasons.append("INCOMPLETE_EVIDENCE_BINDING")
        if active_share is None or active_share < min_auditable_share:
            mechanism_reasons.append("AUDITABLE_SHARE_BELOW_THRESHOLD")
    mechanism_pass = not mechanism_reasons

    # 样本与完整性检查
    sample_reasons: list[str] = []
    if n_tasks < min_independent_tasks:
        sample_reasons.append("INSUFFICIENT_INDEPENDENT_TASKS")
    if unresolved_eval_missing > 0:
        sample_reasons.append("MISSING_EVALUATION_RECORDS")
    if cost_missing_or_invalid > 0:
        sample_reasons.append("MISSING_OR_INVALID_COST_RECORDS")

    # 质量与费用数值判据
    quality_pass = (
        quality_stats["one_sided_95_low"] is not None
        and quality_stats["one_sided_95_low"] > non_inferiority_margin
        and unresolved_eval_missing == 0
    )
    primary_cost_obj = agg_red_stats if cost_estimand == "aggregate_ratio" else cost_stats
    cost_pass = (
        primary_cost_obj["ci_95_low"] is not None
        and primary_cost_obj["point"] is not None
        and primary_cost_obj["ci_95_low"] > cost_ci_low_threshold
        and primary_cost_obj["point"] >= cost_point_threshold
        and cost_missing_or_invalid == 0
    )

    all_reasons = list(safety_reasons) + list(sample_reasons) + list(mechanism_reasons)
    if not quality_pass:
        all_reasons.append("QUALITY_NON_INFERIORITY_NOT_MET")
    if not cost_pass:
        all_reasons.append("COST_REDUCTION_NOT_MET")

    if not safety_pass:
        verdict = "BLOCKED_SAFETY"
    elif sample_reasons:
        verdict = "INSUFFICIENT_EVIDENCE"
    elif quality_pass and cost_pass and mechanism_pass:
        verdict = "SUPPORTED"
    else:
        verdict = "NOT_SUPPORTED"

    return {
        "verdict": verdict,
        "reason_codes": list(dict.fromkeys(all_reasons)),
        "n_records": len(records),
        "n_independent_tasks": n_tasks,
        "gates": {
            "safety": {"pass": safety_pass, "reasons": safety_reasons},
            "quality_non_inferiority": {"pass": quality_pass, "margin": non_inferiority_margin},
            "cost_reduction": {
                "pass": cost_pass,
                "ci_low_threshold": cost_ci_low_threshold,
                "point_threshold": cost_point_threshold,
            },
            "mechanism_attribution": {
                "pass": mechanism_pass,
                "required": require_mechanism_gate,
                "reasons": mechanism_reasons,
            },
            "sample_completeness": {"pass": not sample_reasons, "reasons": sample_reasons},
        },
        "quality": quality_stats,
        "cost": cost_stats,
        "mechanism": {
            "paired_model_call_reduction_total": paired_call_reduction_total,
            "raw_attributed_omitted_model_calls": raw_omitted,
            "raw_bound_omitted_model_calls": raw_bound,
            "capped_auditable_omitted_model_calls": capped_omitted,
            "paired_tail_saved_model_calls": paired_tail_saved_calls,
            "omission_evidence_binding_rate": binding_rate,
            "auditable_share_of_paired_model_call_reduction": auditable_share,
            "paired_tail_auditable_share": paired_tail_auditable_share,
        },
        "safety": {
            "identity_invalid_total": identity_invalid_total,
            "regressed_total": regressed_total,
            "missing_tests_total": missing_tests_total,
            "skipped_tests_total": skipped_tests_total,
            "duplicate_tests_total": duplicate_tests_total,
            "invalid_evidence_reuse": invalid_reuse_total,
            "stale_evidence_detected": stale_evidence_total,
        },
    }


def evaluate_joint_paper_claims(
    *,
    django_b4_b5: Sequence[TaskPairRecord],
    django_fixed_order_b5: Sequence[TaskPairRecord] | None = None,
    sympy_b4_b5: Sequence[TaskPairRecord] | None = None,
    min_django_tasks: int = 30,
    min_sympy_tasks: int = 30,
    resamples: int = 2000,
    seed: int = 20261121,
) -> dict[str, Any]:
    """按预注册分层门禁顺序计算全论文强阳性联合裁决。"""
    main_res = evaluate_arm_pair_claim(
        django_b4_b5,
        min_independent_tasks=min_django_tasks,
        non_inferiority_margin=-0.05,
        cost_ci_low_threshold=0.05,
        cost_point_threshold=0.10,
        require_mechanism_gate=True,
        min_auditable_share=0.25,
        resamples=resamples,
        seed=seed,
    )
    fixed_res = (
        evaluate_arm_pair_claim(
            django_fixed_order_b5,
            min_independent_tasks=min_django_tasks,
            non_inferiority_margin=-0.05,
            cost_ci_low_threshold=0.0,
            cost_point_threshold=0.05,
            require_mechanism_gate=True,
            min_auditable_share=0.25,
            resamples=resamples,
            seed=seed + 100,
        )
        if django_fixed_order_b5 is not None
        else {"verdict": "INSUFFICIENT_EVIDENCE", "reason_codes": ["NOT_EXECUTED"]}
    )
    sympy_res = (
        evaluate_arm_pair_claim(
            sympy_b4_b5,
            min_independent_tasks=min_sympy_tasks,
            non_inferiority_margin=-0.05,
            cost_ci_low_threshold=0.0,
            cost_point_threshold=0.05,
            require_mechanism_gate=False,
            resamples=resamples,
            seed=seed + 200,
        )
        if sympy_b4_b5 is not None
        else {"verdict": "INSUFFICIENT_EVIDENCE", "reason_codes": ["NOT_EXECUTED"]}
    )

    if main_res["verdict"] == "BLOCKED_SAFETY":
        tier = "blocked"
    elif (
        main_res["verdict"] == "SUPPORTED"
        and fixed_res["verdict"] == "SUPPORTED"
        and sympy_res["verdict"] == "SUPPORTED"
    ):
        tier = "full_strong_positive"
    elif main_res["verdict"] == "SUPPORTED":
        tier = "django_strong_positive_only"
    else:
        tier = "engineering_signal_only"

    return {
        "strong_positive_tier": tier,
        "claims": {
            "django_main_b4_vs_b5": main_res,
            "django_strong_control_fixed_order_vs_b5": fixed_res,
            "sympy_cross_repo_b4_vs_b5": sympy_res,
        },
    }


def simulate_joint_power(
    *,
    n_tasks: int,
    repeats: int = 2,
    discordant_rate: float = 0.08,
    true_delta_r: float = 0.0,
    true_rel_cost_reduction: float = 0.17,
    cost_sd_within_task: float = 0.10,
    cost_sd_between_task: float = 0.14,
    non_inferiority_margin: float = -0.05,
    cost_ci_low_threshold: float = 0.05,
    cost_point_threshold: float = 0.10,
    n_trials: int = 400,
    boot_resamples: int = 400,
    seed: int = 20261121,
) -> dict[str, Any]:
    """蒙特卡洛模拟共同主要终点（质量非劣 + 实质降费）的边际与联合功效及置信区间覆盖。"""
    rng = random.Random(seed)
    p_c = max(0.0, min(1.0, (discordant_rate + true_delta_r) / 2.0))
    p_b = max(0.0, min(1.0, (discordant_rate - true_delta_r) / 2.0))

    q_pass = 0
    c_pass = 0
    joint_pass = 0
    q_covered = 0
    c_covered = 0
    for t in range(n_trials):
        task_dr = []
        task_cr = []
        for _ in range(n_tasks):
            task_effect = rng.gauss(true_rel_cost_reduction, cost_sd_between_task)
            dr_sum = 0.0
            cr_sum = 0.0
            for _ in range(repeats):
                u = rng.random()
                if u < p_c:
                    dr_sum += 1.0
                elif u < p_c + p_b:
                    dr_sum -= 1.0
                cr_sum += task_effect + rng.gauss(0.0, cost_sd_within_task)
            task_dr.append(dr_sum / repeats)
            task_cr.append(cr_sum / repeats)
        q_ci = task_cluster_bootstrap_ci(task_dr, resamples=boot_resamples, seed=seed + t * 3)
        c_ci = task_cluster_bootstrap_ci(task_cr, resamples=boot_resamples, seed=seed + t * 3 + 1)
        qp = q_ci["one_sided_95_low"] > non_inferiority_margin
        cp = c_ci["ci_95_low"] > cost_ci_low_threshold and c_ci["point"] >= cost_point_threshold
        q_pass += int(qp)
        c_pass += int(cp)
        joint_pass += int(qp and cp)
        if q_ci["one_sided_95_low"] <= true_delta_r:
            q_covered += 1
        if c_ci["ci_95_low"] <= true_rel_cost_reduction <= c_ci["ci_95_high"]:
            c_covered += 1

    return {
        "n_tasks": n_tasks,
        "repeats": repeats,
        "n_trials": n_trials,
        "assumptions": {
            "discordant_rate": discordant_rate,
            "true_delta_r": true_delta_r,
            "true_rel_cost_reduction": true_rel_cost_reduction,
            "cost_sd_between_task": cost_sd_between_task,
            "cost_sd_within_task": cost_sd_within_task,
        },
        "power_quality_non_inferiority": q_pass / n_trials,
        "power_cost_reduction": c_pass / n_trials,
        "power_joint_co_primary": joint_pass / n_trials,
        "empirical_coverage_quality_one_sided_95": q_covered / n_trials,
        "empirical_coverage_cost_two_sided_95": c_covered / n_trials,
    }
