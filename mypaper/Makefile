# mypaper —— 实验数据治理与研究系统
#
# 用法：cd mypaper && make <target>
#
# 约定：
#   - 每个 target 都保留真实退出码，不使用 `-` 前缀吞错。
#   - 默认 target 全部离线运行；需要联网的只有 fetch-images，且必须显式 --explicit。
#   - 本项目关闭 AUTO_COMMIT / AUTO_REFRESH：没有 autofix-dirty、autofix-contract
#     这类「让门禁转绿」的 target。脏工作区一律阻塞，由人工处理。

PYTHON ?= python
DATACTL = $(PYTHON) -m experiments.tools.datactl

.DEFAULT_GOAL := help
.PHONY: help check schema-validate runs-verify registry-build registry-export \
        all test test-verbose gates data-gates provenance-verify validate-schemas \
        ledger-stats policy-mirror preflight fetch-images clean-report

help: ## 显示可用 target
	@echo "mypaper Makefile targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------
# W1 出口判据
# ---------------------------------------------------------------------------
schema-validate: ## W1 出口判据：全量 schema / catalog / policy 校验
	$(DATACTL) schema validate

# ---------------------------------------------------------------------------
# W2 出口判据
# ---------------------------------------------------------------------------
all: ## W2 出口判据：datactl 全量（离线）
	$(DATACTL) all

# ---------------------------------------------------------------------------
# 分步门禁
# ---------------------------------------------------------------------------
runs-verify: ## RUN bundle 完整性与篡改检查
	$(DATACTL) runs verify

registry-build: ## 增量 merge 生成 result_registry.jsonl（生成物，禁止手改）
	$(DATACTL) registry build

registry-export: ## 从注册表导出 result_master.csv（禁止手改）
	$(DATACTL) registry export-csv

validate-schemas: ## validate-schemas 的别名
	$(DATACTL) schema validate

gates: ## 继承硬门禁 + 本论文特有硬门禁（含 RUN 级）
	$(DATACTL) gate check
	$(DATACTL) data-gates

data-gates: ## 仅本论文特有硬门禁
	$(DATACTL) data-gates

provenance-verify: ## 图表 / 表格 provenance sidecar 校验
	$(DATACTL) provenance verify

# CONTRACT=<相对 code_root 的路径>  例：make preflight CONTRACT=experiments/contracts/EXP-xxx.json GATES=G0,G1,G2,G3,G4,G5
preflight: ## 正式 RUN 前分级门禁（需显式给 CONTRACT，可选 GATES=G0..G5）
	@test -n "$(CONTRACT)" || (echo "用法: make preflight CONTRACT=<path> [GATES=G0,G1]" && exit 2)
	$(DATACTL) preflight --contract $(CONTRACT) --gates $(or $(GATES),G0)

# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
test: ## 运行全部单测（含篡改测试）
	$(PYTHON) -m unittest discover -s tests -t . -b

test-verbose: ## 运行全部单测（详细输出）
	$(PYTHON) -m unittest discover -s tests -t . -v

# ---------------------------------------------------------------------------
# 一键自检
# ---------------------------------------------------------------------------
check: schema-validate runs-verify registry-build registry-export test \
        gates stress value-matrix provenance-verify ## 一键自检（离线）
	@echo ""
	@echo "check: PASS"

# ---------------------------------------------------------------------------
# 治理
# ---------------------------------------------------------------------------
ledger-stats: ## 根因台账统计（W8 起）
	$(DATACTL) governance ledger-stats

stress: ## 8 项压力场景门禁（方案 §7.2）
	$(DATACTL) gate stress

value-matrix: ## 五消费者对账（abstract/results/conclusion/figure/table）
	$(DATACTL) audit value-matrix

publication-status: ## 论文可发表性总览（不进入 check：它判定的是「能不能投稿」）
	$(DATACTL) publication status

policy-mirror: ## 校验 publication_policy 的 YAML 镜像与 JSON 权威一致
	$(PYTHON) scripts/check_policy_mirror.py --check

# ---------------------------------------------------------------------------
# 唯一允许联网的 target
# ---------------------------------------------------------------------------
fetch-images: ## 预取镜像（唯一联网操作，必须显式 --explicit）
	@echo "警告：这是本项目唯一允许联网的 target。"
	@echo "默认校验（datactl all / make check）不联网，镜像缺失一律阻塞而非自动拉取。"
	bash scripts/fetch_images.sh --explicit

.PHONY: native-run native-pair
native-run: ## 原生生成单臂工程验证（显式联网）：CONFIG=<path> OUTPUT=<new-directory>
	$(PYTHON) -m experiments.runner.native_execution --config "$(CONFIG)" --output "$(OUTPUT)"

native-pair: ## 原生 B4/B5 配对工程验证（显式联网）：B4_CONFIG/B5_CONFIG/OUTPUT
	$(PYTHON) -m experiments.runner.native_pair --b4-config "$(B4_CONFIG)" --b5-config "$(B5_CONFIG)" --output "$(OUTPUT)"

clean-report: ## 清理临时报告（不触碰 registry / RUN / raw）
	rm -f reports/*.tmp.json
