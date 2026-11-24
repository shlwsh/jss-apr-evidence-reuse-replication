#!/usr/bin/env bash
# 镜像预取 —— 本项目唯一允许联网的脚本。
#
# 铁律：datactl 默认校验（make check / datactl all）不联网。
# 镜像缺失一律让 G3 门禁阻塞，而不是自动 docker pull。
# 本脚本必须显式 --explicit，防止被 CI 或 Agent 顺手调用。
#
# 退出码：0 全部就绪 / 2 有镜像不可得 / 3 工具错误 / 4 用法错误

set -euo pipefail

EXPLICIT=0
DRY_RUN=0

for arg in "$@"; do
    case "$arg" in
        --explicit) EXPLICIT=1 ;;
        --dry-run)  DRY_RUN=1 ;;
        -h|--help)
            grep '^#' "$0" | head -16
            exit 0
            ;;
        *)
            echo "未知参数：$arg" >&2
            exit 4
            ;;
    esac
done

if [[ "$EXPLICIT" -ne 1 ]]; then
    echo "拒绝执行：预取镜像会访问网络，必须显式加 --explicit。" >&2
    echo "默认校验路径禁止联网；镜像缺失应由 G3 门禁阻塞。" >&2
    exit 4
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "DRY RUN —— 需按 digest 预取的镜像以 contracts/*.json 为准（不实际拉取）"
    exit 0
fi

echo "开始预取镜像（按 digest，禁止使用 :latest 标签）..."

IMAGES=$(python scripts/list_required_images.py)
COUNT=$(printf '%s' "$IMAGES" | grep -c . || true)

if [[ "$COUNT" -eq 0 ]]; then
    echo "无实验合同，跳过预取。合同在 P0 阶段创建，镜像 digest 随合同冻结。"
    exit 0
fi

MISSING=0
while IFS= read -r digest; do
    if [[ -z "$digest" ]]; then continue; fi
    if docker image inspect "$digest" >/dev/null 2>&1; then
        echo "  ok       $digest"
    else
        echo "  MISSING  $digest"
        MISSING=$((MISSING + 1))
    fi
done <<< "$IMAGES"

if [[ "$MISSING" -gt 0 ]]; then
    echo "有 ${MISSING} 个镜像不在本地。" >&2
    echo "请手动 docker pull 后重试，或在 G3 门禁中如实标记缺失。" >&2
    echo "禁止为了让门禁转绿而使用 :latest 替代。" >&2
    exit 2
fi

echo "全部镜像就绪。"