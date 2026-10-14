#!/usr/bin/env bash
set -euo pipefail

# ===== 需要修改的三个路径 =====
JSON_FILE="/root/planner/HDP-nuplan/hdp_nuplan/data_process/refine_data/refine_rejected_scenes_2.json"        # 文件列表 json
SRC_DIR="/root/autodl-tmp/preprocess_refine"       # .npz 文件当前所在目录
DEST_DIR="/root/planner/HDP-nuplan/hdp_nuplan/data_process/refine_data/npz"   # 目标固定路径
# ==============================

# 前置检查
if [[ ! -f "$JSON_FILE" ]]; then
    echo "错误：JSON 文件不存在: $JSON_FILE" >&2
    exit 1
fi

if [[ ! -d "$SRC_DIR" ]]; then
    echo "错误：源目录不存在: $SRC_DIR" >&2
    exit 1
fi

# 解析 json 得到文件名列表（优先 jq，没有则用 python3）
if command -v jq >/dev/null 2>&1; then
    mapfile -t FILES < <(jq -r '.[]' "$JSON_FILE")
elif command -v python3 >/dev/null 2>&1; then
    mapfile -t FILES < <(python3 -c '
import json, sys
with open(sys.argv[1]) as f:
    for name in json.load(f):
        print(name)
' "$JSON_FILE")
else
    echo "错误：需要安装 jq 或 python3 来解析 JSON（sudo apt install jq）" >&2
    exit 1
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "错误：JSON 中没有文件名" >&2
    exit 1
fi

mkdir -p "$DEST_DIR"

total=${#FILES[@]}
copied=0
skipped=0
missing=0

for f in "${FILES[@]}"; do
    src="$SRC_DIR/$f"
    dst="$DEST_DIR/$f"

    if [[ ! -f "$src" ]]; then
        echo "[缺失] $f"
        ((missing++)) || true
        continue
    fi

    # 已存在且内容一致则跳过，便于重复运行
    if [[ -f "$dst" ]] && cmp -s "$src" "$dst"; then
        ((skipped++)) || true
        continue
    fi

    cp -p "$src" "$dst"
    ((copied++)) || true
done

echo "----------------------------------------"
echo "总计: $total | 新复制: $copied | 跳过(已存在): $skipped | 缺失: $missing"
echo "目标目录: $DEST_DIR"

[[ $missing -eq 0 ]] || exit 2