#!/usr/bin/env bash
# 解压仓库中以 gzip 存放的模型文件（*.dae.gz -> *.dae）
# 用法: bash setup_meshes.sh （可重复执行，已解压的文件会自动跳过）
set -eu
cd "$(dirname "$0")"

n=0
while IFS= read -r -d '' gz; do
  target="${gz%.gz}"
  if [ -f "$target" ]; then
    echo "[skip] $target 已存在"
    continue
  fi
  echo "[extract] $target"
  if ! gunzip -c "$gz" > "$target"; then
    rm -f "$target"
    exit 1
  fi
  n=$((n + 1))
done < <(find . -path ./.git -prune -o -name '*.dae.gz' -print0 | sort -z)

echo "完成，本次解压 $n 个文件。"