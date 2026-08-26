#!/usr/bin/env bash
set -euo pipefail

owner="${1:-brios-polimi}"
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
workspace_dir="$(cd "${repo_dir}/.." && pwd -P)"

gh auth status --hostname github.com >/dev/null

repo_exists() {
  gh repo view "$1" >/dev/null 2>&1
}

rename_if_needed() {
  local old_name="$1"
  local new_name="$2"
  if repo_exists "${owner}/${new_name}"; then
    return
  fi
  if ! repo_exists "${owner}/${old_name}"; then
    echo "Neither ${owner}/${old_name} nor ${owner}/${new_name} exists" >&2
    return 1
  fi
  gh repo rename "${new_name}" --repo "${owner}/${old_name}" --yes
}

visibility_source="${owner}/hls4ml_pipeline"
if repo_exists "${owner}/wa-hls4ml-ingest"; then
  visibility_source="${owner}/wa-hls4ml-ingest"
fi
visibility="$(gh api "repos/${visibility_source}" --jq .visibility)"

rename_if_needed hls4ml_pipeline wa-hls4ml-ingest
rename_if_needed ll-hls4ml hls-surrogate-lab

if ! repo_exists "${owner}/hls-ir-graph"; then
  gh repo create "${owner}/hls-ir-graph" \
    "--${visibility}" \
    --description "Backend-aware HLS project to LLVM and enriched ProGraML graphs"
fi

for repository in hls-ir-graph wa-hls4ml-ingest hls-surrogate-lab; do
  git -C "${workspace_dir}/${repository}" push --set-upstream origin main
done
