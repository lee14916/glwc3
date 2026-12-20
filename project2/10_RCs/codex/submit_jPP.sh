#!/usr/bin/env bash
# Submit the small jPP control in a fresh attempt directory under configuration 1729.
set -euo pipefail
umask 002
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exe="$HOME/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200/plegma/codes_by_Yan/jPP"
[[ -x "$exe" ]] || { echo "Compile jPP first: $exe" >&2; exit 1; }
root=/onyx/qdata/cy22yl1/project/10_RCs/_tests/jPP/cB4.060.12/run/1729
mkdir -p "$root"
out="$root/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
job_id="$(sbatch --parsable --chdir="$out" \
  --output="$out/log_%j.out" --error="$out/log_%j.err" "$project/test_jPP.sbatch" "$out")"
printf 'Submitted jPP %s\nRun directory: %s\n' "${job_id%%;*}" "$out"
