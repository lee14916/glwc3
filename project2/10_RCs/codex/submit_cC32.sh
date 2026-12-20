#!/usr/bin/env bash
# Submit the one-momentum test (default) or one production array task per configuration.
# Usage: bash submit_cC32.sh [test|notexture|production [configuration-list]]
set -euo pipefail
umask 002
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
run_root=/onyx/qdata/cy22yl1/project/10_RCs
case_dir=cC32/musea_050/muval_050
batch="$script_dir/run_cC32.sbatch"
mode="${1:-test}"
variant=texture
build=plegma-hip_compile_Yan-b200
case "$mode" in
    test|texture|production) ;;
    notexture) variant=notexture; build+=-notexture ;;
    *) echo 'Use: submit_cC32.sh [test|notexture|production [configuration-list]]' >&2; exit 2 ;;
esac
[[ -x "$HOME/workspace/PLEGMA/build/$build/plegma/codes_by_Yan/Zfac" ]] || { echo "Executable missing in $build" >&2; exit 1; }

if [[ "$mode" == production ]]; then
    (( $# <= 2 )) || { echo 'Supply at most one configuration list.' >&2; exit 2; }
    list="${2:-$script_dir/data_aux/cC32_configurations.txt}"
    run="$run_root/$case_dir/run"
    mapfile -t configurations < "$list"
    (( ${#configurations[@]} )) || { echo "Empty configuration list: $list" >&2; exit 1; }
    task_ids=()
    directories=()
    for configuration in "${configurations[@]}"; do
        configuration="${configuration%$'\r'}"
        # Cyclone's current Slurm array indices run from 0 to 1000.
        if [[ ! "$configuration" =~ ^[0-9]{4}$ ]] || (( 10#$configuration > 1000 )); then
            echo "Expected a four-digit configuration ID up to 1000: $configuration" >&2
            exit 1
        fi
        gauge="/onyx/qdata/gspanoudes/confs_nf4/nonsinglet/cC32/mu0p0050/conf_lgfix.$configuration"
        [[ -r "$gauge" ]] || { echo "Unreadable gauge file: $gauge" >&2; exit 1; }
        if [[ -e "$run/$configuration/raw" || -e "$run/$configuration/flagFinish" ]]; then
            echo "Output already exists in $run/$configuration. Select configurations to run or move that directory aside." >&2
            exit 1
        fi
        task_ids+=("$((10#$configuration))")
        directories+=("$run/$configuration")
    done
    mkdir -p "${directories[@]}"
    array="$(IFS=,; echo "${task_ids[*]}")"
    job_id="$(sbatch --parsable --array="$array" --time=04:30:00 --chdir="$run" \
        --output="$run/%04a/log_%j.out" --error="$run/%04a/log_%j.err" \
        "$batch" production "$script_dir/data_aux/cC32_momenta.txt" "$variant")"
    out="$run"
else
    (( $# <= 1 )) || { echo 'The test expects no configuration list.' >&2; exit 2; }
    parent="$run_root/_tests/$case_dir/run/0300"
    mkdir -p "$parent"
    out="$parent/${variant}_$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir "$out"
    job_id="$(sbatch --parsable --chdir="$out" \
        --output="$out/log_%j.out" --error="$out/log_%j.err" \
        "$batch" test "$script_dir/data_aux/test_cC32_momenta.txt" "$variant")"
fi
printf 'Submitted %s %s\nRun directory: %s\n' "$mode" "${job_id%%;*}" "$out"
