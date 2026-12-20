#!/usr/bin/env bash
#SBATCH --job-name=RCs-C32-B200
#SBATCH --account=qcd
#SBATCH --partition=b200
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00

# Submit with submit_cC32.sh. Each task runs one configuration at all listed momenta.
# Production uses the array index as the configuration number. The test uses 0300.

set -euo pipefail
umask 002
[[ -n "${SLURM_JOB_ID:-}" && $# == 3 ]] || { echo 'Run using submit_cC32.sh.' >&2; exit 2; }
mode="$1"
momenta="$2"
variant="$3"
if [[ "$mode" == production ]]; then
  printf -v configuration '%04d' "${SLURM_ARRAY_TASK_ID:?Missing configuration array index}"
  cd "$configuration"
else
  configuration=0300
fi
out="$PWD"
data="$out"
trap 'rc=$?; if ((rc)); then printf "Job %s failed, configuration %s, exit %s\n" "$SLURM_JOB_ID" "$configuration" "$rc" >&2; fi' EXIT
printf 'Starting %s job %s on %s at %s\n' "$mode" "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)"

plegma="$HOME/workspace/PLEGMA"
source "$plegma/scripts/env-b200.sh"
case "$variant" in
  texture) build="$plegma/build/plegma-hip_compile_Yan-b200" ;;
  notexture)
    build="$plegma/build/plegma-hip_compile_Yan-b200-notexture"
    # Reuse one cache across jobs of this variant, without mixing access timings.
    export QUDA_RESOURCE_PATH="$plegma/tunecache/b200-notexture"
    ;;
  *) echo "Unknown build variant: $variant" >&2; exit 2;;
esac
exe="$build/plegma/codes_by_Yan/Zfac"
gauge="/onyx/qdata/gspanoudes/confs_nf4/nonsinglet/cC32/mu0p0050/conf_lgfix.$configuration"

[[ -x "$exe" ]] || { echo 'Executable is missing.' >&2; exit 1; }
[[ -r "$gauge" && -r "$momenta" ]] || { echo 'Gauge or momentum input is unreadable.' >&2; exit 1; }
nsrc="$(wc -l < "$momenta")"
(( nsrc > 0 )) || { echo "Empty momentum list: $momenta" >&2; exit 1; }
mkdir -p "$QUDA_RESOURCE_PATH"
# Use the validated runtime: pool disabled, connection count at CUDA's default.
unset CUDA_DEVICE_MAX_CONNECTIONS
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
unset QUDA_ENABLE_DSLASH_COARSE_POLICY
unset QUDA_ENABLE_P2P QUDA_ENABLE_GDR
unset CUDA_LAUNCH_BLOCKING CUDA_DEVICE_MAX_COPY_CONNECTIONS
export QUDA_ENABLE_TUNING=1
export QUDA_TUNE_VERSION_CHECK=1
export QUDA_REORDER_LOCATION=GPU
export OMP_NUM_THREADS=1
printf 'CUDA_DEVICE_MAX_CONNECTIONS=%s; QUDA_ENABLE_DEVICE_MEMORY_POOL=%s\n' \
  "${CUDA_DEVICE_MAX_CONNECTIONS-unset (CUDA default)}" "${QUDA_ENABLE_DEVICE_MEMORY_POOL-unset (QUDA default: enabled)}"
printf 'QUDA_ENABLE_DSLASH_COARSE_POLICY=%s; QUDA_ENABLE_P2P=%s; QUDA_ENABLE_GDR=%s\n' \
  "${QUDA_ENABLE_DSLASH_COARSE_POLICY-unset}" "${QUDA_ENABLE_P2P-unset}" "${QUDA_ENABLE_GDR-unset}"
printf 'Executable: %s\nGauge: %s\nMomenta (%s): %s\nRun directory: %s\nShared cache: %s\n' \
  "$exe" "$gauge" "$nsrc" "$momenta" "$out" "$QUDA_RESOURCE_PATH"
printf 'PLEGMA build variant: %s\n' "$variant"
grep '^PLEGMA_TEXTURE:BOOL=' "$build/CMakeCache.txt"
if [[ "$variant" == notexture ]] && ! grep -q '^PLEGMA_TEXTURE:BOOL=OFF$' "$build/CMakeCache.txt"; then
  echo 'The direct-array comparison requires PLEGMA_TEXTURE=OFF.' >&2
  exit 1
fi
printf 'CUDA_VISIBLE_DEVICES=%s; OMP_NUM_THREADS=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}" "$OMP_NUM_THREADS"
sha256sum "$exe" "$plegma/plegma/plegma/codes_by_Yan/Zfac.cpp" "$momenta"
sha256sum "$plegma/plegma/lib/PLEGMA_Field.cu" \
  "$plegma/plegma/lib/kernels/PLEGMA_threep_local.cu" \
  "$plegma/plegma/lib/kernels/PLEGMA_threep_oneD.cu"
git -C "$plegma/plegma" rev-parse HEAD
module list
nvidia-smi
dependencies="$(ldd "$exe")"
printf '%s\n' "$dependencies"
if [[ "$dependencies" == *'not found'* || "$dependencies" == *'/stubs/'* ]]; then
  echo 'GPU driver or another runtime library is missing, or a CUDA stub was selected.' >&2
  exit 1
fi
# dims are LOCAL dimensions: one rank holds the entire 32^3 x 64 lattice.
# Native source uses the +0.5 temporal shift, so keep antiperiodic time BC.
# Explicit mass normalization matches the inspected source default; the old log
# does not independently record that option. Three-derivative stencils are disabled.
# Keep the historical CGNE/no-multigrid setup for this comparison.
if [[ "$mode" == production ]]; then
  data="$out/raw"
  mkdir "$data" || { echo "Move the existing raw directory aside before retrying $configuration." >&2; exit 1; }
fi
cd "$data"
set +e
mpirun -np 1 --map-by slot:PE=16 --bind-to core "$exe" \
  --procs 1 1 1 1 --dims 32 32 32 64 \
  --verbosity 1 --load-gauge "$gauge" \
  --nsrc "$nsrc" --src-filename "$momenta" \
  --boundary-condition antiperiodic --output-path "$data/" \
  --Q-dslash-type twisted-clover --Q-kappa 0.13867350 \
  --Q-mu 0.0050 --Q-csw 1.6452 \
  --Q-prec double --Q-prec-sloppy single \
  --Q-recon 18 --Q-recon-sloppy 18 \
  --Q-inv-type cgne --Q-niter 50000 --Q-tol 1e-9 \
  --Q-use-mg false --Q-matpc even-even --Q-mass-normalization mass \
  --enable-2D false --enable-3D false
run_rc=$?
set -e
printf 'MPI exit: %s; checking numerical output.\n' "$run_rc"

while read -r px py pz pt; do
  tag="px${px}py${py}pz${pz}pt${pt}_conf_$configuration"
  for file in "GpropMom_$tag.dat" "Vloc_$tag.h5" "VoneD_$tag.h5"; do
    [[ -s "$file" ]] || { echo "Expected output missing or empty: $data/$file" >&2; exit 1; }
  done
done < "$momenta"
if [[ "$mode" == production ]]; then
  (( run_rc == 0 )) || exit "$run_rc"
  touch "$out/flagFinish"
  printf 'Completed configuration %s at %s\n' "$configuration" "$(date -Is)"
  exit 0
fi

# Compare the one-momentum test with the validated native and historical data.
PYTHONDONTWRITEBYTECODE=1 "$HOME/workspace/.venv/bin/python" - <<'PY'
import h5py
import importlib.util
import json
from pathlib import Path
import numpy as np

tag = "px4py4pz4pt11_conf_0300"
prop = np.loadtxt("GpropMom_" + tag + ".dat")[:, 5:7]
valid = bool(np.isfinite(prop).all() and np.linalg.norm(prop) > 0)
report = {'propagator_finite_nonzero': valid, 'vertices': {}}
# Last validated native output, before the Yan-style source rewrite.
baseline = Path('/onyx/qdata/cy22yl1/project/10_RCs/_tests/cC32_0300/job_401586')
for prefix, group in [("Vloc", "Local"), ("VoneD", "OneD")]:
    with h5py.File(prefix + "_" + tag + ".h5", "r") as f:
        data = f["/sx00sy00sz00st00/" + group + "/threep"][()]
    with h5py.File(baseline / (prefix + "_" + tag + ".h5"), "r") as f:
        previous = f["/sx00sy00sz00st00/" + group + "/threep"][()]
    assert data.shape == previous.shape
    norm = np.linalg.norm(data.ravel())
    relative = float(np.linalg.norm(data-previous)/np.linalg.norm(previous))
    ok = bool(np.isfinite(data).all() and np.isfinite(norm) and norm > 0)
    agrees = bool(np.isfinite(relative) and relative < 1e-7)
    valid = valid and ok and agrees
    report['vertices'][prefix] = {'finite_nonzero': ok, 'norm': float(norm),
                                  'max_absolute': float(np.max(np.abs(data))),
                                  'relative_difference_from_validated_native_output': relative,
                                  'arrays_exactly_equal_to_validated_native_output': bool(np.array_equal(data, previous)),
                                  'agrees_with_validated_native_output': agrees}
report['validated_native_reference'] = str(baseline)
reference = Path('/onyx/qdata/gspanoudes/Local_operators/Renormalization/cC32/vertex_functions/musea_050/muval_050')
table = np.loadtxt('GpropMom_' + tag + '.dat')
old_table = np.loadtxt(reference / ('GpropMom_' + tag + '.dat'))
np.testing.assert_array_equal(table[:, :5], old_table[:, :5])
new = (prop[:, 0] + 1j * prop[:, 1]).reshape(4, 4, 3, 3)
old = (old_table[:, 5] + 1j * old_table[:, 6]).reshape(4, 4, 3, 3)
spec = importlib.util.spec_from_file_location('converter', Path.home() / 'workspace/PLEGMA/scripts/convert-native-zfac.py')
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)
a, b, _, _ = converter.maps('master')
converted = np.einsum('ik,klcd,lj->ijcd', a, new, b)
report['propagator_relative_difference_from_historical_after_conversion'] = float(np.linalg.norm(converted-old)/np.linalg.norm(old))
old_native = np.einsum('ik,klcd,lj->ijcd', a.conj().T, old, b.conj().T)
new_matrix = new.transpose(0, 2, 1, 3).reshape(12, 12)
old_matrix = old_native.transpose(0, 2, 1, 3).reshape(12, 12)
column_errors = np.linalg.norm(new_matrix-old_matrix, axis=0)/np.linalg.norm(old_matrix, axis=0)
report['propagator_native_source_column_relative_errors'] = column_errors.tolist()
report['propagator_historical_relative_tolerance'] = 1e-7
report['propagator_agrees_with_historical'] = bool(np.all(column_errors < 1e-7))
valid = valid and report['propagator_agrees_with_historical']
text = json.dumps(report, indent=2) + '\n'
Path('checks.json').write_text(text)
print(text, flush=True)
if not valid:
    raise SystemExit('Numerical output or historical propagator comparison failed; inspect checks.json')
PY
printf 'NUMERICAL CHECKS COMPLETE: job %s; MPI exit %s; end %s\nOutput: %s\n' "$SLURM_JOB_ID" "$run_rc" "$(date -Is)" "$out"
exit "$run_rc"
