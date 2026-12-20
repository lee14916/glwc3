#!/usr/bin/env bash
#SBATCH --job-name=Yan-jPP-B12
#SBATCH --account=qcd
#SBATCH --partition=b200
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00

# Submit: bash ~/workspace/glwc3/project2/10_RCs/codex/submit_jPP.sh
# jPP: all 24 source times, LL/SL/SS, four flavors, 16 insertions.
# One zero momentum and one APE/Gaussian step keep this a small control run.
set -euo pipefail
umask 002
[[ -n "${SLURM_JOB_ID:-}" && $# == 1 && "$PWD" -ef "$1" ]] || { echo 'Submit using submit_jPP.sh.' >&2; exit 2; }
trap 'rc=$?; if ((rc)); then printf "jPP TEST FAILED: job %s exit %s\n" "$SLURM_JOB_ID" "$rc" >&2; fi' EXIT
plegma="$HOME/workspace/PLEGMA"
project="$HOME/workspace/glwc3/project2/10_RCs/codex"
source "$plegma/scripts/env-b200.sh"
exe="$plegma/build/plegma-hip_compile_Yan-b200/plegma/codes_by_Yan/jPP"
gauge=/onyx/qdata/gspanoudes/confs_nf4/high_statistical_gauge_fixed_ensembles/cB4.060.12/r2/conf_lgfix.1729
momenta="$project/data_aux/test_jPP_zero_momenta.txt"
[[ -x "$exe" && -r "$gauge" && -r "$momenta" ]] || exit 1
mkdir -p "$QUDA_RESOURCE_PATH"
# Group runtime baseline; this test has no inter-rank GPU communication.
export CUDA_DEVICE_MAX_CONNECTIONS=1
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export QUDA_ENABLE_DSLASH_COARSE_POLICY=0
export QUDA_ENABLE_P2P=0
export QUDA_ENABLE_GDR=0
export QUDA_ENABLE_TUNING=1
export QUDA_TUNE_VERSION_CHECK=1
export QUDA_REORDER_LOCATION=GPU
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
ulimit -s unlimited
printf 'CUDA_DEVICE_MAX_CONNECTIONS=%s; QUDA_ENABLE_DEVICE_MEMORY_POOL=%s\n' \
  "$CUDA_DEVICE_MAX_CONNECTIONS" "$QUDA_ENABLE_DEVICE_MEMORY_POOL"
printf 'QUDA_ENABLE_DSLASH_COARSE_POLICY=%s; QUDA_ENABLE_P2P=%s; QUDA_ENABLE_GDR=%s; OMP_NUM_THREADS=%s\n' \
  "$QUDA_ENABLE_DSLASH_COARSE_POLICY" "$QUDA_ENABLE_P2P" "$QUDA_ENABLE_GDR" "$OMP_NUM_THREADS"
printf 'jPP job %s on %s at %s\nShared cache: %s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)" "$QUDA_RESOURCE_PATH"
printf 'Gauge: %s\nMomenta: %s\nExecutable: %s\nRun directory: %s\n' "$gauge" "$momenta" "$exe" "$PWD"
sha256sum "$exe" "$plegma/plegma/plegma/codes_by_Yan/jPP.cpp" "$momenta"
module list
nvidia-smi
dependencies="$(ldd "$exe")"
printf '%s\n' "$dependencies"
if [[ "$dependencies" == *'not found'* || "$dependencies" == *'/stubs/'* ]]; then exit 1; fi
set +e
mpirun -np 1 --map-by slot:PE=16 --bind-to core "$exe" \
  --procs 1 1 1 1 --dims 12 12 12 24 --verbosity 1 \
  --load-gauge "$gauge" --flagFinish flagFinish --seed_stoc 31729 \
  --confnumber 1729 --outdiagramPrefix Diagram \
  --momlistthreept-filename "$momenta" \
  --nsmear-APE 1 --alpha-APE 0.5 --nsmear-gauss 1 --alpha-gauss 0.2 \
  --Q-dslash-type twisted-clover --Q-kappa 0.1393050 --Q-mu 0.0060 --Q-csw 1.6900 \
  --Q-prec double --Q-prec-sloppy single --Q-prec-precondition single \
  --Q-recon 18 --Q-recon-sloppy 18 --Q-recon-precondition 18 \
  --Q-inv-type cgne --Q-niter 50000 --Q-tol 1e-9 --Q-use-mg false \
  --Q-solve-type direct-pc --Q-matpc even-even --Q-mass-normalization mass
run_rc=$?
set -e
printf 'jPP MPI exit: %s\n' "$run_rc"
PYTHONDONTWRITEBYTECODE=1 "$HOME/workspace/.venv/bin/python" - <<'PY'
import json
from pathlib import Path
import h5py
import numpy as np

files = sorted(Path('.').glob('Diagram_1729_jPP*.h5'))
if not files:
    raise SystemExit('No jPP HDF5 output found')
checks = []
for path in files:
    with h5py.File(path, 'r') as f:
        def inspect(name, obj):
            if isinstance(obj, h5py.Dataset) and '/PhiPhi/' in name and name.endswith('/i_gi=0'):
                a = obj[()]
                checks.append({'dataset': name, 'shape': list(a.shape),
                               'finite': bool(np.isfinite(a).all()),
                               'max_absolute': float(np.max(np.abs(a)))})
        f.visititems(inspect)
report = {'files': [str(p) for p in files], 'finish_flag': Path('flagFinish').is_file(),
          'correlator_datasets': len(checks), 'expected_correlator_datasets': 24*3*4,
          'all_finite': bool(checks) and all(c['finite'] for c in checks),
          'all_nonzero': bool(checks) and all(c['max_absolute'] > 0 for c in checks),
          'all_shapes_correct': bool(checks) and all(c['shape'] == [24, 1, 16, 2] for c in checks),
          'datasets': checks}
Path('checks.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k != 'datasets'}, indent=2), flush=True)
if not (report['finish_flag'] and len(checks) == 24*3*4 and report['all_finite'] and report['all_nonzero'] and report['all_shapes_correct']):
    raise SystemExit('jPP output validation failed; inspect checks.json')
PY
printf 'jPP CHECKS COMPLETE: job %s; MPI exit %s; %s\n' "$SLURM_JOB_ID" "$run_rc" "$(date -Is)"
exit "$run_rc"
