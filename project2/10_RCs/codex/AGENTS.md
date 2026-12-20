# RCs: Codex working conventions

## Current Cyclone PLEGMA build targets

- Yan's sources live in `plegma/codes_by_Yan/` in the PLEGMA checkout. The
  corresponding executables live in `plegma/codes_by_Yan/` in the build tree.
- Build with `make -C ~/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200 Zfac jPP`.
  Target names use the source basenames. The `Yan_*` names in older run notes
  refer to builds from before the move.
- `Zfac_original` builds PLEGMA's original `plegma/Zfac` executable. `Zfac`
  builds Yan's `plegma/codes_by_Yan/Zfac` executable.

## One-loop table-generator search, 2026-11-06

- User specifically requested the perturbative calculation itself, not the
  m2 routines that apply its tabulated corrections. Generator NOT located.
- Correction: the original supplied materials ALREADY include the one-loop
  qprop/qbilinears/D/DD/DDD and EMT tables locally under
  renormalization_handover/materials/artifacts/. Their contents are numerical
  tables, not the code generating them. The previous absence statement concerned
  the inspected Renormalization source tree, not all handover materials.
- Table imports point to /run/media/gregoris/VERBATIM HD/LQCD/
  Nonperturbative_renormalization/lattice/GFs/ followed by
  qprop_Infinite_Volume_MASTER/artifacts/ and qbilinears*_Infinite_Volume_MASTER*/artifacts/.
  Parent directories are a lead for requesting source, NOT a verified generator
  location. /run/media/gregoris is not mounted on Cyclone.
- Additional bounded name search: 465 readable neighboring home/qdata folders
  and 57 private PLEGMA/archive source folders, no matching generator paths.
  Local PLEGMA archive has 347 entries and no matching one-loop/artefact/GFs
  paths. /nvme/h/gspanoudes/data_p146 and
  /onyx/qdata/gspanoudes/data_p146_BACKUP return permission denied; no bypass.
- Original Renormalization_guidelines.pdf was read: it supplies artefact tables
  but no concrete generator-source location. No generators were executed or
  source files changed during this search. Need Gregoris's actual table-generator
  source folders or a readable location to proceed with that implementation.

## Desktop supporting-material download, 2026-11-06

- User requested a Desktop copy of Gregoris's Renormalization folder, then
  explicitly chose code/notes/small analysis files with raw production datasets
  excluded. Destination: C:/Users/yan14/Desktop/Renormalization.
- Transferred 4,564 files, 236,319,925 bytes (225.4 MiB). Every received file's
  SHA256 was verified against the streamed source manifest; zero remote read
  errors, no filename remapping, no file over 10 MiB included.
- DOWNLOAD_MANIFEST.json at the destination records the source, exact included
  paths/hashes and skipped files/directories. This is a filtered supporting-
  material copy, not a complete raw-data mirror. Raw vertex/propagator data,
  binary datasets, generated result trees, logs, symlinks and large files were
  excluded. Key m2 subtraction packages and the RC_analysis_2 driver verified
  present. Source files were not modified. Unneeded full-data size scan stopped.

## Perturbative artefact subtraction located, 2026-11-06

- User requested locating code under Gregoris's readable Renormalization tree.
  Read-only inspection; no calculations, builds or changes to those files.
  Base: /onyx/qdata/gspanoudes/Local_operators/Renormalization/analysis/.
- Actual Mathematica/Wolfram implementations are renormalization_package.m2
  under nonsinglet_ultralocal (section C, lines 21--55), singlet_ultralocal
  (30--64), analysis_1st_derivative_all (28--52), analysis_2nd_derivative,
  analysis_3rd_derivative2 and analysis_3rd_derivative_partial_diagonal_v3.
- Functions runZqimpr, runVqqimpr, runZqqimpr and (ultralocal) runZqqratiosimpr
  import one-loop correction tables, select rows by integer momentum, L,T,
  operator and projector, then subtract directly. runZqqimpr returns
  Zqq-qpropArt+VqqArt; no extra coupling multiplier is applied in these routines.
  Do not infer table normalization or the perturbative generator implementation
  without obtaining the table-generating source.
- Concrete driver: nonsinglet_ultralocal/RC_analysis_2/run_Zfactors.in loads
  ../renormalization_package.m2 and calls runZqqratiosimpr at 86, runZqimpr at
  124 and runZqqimpr at 144. OneD driver analysis_1st_derivative_all/analysis/
  run_Zfactors.in calls runZqqimpr at 85--86 and 107--108.
- Imported paths still point to Gregoris's workstation:
  /run/media/gregoris/VERBATIM HD/LQCD/Nonperturbative_renormalization/lattice/GFs/
  with qprop_Infinite_Volume_MASTER/artifacts/oneloopArtifacts_qprop_*.txt,
  qbilinears_Infinite_Volume_MASTER/artifacts/oneloopArtifacts_qbilinears_*.txt,
  and qbilinearsD_Infinite_Volume_MASTER_new/artifacts/oneloopArtifacts_qbilinearsD_*.txt.
  Higher derivatives reference their DD/DDD and qprop2 counterparts.
- Table-generating perturbative codes and tables have NOT been located here.
  A bounded name search visited 1,801 directories, excluding raw vertex-data
  and generated result/plot trees, and found no artefact/oneloop/perturb names.
  Available home/source top-level directories also had no obvious lattice/GFs
  source tree. This is a scoped search, not proof that no copy exists elsewhere.
- Ultralocal singlet/nonsinglet operator-index maps differ for v/a in some
  routines. Preserve them and trace conventions before reusing correction tables;
  no bug conclusion was drawn during this file-location task.

## Yan-style Zfac rewrite and comparison, 2026-11-05

- User explicitly authorized rewriting Yan_Zfac.cpp in the style of recent
  Yan programs, compiling and setting up its validation run. Reviewed jPP,
  loop, PJP, NpiJNpi, NpiScattering_Wilson, test and NJNpi structural patterns.
- Authoritative source: /nvme/h/cy22yl1/workspace/PLEGMA/plegma/plegma/Yan_Zfac.cpp.
  Local review copy and validated pre-rewrite snapshot are in
  _ignore/yan_zfac_rewrite_20261105/. Source SHA256 now
  e78a0e26bb4fe1e89cded3bd0ba1ea151565d418896ca08a3ea977a2ba8e2bfb.
- Added the existing Yan TIME convention, stage headings and a small
  setupMomentumPropagator lambda. Comments define native-basis outputs, the
  plane-wave columns, gamma5 backward line and preserved open indices.
  Same inversion/source/FT/contraction operations, gamma order, flags, output
  names and normalization. No C/U/physical rotations added. Existing half-unit
  temporal FT convention and optional higher-derivative branches retained.
- All GPU/solver objects now live in a scope ending before finalize(), matching
  the other Yan programs and addressing the known MPI-after-finalize teardown.
  No PLEGMA or QUDA library source changed; all five relevant library/wrapper
  hashes were checked against the pre-rewrite values before submission.
- Incremental login-node make -j1 Yan_Zfac PASSED. Build log:
  /nvme/h/cy22yl1/workspace/PLEGMA/logs/build-b200-Yan_Zfac-style-20261105.log.
  Executable SHA256 82f14de3112a2dcb7008d6932bfb1e5cf105f6c1e9d318fd6384de8dc514865a.
- Submitted B200 job 401660 using pool-off and default connections, same cC32
  inputs. Maintained test_cC32.sbatch additionally compares ALL local/oneD
  array entries with validated pre-rewrite job 401586, tolerance 1e-7, reporting
  exact equality as well. Historical 12-column propagator check retained.
  Job folder: /onyx/qdata/cy22yl1/project/10_RCs/_tests/cC32_0300/job_401660.
  COMPLETED exit 0 in 2m44s. Propagator file is byte-identical to job 401586;
  both local and oneD numerical arrays are exactly equal to 401586 (relative
  difference 0). All historical source columns still agree at ~3.0e-9.
  The object-lifetime scope fixes the MPI-after-finalize error: MPI exit 0,
  numerical checker passes and Slurm reports COMPLETED. Local report:
  _ignore/yan_zfac_rewrite_20261105/checks_401660.json.
  Optional two-/three-derivative branches were retained, not exercised here.

## Pool-off synchronization semantics traced, 2026-11-05

- User requested distinguishing real synchronization from merely adding delay.
  Read-only source audit: QUDA DiracTwistedCloverPC::reconstruct in
  /nvme/h/cy22yl1/workspace/PLEGMA/quda/lib/dirac_twisted_clover.cpp:374--375 launches
  TwistCloverInv using tmp1, then deleteTmp. Dirac::newTmp/deleteTmp (dirac.cpp:
  73--85) allocate when null and delete/reset the owned temporary. DiracParam
  starts tmp1=null; createDirac/setDiracParam do not supply an external tmp1;
  matrix-call overloads restore temporary pointers after applications.
- ColorSpinorField::destroy (color_spinor_field.cpp:303--310) calls
  pool_device_free. Pool-off reaches ordinary cudaFree at
  lib/targets/cuda/malloc.cpp:430; allocation is ordinary cudaMalloc at :233,
  not cudaMallocAsync. Existing wrapper copies only after reconstruct returns
  (PLEGMA utils/QUDA_interface.cpp:370,394--395).
- NVIDIA Programming Guide section 4.3.1 explicitly documents synchronization
  across executing streams for ordinary cudaMalloc/cudaFree. Thus this cleanup
  path supplies implicit synchronization, not a fixed-duration timing cushion.
  A longer reconstruction increases the blocking time; it does not outrun a
  chosen delay. Distinguish this source/API argument from the finite test data.
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html
- Scope matters: cudaFree on cudaMallocAsync allocations does not supply this
  guarantee; external/reused temporaries or different code paths can remove
  the cleanup. Pool-off is not universally equivalent to an explicit wait
  before every PLEGMA copy. No source fix, rebuild or job was performed here.

## Broad archived runtime-settings audit, 2026-11-05

- User requested checking available scripts for pool-on/default exceptions and
  interpreting any differences. READ ONLY: no jobs, builds or remote edits to
  scientific code or launch scripts. Gregoris's readable Cyclone source trees
  contain installation scripts, not the original production launcher; his
  restricted launch directory remains outside the audited scope.
- Inventoried 13,301 candidate shell/Python scripts under Alps lyan/run and
  lyan/code, including preserved FromPizdaint and FromBooster trees. Found
  12,576 relevant files, including generated/backup copies, with no read errors.
  runtime_settings_inventory.json in _ignore/alps_stream_audit_20261105 records
  paths, setting lines, source commands and launch lines (not execution proof).
- 12,522 files explicitly disable the device pool: 2,471 assign literal 0;
  10,051 export ${mempool}. A second read of ALL 10,051 parameterized files
  confirms each defines mempool=0. pool_bindings_inventory.json records zero
  nonzero/unresolved bindings. No explicit pool=1 or unset-pool launcher found.
- The other 54 relevant files are utilities, environment aliases, MPS wrappers
  and two submission helpers. Both do_run.sh helpers copy/submit testYan.sh,
  whose actual batch scripts disable the pool. MPS wrappers preserve the parent
  environment and execute "$@". Their omission is not a pool-on exception.
- Connection count differs: 7,577 files set it to 1; 4,999 do not assign it,
  including 54 helpers/utilities and 4,945 files with explicit pool-off.
  Concrete older cA211.53.24 Piz Daint JPP/loop templates omit the connection
  override while retaining mempool=0. Their comments/history do not explain
  that omission; do not invent intent or label it a demonstrated error.
- Representative tracked template:
  /capstor/store/cscs/userlab/lp139/lyan/code/glwc3/project/NST_f_daint/dataProduction_run/cA211.53.24/jPP/runAux/run.sh
  defines mempool=0 at line 42 and exports the pool variable at line 68.
  Corresponding loop template is identical in those choices. History available
  here starts with an initial import, not the original design decision.
- This establishes script configuration, not numerical validation of all old
  jobs or the settings of inaccessible colleagues' production directories.

## Pool-off-only control submitted, 2026-11-05

- User explicitly requested isolating the other setting. Submitted B200 job
  401586 using QUDA_ENABLE_DEVICE_MEMORY_POOL=0 with CUDA_DEVICE_MAX_CONNECTIONS
  explicitly unset. Startup on b201 confirms both values and pool disabled;
  239 shared tuning entries reused. Finished in 1m48s: numerical checks PASS.
  All 12 propagator columns agree with historical to ~3.0e-9; the propagator
  file is byte-identical to successful two-setting job 401567. Local and oneD
  numerical arrays are EXACTLY equal to 401567 (HDF5 bytes differ in metadata).
  Comparison report: job_401586/pool_only_vs_both_settings.json.
- Thus pool-off ALONE suffices for this tested case; connections=1 alone
  fails and adds no numerical change when pool-off is already set. The missing
  cross-stream dependency remains the underlying code defect; pool-off is an
  effective runtime workaround here, not a demonstrated general source fix.
  Slurm FAILED exit 1 still comes from the known post-output MPI shutdown error.
- Same executable, inputs and other settings as 401567; no rebuild or library
  change. Current test_cC32.sbatch is the pool-only control (including safe
  logging of the unset connection variable), not the earlier two-setting test.
- Output/logs: `/onyx/qdata/cy22yl1/project/10_RCs/_tests/cC32_0300/job_401586`.

## Connection plus pool-off test submitted, 2026-11-05

- User explicitly authorized the two-setting follow-up. Submitted B200 job
  401567: CUDA_DEVICE_MAX_CONNECTIONS=1 and QUDA_ENABLE_DEVICE_MEMORY_POOL=0.
  Startup on b201 confirms "Not using device memory pool allocator" and reuses
  239 shared tuning entries. Finished in 1m45s: all 12 propagator source columns
  agree with historical data at relative 2.992e-9--3.038e-9; overall 3.014e-9.
  The previous connections-only job was wrong, so adding pool-off restores
  agreement for this case. Pool-off alone has not been tested; do not claim
  this establishes a general stream-dependency fix across hardware.
- Only test_cC32.sbatch's device-pool setting changed relative to job 401489;
  all scientific inputs, other runtime overrides and comparison checks remain
  unchanged. No rebuild or PLEGMA/QUDA source change. Executable SHA256 remains
  b4b661fa44f12c22848edd9273a2645d20c3ff62c748d62ae31f259f5c8238b4.
- Output/logs: `/onyx/qdata/cy22yl1/project/10_RCs/_tests/cC32_0300/job_401567`.
  checks.json passes. Additional vertex_historical_comparison.json compares
  all 64 times, all 16 local insertions and every external spin/colour index:
  overall relative 2.235e-8, per-time 9.531e-9--4.696e-8. The matching historical
  VoneD file is absent; the oneD output is finite/nonzero but not historically
  validated. Slurm FAILED exit 1 solely from the known MPI-after-finalize error,
  after writing the numerical outputs. No new job or production code change.

## Connection-only test submitted, 2026-11-05

- User explicitly requested submission. B200 job 401489 uses the existing
  maintained cC32/0300 one-GPU script with CUDA_DEVICE_MAX_CONNECTIONS=1.
  Existing texture/direct-access fixes and the production executable are held
  fixed; the memory pool remains enabled (confirmed in the startup log).
- Output and both Slurm logs are together in
  `/onyx/qdata/cy22yl1/project/10_RCs/_tests/cC32_0300/job_401489`.
  Finished in 1m47s on b201, reusing 239 shared tuning entries. Setting
  connections=1 ALONE DOES NOT fix the discrepancy: the propagator table is
  byte-identical to the failing job 398461 (SHA256 471fe5d743db3191625c1e667d179342929b0b54a41f68b10fcfbe19ee0ab9e1).
  Overall historical relative difference remains 0.29396335163507403;
  source column 0 agrees to 3.009817e-9, columns 1--11 differ by ~0.307.
  Both vertex files are finite/nonzero, which does not prove their accuracy.
  Slurm FAILED exit 1: the known MPI-after-finalize error and numerical checker
  failure are both present. No follow-up job or production source change made.
- The script checks all 12 propagator source columns against the historical
  convention-converted data at relative tolerance 1e-7. Local/oneD checks in
  this script establish finite/nonzero output, not full historical agreement.
  The known separate post-output MPI shutdown error remains unmodified.

## History audit and single-setting test, 2026-11-05

- User requested the complete history and minimal library changes: fixes already
  in master are preferred; changes from other branches need explicit scrutiny.
  Do not conflate the texture/contraction issue with the later copy-stream race.
- Verified current HPC diff: exactly three production PLEGMA library files are
  modified (PLEGMA_Field.cu, threep_local.cu, threep_oneD.cu). Stream tuner and
  QUDA solver wrapper are UNCHANGED. QUDA has only the two-line comm_quda.h
  declaration build patch. CMake has separate diagnostic targets, not solver fixes.
- Important provenance correction: the retained local/oneD direct-access patch
  follows merge_aniket 90b8f632 and ckummer_branch 69a808b0, with texture error
  handling inspired by ce878602. These changes are NOT in current master.
  They were selectively ported with earlier user authorization; do not describe
  them as master fixes. The actual diff is retained in selective-library-fixes.patch.
- Actual B200 texture probe: maxTexture1DLinear=268435456 texels; full propagator
  needs 301989888 texels/4831838208 bytes (4.5 GiB). A two-GPU local field is half
  this size. Global PLEGMA_TEXTURE=OFF build was stopped; normal build remains
  TRUE while local/oneD specifically use direct access. This localized change
  is a texture workaround and remains applied. Existing one-GPU patched vertex
  outputs match earlier two-GPU output ~1e-10, but do not fix the propagator race.
- User now wants to test ONLY CUDA_DEVICE_MAX_CONNECTIONS=1 before any further
  library changes. Prepared maintained test_cC32.sbatch for that exact comparison:
  same Yan_Zfac executable, existing three-file patch held fixed, pool left at
  default ON, coarse-policy/P2P/GDR overrides unset, OMP=1, original solver CLI
  restored. Debug launch-blocking/copy-connection overrides are unset. New
  historical 12-column checker remains postprocessing only. JPP script retains
  the fuller group baseline; it is NOT a single-setting control.
- No C++ rollback, rebuild, other-branch merge, or new GPU submission occurred.
  Default-stream and pre-copy synchronization fixes exist only as proposals or
  separate diagnostics, so no production stream fix needs reverting.
- Separate MPI-after-finalize bug remains in the production main. A scope patch
  was prepared but not applied. Do not hide this error or mix its fix into the
  single-setting comparison. Full RC analysis/production validation is unfinished.

## Runtime defaults in maintained scripts, 2026-11-05

- User clarified that working group scripts should be the baseline, with only
  necessary machine/build/test adaptations. Both maintained scripts now include
  the group runtime block: connections=1, device pool=0, coarse policy=0, P2P=0,
  tuning=1, reorder=GPU, unlimited stack. GDR is explicitly 0 for the present
  single-rank test; cache-version checks remain 1. OMP_NUM_THREADS follows the
  allocated CPUs (16); env-b200's OPENBLAS_NUM_THREADS=1 remains explicit.
- Made existing direct-pc/preconditioner precision/reconstruction defaults
  explicit in the CLI. Gauge, mass, seed, smearing, CGNE/no-MG and one-GPU
  geometry are unchanged. No new wrapper or user C++ change.
- Removed the obsolete texture-probe dependency/invocation from normal cC32
  testing and removed comparisons to known pre-fix A100/B200 native outputs.
  cC32 checker now requires EACH native source column to agree with the
  convention-converted historical reference at relative <1e-7; it still checks
  local/oneD outputs for finite/nonzero data and retains the actual MPI exit.
- Verified both deployed scripts with bash -n and matching SHA256. Executed the
  actual revised comparison block locally on existing fixtures: known bad data
  fails on columns 1--11 while 0 passes; converted historical data passes all.
  No GPU run or rebuild was performed. Full 12-column runtime test is pending.
- Original Gregoris production scratch is permission-denied; recorded Cyclone
  production logs supply the matched physics/solver settings. Do not claim the
  inaccessible original Cyclone batch file was read. Working Alps scripts supply
  the group's baseline runtime choices, adapted to OpenMPI/B200 and one GPU.

- User requested that the group settings live inside scripts, not in submission
  command prefixes. Maintained test_cC32.sbatch and test_jPP.sbatch now export
  CUDA_DEVICE_MAX_CONNECTIONS=1 and QUDA_ENABLE_DEVICE_MEMORY_POOL=0 and print
  both values to the job log. Normal submit_cC32.sh/submit_jPP.sh commands suffice.
- No production C++ or global build environment changed; original diagnostic
  scripts preserve their investigation settings. No new job was submitted.
  These two settings together have not yet been numerically validated on Cyclone.

## Repeated script audit, 2026-11-05

- User requested another full comparison after the missed max-connections line.
  Read-only review: no jobs, builds, remote edits or production-code changes.
  `_ignore/alps_stream_audit_20261105/script_comparison.json` records 21 findings
  and verbatim snapshots of 15 archived/current scripts and wrappers.
- NEW material runtime difference: Alps QUDA_ENABLE_DEVICE_MEMORY_POOL=0 is
  confirmed by both archived logs; Cyclone leaves it unset (default ON, logs
  confirm). QUDA pool::device_free caches memory when ON, but calls the ordinary
  device_free/cudaFree when OFF. ColorSpinorField::destroy -> pool_device_free;
  reconstruction may delete a temporary before returning. CUDA frees can insert
  synchronization, so this is another possible mask of the confirmed race.
  No isolated pool-off or connections=1 numerical control has yet run. Do not
  attribute old Alps behavior solely to max connections.
- NEW confirmed old-script ambiguity: --Q-mg-coarse-solver-tol 1 0.22 0.22 is
  parsed as levels 0=.22 and 1=.22, leaving level2=.25. Historical JPP/loop logs
  line 131 confirm this. Parser uses numeric extraction of level/value pairs;
  final 0.22 can split into integer 0 and double .22. Affects MG configuration,
  not current no-MG CGNE controls; no new observable error was demonstrated.
- Old PREC_PRECON=half is never passed as --Q-prec-precondition. Inspected
  source defaults an unspecified precision to sloppy precision (single here).
  Verbosity-2 log line Q-prec-precondition double is printed before fallback,
  so is not a reliable final-effective-value record. SOLVE_TYPE, VERIFY, UseEven,
  MG_SMOOTHER_TOL and several other assigned variables are likewise not forwarded;
  actual smoother tolerances are hard-coded .22/.46. L/T ARE used in arithmetic.
- QUDA_ENABLE_DSLASH_COARSE_POLICY=0 selects BASIC host-staged coarse policy;
  it does not disable the coarse operator. Omitted on Cyclone, but no MG is used
  there. Alps GDR=1/P2P=0, Cray MPICH+MPS/16 ranks differ from current OpenMPI,
  no-MPS/one-rank tests. Cray MPICH_* variables should not be blindly copied.
- Same normalization (mass), antiperiodic time, even-even/direct-pc and 1e-9
  outer tolerance were verified. Ensemble/masses/momenta/sources/smearing and
  CGNE/no-MG versus GCR/MG differences are intentional controls, not full Alps
  reproductions. Keep QUDA_TUNE_VERSION_CHECK=1, unlike Alps's disabled guard.
- OMP_NUM_THREADS is finally 12 on Alps (overrides earlier 1), versus 1 on
  Cyclone. NNODES=1/GPUPERNODE=1 shell labels do not define the old four-node
  allocation. Old shell eval/echo/wait can lose program exit status; preserve
  current explicit exit checks and fresh job folders. Full details in report.

## Alps read-only production audit, 2026-11-05

- User explicitly requested source/build/log inspection WITHOUT RUNS. No Alps
  file changed, no simulation executable invoked, no compile or GPU job submitted.
- Report: `_ignore/alps_stream_audit_20261105/summary.json`. Current source is
  `/capstor/store/cscs/userlab/lp139/lyan/code/PLEGMA/PLEGMA`, hip_compile_Yan
  b3d28cf5; tuner, wrapper and QUDA stream selection have the same unsafe pattern.
- Independently disassembled the actual saved B64 jPP/runAux/Yan_jPP and
  loop/runAux/Yan_loop executables under `/capstor/scratch/cscs/lyan/run/Nsgm/`.
  Both contain solve -> copy without a wait and the copy selects get_stream(0).
  ELF build IDs and instruction addresses are in the report. No source-only
  assumption about the compiled copy stream is needed for these saved binaries.
- Crucial difference: archived generated run/a0500/run_a0500.sh in BOTH projects
  has `export CUDA_DEVICE_MAX_CONNECTIONS=1` at line 66, and launches via MPS.
  This limits preferred hardware work queues and can serialize kernels from
  different streams; it is a plausible mask of the race, NOT proof that all old
  outputs are correct or a portable substitute for a stream dependency.
- JPP log 580903 (2025-04-01) and loop log 733332 (2025-04-16) record GH200,
  CUDA12.4, QUDA1.1.0/e2415ef16-dirty, GCR+MG, four nodes/16 ranks. Finish flags
  exist. Residuals/completion do not detect a post-solve copy race.
- Also sampled A15 Wilson, hybrid old/new QUDA and NpiJNpi launch scripts/logs:
  all set connections=1; hybrid_newQuda actually logs 2aa28172c, not e2415ef16.
  Tuning-cache directory names do not identify the actual loaded QUDA revision.
- Exact historical provenance remains limited: no executable hashes in logs;
  saved binary-copy mtimes are 2026 while these logs are 2025; original s1174
  shared-library path is gone. Current lp139 QUDA is a later surviving build.
  Report code exposure, not demonstrated historical numerical corruption.

## Stream-order investigation, 2026-11-05

- Completed controls now CONFIRM the reconstruction-to-copy ordering defect
  for the current B200 build. Both jobs exited 0; production libraries and
  original Yan sources remain unchanged. Do not extrapolate this measured
  impact to old production on other machines without checking those builds.
- Job 400853 (36 s): source column 0 agrees with historical to 3.009817e-9
  with either copy. Column 1 immediate copy differs by 0.307143859; waiting
  BEFORE copying the SAME QUDA solution restores agreement to 3.018273e-9.
  Immediate vs protected column 1 differs by 0.307143860. Thus the wrong values
  arise at the asynchronous output transfer, not from inversion convergence,
  FT or physical-basis conversion. This control tests two columns, not all 12.
  Local report `_ignore/propagator_ftcheck_20261104/streamcopy_400853_checks.json`.
- Job 400898 (2m51s): concrete second affected program is Yan_jPP on cC32/0300
  with this build. Identical stochastic source signatures; all 12 solves have
  matching iterations/reported residuals in both modes, below 1e-9. The wait
  changes all twelve correlator datasets; combined relative L2 difference is
  0.304499298. Excluding times 0,1,62,63, LL/SL datasets differ by about 0.50
  and SS by 0.740--0.745. Example uu/LL, sink insertion ID, t=2:
  normal -869.786255+33.555260i; protected -1740.279541+67.012932i.
  Local report `_ignore/yan_jpp_streamcheck_20261105/comparison_400898.json`.
  These are differences for this diagnostic; they are not universal correction
  factors and do not by themselves establish correctness of every protected
  JPP output or invalidate all historical JPP/loop production.

- User renewed investigation of the ordinary-production colour asymmetry.
  Use the already Landau-fixed cC32/0300 input; no new gauge fixing is involved.
- CPU analysis of saved job 399177 fields split the FT by site parity. Real
  diagonal contributions /1e5 for source colours 0,1,2: even = 4.102399,
  4.103425,4.101172; odd = 4.102361,3.499107,3.497049. Summing both parities
  reproduces the saved native propagator to 2.401e-16 relatively. Reports:
  `_ignore/propagator_ftcheck_20261104/parity_ft_checks.json` locally, and
  `parity_ft_checks.json`/`parity_ft_columns.npz` in job 399177 remotely.
- Concrete code issue: current `lib/kernels/PLEGMA_kernel_tuner.cuh:268`
  defaults to `device::get_stream(0)`, which maps to an explicit QUDA stream,
  while reconstruction uses `device::get_default_stream()` (index Nstream-1).
  No dependency orders the copy after odd reconstruction. Both created CUDA
  streams having flag cudaStreamDefault does NOT make either the CUDA NULL
  stream or order them against each other. The historical CUDA stream 0 was
  the legacy NULL stream. The current tuner's device synchronization is commented.
- Proposed one-line fix selects `device::get_default_stream()` for the tuner.
  Patch is `_ignore/propagator_ftcheck_20261104/proposed_stream_fix.patch`.
  NOT APPLIED: diagnostic waiting before the copy is validated, but the proposed
  default-stream change itself has not been tested. Preserve the production
  library pending explicit authorization for a production-source correction.
- Refreshed all upstream refs on 2026-11-05. A later upstream example exists:
  Baryon_LIBE_jupiter_build commit db1a396b2a8ec7f0684fb83958698869b069afd9
  (2026-09-04), lib/kernels/PLEGMA_kernel_tuner.cuh:282--285 explicitly uses
  apply(device::get_default_stream()). Its apply(stream) maps the QUDA wrapper
  to a CUDA handle before launching. This is a relevant source-level solution;
  we have not built/tested that entire branch or established author intent.
  Current upstream hip_compile c2423872 (2026-08-25), hip_compile_Yan b3d28cf5,
  and several other adapted branches still select get_stream(0). Current master
  0fb66a9f retains the older native CUDA NULL-stream implementation. There is
  no universal newer-version fix across branches. Do not merge a whole branch
  or claim all latest branches are fixed. No production code changed in this audit.
- Diagnostic target Yan_Zfac_transfercheck now performs just two ordinary
  source solves (0 and 1), one solver, no repeats or fresh solver objects.
  Each result is copied before and after a device wait. Build completed using
  existing PLEGMA/QUDA libraries; production Yan_Zfac.cpp SHA remains b76501e1...
  CMake only relocated this diagnostic target after the complete link list.
- Submitted B200 job 400853; output:
  `/onyx/qdata/cy22yl1/project/10_RCs/_tests/streamcopy_cC32_0300/job_400853`.
  Final status COMPLETED, exit 0; checked `checks.json`, results above.
  Runner/checker and source
  are under the same local/remote `_ignore/propagator_ftcheck_20261104` directory.

- User requested a concrete other Yan program affected, rather than just a
  general fix. Source audit finds the same wrapper call in Yan_jPP.cpp:92,
  Yan_PJP.cpp:89, Yan_loop.cpp:96, Yan_test.cpp:85 and the Npi programs.
  This establishes shared exposure, NOT that each output is numerically wrong.
- Isolated Yan_jPP_streamcheck uses the original JPP algorithm, restricted to
  one source time, with a runtime YAN_WAIT_COPY switch. Normal mode uses the
  unchanged wrapper; protected mode calls its raw solve overload, waits for
  device completion, then performs the identical output copy and normalization.
  Original Yan_jPP.cpp SHA256 remains bac2f39ee68edfa19c010e8ea6118be0e27ef08f3046afece96dfbe159b77884.
  No production library fix has been applied. Separate source/CMake target only.
- Diagnostic scripts/source are `_ignore/yan_jpp_streamcheck_20261105/`.
  Paired runs use cC32/0300, seed 31729, one source time, LL/SL/SS and the
  original four flavor combinations/16 sink insertions. A read-only FT of the
  original Z4 field checks identical source signatures before comparing all
  twelve correlator datasets. Existing B12 smoke test checked finite/nonzero
  outputs only; it did not prove accuracy. The follow-up depends on success of
  direct copy-control job 400853. Both jobs now completed; results above.
  Target built successfully, log `~/workspace/PLEGMA/logs/build-b200-jpp-streamcheck-20261105.log`.
  Submitted job 400898 with afterok:400853; results/logs stay together under
  `/onyx/qdata/cy22yl1/project/10_RCs/_tests/jPP_streamcopy_cC32_0300/job_400898`.
  Each mode has run.log and outputs in normal/ or synchronized/; final
  comparison.json reports discrepancies; checked results are summarized above.

- Follow `../AGENTS.md`: use the RC-local `../util.py` snapshot for the user's
  libraries. Do not import helpers from another GLWC3 project. The comparison
  notebook loads this module as `yu` and selectively autoreloads edits to it.

## Cyclone notebooks, 2026-11-04

- The original notebook, now `cross_check_Zfac.ipynb`, was the short comparison for
  original cC32/0300 job 398461, not the separate B12 JPP control. All four cells
  were executed locally against downloaded original tables; column 0 gives
  3.009817e-9 and the others about 0.307. Remote notebook uses absolute data paths.
- Fixed kernel discovery by configuring the remote Python interpreter and
  registering `~/.local/share/jupyter/kernels/cyclone-code/kernel.json`, display
  name `Python (Cyclone .venv)`, executable `~/workspace/.venv/bin/python`.
  Remote VS Code settings preserve the original in
  `settings.before-cyclone-venv-20261104.json` beside Machine/settings.json.
- Cyclone `.bashrc` now conditionally sources `~/workspace/.venv/bin/activate`.
  Original backup: `~/.bashrc.before-cyclone-venv-20261104`. Unix line endings
  and `bash -n` checked; fresh SSH sessions resolve python/python3 to this venv.
  Alps comparison showed a python3 alias in .bashrc; its activation line was
  commented out. No changes were made on Alps.
- PET environment discovery repeatedly timed out. Search paths now target the
  direct .venv, avoiding recursive scans through builds; explicit interpreter,
  legacy-discovery preference and Jupyter launch timeout 300000 are set remotely.
  User restarted the VS Code server and confirmed environment detection.
- Kernel startup was slow NFS I/O, confirmed by process wait channels and a
  file-only strace showing debugpy imports compiling missing bytecode caches.
  User's retry PID 331037 was NOT stopped. VS Code Jupyter log exthost4,
  output_logging_20261104T201850/1-Jupyter.log reports "Kernel successfully started"
  at 20:26:09.619, about 3m13s after launch. Leave that user kernel running.
  Separate diagnostic kernels were shut down; no GPU jobs or packages installed.

## Latest scope and comparison, 2026-11-04

- User asked to broaden the historical comparison and inspect actual local
  code versions. Sources recovered from Gregoris's readable Cyclone directories
  are documented in local `renormalization_handover/production_provenance_20261104/README.txt`.
  Actual producer/wrapper copies revealed no extra rotation or missing solver-loop
  numerical fix. Exact February 2023 PLEGMA provenance remains unidentified.
- Explicit ordering test: native and historical cC32 matrix norms differ by
  21.5566%. Any entry permutation preserves norm, so cannot resolve the mismatch.
  Exhausted independent spin/colour permutations, transpositions and conjugation;
  identity ordering was best, at 29.3963% relative error. Report is
  `_ignore/propagator_ftcheck_20261104/index_order_checks.json`.
- User subsequently asked not to spend further effort on the repeated-source /
  fresh-solver investigation. Set it aside. A separate transfercheck source and
  runner were prepared but NOT submitted. Its unused configure/build process
  group 2987602 was stopped; do not claim that diagnostic was compiled or run.
  Do not infer the earlier result is expected solver behaviour; its cause is
  unresolved, and the user prefers ordinary-production comparisons now.
- Submitted ordinary production job 399276 using unchanged `Yan_Zfac`: one
  solver and the normal 12 sources per case. Cases are cC4.050.24/r0 configs
  0001 and 0002, plus cE4.035.24/r0 config 0001, all momentum (1,1,1,1).
  Output is `/onyx/qdata/cy22yl1/project/10_RCs/_tests/newer_production/job_399276`.
  Batch/checker are `_ignore/propagator_ftcheck_20261104/test_newer_production.sbatch`
  and `check_newer_production.py`, shared locally and remotely.
- Job 399276 finished in 3m05s, FAILED exit 1 due to the known post-output
  MPI_Comm_rank-after-MPI_FINALIZE error in each case. All three cases wrote
  propagators plus finite/nonzero local and oneD threep datasets; their zero
  mvec metadata are expected. All 36 solves reported residuals below 1e-9.
  Relative full-propagator mismatches after convention conversion are 46.0873%
  (cC24/0001), 45.8946% (cC24/0002), 45.7108% (E24/0001). In every case native
  source column 0 agrees to about 5.9e-9 while the other 11 differ by roughly
  47.7--48.1%. The pattern thus also occurs in ordinary one-solver production;
  it is not confined to the separate repeated-source/fresh-solver diagnostic.
  First-reference gauge plaquettes match the run logs (0.568627, 0.568247,
  0.596215). Root cause remains unresolved. Downloaded report is
  `_ignore/propagator_ftcheck_20261104/newer_production_399276_checks.json`.
  Logs and data stay together in each `case_*/` folder. Original program's known
  MPI-finalization failure is preserved in per-case exit_status.txt and final
  job status; checker must not report a clean production run if it occurs.
- Newer cC24 reference log dates October 4, 2025, QUDA 1.1.0 / 4ad5fcf5d-dirty,
  P100, CGNE. E24 reference log dates February 16, 2026, QUDA 1.1.0 / e31870811,
  A100, multigrid. New E24 comparison uses CGNE to compute the same inverse.
  Gauge/reference paths and masses are explicit in the batch. Shared tuning
  cache is reused. Production source SHA256 still starts b76501e1f371b53c.

These instructions apply to `project2/10_RCs/codex/` and its descendants in every checkout.
Follow `glwc3/agents_glwc_coding.md`. For manuscript work, also read
`glwc3/agents_paper_writing.md`.

## File locations and ownership

- Follow the neighboring `09_gravitationalFFs/codex/` layout: maintained production
  entry points and adopted analysis belong in `codex/`; fixed configuration and
  momentum lists belong in `codex/data_aux/`.
- Put disposable runners, exploratory checks and small temporary reports in
  `codex/_ignore/`. This directory is already excluded by the repository ignore rules.
- Files outside `codex/` are the user's working area. Do not reorganize them.
- Keep maintained run scripts in GLWC3 and generated datasets outside the repository.
  Do not copy the PLEGMA or QUDA source/build trees into this project.
- Do not change the user's PLEGMA source while reviewing it. Report findings first;
  an instruction to check code does not authorize cleanup or corrections.

## Cyclone locations

- GLWC3 checkout: `/nvme/h/cy22yl1/workspace/glwc3`.
- PLEGMA checkout: `/nvme/h/cy22yl1/workspace/PLEGMA/plegma`, branch `hip_compile_Yan`.
- Yan's source is `plegma/codes_by_Yan/Zfac.cpp` in that checkout.
- Use `~/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200/plegma/codes_by_Yan/Zfac`.
- Project run/output root: `/onyx/qdata/cy22yl1/project/10_RCs`.
  The existing `~/workspace/project_qcd` link points to `/onyx/qdata/cy22yl1/project`,
  so `~/workspace/project_qcd/10_RCs` names the same output root.
- Scratch: `/nvme/scratch/cy22yl1`, also reachable through `~/workspace/scratch`.
  Current small comparison runs should write directly to project storage.
- Python environment: `/nvme/h/cy22yl1/workspace/.venv`.
- Shared B200 tuning cache: `/nvme/h/cy22yl1/workspace/PLEGMA/tunecache/b200`.
  The B200 environment sets `QUDA_RESOURCE_PATH` to this location. Reuse it across
  jobs and ensembles with this compatible build; keep QUDA's version checks enabled.
  Keep fixed inputs in `data_aux/` and use the shared executable directly. Do not
  copy sources, scripts, input files or tuning caches into each job directory.
  Slurm logs record the paths and hashes; only results and checks are job-specific.

## Compilation and execution

- Compile with ordinary make in the existing configured build tree. Load the existing
  environment once per shell with `source ~/workspace/PLEGMA/scripts/env-b200.sh`, then use
  `make -C ~/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200 -j1 Zfac`.
  Compilation runs on the login node and submits no Slurm job. The single compiler
  job respects the previously observed shared 8 GiB login memory limit.
- Keep GPU calculation submission separate from compilation. A production entry
  point must make it clear whether it prepares input, submits a job, or executes
  inside an allocation. Do not add layers of compilation/submission wrappers.
- Preparing scripts does not authorize submitting jobs. Submit only when requested.
- Follow the [HPC coding guide](../../../agents_hpc_coding.md).
  Use account `qcd` and only the `b200` partition on Cyclone, including tests.
  The current test requests one GPU, one MPI rank, 16 CPU cores, 64 GiB host memory
  and local dims `32 32 32 64`.
  Recheck scheduler options and inputs before a real run.
- Put batch logs, raw output, converted data and comparison reports under the
  corresponding project run directory. Keep the working directory and output path
  explicit so invoking a script from GLWC3 does not write data into the repository.
- Keep temporary GPU tests under `<output root>/_tests/`; reserve ensemble production
  directories for adopted production. Do not overwrite historical data.

## Historical comparison context

- For current launches, see the run layout in [../AGENTS.md](../AGENTS.md).
  Older jobs used `/onyx/qdata/cy22yl1/project/10_RCs/_tests/cC32_0300/job_JOBID/`
  with `stdout.log`, `stderr.log`, raw files and checks. The cross-check notebook
  uses the archived outputs in that layout.
- Planned first test: cC32 configuration `0300`, integer momentum `(4,4,4,11)`,
  antiperiodic time boundary condition, global lattice `32^3 x 64`.
- The maintained test script now uses B200 and the shared cache. It runs the small
  `_ignore/texture_probe_b200` diagnostic before the unchanged `Yan_Zfac` executable.
  Output is validated even if the known MPI-finalization error returns nonzero.
  The earlier A100 jobs remain untouched in their original output directories.
- Parameters recovered from the matching historical log: kappa `0.13867350`,
  twisted mass `0.0050`, c_SW `1.6452`, CGNE tolerance `1e-9`, double precision,
  single sloppy precision, reconstruction 18 and no multigrid. The inspected
  source defaults to mass normalization; the historical log does not print it.
- Gauge: `/onyx/qdata/gspanoudes/confs_nf4/nonsinglet/cC32/mu0p0050/conf_lgfix.0300`.
- Historical raw propagator and local-vertex directory:
  `/onyx/qdata/gspanoudes/Local_operators/Renormalization/cC32/vertex_functions/musea_050/muval_050`.
- Matching log: the same `vertex_functions` directory's `logs/050_050_1.out`.
- Existing case metadata: `~/workspace/PLEGMA/validation/native-zfac-cC32/`.
  Existing raw-file conversion and comparison utilities are in `~/workspace/PLEGMA/scripts/`.
  They have not yet been adopted as maintained GLWC3 sources. If adopted, keep one
  maintained implementation and make launchers call it rather than duplicating logic.
- The user's simplified source removes the C and physical rotations; it retains
  the required gamma5 backward-line construction. Its data use native UKQCD gamma
  matrices. U belongs to the old postprocessing conversion, not this producer.
- Local and one-derivative outputs retain all 16 insertions and external spin/colour
  indices. Preserve them when changing convention. Do not apply old postprocessing
  blindly to native output; keep basis, signs and normalization explicit.
- Keep three derivatives disabled: the branch's three-derivative stencil blocks
  are behind `#if 0`. Native source review and syntax checks are not a GPU validation.
- Historical PLEGMA provenance remains unverified. Conversion algebra has been
  checked, but agreement with the historical dataset still needs the numerical run.
- The A100 one-/two-GPU propagators agreed to about 1.34e-12 relatively; after the
  known master-convention transformation, both differed from historical data by
  29.4%. Two-GPU local/one-derivative vertices were finite and nonzero, unlike the
  one-GPU vertices. A warm-cache repeat was identical to the cold two-GPU data.
  These are unresolved comparison findings, not a validation of the new data.
- Use lowercase gamma for Dirac matrices in explanations and define indices.

## Direct-array comparison

- The user subsequently requested stopping this build in favour of selective
  upstream fixes in the normal build. Process group 2488877 was stopped on
  2026-11-03 before it submitted a job. Completed object files remain reusable;
  changed source files will rebuild if the OFF variant is resumed.
- The user authorized testing the existing `PLEGMA_TEXTURE=OFF` option. Use the
  separate build `~/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200-notexture` with
  the same QUDA installation and unchanged scientific source. Keep scattering
  disabled in this variant, matching the original RC executable's components.
- Configure with `bash ~/workspace/PLEGMA/scripts/configure-b200.sh plegma notexture`,
  then `make -C ~/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200-notexture -j1 Yan_Zfac`.
  Serialize this build with the ongoing jPP build using the existing B200 build
  lock; two compiler processes could exceed the login-node memory limit.
- Submit with `bash ~/workspace/glwc3/project2/10_RCs/codex/submit_cC32.sh notexture`.
  It uses the same case, one GPU, solver and output layout. Its shared cache is
  `~/workspace/PLEGMA/tunecache/b200-notexture`, reused across all jobs of this variant.
  Keep PLEGMA access-method timings separate, although QUDA itself is unchanged.
- The hardware texture probe still reports the independent binding limit; the
  direct-array executable does not use that interface for the large fields.
  Check vertices against the nonzero A100 two-GPU native output, and compare the
  propagator with both the previous B200 output and historical converted data.
  Do not change the separate MPI shutdown issue in this controlled comparison.

## Selective upstream fixes, 2026-11-03

- The user explicitly authorized porting relevant fixes into `hip_compile_Yan`,
  without merging whole branches. Only `lib/PLEGMA_Field.cu`,
  `lib/kernels/PLEGMA_threep_local.cu` and `lib/kernels/PLEGMA_threep_oneD.cu`
  were changed. `plegma/Yan_Zfac.cpp` remains byte-identical to the baseline.
- Local and oneD now use the direct accessors from upstream commits 90b8f632
  and 69a808b0. The field allocation flag is set before zeroing, and texture
  creation errors are checked, following ce878602. Contraction arithmetic,
  directions and index ordering remain unchanged. Existing raw-CUDA allocation
  wrappers are retained; unrelated communication/derivative changes were excluded.
- Local/oneD result-copy errors are checked directly; failed final contractions
  abort with a diagnostic after cleanup. Trial-launch failures remain allowed
  while `activeTuning()` is true, as required by QUDA's tuner.
- The normal B200 build retains `PLEGMA_TEXTURE=TRUE` for other routines.
  QUDA is unchanged. Its incremental rebuild uses ordinary `make -j1 Yan_Zfac`.
  Build log: `~/workspace/PLEGMA/logs/build-b200-local-direct-20261103.log`.
  Metadata: `~/workspace/PLEGMA/logs/build-b200-local-direct.json`.
  The authorized background command submits the existing one-GPU cC32 test only
  after a successful build and source-hash checks. Do not submit a duplicate.
- Only the two obsolete threep_local/threep_oneD lines were removed from the
  shared B200 tune cache; QUDA entries were retained. The original cache is saved
  in `~/workspace/PLEGMA/logs/tunecache-before-local-direct-20261103.tsv`.
- Review patch and before/after hashes are in `~/workspace/PLEGMA/logs/` as
  `selective-library-fixes.patch` and `source-hashes.json`; local review artifacts
  are under `_ignore/upstream_fixes_20261103/`. No commits or pushes were made.
- Test job 398461 finished in 5m01s. All 12 solves reached the requested 1e-9
  residual. Vloc and VoneD are finite/nonzero and agree with A100 two-GPU job
  396861 to relative 8.747e-11 and 7.742e-11, respectively. The propagator is
  unchanged from B200 job 397609; the 29.396% historical mismatch persists.
  Slurm reports FAILED exit 1 because the existing post-output MPI-finalization
  error remains. Do not describe this as a fully successful production run.
- The two changed kernels retuned and saved their shared cache entries (about
  36s local and 141s oneD), while 140 existing tuning entries were loaded.
  A repeat of this same case can reuse those entries; no warm repeat was submitted.

## Yan_jPP control

- The user requested a cheap control with the existing, unmodified `Yan_jPP.cpp`.
  `test_jPP.sbatch` uses the available cB4.060.12 configuration 1729, a 12^3 x 24
  lattice, kappa 0.1393050, mu 0.0060 and cSW 1.6900, one zero-momentum entry,
  one APE step and one Gaussian step. These are smoke-test smearing choices,
  not the user's B64 production smearing parameters.
- The program always loops over all source times. Do not claim that passing nsrc
  limits it. With this input it performs 24*3*4=288 solves and writes 288 correlator
  datasets, each with shape (24,1,16,2), covering LL/SL/SS and uu/ud/du/dd.
- Build target `Yan_jPP` needs `PLEGMA_SCATTERING_CONTRACTIONS=ON`. The B200
  configuration now enables the existing routines; QUDA is reused. This requires
  a PLEGMA rebuild but no edits to scientific source. Its static-library rebuild
  does not alter the existing Yan_Zfac executable unless that target is relinked.
- Submit after compilation with
  `bash ~/workspace/glwc3/project2/10_RCs/codex/submit_jPP.sh`.
  Results and logs go together under
  `/onyx/qdata/cy22yl1/project/10_RCs/_tests/jPP_cB12_1729/job_JOBID`.
  The same B200 tuning cache is shared. Check the completion flag, all correlator
  datasets for finite/nonzero data, their number and shape, and the solver logs.
- This is a code-path control, not an exact cross-machine reproduction: the
  inspected Alps production script used B64, multigrid and extensive smearing.

## Position-space FT and solver-state diagnostics, 2026-11-04

- User authorized saving the native propagator, independently transforming it,
  and submitting a test of a plausible cause. Diagnostic sources/scripts are
  under `_ignore/propagator_ftcheck_20261104/` locally; C++ sources are uploaded
  into PLEGMA's `plegma/` directory as separate EXCLUDE_FROM_ALL targets.
  Original `Yan_Zfac.cpp` is unchanged. No further library patches were applied.
- Target `Yan_Zfac_FTcheck` submitted job 399177 on one B200 GPU. Output:
  `/onyx/qdata/cy22yl1/project/10_RCs/_tests/propagator_cC32_0300/job_399177`.
  It saved native position-space propagator (~4.5 GiB), source column 0 and
  solution column 0 (~0.375 GiB each), and three small momentum-space files.
- Independent NumPy FT agrees with GPU GEMV to 2.970e-16; source plane wave
  agrees to 4.826e-15; saved solution column 0 agrees exactly with the assembled
  propagator column. Native momentum output matches job 398461 exactly.
- GPU C/physical rotations agree with Python conversion to 2.473e-11 and
  preserve norm to 4.35e-12 relatively. The GPU program exited 0. The original
  checker caused Slurm FAILED because it demanded <1e-11 for the rotation check;
  the criterion was reviewed to 1e-9 (the inversion tolerance), with the measured
  discrepancy retained. Do not confuse this assertion with the old shutdown bug.
- Master and Yan use identical FT arithmetic; differing FT/copy code mainly
  concerns allocation wrappers, error-check API and QUDA-version adapters.
  No missing master numerical fix has been established in this path.
- Crucial column pattern: inverse-convert the historical physical/master matrix
  to native before comparing source columns. Column (source spin 0, colour 0)
  agrees to relative 3.010e-9, while the other 11 differ by 0.3067--0.3074.
  Physical rotations mix columns, obscuring this pattern. This suggests state
  reuse during sequential solves; it is not yet an identified cause.
- New target `Yan_Zfac_solvercheck` performs five solves: reused solver on
  columns 0,1; fresh solvers on columns 0,1; reused solver on column 0 again.
  Only small FT vectors are written. Build log:
  `~/workspace/PLEGMA/logs/build-b200-solvercheck-20261104.log`;
  metadata `~/workspace/PLEGMA/logs/build-b200-solvercheck.json`.
  The background build automatically submits `submit_ftcheck.sh solver` after
  success. Its output root is `<run root>/_tests/solver_cC32_0300/`.
  Check its log/queue before submitting another copy.
- Solver control job 399185 completed with exit 0 in 1m39s. Reused column 0 on
  the first solve agrees with historical to 3.010e-9; reused column 1 differs
  by 30.714%. Fresh solver column 0 differs by 30.743%; fresh solver column 1
  is identical to reused column 1. Repeating column 0 with the reused solver
  also differs from its first result by 30.743%. Therefore constructing a new
  QUDA_solver object does not reset the effect. It may involve shared input/
  output fields or process-wide QUDA state; no exact cause is established.
  The original source/gauge setup and FT remain unchanged; no further GPU job
  or library correction was started after this control.
- Historical GpropMom has 144 rows and a dummy time column containing only 0;
  historical Vloc retains 64 time slices. The user requested a time-resolved
  check. `compare_vertex_times.py` in the diagnostic directory compares all
  external indices/gammas at each time after convention conversion. Relative
  mismatch ranges from 0.363313 to 0.366644, with mean 0.365022 (not the 29.4%
  propagator mismatch; this is a different quantity).
- Inverse-converting the old vertex and multiplying its external left spin by
  gamma5 isolates S^dagger gamma5 gamma S with a first-source/first-source
  external pair. This contribution agrees at every time: relative errors
  7.024e-9 to 4.241e-8 over 64 slices. Thus first-source agreement is not merely
  cancellation in the full time sum. Full report is
  `job_398461/vertex_time_comparison.json`; no GPU job was required.

## Procedure IDs and synchronization

- On 2026-11-04 the user requested tracing actual local production code rather
  than inferring it from GitHub. Detailed evidence and copied sources are in
  local `renormalization_handover/production_provenance_20261104/README.txt`
  outside GLWC3. Gregoris's current PLEGMA and cyclamen/PLEGMA are TMD at
  2daaa3e5 with private Zfac/library edits; surviving binaries/caches are from
  late 2025, so they do not identify the exact February 2023 producer.
- Actual PLEGMA_old Zfac.cpp and QUDA_interface.cpp are byte-identical to the
  user's hip_compile_Yan baseline. Actual current/old2 QUDA_interface.cpp is
  byte-identical to master/TMD; private producer edits mainly add output and
  derivative switches. No hidden private solver fix was found in that wrapper.
- Historical log gives exact QUDA 28287a7f83cf027d71da0d475706b5c82b1c0eb5
  (0.9.1). Current B200 uses e2415ef... (1.1.0). Both historical/current QUDA
  stream creation uses cudaStreamDefault; do not assert a nonblocking-mode change.
- Current custom checkQudaError (utils/PLEGMA_utils.cpp:41) can swallow an
  initial CUDA error by clearing it then testing only a subsequent error.
  This differs from the old immediate-report checkCudaError; its role in the
  30.7% discrepancy is unproven. No code change/build/GPU job was made for this audit.

- Follow the `run001_`, `run002_`, ... convention when procedures are adopted.
  An ID denotes a whole procedure, including production and its analysis, not a
  source version. Discuss a new ID with the user before assigning it.
- Keep `runs.md` as a short procedure change history; put commands and input/output
  details with the relevant entry point rather than repeating them in the ledger.
- Check local and HPC changes before synchronization and preserve unrelated work.
  Synchronize requested source files directly when needed. Commits and pushes
  require explicit user permission.
- This initial directory setup does not assign a procedure ID or submit a job.
