# Run changes

No procedure ID has been assigned yet.

- 2026-11-05: Copy-order control 400853 confirms the post-reconstruction race:
  waiting before copying restores source column 1 from 30.7% disagreement to
  3e-9. JPP control 400898 also changes numerically. Synchronization changes
  remain in separate diagnostics; no production stream fix was applied.
- 2026-11-05: Audited Alps source, executable copies and scripts without jobs.
  Group scripts use connections=1 and device pool=0; either may mask the race.
  The retained three-file one-GPU contraction repair comes from other upstream
  branches, not current master; keep its review separate from the stream issue.
- 2026-11-05: Prepared the next maintained cC32 test to change ONLY connections
  to 1 relative to the failing runtime, keeping the same executable/library and
  default-enabled device pool. Full historical 12-column check is required.
  Script syntax checked; no new job submitted and no C++ rollback/rebuild done.

- 2026-11-03: B200 tests use a shared tuning cache and fixed inputs. Each job folder
  contains its stdout/stderr logs, data and numerical checks. Submit with
  `bash ~/workspace/glwc3/project2/10_RCs/codex/submit_cC32.sh`.
- 2026-11-03: Prepared the unchanged Yan_jPP as a small cB12 control. Its B200
  build enables the existing scattering-contraction routines and reuses QUDA;
  the test uses one momentum and minimal smearing, with logs beside its outputs.
- 2026-11-03: Prepared an isolated B200 direct-array comparison using the existing
  PLEGMA_TEXTURE=OFF option, unchanged Yan_Zfac source and the same QUDA library.
  It reuses the cC32 script with the `notexture` argument and a shared variant cache.
- 2026-11-03: Stopped that OFF build at the user's request, retaining its objects.
  Ported only the local/oneD direct-access, field-initialization and error-reporting
  fixes into the user's branch. Rebuilding the normal B200 target with QUDA reused;
  the same one-GPU cC32 test follows a successful build. GPU validation is pending.
- 2026-11-04: Checked patched-build job 398461. Local/oneD vertices now agree
  with the previous two-GPU results to about 1e-10 relatively. The propagator
  and its 29.4% historical discrepancy are unchanged. The job still exits 1
  during MPI shutdown after writing outputs. Both contraction tuning entries
  were regenerated and saved in the shared cache.
- 2026-11-04: Position-space diagnostic 399177 independently verifies the FT
  (3e-16 relative), source phase and assembly. GPU/Python convention rotations
  agree to 2.5e-11; the original 1e-11 rotation assertion was too strict and
  reviewed to 1e-9. Historical mismatch persists but is sharply column-dependent:
  native source column 0 agrees to 3e-9; the other eleven differ by about 30.7%.
  Prepared a five-solve fresh-versus-reused solver control to test that pattern.
- 2026-11-04: Solver control 399185 completed successfully. Only the process's
  first solve agrees with historical; fresh solver objects and a repeat of the
  original column still show about 30.7% discrepancy. Recreating the solver
  object is insufficient; shared fields/QUDA state remain to be investigated.
- 2026-11-04: Checked all 64 historical Vloc time slices. Full-vertex discrepancy
  is nearly uniform (36.33--36.66%). Isolating the first source on both lines
  gives 7e-9--4.2e-8 agreement at every time, strengthening the source-order clue.
