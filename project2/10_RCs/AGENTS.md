# Renormalization constants: project-local utilities

These rules apply to this directory and all descendants, including `codex/_ignore`.

- Use the user's scientific utilities copied into `project2/10_RCs`. Do not
  import, execute, AST-load, symlink, or add import paths for helpers in other
  GLWC3 projects. Installed third-party packages and the configured HPC datasets
  remain external dependencies.
- `util.py` is an exact snapshot of `project2/07_Nsgm/util.py`, copied at the
  user's request. Its source and checksum are recorded in
  `codex/data_aux/utility_snapshots.json`. RC notebooks and scripts must use
  this RC-local copy for the user's library functions.
- Import it with `import util as yu`, following the user's established alias.
- Do not automatically refresh the snapshot from another project. Copy further
  established helpers here only when authorized, preserving their numerical
  conventions and recording their origins. Do not reimplement available fitting
  or resampling functions independently.
- Follow `agents_glwc_coding.md` and `codex/AGENTS.md` for the remaining rules.
  Commits and pushes require explicit user permission.

## Zfac coding conventions

- Follow the three stage boundaries. `Zfac.cpp` writes native data, `Zfac.py`
  packs per-configuration matrices, and `Zfac_RIMOM.py` handles ensemble
  averaging, jackknife, amputation, and projection.
- Keep PLEGMA's native twisted basis, gamma representation, and `(x, y, z, t)`
  order through production and analysis. Put conversions to Gregoris's
  convention in the comparison code. Use lowercase gamma for Dirac matrices.
- In `codex/cross_check_Zfac.ipynb`, document the external commands in Markdown
  and use the cells to compare the saved outputs. State which configurations,
  masses, momenta, and projector families a comparison covers.

## Cyclone run layout

- Keep batch scripts and input lists in GLWC3 under `codex/`. Use the shared
  PLEGMA executable and B200 tuning cache from the home-directory build.
- For cC32 production, use `bash codex/submit_cC32.sh production` from this
  directory. The default list has 30 configurations and 41 momenta. Each
  Slurm array task handles one configuration. A custom configuration list
  may be passed after `production`.
- The cC32 mass pair lives under
  `/onyx/qdata/cy22yl1/project/10_RCs/cC32/musea_050/muval_050/`. Each
  `run/<configuration>/` contains the logs, `raw/`, and `flagFinish` after
  a successful run. Run `Zfac.py` once per configuration and write its
  `vertices.h5` beside the raw files and logs. Use the configuration list
  with `xargs -I @ -P 4` to run the packers in parallel, then pass the packed
  files to `Zfac_RIMOM.py` together. Move a failed configuration's directory
  aside before a GPU retry.
- Small cC32 and jPP tests use dated attempts under
  `/onyx/qdata/cy22yl1/project/10_RCs/_tests/`, with each attempt's logs, raw
  files and checks together. The notebook's archived reference uses the
  original job-numbered test paths.

After the cC32 production jobs finish:

```bash
case_dir=/onyx/qdata/cy22yl1/project/10_RCs/cC32/musea_050/muval_050
py="$HOME/workspace/.venv/bin/python"
zfac="$HOME/workspace/PLEGMA/plegma/plegma/codes_by_Yan"
cfgs="$HOME/workspace/glwc3/project2/10_RCs/codex/data_aux/cC32_configurations.txt"

xargs -a "$cfgs" -r -I @ -P 4 "$py" "$zfac/Zfac.py" \
  --input "$case_dir/run/@" --output "$case_dir/run/@/vertices.h5" --L 32 --T 64 \
  > "$case_dir/zfac_pack.log" 2>&1 &&
"$py" "$zfac/Zfac_RIMOM.py" "$case_dir"/run/*/vertices.h5 --output "$case_dir/ri_mom.h5"
```

To see one `flag_cfg_done: <configuration>` line per successful conversion,
run this in another terminal.

```bash
tail -F /onyx/qdata/cy22yl1/project/10_RCs/cC32/musea_050/muval_050/zfac_pack.log
```
