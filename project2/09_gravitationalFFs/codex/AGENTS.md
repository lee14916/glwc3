# Gravitational form factors: Codex working conventions

These instructions apply to `project2/09_gravitationalFFs/codex/` and its descendants in every checkout.
The HPC project directory is `/p/project1/ngff/li47/code/glwc3/project2/09_gravitationalFFs/`.

Follow the project-independence rules in [../AGENTS.md](../AGENTS.md) and the shared `glwc3/agents_glwc_coding.md` guide. For manuscript work, also consult `glwc3/agents_paper_writing.md`.

## Scientific notation

- Follow the notation of the user's spin and momentum fraction paper (arXiv:2607.21230) and its detailed one-derivative EMT companion (arXiv:2607.20337) in explanations, derivations, notes and figure labels.
- Use `p` for the initial/source momentum and `p'` for the final/sink momentum, with `q = p - p'` and `P = (p + p')/2`. Use vector notation for spatial momenta. Avoid `p_i`/`p_f` in new exposition.
- Use `t_s` for the source-sink separation and `t_ins` (typeset with roman ins) for the insertion time, with the source at zero. Avoid `T`/`tau` for these times. Distinguish physical times from lattice-unit integers: the current midpoint diagnostic has `t_s/a = 16` and `t_ins/a = 8`.
- Prefer the paper's `m_N`, `E_N(p)`, `E_N(p')`, `Gamma_0`, `Gamma_k`, `N_conf`, and `n_s` for nucleon mass, energies, projectors, configuration count, and stout steps. Define additional noise-model symbols explicitly.
- Use parenthetical uncertainty notation by default where suitable; do not explain standard error notation unless asked.
- This is an exposition convention; existing numerical normalizations, utility APIs, stored keys and CLI options retain their established meanings.

## Study-note writing

- Export scientific plots directly as vector PDFs. Use relative links to the PDFs in Markdown notes.
- Keep study notes in `codex/run001/notes/`. Place each note's PDFs in a sibling folder named after the Markdown file without `.md`.
- Put plots in `codex/run001/fig/` only when the user explicitly asks to save them there. Use `codex/run001/_ignore/` for working and exploratory plots.
- Add to, maintain, or rewrite study notes only when the user explicitly requests or approves it; do not automatically append each investigation.
- Prioritize figures; use compact tables when they communicate the result more clearly. Use prose only when necessary and keep it brief.
- Make figure legends and axis labels clearly identify quantities, cases, and methods so the figure can be understood without a caption where possible. Use clear table headers and row labels. Add a concise caption only for essential context that the labels and legend cannot convey.
- Follow each figure or table with concise bullet-point conclusions. Prefer bullets over explanatory paragraphs.
- Use the fewest figures and tables needed for visual clarity. Remove redundant information across figures, panels, and tables.

## File locations and ownership

- Keep `AGENTS.md` in `codex/`. Store the current run's scripts, data, notes, figures, and history in `codex/run001/`. The production entry point is `run001/post2avgmore.py`.
- Put disposable scripts, one-off diagnostics, small exploratory tests, and their temporary outputs in `codex/run001/_ignore/`.
- Keep exploratory momentum, rank, and coverage investigations in `codex/run001/_ignore/` unless the user adopts them as maintained project code; these investigations are not GitHub-maintained sources.
- Put supporting validation scripts, tests, launcher examples and extra notes in `codex/run001/_ignore/` unless the user explicitly adopts them as maintained files. Do not create several top-level support files for one production script.
- Preserve the existing lowercase directory names `codex` and `_ignore`.
- Files outside `codex/` are primarily the user's working area. Modify or move them only when the user's requested task calls for it; do not reorganize them as part of routine Codex work.
- The user may move adopted code outside `codex/`. Respect that organization and avoid creating competing maintained copies.

## Reuse and reproduction

- The user will refine which implementations and results should become maintained project sources as the work develops.
- When code is adopted for reuse or is essential to reproduce a key result, keep its scientific logic in maintained sources under `codex/`, with the entry point, inputs, relevant settings, and output locations documented.
- Scratch runners in `_ignore/` may orchestrate maintained code. Essential reproduction logic must not remain only in disposable scratch files.
- Reuse the frozen utility copies inside `09_gravitationalFFs`, preserving the user's established scientific conventions. Never execute or import helpers from another GLWC3 project without explicit user instruction or approval; copy the needed definitions into this project first.
- Run large data-production tasks on the HPC and keep bulk datasets there. Keep temporary diagnostics and logs in `_ignore/` unless a task specifies another location.
- In `/p/project1/ngff/li47/code/scratch/run/09_gravitationalFFs/`, reserve ensemble directories for production output. Put temporary run output under the separate `_tests/` directory, then remove completed intermediate bulk test data after verification; small reports can remain in `codex/run001/_ignore/`.
- Record confirmed project conventions here as they develop. Keep proposed momentum cuts, fit choices, and other unsettled scientific decisions separate from established rules.

## Local and HPC work

- Commits and pushes require the user's explicit permission. Do not create routine checkpoint or synchronization commits.
- Synchronize local and HPC files directly when needed; using both checkouts does not authorize a commit or push.
- Use local work for source editing and lightweight diagnostics. Keep bulk production data and large computations on the HPC.
- Check both working-tree states before synchronizing and preserve unrelated edits. When a commit or push is explicitly authorized, include only the authorized changes.

## Analysis procedure IDs

- Use one three-digit procedure directory such as `codex/run001/` per analysis stream. Use descriptive file and folder names within it. Keep figures selected by the user directly in the run's `fig/`.
- An ID identifies a whole analysis procedure, which may contain several codes and datasets. It is not an individual code version or a one-file run number.
- Data production, plateau fits, SVD extractions and form-factor fits within one analysis stream share its run ID. Do not allocate a new run ID without discussing it with the user and receiving their agreement; adding an analysis stage alone does not create a new run.
- A procedure may depend on codes or results with the same or an earlier ID. Keep the run's `runs.md` as a short change history: name the earlier run(s) it builds on and explain the meaningful changes. Do not repeat defaults, launch instructions, validation details or long dependency mappings. The first entry can simply say "Initial version."

## Current production command

- In an allocated CPU job, from `codex/run001/` run `python3 -u post2avgmore.py -c CFG`; the familiar one-line `xargs -P` launch command is in the script header.
- Use the user's existing HPC virtual environment at `/p/project1/ngff/li47/code/.venv`. Keep the header launch command in the familiar one-line `cat ... | xargs ...` form; do not add repeated module-loading or environment-setup blocks.
- Keep the fixed configuration list locally in `codex/run001/data_aux/cfgs_run`; the launch command should not reach into another project for the list.
- By default print exactly one `flag_cfg_done: CFG` line per completed or already-complete configuration. Keep detailed block, momentum, timing and memory progress behind `--verbose` for testing.
- The production entry point reads the project-local `util_disconnected.py` snapshot and the configured source-resolved datasets. Statistical and kinematic helpers use project-local `util.py` and `util_moments.py`; the extra notes and checks in `_ignore/` are optional.
- Procedure run001 is B64, gluon at stout levels 10, 20 and 30 together, using the original common725 cohort without superjackknife. This generalizes the original stout-10 stream under the same user-approved run ID. The script verifies cohort membership before writing output.
- Its default output is one HDF5 file per configuration under the scratch root's `<ensemble>/run001_gluon_stout_levels10_20_30/data_avgmore/`; each stout has separate datasets, and `avgsrc` is disabled unless requested. Retain the existing `run001_gluon_stout_level10` data. The existing stout-10 analysis keeps its original input default until an explicit input selection is made. Existing scratch names and recorded provenance retain their original identifiers after the code relocation.

## Preliminary matrix-element analysis (run001)

- `fit_matrix_elements.py` applies the paper's full energy exponent, trace-projects the raw gluon diagonals, and subtracts the q=0 vacuum product using matched jackknife means. The checked-in legacy `doSVD.py` has an extra square root in the energy correction; do not inherit that half exponent.
- The initial symmetric constant-fit window is tf=8..16 and tau=4..tf-4, with tf<=13 for q=0 following the forward analysis's upper bound. The legacy asymmetric-cut optimization is deferred. Cases with nonpositive two-point normalization in any required jackknife sample are flagged rather than repaired with absolute values.
- Remove exact signed cubic/operator dependencies, preserving distinct noisy estimators and rank-deficient ground-state information. Keep source-sink orientations separate; no time-reflection average is imposed.
- `fit_gffs.py` fits the bare diagonal and off-diagonal sectors independently. Its initial linear/quadratic z models use actual Q2, fixed diagonal fit weights and paired jackknife propagation. They are preliminary extrapolations, without renormalization or quark-gluon mixing.
- The fitted C normalization is fixed by the reused `05_moments/util_moments.py` coefficient `lc=I/m*(q_mu*q_nu-delta_mu_nu*Q2/4)` with `factorC=1`. Compared with the traceless projection of the MIT paper's D/(4m) coefficient (arXiv:2310.08484v3, Eq. 1), this gives D=4*C_fit. The user's EMT-paper appendix agrees with the implemented C column. Recheck explicit tensor coefficients before using a differently defined C or another overall operator normalization; the name C20 alone does not establish a conversion factor.
- `svd_plateaus.py` extracts exact-Q2 and binned points from those saved plateaus without changing their fits. Report an individual form factor only when its coordinate annihilates the SVD null space; preserve the other measured linear combinations. Ordinary bins keep Q2=0 isolated. The cumulative low-Q2 scan excludes zero, fixes the smallest positive Q2 as its lower bound, and varies only its upper bound. Its nested estimates are correlated interval estimates, not direct form factors at Q2=0. Distinguish bin spans and model-based binning closure from statistical errors.

## Existing kinematic preview

- The earlier `project2/05_moments/general.ipynb` contains `getRank`, `getRanks`, and `ranks2fillstyle`, followed by the `momDistribution` plot.
- The current project analyzes diagonal (`equal`, mu=nu) and off-diagonal (`unequal`, mu!=nu) tensor components separately. Do not use the earlier preview's combined (`all`) sector for the current momentum study. Any later combination must account for the sector-specific renormalization and mixing; its stage remains a scientific choice.
- These previews diagnose kinematic rank, not statistical precision. Preserve the oriented sink momentum when applying a sink cut, and distinguish exact-Q-squared stacking from approximate binning across different Q-squared values.
