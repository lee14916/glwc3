# Nucleon momentum and spin paper reproduction

These instructions apply to `project2/05_moments/codex/` and its descendants on JUWELS Booster.
Follow the shared `glwc3/agents_glwc_coding.md` and, for manuscript work, `glwc3/agents_paper_writing.md`.

## Files and ownership

- Keep maintained reproduction entry points and their documentation in `codex/`. Use `codex/_ignore/` for temporary runners, logs, checks, and generated outputs.
- Treat the original paper notebooks, source, inputs, and caches under `05_moments/` as the baseline. Read them in place. Route writes to the Codex area, and preserve existing edits.
- Reuse the established `05_moments` utilities and numerical conventions. Keep new scientific code within this project. External packages and explicitly configured data files are inputs.
- Work on Booster. Keep bulk data on the HPC and use an allocated job for expensive analysis.
- Commits, pushes, and synchronization require the user's explicit permission. Confirm new run IDs with the user before allocating them.

## Paper baseline

- Use arXiv:2607.20337 (PRD) and arXiv:2607.21230 (PRL) as reference manuscripts. Record the version used in numerical comparisons.
- Reproduce the published choices before testing changes for the referee. Keep changes to fit windows, covariance, renormalization, or continuum extrapolation separate from the baseline.
- Record the source and stage of each input, the notebook or script and settings used, and what was regenerated. Distinguish table and figure checks from rerunning the upstream fits or producing raw correlators.
- Follow the paper's notation for physical quantities and use parenthetical uncertainties.
