# Reproducing the submitted PRD and PRL results

The reference tables and figure hashes in `paper_v1_reference.json` are from the v1 TeX sources of arXiv:2607.20337 and arXiv:2607.21230.

Run from the `05_moments` directory on JUWELS with the existing project virtual environment.

```bash
module load Python/3.13.5 texlive/20250308
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /p/project1/ngff/li47/code/.venv/bin/python -B codex/reproduce_papers.py --from intercepts --output codex/_ignore/reproduction
```

- `--from intercepts` reruns renormalization, the continuum fits, flavor reconstruction and the five analysis variants from the archived bare zero-transfer intercepts.
- `--from paper-samples` starts from the archived renormalized samples. Use it to check tables or regenerate the final plots.
- `--from plateaus` also refits the zero-transfer intercepts from the archived plateau samples. Use an allocated CPU job for this longer stage.
- `--q2-figures` includes the momentum-transfer and insertion-cut plot notebooks. `--check-archived-figures` searches the original figure tree for byte-identical copies of the manuscript figures.
- Outputs go under a new directory in `codex/_ignore/`. Check `table_differences.txt` for exact printed differences. The program exits with status 1 when an entry differs.

Use revision `f6380f9` for the notebooks and utilities. Later `jackfit` code changes the jackknife fit statistic used by the continuum model average. The original PRL axial-charge input is `projectData/05_moments/fromOthers/gA_fromChristos.h5`. PRD Table V uses the older two-point fit cache in `pkl/analysis_c2pt_backup`. The submission-era axial analysis generates pseudo-jackknife samples independently of the EMT samples. The reproduction uses seed 1234.

## Referee revision with the direct isovector momentum fraction

Run these notebooks from `project2/05_moments` in the project environment.

1. In `lhapdf.ipynb`, run the imports, the moment helpers, and the cell headed
   “Polarized PDF moments used in the paper comparison.” This prepares the
   four polarized PDF sets at \(Q=2\) GeV with \(x \ge 0.001\).
   The unpolarized comparison uses the saved `label2j2me_avgx` moments
   from the same notebook, including JAM24. The lattice comparison
   inputs are in `util_moments.py`.
2. Run `plot_paper_a2dep_bar.ipynb` with `use_forward_isovector = True`.
   It reads the saved plateau and renormalization samples for the five
   analysis variants. The only change to the EMT inputs is the use of
   the diagonal forward matrix element for \(A_{20}^{u-d}(0)\).
   The constant and linear fits retain the paper's model weighting.
   The notebook uses the November 6 selected and alternative axial-charge
   samples to obtain the orbital results and their uncertainties.
3. The tables appear in the notebook. The figures, including all ten
   PRL result PDFs, are under `fig/plot_paper_forward/internal_ignore/`.
   Setting `use_forward_isovector = False` writes the dipole comparison
   to `fig/plot_paper_dipole/internal_ignore/`.

The separate referee checks continue to use their existing analysis and
plotting scripts. The Ward-identity comparison PDFs supplied by the
renormalization collaborators are manuscript inputs.

## Verification

- All 165 entries in PRD Tables VIII–X match after refitting from the saved plateau samples, including the printed uncertainty components.
- The replay matches all 1,905 ensemble and continuum sample arrays for A20, B20 and J across the five variants at relative tolerance 1e-7 and absolute tolerance 1e-10.
- All central values in PRD Table XI and the PRL result table match. Some orbital-angular-momentum statistical errors differ by a few last digits. Changing the pseudo-jackknife seed changes these differences.
- PRD Table V matches in all 26 entries in the full table replay. An isolated run of the mass notebook shifts one continuum value by 0.1 MeV because it starts with a different pseudo-jackknife random-number sequence.
- PRD Table VII matches in 21 of 24 entries when using the stated statistical-plus-AIC prescription for the nonsinglet errors. The saved nonsinglet replicas used in the EMT analysis carry the statistical errors from the source file. See `Zfactors.tsv` for both inputs. The other difference is D96 `Zgg`, 0.782(50) versus 0.781(50).
- The full plateau replay and tables are under `_ignore/submission_plateaus`. The separate replay from bare intercepts is under `_ignore/submission_intercepts`. The figure entry point check is in `_ignore/entrypoint_check`.
- The plot notebooks regenerate all 10 PRL figure files and 14 of the 45 PRD figure files. A separate exact-file check found 21 PRD PDFs in the original figure tree. Together these cover 31 distinct PRD files. The exact-file check is in `_ignore/published_samples/archived_figures.json`.
- The baseline verifies the final analysis from saved fit data. Upstream correlator construction, the full time-fit chain, and the renormalization-factor determinations require separate reruns.
