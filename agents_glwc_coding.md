# General Coding Guide

This guide contains reusable engineering practices. It does not define repository-specific ownership, file locations, data layouts, analysis selections, or project workflow. For N-sigma project context, consult `project2/07_Nsgm/AGENTS.md` when that project is in scope, and verify its time-sensitive details against current code and data.

For cluster builds, GPU programs, job scripts and transfers, also read [the HPC coding guide](agents_hpc_coding.md).

## Before Editing

- Read the relevant code, tests, repository instructions, and working-tree state before changing behavior.
- Follow the local architecture and established helpers. Keep edits within the ownership boundaries and behavior implied by the request.
- Preserve user changes and unrelated work. Never revert edits you did not make. Ask how to proceed only when a conflicting change prevents safe completion.
- Obtain authorization before modifying files the user controls. Authorization for one change is not blanket permission for later changes.
- Prefer `rg`/`rg --files` for code search and structured parsers for structured formats.

## Implementation

- Make the smallest coherent change that solves the problem. Avoid unrelated refactors, abstractions without a clear payoff, and metadata churn.
- Prefer existing frameworks, libraries, and helper APIs. For domain problems with established engines or standards, use a proven implementation unless the user explicitly requests otherwise.
- Keep names descriptive and code understandable to the intended maintainer. Add comments only to explain non-obvious reasoning or invariants.
- Use lowercase `_jk` when a name needs to distinguish jackknife data from raw data. When jackknife data are the default in a block, use the unqualified name and label the other representation where needed.
- Keep short, single-use expressions at or next to their use. Inline a literal or short pattern when it reads clearly. Keep a descriptive name for shared definitions, user settings, and longer expressions that explain the calculation.
- Use ordinary control flow and built-in file handling where practical. Give a helper one clear job, and name it for what it guarantees. Keep distinct pipeline stages easy to run on their own. Within a stage, reuse common code and vectorize repeated numerical work when the axes stay clear.
- For rare, recoverable failures, report the problem and let the user retry or remove incomplete output. When continuing could overwrite data or give a wrong result, stop with a clear error before proceeding. Add recovery logic when it addresses a concrete risk.
- Put user-adjustable settings near the start of a script or expose them as clearly named options with defaults. Open a script with a short description of its inputs, outputs, and a command to run it. Use brief comments for the main steps.
- Use datasets for required HDF5 values. Ask the user for explicit approval before using an HDF5 attribute, and explain what benefit the attribute provides.
- In comparison notebooks, show the exact external commands and paths in Markdown. Keep Python cells focused on loading the results and doing the comparison. Keep historical debugging cells out of the current comparison when they no longer explain the result.
- When the user chooses a clean cutover, update the active callers and examples to the new names and drop compatibility aliases from that cutover.
- Import the user's generic utility module as `import util as yu`, matching the established notebooks. Do not shorten this alias to `u`.
- Use ASCII by default unless the file's existing content or the domain requires other characters.
- Use patch-based edits for manual changes. Do not use shell redirection or ad hoc scripts as a substitute for deliberate file edits. Formatting tools and clearly mechanical transformations are exceptions.
- Never use destructive Git or filesystem commands without explicit authorization. Avoid force pushes and interactive Git workflows when a noninteractive alternative is available.
- Cache validity includes the input samples and the fit setup: model, ranges, cuts, covariance/mask, fixed parameters, priors, downsampling, and any data captured by callbacks. Include effective defaults rather than only explicit keywords. After changing the scientific implementation itself, invalidate or version the affected caches even when the data and call arguments are unchanged; a configuration hash is not automatically a code-version hash.

## Paper Figures

- Run exploratory tests not intended for publication in the code executor. If a file is needed, keep the one-off runner and its outputs in the project's ignored scratch area, not among maintained analysis sources.
- Once a result or figure is adopted for the paper, integrate its reproducible analysis and plotting into the canonical Git-tracked notebooks/scripts and reproduction inventory. A scratch script or saved figure alone is not a publication source. Keep scratch runners limited to orchestration of maintained code; do not leave essential analysis, fit selections, or plotting logic only in ignored files.
- Use the user's existing utility libraries, especially their fitting and resampling functions, for exploratory and publication analyses alike. Preserve their covariance, normalization, uncertainty, and cache conventions. Do not independently reimplement fitting logic or silently substitute a different fitter; discuss missing functionality before extending or replacing a user-controlled utility.
- Before changing a publication figure, inspect its current rendered version, plotting code, and manuscript caption. Extend the established style and helper APIs rather than designing a new presentation. Preserve color groups, marker meanings, open/filled conventions, reference bands, typography, and error-bar treatment unless a change is requested.
- Paper figures have no plot titles, explanatory footers, or grid lines by default. Keep interpretation in the discussion and identify displayed quantities, symbols, and methods in captions, not below the axes. Do not routinely explain statistical/systematic errors in captions unless the user requests it. Keep only the axis labels, concise method/group labels, legends, and annotations needed to identify the plotted results. Do not add numerical result columns unless requested. Deliberate group separators are not grid lines.
- Use the existing paper-style settings and check readability at the intended column or page width. Preview figures intended for a paper must already follow these publication conventions; general display or diagnostic plots may use a different presentation.
- When splitting a comparison, keep each analysis identifiable by the same marker across panels. Do not change a selected alternative to the default marker merely because it becomes the sole point in its row. Center a requested reference band on the selected result and use the specified uncertainty.
- Inner and outer error bars use the same line weight and cap length. Draw both behind opaque white-filled open markers so error-bar lines and caps do not appear inside the symbols.
- Before/after comparisons must execute the same maintained analysis and plotting source, changing only the authorized inputs or settings. An ignored runner may orchestrate that source, but must not reimplement it. Keep display thinning separate from the fit support.

## Verification and Handoff

- When plotting under repository-specific Matplotlib defaults, use the established reference-line helper or set both the line style and marker explicitly. Check the rendered figure: an inherited empty line style can leave only endpoint markers. Offset estimates sharing a plot row enough to distinguish their markers and error bars.

- Scale tests to the risk and reach of the change. Run relevant existing tests or checks; do not add new tests unless requested or necessary to validate risky behavior.
- Routine publication reproduction runs the required analysis/plotting path and its upstream dependencies, not every historical diagnostic. When narrowing an execution path, verify that its exported samples and used figures agree with the original path. Preserve diagnostic source and distinguish unexecuted outputs from freshly verified results.
- Report what changed, why, what verification ran, and any important limitation. Do not claim tests or checks passed if they were not run.
- Keep generated outputs, caches, and diagnostics out of source directories unless the project explicitly requires them there.
- Check the final diff and working-tree status. Preserve unrelated changes and identify the files that remain modified.
