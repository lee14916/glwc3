# HPC coding guide

Use this alongside [the general coding guide](agents_glwc_coding.md) for cluster builds, CUDA, MPI, batch jobs and data transfers. Follow the active project instructions for scientific conventions and paths. Treat old jobs as evidence about a particular run.

## Start with a working example

- Read the closest validated group script for the same machine and calculation, the source it launches and a successful log. Compare the effective environment, executable, options, inputs and rank layout. Check inherited and explicitly unset variables too.
- Keep established settings in the script. Explain consequential deviations next to the setting. For example, check the device memory pool and CUDA connections separately. The validated Zfac and jPP launchers differ. Standalone GluonLoops uses no QUDA.
- Check the branch, local edits, upstream fixes and actual linked libraries before changing a dependency. Prefer a small verified fix. Explain which calculations it affects and keep experimental changes out of production.

## Write for the next person

- Open a program with its purpose, a runnable command and the output layout. Show filenames, dataset names, types, shapes, axis order and operator order. Put conventions needed to interpret the numbers next. Label machine-specific commands as examples.
- Keep physics and algorithms in portable source. Put ensemble, paths, measurement choices and resource requests in the launcher. Allow changes like momentum cut and stout levels without recompiling. Use a machine-specific launcher when the scheduler, environment or binding differs.
- Follow the newest neighboring Yan programs. Use meaningful names, brief stage comments and a common calculation for cases that differ only by parameters. Keep the order of the code close to the mathematics.
- Keep production sources and launchers together where the project specifies. For GluonLoops use `GluonLoops.cu` and `GluonLoops_aphroditi_b200.sbatch` in PLEGMA's `plegma/codes_by_Yan/`. Keep comparisons in GLWC3 and experiments under the project's ignored test area.

## Compile and run

- Reuse the configured build and compatible tuning cache. Confirm the GPU architecture, compiler, MPI, HDF5 and library paths. Build the requested target. Separate compilation, submission and execution. Submit only within the user's authorization. A test and a production launch are separate decisions.
- Estimate memory per GPU before choosing ranks. Include workspaces, halos and temporary buffers. Check volume and byte counts for overflow. Make rank mapping and synchronization explicit. A delay or a passing run cannot establish safe stream ordering.
- Keep the launcher in one reading order. Group editable settings at the top, explain the configuration list and path resolution, then show exact test and production commands. Keep stable execution logic below. Distinguish nodes, GPUs per job, configurations per job and the time limit per task.
- For new Slurm arrays, prefer a one-configuration test using production settings in a timestamped directory. Keep production data and logs separate. Preserve replica paths. Use a concurrency cap only for an identified reason. Keep the input list fixed while jobs use it.
- Stop clearly on missing input, conflicting output or invalid values. Check for collisions before submission and again at write time. Log completion per configuration after a successful close. Follow existing project conventions for retries and finish markers.

## Data and verification

- Store analysis values and the labels needed to read them. Prefer complex128 for complex doubles with h5py. Keep diagnostics such as the average plaquette in the log. Follow the general guide on HDF5 attributes. Update active readers and checks when the layout changes.
- Check outputs for missing configurations, shape, dtype, axis order, nonfinite values and unexpected zeros. Compare against trusted raw results over all available common entries. Report maximum absolute and meaningful elementwise relative errors, handling zero references separately. Check reconstructed momenta and both signs where relevant.
- Record which inputs, executable, job and hardware were tested. Separate scheduler completion from numerical agreement. State what remains untested. Keep old debugging steps out of the current comparison.
- Combine useful tests in few allocations. Compare equivalent work and separate input, setup, computation, output and queue time. Report elapsed time and GPU-hours. Reuse buffers and batch configurations when measurements support it.
- For large transfers, check the required list, available space, scratch retention and source availability. Keep progress recoverable across disconnects. Verify completeness and report whether sizes or checksums were checked.

## Cyclone / Aphroditi only

Use account `qcd` and **B200 only** (`b200`, `sm_100`), including short tests. Never use A100 as a fallback or rebuild its stack. Keep GPU runs and heavy processing on compute nodes.

Example for the existing Cyclone checkout

```bash
source ~/workspace/PLEGMA/scripts/env-b200.sh
make -C ~/workspace/PLEGMA/build/plegma-hip_compile_Yan-b200 -j1 GluonLoops
```

Yan's target names match the source basenames. Executables are under `plegma/codes_by_Yan/` in the build tree. Check `~/workspace/PLEGMA/README.txt` and the current launcher before running.
