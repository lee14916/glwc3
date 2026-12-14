# Gravitational form factors: project independence

These rules apply to this directory and every descendant.

- Keep scientific utilities and helper code inside project2/09_gravitationalFFs. Do not import, execute, AST-load, add sys.path entries for, or symlink code from other GLWC3 project directories.
- Copy the needed established utility definitions into this directory first, preserving their numerical conventions. Never automatically refresh these copies from another project. External project code requires the user's explicit instruction or approval; ask only if a local copy cannot meet the task.
- The local snapshots are util.py, util_moments.py and util_disconnected.py. Their origins and hashes are in data_aux/utility_snapshots.json. Copy any additional small mutable analysis reference inputs into this project as well; the B64 mass-fit snapshot is data_aux/ens2msq2pars_jk.pkl.
- Installed third-party packages and the explicitly configured HPC raw/production datasets outside GLWC3 remain external inputs. This does not permit live dependencies on code or mutable references in another GLWC3 project.
- When utility contents change, follow the repository's cache/provenance rules. A verified relocation of identical definitions must be recorded explicitly; do not silently rewrite old numerical results.
- Follow the shared GLWC3 coding guide and codex/AGENTS.md for the remaining project conventions. Commits and pushes still require explicit user permission.
