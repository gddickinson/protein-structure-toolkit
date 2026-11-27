# Session log

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created and first full build
- Scaffolded from the shared analysis-toolkit template (registry -> CLI / web / static demo / tests).
- Built 22 tools (15 routine, 7 advanced) in six areas: Sequence (`seq_props`, `hydropathy_tm`, `pairwise_align`,
  `motif_search`, `low_complexity`), Families & evolution (`msa`, `conservation`, `nj_tree`, `identity_matrix`),
  Coevolution & variants (`coevolution`, `variant_effect`), Structure (`pdb_summary`, `superpose`, `ramachandran`,
  `secondary_structure`, `contact_map`, `sasa`), Models & pockets (`alphafold_confidence`, `pockets`), Ion
  channels (`pore_profile`, `electrostatics`, `helix_moment`). Removed the template's example `spots` tool.
- Decisions:
  - Own coordinate reader (`pdbio.py`: PDB fixed columns, all MODELs, first altloc; minimal mmCIF `_atom_site`).
  - Affine-gap DP vectorised per row (running-max trick); verified against a plain-Python reference in the tests.
  - Synthetic structures grown by NeRF from phi/psi with backbone + C-beta + one gamma atom. The simplified side
    chains are documented wherever they matter (SASA contrast, pockets).
  - Synthetic families track every residue's ancestral column, so true alignments, trees, invariant sites,
    coevolving pairs and per-site preferences (for variant fitness) are known exactly.
  - The pore demo is a homotetramer, so the symmetry axis is exact. A Leu gate is designed at 1.90 Å and a Thr
    ring at 3.08 Å.
  - No downloads anywhere; `python -m protkit examples` writes the demo inputs as files.
  - ruff E741 ignored (N, CA, C, O are the standard backbone variable names).
- Measured validation (demo, defaults): TM 6/6 (F1 0.91); pairwise accuracy 0.93; MSA SP 0.91 / CS 0.73; NJ RF 0,
  4/4 clades; conservation AUC 0.93; coevolution top-L/5 precision mfDCA 1.00 / 0.90 / 0.79 vs MI 1.00 / 0.83 /
  0.67 (300 / 60 / 40 sequences); variant AUC 0.74 vs 0.54 BLOSUM-only; superposition core RMSD 0.77 Å
  (expected ~0.69 Å), rotation error 0.85°; Ramachandran 0.03° error; DSSP Q3 0.91; SASA AUC 0.83; PAE domain
  ARI 1.0; pocket centre 3.0 Å (precision 0.94, recall 0.37); pore gate radius error 0.004 Å; electrostatics rings
  found within 0.4 Å; amphipathic helix 1/1.
- Front end: helix-wire background, helix icon, 3-D viewer page (`viewer.js`, `/api/structures`; opens local PDB
  files in the browser). 115 tests pass; ruff clean; static smoke test of all routes passes.
- Next: plmDCA, MSA refinement, conservation mapping onto B-factors, curved pore paths (see ROADMAP).
