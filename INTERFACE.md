# INTERFACE: navigation map

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, tools table, quick start, web app, CLI, Python API, input formats, validation summary |
| `CLAUDE.md` | Collaboration notes for Claude Code |
| `ROADMAP.md` / `SESSION_LOG.md` | Plans (Done / Next / Ideas) and dated session entries |
| `docs/usage_guide.md` | Inputs, key parameters, worked examples |
| `docs/methods.md` | Per tool: algorithm, validation as measured, references |
| `docs/img/` | Screenshots used by the README (from `scripts/screenshots.py --shots`) |
| `run_web.py` | Start the FastAPI app on http://127.0.0.1:8276 |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `pyproject.toml` | Package metadata, ruff (E741 ignored: N, CA, C, O names), pytest settings |
| `requirements*.txt` | Pinned dependencies (numpy, scipy, scikit-learn, Pillow, FastAPI...; no Biopython) |

## Package `protkit/`: framework (from the shared template)
| Module | Contents |
|---|---|
| `registry.py` | `Param`, `Tool` (resolve / execute / describe), `register`, `get`, `all_tools`, `areas`, `LEVELS` |
| `results.py` | `Result`: `metric`, `image` (with point overlays), `table`, `plot`, `note`, `to_dict`, `save` |
| `render.py` | Colour maps (`lut`), `to_rgb`, `to_png_data_url` |
| `io.py` | Loaders by input kind: `load_fasta`, `load_msa`, `load_pdb` (+ template image/table/text); `load`, `load_path`, `KINDS` |
| `cli.py` | `list`, `help TOOL`, `run TOOL [FILE] -p k=v -o DIR`, `examples [DIR]` |
| `glossary.py` | `GLOSSARY` (58 terms) |
| `workflows.py` | `WORKFLOWS` (5 workflows with roles and steps) |

## Package `protkit/`: science
| Module | Key functions |
|---|---|
| `seqdata.py` | `AA`, `THREE`, `RESIDUE_MASS`, `PKA_SETS`, `KYTE_DOOLITTLE`, `EISENBERG`, `BACKGROUND`, `BLOSUM62`, `encode`, `blosum_lookup` |
| `core_seq.py` | `parse_fasta`, `to_fasta`, `molecular_weight`, `net_charge`, `isoelectric_point`, `extinction_coefficient`, `gravy`, `window_mean`, `hydropathy_profile`, `predict_tm`, `segments`, `segment_overlap_scores`, `residue_f1`, `local_entropy`, `low_complexity`, `charge_hydropathy`, `PROSITE_LIBRARY`, `prosite_to_regex`, `find_motifs`, `expected_random_hits` |
| `core_align.py` | `gotoh` (vectorised affine-gap DP on any score matrix), `align_pair` -> `PairAlignment` (`stats`), `aligned_pairs`, `profile`, `profile_scores`, `align_profiles` |
| `core_msa.py` | `progressive_msa`, `pairwise_distances`, `kmer_distance`, `sp_score`, `column_score`, `onehot`, `sequence_weights`, `column_freqs`, `shannon_conservation`, `js_conservation`, `identity_matrix`, `consensus`, `roc_auc` |
| `core_tree.py` | `Node`, `neighbour_joining`, `upgma`, `splits`, `robinson_foulds`, `kimura`, `distance_matrix`, `bootstrap`, `newick`, `layout` |
| `core_coevo.py` | `coevolution` (MI or mfDCA + APC), `mutual_information`, `mfdca`, `apc`, `top_pairs`, `precision` |
| `pdbio.py` | `Structure` (per-atom arrays; `residues`, `atom_coords`, `sequence`, `select`, `models`), `parse_pdb`, `parse_mmcif`, `read_structure`, `write_pdb`, `load_pae` |
| `core_geom.py` | `kabsch`, `superpose`, `core_superpose`, `tm_score`, `rotation_angle`, `radius_of_gyration`, `gyration_shape`, `dihedral`, `backbone_dihedrals`, `rama_region`, `distance_matrix`, `contacts`, `contact_order`, `chain_breaks` |
| `core_dssp.py` | `amide_h`, `hbond_energy`, `assign` (DSSP-like letters + H-bond matrix), `to_q3`, `q3_accuracy`, `ss_segments` |
| `core_sasa.py` | `sphere_points`, `shrake_rupley`, `residue_sasa`, `two_sphere_sasa` (analytic check) |
| `core_pore.py` | `vdw_radii`, `symmetry_axis`, `pore_profile`, `constrictions`, `lining_atoms`, `classify_radius`, `find_pockets`, `pocket_lining` |
| `core_helix.py` | `moment`, `moment_profile`, `classify_window`, `residue_charges`, `dipole`, `debye_length`, `potential` |
| `draw.py` | Pillow pictures: `scene` (orthographic 3-D projection of traces/spheres/points), `trace_segments`, `tree_image`, `helical_wheel`, `plddt_colour`, `cmap_colours` |
| `synth_seq.py` | `membrane_protein`, `amphipathic_protein`, `balanced_tree`, `evolve` (rates, preferences, invariant sites, coevolving pairs, indels, true alignment), `family`, `coevolving_family` |
| `synth_build.py` | NeRF `place`, `build_chain`, `ideal_cb`, `ideal_helix` (screw axis on z), `apply`, `rot_axis`, `facing`, `set_sequence`, `to_structure`, `ca_loop` |
| `synth_struct.py` | `bundle`, `hairpin`, `coil`, `demo_protein`, `model_pair`, `pore`, `pocket_cup`, `af_model` |
| `synth.py` | `write_examples(folder)`: demo inputs as FASTA / PDB / JSON files |

## Tools (`protkit/tools/`, one module per area; `common.py` = shared helpers)
| Module | Tools |
|---|---|
| `common.py` | `unpack` (demo dict vs upload), `records`, `structure`, `backbone`, `labels`, `trace_image`, `chain_colours`, `series`, `band` |
| `sequence.py` | `seq_props`, `hydropathy_tm` |
| `sequence2.py` | `pairwise_align`, `motif_search`, `low_complexity` |
| `family.py` | `msa`, `conservation` (+ `demo_family`, `big_family`, `alignment_image`) |
| `family2.py` | `nj_tree`, `identity_matrix` |
| `coevo.py` | `coevolution`, `variant_effect` (+ `parse_variants`, `variant_scores`) |
| `structure.py` | `pdb_summary`, `superpose`, `ramachandran` |
| `structure2.py` | `secondary_structure`, `contact_map`, `sasa` |
| `models.py` | `alphafold_confidence` (+ `pae_domains`), `pockets` |
| `channel.py` | `pore_profile`, `electrostatics` |
| `helix.py` | `helix_moment` |

## Web (`protkit/web/`)
| File | Contents |
|---|---|
| `app.py` | FastAPI: `/api/info`, `/api/tools`, `/api/demo/{id}`, `POST /api/run/{id}`, `/api/glossary`, `/api/workflows`, `/api/structures`, `/api/docs/{name}`; `STATIC_ENDPOINTS` |
| `structures.py` | `structures()`: C-alpha traces, pore spheres and pocket points of the demo structures for the viewer |
| `static/core.js`, `style.css` | Shared kit (do not edit) |
| `static/main.js`, `index.html` | Router entry, lazy pages, nav (incl. 3-D viewer) |
| `static/tools.js`, `result.js`, `plot.js`, `md.js`, `docs.js`, `workflows.js`, `home.js`, `static_api.js` | Template pages and renderers |
| `static/viewer.js` | 3-D viewer page (canvas, drag/auto-rotate, colour modes) + `parsePdbCA` (local PDB file) |
| `static/background.js` | Faint rotating helix wires (off under reduced motion) |
| `static/style_app.css`, `icon.svg` | Project palette and styles, helix icon |
| `static/*.test.mjs` | Node tests: plot ticks, viewer PDB parser |

## Scripts and tests
| Path | Purpose |
|---|---|
| `scripts/build_static.py` | Export the static demo site (API responses as JSON) |
| `scripts/screenshots.py` | Playwright smoke test; `--shots` writes `docs/img/*.png` |
| `tests/test_registry.py`, `tests/test_web.py` | Template contract tests (every tool documented, demo runs, web API, static build, JS) |
| `tests/test_sequence.py` | Masses, pI, TM recovery, alignment accuracy, brute-force Gotoh check, PROSITE, LC/disorder, FASTA loader |
| `tests/test_family.py` | MSA SP score, NJ exactness, bootstrap vs true tree, conservation AUC, clustering ARI |
| `tests/test_coevolution.py` | Planted-pair precision (mfDCA and MI), APC, variant-score AUC vs BLOSUM, variant parsing |
| `tests/test_structure.py` | PDB/mmCIF round trips, altloc, Kabsch, analytic geometry and SASA, DSSP Q3, tool truth metrics |
| `tests/test_channels.py` | Pore radius vs design, electrostatics rings, dipole, hydrophobic moment, pLDDT/PAE domains, pockets |

## Data flow
Upload / file -> `io.load(kind)` (`fasta` -> list of (name, seq); `msa` -> aligned rows; `pdb` -> `pdbio.Structure`)
-> `Tool.execute` -> tool `_run` (calls `core_*` functions; demo input = `{"data", "truth"}` from `synth_*`) ->
`Result` (metrics vs truth, images via `render`/`draw`, plots, tables) -> JSON for the web app / static site, or
`Result.save` for the CLI.
