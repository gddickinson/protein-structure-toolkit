# Protein Sequence & Structure Toolkit

`protkit` is a Python toolkit for analysing protein sequences, families and 3-D structures, with a slant towards ion
channels. It has 22 tools in six areas: sequence properties, transmembrane prediction, alignment, conservation,
trees, coevolution contacts, variant scoring, structure comparison, secondary structure, solvent accessibility,
AlphaFold confidence, pockets, channel pore radius and electrostatics. Each method is implemented from its
published description with numpy/scipy and has its own PDB/mmCIF and FASTA readers (no Biopython). Every tool
comes with a synthetic demo whose answer is known, and each result reports how close the method gets to that
answer. You can use the tools from a local web app, the command line or Python.

![Home page](docs/img/home.png)

## Who it is for

- **Lab tasks:** characterising a new protein, choosing constructs and mutations, comparing a predicted model with
  an experimental structure, deciding whether a channel structure is open or closed, triaging missense variants,
  finding conserved and coevolving residues in a family.
- **Job roles:** protein scientist, structural bioinformatician, computational biologist (drug discovery),
  ion-channel biophysicist, computational chemist.

## Tools

| id | area | level | what it does |
|---|---|---|---|
| `seq_props` | Sequence | routine | Molecular weight, pI, net charge, extinction coefficient, GRAVY, composition |
| `hydropathy_tm` | Sequence | routine | Kyte-Doolittle hydropathy, TM helix prediction, positive-inside topology |
| `pairwise_align` | Sequence | routine | Needleman-Wunsch / Smith-Waterman, BLOSUM62, affine gaps, identity |
| `motif_search` | Sequence | routine | PROSITE-syntax motifs (library + custom) with expected chance hits |
| `low_complexity` | Sequence | routine | SEG-like entropy masking and charge-hydropathy disorder |
| `msa` | Families & evolution | routine | Progressive multiple alignment (UPGMA guide tree, profile-profile) |
| `conservation` | Families & evolution | routine | Jensen-Shannon / Shannon conservation per column |
| `nj_tree` | Families & evolution | routine | Neighbour-joining tree (Kimura distances) with bootstrap |
| `identity_matrix` | Families & evolution | routine | Percent-identity matrix and average-linkage clustering |
| `coevolution` | Coevolution & variants | advanced | MI-APC and mean-field DCA contact prediction |
| `variant_effect` | Coevolution & variants | advanced | Log-odds scores of all missense variants from the family (SIFT-like) |
| `pdb_summary` | Structure | routine | PDB/mmCIF parsing: chains, breaks, ligands, sequence, Rg, shape |
| `superpose` | Structure | routine | Kabsch superposition, global/core RMSD, TM-score, GDT_TS |
| `ramachandran` | Structure | routine | phi/psi angles, region counts, outliers |
| `secondary_structure` | Structure | routine | Simplified DSSP from backbone H-bond energies |
| `contact_map` | Structure | routine | Distance matrix, contacts, contact order |
| `sasa` | Structure | routine | Shrake-Rupley accessible surface per atom and residue |
| `alphafold_confidence` | Models & pockets | advanced | pLDDT bands, low-confidence regions, domains from PAE |
| `pockets` | Models & pockets | advanced | Grid buriedness pocket detection (LIGSITE-like) |
| `pore_profile` | Ion channels | advanced | HOLE-like pore radius profile, constrictions, lining residues |
| `electrostatics` | Ion channels | advanced | Charges at a pH, dipole, charge per slab, screened potential on the axis |
| `helix_moment` | Ion channels | advanced | Hydrophobic moment, Eisenberg plot, helical wheel |

## Quick start

```bash
git clone https://github.com/gddickinson/protein-structure-toolkit.git
cd protein-structure-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt
python -m protkit list                  # all tools
python -m protkit run pore_profile      # run on the synthetic demo; results in results/pore_profile/
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8276 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).

Pick a tool, read its help, hover the **?** next to any parameter, upload a file (or keep the demo data) and press
**Run**. The **3-D viewer** page rotates the demo structures, and it can open your own PDB file in the browser
without uploading it.

![Pore profile tool](docs/img/tool_pore_profile.png)

## Command line

```bash
python -m protkit help superpose                              # what it does, parameters, references
python -m protkit run superpose my_two_models.pdb -p core_cutoff=1.5 -o results/sup
python -m protkit run alphafold_confidence AF-model.pdb -p pae_path=AF-model_pae.json
python -m protkit examples examples/                          # write the demo inputs as FASTA / PDB / JSON files
```

Each run writes `result.json`, one PNG per image and one CSV per table.

## Python API

```python
from protkit import io, registry
s = io.load_path("pdb", "channel.pdb")                        # pdbio.Structure
res = registry.get("pore_profile").execute(s, {"axis": "z"})
print(res.metrics)
res.save("results/pore")

from protkit.core_align import align_pair                     # the pure functions are importable too
al = align_pair("MKTAYIAKQR", "MKTAHIAKQR")
print(al.a, al.b, al.stats()["identity"])
```

## Static demo site

`python scripts/build_static.py --out site` exports every tool's description and demo result (computed by the
Python code) as JSON next to the front end, so the site can be hosted without a server. Running tools on your own
files or with other parameters needs the local app.

## Input formats

| kind | used by | format |
|---|---|---|
| `fasta` | sequence tools, `msa` | FASTA (`>name` + sequence lines); a bare sequence also works; gaps/digits removed |
| `msa` | `conservation`, `nj_tree`, `identity_matrix`, `coevolution`, `variant_effect` | aligned FASTA, all rows the same length, `-` or `.` = gap |
| `pdb` | structure, model and channel tools | PDB (ATOM/HETATM, all MODELs kept) or mmCIF (`_atom_site` loop); first altloc |

`superpose` reads two structures from one file (MODEL 1 = reference, MODEL 2 = model, or two chains).
`alphafold_confidence` reads pLDDT from the B-factor column and, optionally, a PAE JSON file (`pae_path`).
The toolkit never downloads anything: get structures from the PDB or the AlphaFold DB yourself and open the files.

## Validation summary

Measured by running each tool's demo with default parameters (synthetic data with known answers; see
`docs/methods.md` for details and harder conditions):

| tool | check | result |
|---|---|---|
| `hydropathy_tm` | planted TM helices found / residue F1 | 6/6, F1 0.91, mean boundary shift 2.1 residues |
| `pairwise_align` | true residue pairs reproduced (A1 vs C2, 54 % identity) | 0.93 |
| `msa` | sum-of-pairs / column score vs simulated alignment (16 seqs) | 0.91 / 0.73 |
| `nj_tree` | Robinson-Foulds distance to true tree; clades recovered | 0 of 26; 4/4 (mean bootstrap 95 %) |
| `conservation` | AUC invariant columns; Spearman vs true rate | 0.93; 0.90 |
| `coevolution` | precision of top-L/5 pairs (planted), 300 / 60 / 40 sequences | mfDCA 1.00 / 0.90 / 0.79; MI 1.00 / 0.83 / 0.67 |
| `variant_effect` | AUC damaging (vs BLOSUM62-only baseline); Spearman | 0.74 (0.54); 0.49 |
| `superpose` | core RMSD (expected ~0.69 Å); rotation error; moved helix F1 | 0.77 Å; 0.85°; 0.84 |
| `ramachandran` | mean phi/psi error vs designed angles | 0.03° |
| `secondary_structure` | Q3 vs designed SS | 0.91 |
| `sasa` | single-sphere area error; AUC core vs surface | 0.0 %; 0.83 |
| `alphafold_confidence` | low-pLDDT F1 vs disordered; PAE domain ARI | 1.00; 1.00 |
| `pockets` | top pocket centre error; precision / recall of cavity points | 3.0 Å; 0.94 / 0.37 |
| `pore_profile` | gate radius error (designed 1.90 Å); polar ring error (3.08 Å) | 0.004 Å; 0.0002 Å |
| `electrostatics` | acidic / basic ring located by the potential | yes (0.4 Å) / yes (0.1 Å) |
| `helix_moment` | planted amphipathic helix found; TM helix wrongly called | 1/1; 0 % |

The demos are deliberately clean, so these numbers show that each method is implemented correctly. They do not
predict accuracy on real proteins, which is usually lower (see each tool's **Pitfalls**).

## Testing

```bash
python -m pytest -q                      # registry contract, web API, static build, JS, per-area accuracy tests
python -m ruff check .
python scripts/screenshots.py --static "" tools tool/pore_profile   # browser smoke test (Playwright)
```

## Project layout

```
protkit/            package: registry, results, io, pdbio, core_*.py (methods), synth_*.py (demo data), draw.py
protkit/tools/      one module per area; each registers its tools
protkit/web/        FastAPI app, viewer payload, static/ front end (plain ES modules)
scripts/            build_static.py, screenshots.py
tests/              contract tests + test_sequence/family/coevolution/structure/channels.py
docs/               usage_guide.md, methods.md, img/
```

`INTERFACE.md` maps every module and function.

![3-D viewer](docs/img/viewer.png)

## Credits

Built by George Dickinson with Claude Code (Anthropic). The methods belong to their authors, who are credited
on each tool page and in `docs/methods.md`: Needleman & Wunsch, Smith & Waterman, Gotoh, Henikoff & Henikoff
(BLOSUM62), Kyte & Doolittle, von Heijne, Wootton & Federhen (SEG), Uversky, Feng & Doolittle, Thompson et al.
(ClustalW), Capra & Singh, Saitou & Nei, Felsenstein, Morcos et al. (DCA), Dunn et al. (APC), Ng & Henikoff (SIFT),
Kabsch, Zhang & Skolnick (TM-score), Kabsch & Sander (DSSP), Shrake & Rupley, Jumper et al. (AlphaFold),
Hendlich et al. (LIGSITE), Smart et al. (HOLE), Eisenberg et al. All demo data are synthetic and generated by the
code.

## Licence

MIT (see `LICENSE`).
