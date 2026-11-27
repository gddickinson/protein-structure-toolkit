# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8276, pick a tool, read its help, hover the **?** next to
   any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV. The
   **3-D viewer** page shows the demo structures in 3-D and opens your own PDB file locally in the browser.
2. **Command line**: `python -m protkit list`, `python -m protkit help TOOL`,
   `python -m protkit run TOOL my_file -p name=value -o results/`. Without a file a tool runs on its demo data.
3. **Python**:
   ```python
   from protkit import registry, io
   data = io.load_path("pdb", "my_structure.pdb")
   res = registry.get("sasa").execute(data, {"probe": 1.4})
   res.save("results/")      # result.json + PNGs + CSVs
   ```

To try the upload path on the synthetic inputs, write them as files: `python -m protkit examples examples/`
(a channel-like sequence, an unaligned and an aligned family, the bundle/hairpin/coil structure, the tetrameric
channel, a reference + model pair, an AlphaFold-style model with its PAE JSON, and the pocket cup).

## Input files

| kind | loader | what it accepts |
|---|---|---|
| `fasta` | `io.load_fasta` | FASTA text. Lines starting with `>` name a sequence; whitespace, digits and `*` are removed. Text without a header is read as one sequence. |
| `msa` | `io.load_msa` | Aligned FASTA. All rows must have the same length; `-` and `.` are gaps. Put your protein first for `variant_effect`. |
| `pdb` | `io.load_pdb` | PDB format (fixed columns; all MODELs kept, first altloc) or mmCIF (`.cif`; the `_atom_site` loop, author numbering, first model). Protein residues are standard amino acids (MSE counted as Met). |

Python callers can pass a list of `(name, sequence)` pairs, a FASTA string or a `pdbio.Structure` directly.

## Parameters that matter most

| tool | parameter | advice |
|---|---|---|
| `hydropathy_tm` | `window`, `threshold` | 19 / 1.6 are the Kyte-Doolittle defaults for TM helices. A smaller window (7-11) shows surface regions. |
| `pairwise_align` | `mode` | Use `local` when a domain is aligned against a full-length protein. |
| `msa` | `distance` | `alignment` is accurate up to ~40 sequences; `kmer` is faster for more. |
| `conservation` | `reweight` | Keep on: it stops one over-sampled subfamily dominating. |
| `nj_tree` | `n_boot` | 100 for a look, 1000 for publication. |
| `coevolution` | `method`, `top` | mfDCA is the better default; judge the top L/5 pairs, and only when Meff/L > 1. |
| `variant_effect` | `pseudo`, `threshold` | A larger pseudocount is more cautious for small families; -3 is about 20x less frequent than the wild type. |
| `superpose` | `core_cutoff` | 1-2 Å for models of the same protein; larger for distant homologues. |
| `secondary_structure` | `energy_cutoff` | -0.5 kcal/mol is DSSP's value. |
| `contact_map` | `atom`, `cutoff`, `min_sep` | CB < 8 Å with separation >= 6 matches the coevolution / CASP convention. |
| `sasa` | `n_points` | 96 points per atom is about 1 % precise; 960 for publication numbers. |
| `alphafold_confidence` | `pae_path`, `pae_cutoff` | Give the PAE JSON path to get domains; 10 Å separates domains that are confidently placed relative to each other. |
| `pockets` | `min_buried`, `spacing` | Raise `min_buried` (10-12) to keep only deep pockets; 1 Å spacing is a good compromise. |
| `pore_profile` | `axis` | `auto` works for symmetric homo-oligomers; for heteromers orient the pore along z (e.g. an OPM file) and choose `z`. |
| `electrostatics` | `ph`, `ionic_strength` | Charges follow the pH; salt sets how far charges act (Debye length ~8 Å at 150 mM). |
| `helix_moment` | `window`, `delta` | 18 / 100 deg for alpha helices; 11 for short helices; 160-180 deg for strands. |

## Worked examples

### Is this channel structure open or closed?

```bash
python -m protkit run pdb_summary channel.pdb          # chains, breaks, is the oligomer complete?
python -m protkit run pore_profile channel.pdb -p axis=z -p step=0.25 -o results/pore
python -m protkit run electrostatics channel.pdb -p axis=z
```

Read the minimum radius and the lining residues in `results/pore/result.json` (or the Constrictions CSV). A
hydrophobic ring below ~2.3 Å is usually a closed (dewetted) gate. Check whether the lining side chains are
complete in the file, because missing side chains make pores look wider.

### Which parts of an AlphaFold model can I trust?

```python
from protkit import io, registry
s = io.load_path("pdb", "AF-Q00000-F1-model_v4.pdb")
res = registry.get("alphafold_confidence").execute(
    s, {"pae_path": "AF-Q00000-F1-predicted_aligned_error_v4.json", "pae_cutoff": 10})
for m in res.metrics:
    print(m["label"], m["value"], m["unit"])
```

### Score patient variants against a family alignment

```bash
python -m protkit run msa orthologues.fasta -o results/msa          # or align with MAFFT
# save the aligned rows (results/msa/*Aligned_sequences*.csv) as aligned FASTA with your protein first, then
python -m protkit run variant_effect aligned.fasta -p "variants=R123W, G456S" -o results/var
```

### Compare a model with the experimental structure

Put both in one file (MODEL 1 = experiment, MODEL 2 = model, the same residue numbering) or use two chains:

```bash
python -m protkit run superpose both.pdb -p mode="two models" -p core_cutoff=2
python -m protkit run superpose complex.pdb -p mode="two chains" -p chain_a=A -p chain_b=B
```
