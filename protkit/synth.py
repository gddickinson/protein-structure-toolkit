"""Synthetic data index and example files. The generators live in synth_seq.py (sequences, families),
synth_struct.py (coordinates) and synth_build.py (geometry helpers); everything is seeded, so demos and tests are
reproducible.

`write_examples(folder)` writes the demo inputs as ordinary files (FASTA, aligned FASTA, PDB, PAE JSON) so the
upload path of the web app and the command line can be tried on them.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import synth_seq, synth_struct
from .core_seq import to_fasta
from .pdbio import write_pdb


def write_examples(folder) -> list[Path]:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    seq, _ = synth_seq.membrane_protein()
    files["channel_protein.fasta"] = to_fasta([("synthetic_6TM_channel", seq)])
    fam = synth_seq.family()
    files["family_unaligned.fasta"] = to_fasta(list(zip(fam["names"], fam["seqs"])))
    files["family_aligned.fasta"] = to_fasta(list(zip(fam["names"], fam["true_rows"])), width=1000)
    s, _ = synth_struct.demo_protein()
    files["bundle_hairpin.pdb"] = write_pdb(s)
    p, _ = synth_struct.pore()
    files["tetrameric_channel.pdb"] = write_pdb(p)
    exp, model, _ = synth_struct.model_pair()
    files["reference_and_model.pdb"] = write_pdb(exp, "MODEL 1 reference, MODEL 2 model", models=[model])
    af, pae, _ = synth_struct.af_model()
    files["af_model.pdb"] = write_pdb(af)
    files["af_model_pae.json"] = json.dumps([{"predicted_aligned_error": pae.round(2).tolist(),
                                              "max_predicted_aligned_error": 31.75}])
    cup, _ = synth_struct.pocket_cup()
    files["pocket_cup.pdb"] = write_pdb(cup)
    paths = []
    for name, text in files.items():
        (out / name).write_text(text)
        paths.append(out / name)
    return paths
