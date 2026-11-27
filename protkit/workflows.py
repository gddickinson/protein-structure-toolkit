"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "new-sequence", "title": "Characterise a new protein sequence",
     "goal": "From a bare sequence to a first annotation: size and charge, membrane topology, motifs, disorder and "
             "amphipathic helices.",
     "roles": ["Protein scientist", "Research associate (protein biochemistry)", "Ion-channel biophysicist"],
     "steps": [
         {"tool": "seq_props", "why": "Mass, pI and extinction coefficient for expression, purification and A280."},
         {"tool": "hydropathy_tm", "why": "How many TM helices and which loops face the cytoplasm."},
         {"tool": "motif_search", "why": "Glycosylation sites, P-loops, EF-hands, channel signatures (vs chance)."},
         {"tool": "low_complexity", "why": "Mask low-complexity stretches; flag disordered termini before cloning."},
         {"tool": "helix_moment", "why": "Find amphipathic helices (membrane-surface or pore-lining candidates)."}]},
    {"id": "family-coevolution", "title": "Family conservation and coevolution contacts",
     "goal": "Align a family, see which residues are conserved and which pairs coevolve (predicted contacts).",
     "roles": ["Computational biologist", "Structural bioinformatician", "Evolutionary biologist"],
     "steps": [
         {"tool": "msa", "why": "Put homologous residues in columns (or bring an alignment from MAFFT)."},
         {"tool": "identity_matrix", "why": "Check diversity and redundancy; group subfamilies."},
         {"tool": "nj_tree", "why": "Relationships with bootstrap support; spot paralogues among orthologues."},
         {"tool": "conservation", "why": "Invariant columns mark functional and structural residues."},
         {"tool": "coevolution", "why": "Top coupled pairs = predicted 3-D contacts (needs hundreds of sequences)."},
         {"tool": "contact_map", "why": "Compare predicted pairs with the contacts of a known structure or model."}]},
    {"id": "model-vs-experiment", "title": "Compare a predicted model with an experimental structure",
     "goal": "Decide which parts of an AlphaFold (or homology) model to trust and how it differs from experiment.",
     "roles": ["Structural bioinformatician", "Structural biologist", "Computational chemist (drug discovery)"],
     "steps": [
         {"tool": "pdb_summary", "why": "Check both files: chains, numbering, missing loops."},
         {"tool": "alphafold_confidence", "why": "pLDDT and PAE: which regions and domain placements are reliable."},
         {"tool": "superpose", "why": "Core vs global RMSD, TM-score and where the model deviates."},
         {"tool": "secondary_structure", "why": "Same helices and strands in model and experiment?"},
         {"tool": "ramachandran", "why": "Backbone geometry outliers point at modelling errors."}]},
    {"id": "pore-analysis", "title": "Ion-channel pore analysis",
     "goal": "Is this channel structure open or closed, where is the gate, and what lines the pore?",
     "roles": ["Ion-channel biophysicist", "Structural biologist", "Electrophysiologist"],
     "steps": [
         {"tool": "pdb_summary", "why": "Confirm the oligomer and chains; orient the pore along z if needed."},
         {"tool": "pore_profile", "why": "Radius along the axis; constrictions and their lining residues."},
         {"tool": "electrostatics", "why": "Charged rings at the mouths that attract or repel cations."},
         {"tool": "helix_moment", "why": "Is the pore-lining helix amphipathic (polar face towards the pore)?"},
         {"tool": "sasa", "why": "Which gate residues are exposed to the pore vs buried between helices."}]},
    {"id": "variant-impact", "title": "Assess the impact of missense variants",
     "goal": "Prioritise variants (e.g. channelopathy candidates) by conservation, structure and location.",
     "roles": ["Clinical / variant scientist", "Computational biologist", "Protein engineer"],
     "steps": [
         {"tool": "msa", "why": "Align orthologues with your protein first."},
         {"tool": "conservation", "why": "How constrained is each variant's position?"},
         {"tool": "variant_effect", "why": "Log-odds of the new residue in the family (SIFT-like), all substitutions."},
         {"tool": "sasa", "why": "Buried positions: variants likely destabilise the fold."},
         {"tool": "pockets", "why": "Variants lining a pocket may affect ligand or drug binding."}]},
]
