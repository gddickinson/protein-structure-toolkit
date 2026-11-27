"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "Alpha helix": "Right-handed helical backbone conformation, 3.6 residues per turn, held by C=O(i) to N-H(i+4) "
                   "hydrogen bonds; phi/psi near -60/-45 degrees.",
    "Beta strand": "Extended backbone segment (phi/psi near -120/+130) that pairs with other strands through "
                   "hydrogen bonds to form a sheet.",
    "Amphipathic helix": "A helix with hydrophobic residues on one face and polar ones on the other, so it can lie at "
                         "a membrane surface or line a water-filled pore.",
    "Hydrophobic moment": "Vector sum of residue hydrophobicities around a helical wheel; large when one face is "
                          "hydrophobic (Eisenberg 1982).",
    "Hydropathy": "A residue's preference for water vs oil on a numeric scale (Kyte-Doolittle: Ile +4.5 to Arg -4.5).",
    "Transmembrane helix": "An alpha helix of about 20 mostly hydrophobic residues that spans the ~30 Å lipid core.",
    "Positive-inside rule": "Loops of membrane proteins facing the cytoplasm carry more Lys and Arg than those "
                            "facing outside (von Heijne).",
    "Isoelectric point (pI)": "The pH at which a protein's net charge is zero; it is least soluble and does not move "
                              "in an electric field there.",
    "Extinction coefficient": "How strongly a protein absorbs 280 nm light per molar concentration per cm (from "
                              "its Trp, Tyr and cystines); converts A280 to concentration.",
    "BLOSUM62": "Substitution matrix of log-odds scores for amino-acid pairs, derived from conserved blocks of "
                "sequences clustered at 62 % identity.",
    "Affine gap penalty": "Gap cost = opening penalty + extension penalty x (length - 1), so one long gap is "
                          "cheaper than many short ones.",
    "Global alignment": "Alignment of two sequences end to end (Needleman-Wunsch).",
    "Local alignment": "Alignment of the best matching parts of two sequences only (Smith-Waterman).",
    "Percent identity": "Identical residues divided by aligned (non-gap) positions.",
    "Multiple sequence alignment (MSA)": "Many homologous sequences arranged so equivalent residues share a column.",
    "Guide tree": "The merge order used by a progressive aligner; not meant as a phylogeny.",
    "Profile": "Column-by-column amino-acid frequencies of an alignment, used to align alignments.",
    "Sum-of-pairs score": "Fraction of truly homologous residue pairs that an alignment places in the same column.",
    "Neighbour joining": "Fast distance-based tree-building method that joins the pair minimising the total tree "
                         "length at each step.",
    "Bootstrap support": "Percentage of trees built from resampled alignment columns that contain a given branch.",
    "Robinson-Foulds distance": "Number of branches (bipartitions) found in only one of two trees.",
    "Conservation": "How little a position varies across a protein family; high conservation suggests constraint.",
    "Jensen-Shannon divergence": "Symmetric measure of difference between two distributions; here a column's residue "
                                 "frequencies vs background.",
    "Effective number of sequences (Meff)": "Number of sequences after down-weighting near-duplicates; measures the "
                                            "real information in an alignment.",
    "Coevolution": "Correlated changes at two positions across a family, typical of residues in contact.",
    "Mutual information": "How much knowing the residue in one column tells you about another column.",
    "Direct coupling analysis (DCA)": "Statistical model that separates direct pair couplings from indirect "
                                      "correlations transmitted through other residues.",
    "Average product correction (APC)": "Subtracts the background coupling expected from each column's average, "
                                        "removing phylogenetic and entropic noise.",
    "Contact map": "Matrix showing which residue pairs are close in 3-D (e.g. C-beta < 8 Å).",
    "Contact order": "Average sequence separation of contacting residues relative to chain length.",
    "Kabsch algorithm": "SVD-based method that finds the rotation minimising the RMSD between two matched point sets.",
    "RMSD": "Root-mean-square deviation between matched atoms after superposition, in Å.",
    "TM-score": "Length-normalised structural similarity score between 0 and 1; > 0.5 usually means the same fold.",
    "GDT_TS": "Global distance test: mean % of residues within 1, 2, 4 and 8 Å of the reference.",
    "Radius of gyration": "Root-mean-square distance of atoms from their centre: a measure of compactness.",
    "Ramachandran plot": "Scatter of backbone phi and psi angles; allowed regions reveal secondary structure and "
                         "modelling errors.",
    "Dihedral angle": "Rotation angle about a bond defined by four atoms (phi: C-N-CA-C; psi: N-CA-C-N).",
    "DSSP": "Standard algorithm assigning secondary structure from backbone hydrogen-bond patterns.",
    "Solvent-accessible surface area (SASA)": "Surface traced by the centre of a water-sized probe rolling over the "
                                              "protein, in Å².",
    "Relative exposure": "A residue's SASA in the protein divided by its SASA alone; < 0.2 is usually called buried.",
    "pLDDT": "AlphaFold's per-residue confidence (0-100), stored in the B-factor column of its model files.",
    "PAE": "Predicted aligned error: AlphaFold's expected position error of residue x when aligned on residue y; "
           "tells you if domains are placed reliably relative to each other.",
    "B-factor": "Temperature factor of an atom in a crystal structure, reflecting its mobility or disorder.",
    "Pore radius profile": "Radius of the largest sphere that fits through a channel at each position along its axis.",
    "Hydrophobic gate": "A ring of hydrophobic residues narrow enough to exclude water, closing a channel without "
                        "physically occluding it.",
    "Selectivity filter": "The narrowest, often polar or carbonyl-lined, part of a channel that discriminates between "
                          "ions (e.g. TVGYG in K+ channels).",
    "Hydrated ion radius": "Effective radius of an ion with its shell of water molecules (K+ about 3.3 Å, Ca2+ about "
                           "4.1 Å).",
    "Pocket": "Concave, enclosed region of a protein surface where small molecules can bind.",
    "Buriedness": "How enclosed a point is by protein, here the number of lines that hit protein on both sides.",
    "Debye length": "Distance over which ions in solution screen an electric charge (about 8 Å at 150 mM salt).",
    "Dipole moment": "Separation of positive and negative charge in a molecule, in Debye (1 e·Å = 4.8 D).",
    "Missense variant": "A DNA change that substitutes one amino acid for another.",
    "Log-odds score": "Logarithm of how much more (or less) likely an event is than expected; negative = disfavoured.",
    "Low complexity": "Sequence stretch dominated by a few amino acids (poly-Q, Ser/Gly repeats).",
    "Intrinsically disordered region": "Part of a protein with no fixed 3-D structure on its own, often charged and "
                                       "poor in hydrophobic residues.",
    "PROSITE pattern": "Compact notation for sequence motifs: x = any, [ST] = one of, {P} = not P, x(2) = repeats.",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
    "Homo-tetramer": "A complex of four identical subunits, typical of K+ channels and IP3 receptors.",
}
