# Protein Sequence & Structure Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests
- [x] Own PDB / mmCIF / FASTA / aligned FASTA / PAE JSON readers (no Biopython)
- [x] 22 tools in 6 areas: sequence (5), families (4), coevolution & variants (2), structure (6), models & pockets (2),
      ion channels (3); every demo reports accuracy against synthetic ground truth
- [x] Synthetic generators: channel-like sequence, families evolved on known trees (true alignment, coevolving pairs,
      site preferences), NeRF-built structures (bundle, hairpin, coil, tetrameric pore, pocket cup, AlphaFold-style model)
- [x] 3-D viewer page (canvas, opens local PDB files in the browser), helix background, icon
- [x] 5 workflows, 58 glossary terms, README / usage guide / methods with measured validation

## Next
- [ ] Pseudo-likelihood DCA (plmDCA) next to mfDCA; benchmark on families with indirect coupling chains
- [ ] Iterative refinement for the MSA (re-align each sequence against the profile of the rest)
- [ ] Full DSSP features (pi-helices, bulges, bends) and the MolProbity Ramachandran contours
- [ ] Structure-based conservation mapping: write conservation / variant scores into the B-factor column
- [ ] Pore profile along a curved path (HOLE's capsule option) and lateral fenestration search
- [ ] Optional local-only helper to fetch a PDB / AlphaFold DB entry by ID (never used by tests or demos)

## Ideas
- [ ] TM-align-style sequence-independent structural alignment
- [ ] Poisson-Boltzmann electrostatics (finite differences) with a membrane slab
- [ ] Epistatic variant scores from the DCA couplings (EVmutation-style)
- [ ] Interface analysis for oligomers (buried area per chain pair, interface residues)
