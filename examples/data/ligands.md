# Reference ligands

Every SMILES here was taken from the RCSB chemical component definition and is
recorded with the query that produced it. None were written from memory.

Reproduce any row with:

```bash
curl -sL https://data.rcsb.org/rest/v1/core/chemcomp/<ID>
```

and read `pdbx_chem_comp_descriptor` where `type = SMILES_CANONICAL` and
`program = OpenEye OEToolkits`.

---

## X77 — non-covalent SARS-CoV-2 Mpro inhibitor

**Use this one for pose-variance work.**

```
CC(C)(C)c1ccc(cc1)N([C@H](c2cccnc2)C(=O)NC3CCCCC3)C(=O)c4c[nH]cn4
```

| | |
|---|---|
| Component ID | `X77` |
| Structure | [PDB 6W63](https://www.rcsb.org/structure/6W63), X-ray, 2.1 Å |
| Formula | C27 H33 N5 O2 |
| Molecular weight | 459.583 |
| Heavy atoms | 34 |
| Formal charge | 0 |
| Released | 2020-03-17 |
| Retrieved | 2026-07-21 |

The 6W63 entry title reads: *"Structure of COVID-19 main protease bound to
potent broad-spectrum non-covalent inhibitor X77."*

Verified non-covalent rather than taken on the title's word — the deposited
mmCIF contains no covalent linkage records. The only two `covale` string
matches in the file are the words "non-covalent" in the title and keyword list.
Nothing bonds to Cys145.

The chemistry agrees: a *tert*-butylphenyl, a pyridine, a cyclohexyl amide and
an imidazole carboxamide. No nitrile, aldehyde, ketoamide or Michael acceptor —
nothing capable of forming an adduct.

X77 has been the standard non-covalent Mpro reference since March 2020 and
appears widely in docking and virtual-screening literature, so a variance
number measured on it is comparable with other people's work.

---

## 4WI — nirmatrelvir, covalent. Do not use here.

```
[H]/N=C/[C@H](C[C@@H]1CCNC1=O)NC(=O)[C@@H]2[C@@H]3[C@@H](C3(C)C)CN2C(=O)[C@H](C(C)(C)C)NC(=O)C(F)(F)F
```

Recorded so the exclusion is documented rather than folklore.

| | |
|---|---|
| Component ID | `4WI` |
| Formula | C23 H34 F3 N5 O4 |
| Molecular weight | 501.542 |

Two reasons this is the wrong subject for a pose-variance measurement.

The warhead constrains placement. A covalent bond to Cys145 fixes the ligand in
ways the model does not represent, so measured pose agreement reflects the
chemistry of the bond rather than the model's confidence — the variance you
would be trying to detect is suppressed by construction.

The deposited form is not the free drug. Nirmatrelvir is C23H32F3N5O4 with a
nitrile warhead; component 4WI carries two additional hydrogens and an imine
(`C=N`), i.e. the covalent adduct. Docking the adduct SMILES as a free ligand
asks the model a question nobody meant to ask.

The same objection applies to the other potent Mpro inhibitors — N3 and GC376
are both covalent.
