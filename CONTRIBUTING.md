# Contributing

Issues and pull requests are welcome. A few things about this project are
unusual enough to state upfront.

## Every factual claim needs a source you can follow

This is a tool for checking other people's numbers, so its own numbers have to
survive the same treatment.

If you add a claim about a paper, a model, a molecule or a dataset, put the
citation next to it — DOI, arXiv ID, database accession, or the API call that
returns it. `examples/data/ligands.md` is the standard: every SMILES there
records the component ID, the structure it came from, the retrieval date, and
the query that reproduces it.

This is not pedantry. Two claims in an early version of this README were wrong
because they came from a summary rather than a source: a run-to-run pose
divergence that the cited paper never reported, and a correlation that moved in
the opposite direction from what was written. Both survived several rounds of
review because they *sounded* right. A citation you can click is the only
defence against that.

Chemical structures are the sharpest case. A SMILES written from memory can be
subtly wrong and will still parse, dock, and produce confident numbers. Fetch
it from RCSB, PubChem or ChEMBL, and say which.

## Failing loudly beats degrading quietly

The parser used to skip rows it could not read. That silently dropped atoms,
which changed RMSDs with nothing on screen to indicate it. It now raises.

Prefer this shape throughout:

- Refuse to guess when input is ambiguous — `resolve_weights` errors on multiple
  checkpoints, `parse_ligand_coords` errors on multiple hetero chains.
- Never impute a missing value. A failed replicate is dropped and reported, not
  replaced with a zero or a mean.
- Report completeness separately from statistics. A spread over three of five
  runs is a different measurement than one over five.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

CI runs on 3.11–3.13. Two conventions:

**Test against real artefacts, not approximations.** CIF fixtures are generated
with `modelcif` — the same library Boltz writes output with — because
hand-written fixtures are precisely what let two parser bugs through.

**Test process behaviour with real processes.** `LocalExecutor` tests spawn
actual subprocesses. Exit codes, timeouts and output recovery *are* the
behaviour; a mock would test nothing that matters.

## Scope

This measures variance and provenance. It is not a model, a docking pipeline,
or a workflow manager, and it does not wrap models for convenience — that space
is well served already.

A good addition makes a claim about a model checkable. A less good one makes the
tool more capable in general.

## Licensing

AGPL-3.0-or-later. By contributing you agree your work ships under it.

There is no CLA, which is a deliberate trade with a real consequence: the
licence cannot be changed later without every contributor's agreement. That is
the point — a reproducibility tool that could be forked, closed and hosted as
the authoritative version would be worth considerably less.

If you are contributing on behalf of an employer, check that this is compatible
before you open the PR rather than after.
