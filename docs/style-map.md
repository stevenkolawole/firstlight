# Which text is in Simplified Technical English

Every sentence in this repository is written one of two ways. The test is what the reader does with the sentence.

**Simplified Technical English (STE)** when the reader acts on the sentence or looks it up. The rules are those of the
`simplified-technical-english` skill (ASD-STE100 Issue 7), with the terms of [glossary.md](glossary.md) as technical names.

**The writing guide** (`~/workspace/guides/WRITING.md`) when the reader has to understand why, or be convinced.

| Text | Form |
|---|---|
| Quickstart, install pages, per-device guides (the numbered steps) | STE, procedural |
| Command-line help, error messages, warnings | STE |
| Record schema and configuration reference (field definitions) | STE, descriptive |
| Glossary, change log entries | STE, descriptive |
| `plan/LOOP.md`, `plan/STANDARDS.md` rules, agent briefs | STE, procedural |
| Docstrings: the first sentence and the argument, return and error lines | STE |
| Landing page, the opening of `README.md` | writing guide |
| Benchmark description and motivation | writing guide |
| Design notes and the reasoning in `plan/STATE.md` | writing guide |
| Code comments that give a reason | writing guide |
| Experiment specs in `plan/experiments/` | writing guide; the procedure steps in STE |

A page can hold both forms, but one paragraph never mixes them. A section in STE starts with the marker
`<!-- ste: procedural -->` or `<!-- ste: descriptive -->` and ends with `<!-- ste: end -->`; the lint runs the STE
check on marked sections only. Code, identifiers, commands, paths and quoted output are outside both forms.

The word list of ASD-STE100 is the property of ASD and is not copied into this repository.
