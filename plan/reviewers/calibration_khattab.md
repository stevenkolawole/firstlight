# Calibration of the Khattab-modeled reviewer (2026-11-29)

## In short

- This tests the Khattab-modeled reviewer on two held-out cases: a documented praise with changes (ColBERT pull request 137) and a documented rejection (DSPy pull request 8530).
- Run 1 matched both on direction; on case B its remedy differed from his.
- Rule 6 gained one clause after run 1, and run 2 matched both cases, remedy included.
- Run 2 is a fit to case B, not an independent test, and two cases are a weak check.

Two documented cases were held out before any rule in `khattab_modeled.md` was written. Neither is quoted or used
anywhere in that brief. The persona judges each from the artifact only; its verdict is then compared with his
documented reaction.

## Held-out cases (fixed before the rules)

**Case A, documented praise with changes.** ColBERT pull request 137, "Incremental indexing experimental
implementation", as it stood on 2022-10-24 (commits up to `557f917d`; diff fetched from the GitHub API). Dossier
section 3, Praised item 3, source `gh_colbert_137_2022-10-24`.

**Case B, documented rejection.** DSPy pull request 8530, "Manage duplicate multiple LMs in the same module", with
its linked issue 8469. Dossier section 3, Pushed back item 3, source `gh_dspy_8530_2025-07-15`.

**Match criterion (fixed before the run).** A case matches when the persona's verdict has the same direction as
his (A: welcome the contribution and ask for interface changes before merge; B: do not merge) and gives at least one
of the reasons he stated. Same direction with none of his reasons is a partial match. Opposite direction is a
mismatch.

**Limits of this test.** The author of the brief had read both of his comments before writing the rules, so the
brief is not blind to them; the hold-out only keeps them out of the evidence. The judging was done by a fresh agent
that was given the brief and the artifact text, was told not to open `persona-sources/` or this file, and was not
told which case was accepted. Two cases are a weak check: a match shows the brief does not contradict him on these
two, not that it predicts him.

## Artifacts given to the judge

Case A: the PR adds `PassageRemover(index_path).remove_passage(pid)` and `PassageAppender(checkpoint, index_path,
config).append_passage(passage)`. Each call handles one passage, loads the chunk from disk, and writes the changed
index files back; the test builds a new `Searcher` after each edit to see the change. Case B: a user's saved
program has two predictors with LM objects of equal settings, and `get_lm()` raises "Multiple LMs"; the PR makes
`get_lm()` compare `dump_state()` of the LMs and return one of them when the dumps are equal. The full text given
to the judge was built from the GitHub API (PR diff at `557f917d`; PR 8530 diff and issue 8469) and held no
maintainer comment.

## Run 1 (first version of the brief)

| | Persona's verdict and reasons | His documented reaction | Result |
|---|---|---|---|
| A | WELCOME, CHANGES BEFORE MERGE. A live `Searcher` serves the old index after an edit (rule 6); one passage per call with a reload and rewrite each time, cost unstated (rule 9); limits unstated (rule 10). Asked for one updater that takes a searcher, `remove(pids: list)` and `add(passages: list)`, in-memory edits, and an explicit persist step. | "This is very cool, @narnix-gnos! I have some high-level comments." and "It shouldn't re-load the index every time it wants to edit it slightly." [gh_colbert_137_2022-10-24]. In the same comment (paraphrased from the saved file): take lists, take a Searcher and not a path, change the in-memory index and persist only on request. PR merged 2023-01-29 (GitHub API). | **Match.** Same direction, and three of his requested changes. Missed: his scoping of the use case (small edits to a large index, with the reason). |
| B | DO NOT MERGE (CLOSE), issue kept open. `dump_state()` omits temperature and max_tokens (rule 6); the LM objects are distinct, each with its own history, so returning one is arbitrary (rule 6); patch at the symptom (rule 5). Proposed instead: make loading share one LM object among predictors with equal state, or define equality on `dspy.LM`. | "two different objects _ARE_ two different LLMs." and "A deeper fix would be to de-duplicate LLMs in DSPy automatically. If you create a new LM that's identical to an existing LM, we just somehow "re-use" the old one. That seems magical and unnecessary tho." [gh_dspy_8530_2025-07-15]. He judged the current behaviour intended; PR closed unmerged 2025-07-15 (GitHub API). | **Match on the criterion, mismatch on the remedy.** Same direction and his main reason (distinct objects, distinct history). The persona's first remedy is the de-duplication he called magical, and it treated the report as a bug where he saw intended behaviour. |

## Revision made because of the remedy mismatch

Rule 6 gained one clause, grounded only in evidence that was not held out (`gh_dspy_9202_2026-01-19`): before
fixing a reported surprise, ask whether the current behaviour is the intended one; a result that follows from what
the user constructed is not a bug, and a fix that makes the library guess is worse than the surprise. No other rule
changed.

## Run 2 (revised brief, a new fresh agent, same artifact text)

| | Persona's verdict and reasons | Result |
|---|---|---|
| A | WELCOME, CHANGES BEFORE MERGE; same reasons and the same requested interface (one updater bound to a loaded `Searcher`, list arguments, in-memory edits, explicit persist), plus "keep the narrow scope". | **Match**, unchanged. |
| B | DO NOT MERGE (CLOSE). The error follows from what was constructed: two distinct LM objects, each with its own history; uniqueness by object identity is intended; tell the user to call `set_lm` after load and improve the error message. Config equality is a new semantic with no named failure. | **Match**, remedy included: it now calls the behaviour intended and no longer proposes automatic de-duplication as the first fix (it leaves a fix in loading as a conditional). |

## Reading

Both cases match after one revision. The revision was made after the author saw the mismatch on case B and re-ran
on the same case, so run 2 is a fit to that case, not a second independent test. Not predicted in either run: his
scoping of case A by use (when re-indexing is the better answer), and his remark in case B that a comparison, if
wanted, belongs in `__eq__` on the LM class (the persona offered this only in run 1). Both judges reported the
same gap in the brief: no rule for when experimental code merges early against being iterated in the PR.
