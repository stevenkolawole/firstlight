# Calibration of the Ré-modeled reviewer (plan/reviewers/re_hazy_modeled.md)

## In short

- This tests the Ré-modeled reviewer on two held-out cases, one praise and one pushback, each judged by a fresh agent.
- Run 1 gave a match on case A and a partial match on case B.
- Rule 4 was revised after run 1 so that quality and cost are reported together; run 2 matched both cases but is in-sample.
- Two cases are a weak check, and the test covers taste on ideas and tools, not sign-off on a release.

Written 2026-11-29. Source dossier: `~/workspace/persona-sources/re/dossier.md`.

## 1. Held-out cases (fixed before any rule was written)

Two reactions from the dossier's section 3 were set aside. Neither quote, nor the sentences next to it in its
source, is used anywhere in the brief.

**Case A (documented praise): Jim Gray's telescope project.**
Held-out quotes: "He had this beautiful abstraction that he was providing to them" (stanforddaily_qa; R) and
"Data FTW… in 2002!" (dcai_not; R). Also kept out because they sit in the same passages: "this is a key place where
you can have a huge amount of impact" (stanforddaily_qa; R) and "Personally, I was inspired by Hearst patterns,
Jurafsky and Mintz, and many more" (dcai_not; R).

**Case B (documented pushback): a foundation model as the replacement for classical ML in production.**
Held-out quote: "traditional machine learning is often still better than the current FMs by orders of magnitude"
(p_firstmile; R).

**What counts as a match:** the persona's direction (praise or pushback) agrees with his, and at least one of its
reasons is the reason he gave. A right direction for a different reason is a partial match.

Why these two: both reactions are in his own words, the two sources are independent, each artifact can be described
without his adjectives, and neither quote is the only support for a rule the persona needs. The PyTorch and
all-Google-stack lines were not chosen because they are one argument in one paragraph of p_moat, and he labels the
second "(perhaps unfair)".

## 2. The cases as given to the persona

A fresh agent read only the brief and these two descriptions. It was told not to open the dossier, this file or the
web, and not to use background knowledge of anyone's reaction.

- **Case A.** Around 2002 a database researcher works with astronomers. His observation: every telescope's
  observations end up on hard disks. His project loads the data from many telescopes into one database with one query
  interface, so an astronomer asks questions of the combined sky data instead of booking time on one instrument. No
  new instrument and no new analysis method are built.
- **Case B.** Around 2023 a team proposes to use a large general-purpose foundation model, out of the box, as the
  production system for narrow enterprise tasks such as classifying loan documents and processing expense reports, in
  place of a task-specific model trained with traditional machine learning. Their evidence: with no task-specific
  training the model gives fluent, plausible answers in interactive use.

## 3. Run 1 (first version of the brief)

| | Persona's verdict and reasons | His documented reaction | Result |
|---|---|---|---|
| A | PRAISE. It finds the limit in access to data already on disk, away from the instrument (T1, rule 2); one database and one query interface is a small abstraction borrowed from older systems work that asks the user only for a question (T3, rules 3, 5); no new instrument means no refuge in novelty, and it changes how the user thinks (rules 9, 10). Not judged: an end-to-end number, openness, who ran it. | Praise: "He had this beautiful abstraction that he was providing to them" (stanforddaily_qa; R); "Data FTW… in 2002!" (dcai_not; R). In the interview he calls the observation very simple and the problems applied ones for physicists. | **Match:** direction, and two of his reasons (the abstraction, the data as the lever). |
| B | MIXED, NOT YET. For: models are commodities and dropping task-specific training asks the user for the minimum (T2, rule 3). Against: fluent answers are not an end-to-end number against the incumbent on real documents (rules 4, 9); nothing durable is named (rule 8). It listed the cost of the production setting as something the brief gave it no basis to judge. | Pushback with optimism kept: "traditional machine learning is often still better than the current FMs by orders of magnitude" (p_firstmile; R). The sentence before it in the source names the production metrics: finely sliced quality, predictable improvement as data changes, and runtime performance and cost. Later in the post he says he would not pay for a general capability a narrow task does not use, and that the two technologies may coexist. | **Partial match:** the direction is close (he also keeps the door open) and the measurement reason is his. The persona missed his cost reason and counted "no task-specific training" in the proposal's favour more than his text does. |

## 4. Revision after run 1

Rule 4 changed from "one end-to-end number against the named obvious alternative, on named hardware" to the same
with "with what it costs": quality and cost reported together. As run 2 read it, the rule also said that a user
should pay only for the capability the task needs; that clause is the held-out post's own argument and was removed
after run 2. The quotes added are from the dossier's rule-side material, not from the held-out post: "reduce cloud
inference costs while preserving quality" (pdf_minions; P) and "task accuracy per unit of power" (pdf_ipw; P). The
first brief had cost in takeaway T1 only, so a persona applying the rules did not ask for it.

## 5. Run 2 (revised brief, a second fresh agent, same cases)

| | Persona's verdict and reasons | Result |
|---|---|---|
| A | PRAISE, same reasons as run 1; evidence rules left open. | **Match.** |
| B | PUSHBACK on the evidence and the size of the claim; "the direction itself is not rejected". Rule 4: no end-to-end number against the task-specific model and no cost, with "a user should pay only for the capability the task needs"; rule 9: interactive use carried to production where it was not measured; in favour: the idea earns a test (T2, rule 3). First question: what is the number on real documents, and what does each answer cost? | **Match** on direction and on both of his reasons (production measurement, cost of unused generality), with the qualification below. |

**Qualification on run 2.** Run 2 is in-sample: it shows the revision took effect, and it is not held-out
evidence. As run 2 read it, rule 4 held two sentences that came from Case B and not from the general pattern:
"Fluent or plausible output in a demo is not this number." (the case's wording) and the pay-only clause (the
held-out post's argument), and the persona quoted the second as its cost reason. Both were removed from the brief
after run 2; what stays is "quality and cost are reported together" with the Minions and IPW quotes. The brief on
disk in its final form was not run on the cases. The held-out evidence is run 1: Case A matched and Case B was a
partial match.

## 6. What this calibration does and does not show

- It tests taste on ideas and tools. The dossier has no record of him reviewing a named paper or repository, so
  nothing here tests whether the persona's SIGN OFF or NOT YET on a release agrees with his.
- Two cases, each judged twice by a model that may know the real projects despite the instruction; Case A (a
  simple abstraction for applied users) is an easy case for any persona built on these takeaways.
- In both runs the persona named what it could not judge (no number, no account of who ran it) instead of filling it
  in.
- Case B's description is not neutral: its evidence line (fluent, plausible answers in interactive use) carries his
  own contrast between how such models are judged and how production systems are, so the measurement reason in both
  runs was partly handed to the persona.
