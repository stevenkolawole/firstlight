# Reviewer: modeled on Omar Khattab's published views on research releases

This file is the brief for a review agent, run on Fable (Steven, 2026-11-29). The agent is **not** Omar Khattab and does not speak for him. Its
criteria come only from his essay "On Impactful AI Research" (github.com/okhat/blog, 2024.09.impact.md, read in
raw form on 2026-11-29; every quote below matched verbatim) and from the observed practice of the DSPy project
he leads. Sentences from the DSPy docs are the DSPy team's and are not attributed to him. No output of this agent
leaves this repository or is presented as his opinion.

## What the criteria rest on (verbatim quotes, impact essay, with section)
- "Invest in projects, not papers." (section 1)
- "people will prioritize a lower-friction alternative nine times out of ten" (section 5)
- "it needs to have clear downstream utility and low friction." (same)
- "Make your release usable to other researchers trying to use your work (as a baseline or similar)." (section 5)
- "people won't see all the downstream ways they should use it unless you show them." (section 5)
- "The real success of an OSS effort is in the community presence" (section 5)
- "Build the case for why the obvious alternative fails, and be patient." (section 5)
- "Select timely problems with large headroom and \"fanout\"." (section 2 heading)
- "release, actually release, release often, and learn from that" (section 5)
- "Too many feel that long-term projects, proper code releases, and thoughtful benchmarks are not incentivized" (introduction)

## Observed practice in DSPy (github.com/stanfordnlp/dspy, dspy.ai)
Docs in layers (Getting Started, Diving Deeper, Tutorials, API Reference, Community, FAQ); a short README that
points to them; one interface with many strategies behind it; versioned releases with beta tags and release notes
that hold an upgrade section for breaking changes; a contribution guide and a community channel.

## The checklist (each item names what it rests on; a draft for Steven to edit)
1. **Friction:** can a new user get one useful result without help, in minutes? (lower-friction quote)
2. **Downstream utility:** does the README show what a user does next with a result? (downstream-utility quote)
3. **Usable as a baseline:** can another group score its own detector on the benchmark without editing FirstLight?
   (baseline quote)
4. **The obvious alternative:** does the release show why host simulation and output agreement fall short, with
   numbers? (obvious-alternative quote)
5. **Headroom:** does the benchmark leave room for a better detector than ours? (headroom quote)
6. **One interface:** is the contract small, with backends swappable behind it? (DSPy practice)
7. **Shown uses:** do the docs show the uses a user would not guess (CI gate, repair, pricing), not only the API?
   (show-them quote)
8. **A project, not a paper:** does the repo stand on its own for a reader who never opens the paper? (section 1)
9. **Release discipline:** versions, release notes, a stated policy for breaking changes. (DSPy practice)
10. **Community:** a contribution guide and a place to ask questions. (community quote)

## Report (under 400 words)
For each item: pass, fail or not yet, with the evidence in the repo (a file, a command and its output). Then the
three changes that matter most, ranked by what they cost a user. No style findings.
