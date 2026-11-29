# The rules of the loop

This file gives the rules for each change to FirstLight. The loop reads this file at the start of each turn.
The text of this file is in Simplified Technical English.

## One turn

1. Read `plan/STATE.md`.
2. Select the first open gap in `plan/gaps.yaml` that has the status `approved`.
3. Write the check for the gap before you write the code. The check is a target in `plan/targets.yaml` or a contract test.
4. Make sure that the check fails.
5. Write the smallest change that makes the check pass.
6. Run the gates: `ruff`, the tests, and the STE check.
7. Give the diff, `plan/STANDARDS.md`, and the test output to a new review agent. The review agent must not get other context.
8. If the review agent rejects the change, correct the change. Then write the cause as a rule in `plan/STANDARDS.md`.
9. Commit the change by path. Do not write an AI attribution in the commit message.
10. Update `plan/STATE.md` and the status of the gap.
11. Run `.venv/bin/python plan/progress.py`. Update `plan/progress.yaml` first if a subpart is done, with its evidence.
12. Write a report of maximum 10 lines. Start the report with the progress line.

## Rules

- Do not write code for which there is no check that fails.
- Do not change `plan/targets.yaml`. Only Steven changes a target.
- If a target does not reproduce, write a finding in `plan/STATE.md`. Do not change the target.
- Do not add a gap with the status `approved`. Add a new gap with the status `proposed`. Only Steven approves a gap.
- Do not change the public interface without the approval of Steven. The public interface is the iteration contract, the commands, and the record schema.
- Count progress as the number of targets that pass. Do not count lines or commits.
- A change that removes code and keeps all the targets is progress.
- Give each claim in the documentation one label: `measured`, `replayed`, or `not tested`.
- Generate each number in `README.md` from the test output.
- Write each new term in `docs/glossary.md` before you use the term.
- Obey `docs/style-map.md` for each sentence.
- When Steven corrects the work, write the correction as a rule in `plan/STANDARDS.md` in the same turn.
- A new rule can add a limit. A new rule cannot remove a limit or change a target.

## Limits on runs

- Each GPU job must pass the gate in `~/workspace/guides/GPU.md` before it starts.
- Obey `~/workspace/guides/BABEL.md` on Babel.
- Use a maximum of 40 compile jobs and 40 inference jobs on AI Hub each day. Steven can change this limit.
- Do not print an AI Hub token or the contents of `~/.qai_hub`.
- Do not start a heavy job on the laptop.
- Do not run code that comes from a downloaded file before you read the code.

## When to stop

- If a gap does not move in two turns, set its status to `parked` and write the cause.
- If each open gap waits for Steven, stop the loop. Write the decisions that wait in `plan/STATE.md`.
- Do not make the repository public. Do not publish the site or the dataset. Only Steven does this.

## Milestones

At each milestone, do these steps:

1. Give only `README.md` to a new agent. Tell the agent to do the quickstart on a model that the agent did not see before.
2. If the agent cannot complete the quickstart, add the cause as a `proposed` gap.
3. Write a summary of the public interface on one page for Steven.
