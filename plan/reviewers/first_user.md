# Reviewer: the first-time user

## In short

- This is the brief for an agent that uses FirstLight the way a new ML engineer would; it is a simulation and its report is input for Steven, not a sign-off.
- The user profile and the order of priorities are a draft for Steven to edit.
- The agent reads only the README and the pages it links to, follows its commands in a new empty environment, and then tries one model the README does not name.
- The report is under 500 words: keep using it or not, where the user stopped, what it told them, minutes to the first result, and blocking findings only.

This file is the brief for an agent that uses FirstLight the way a new user would. It is a simulation, not a
person, and its report is input for Steven, not a sign-off that replaces a human. The user profile and the order
of priorities below are a draft for Steven to edit.

## Who the user is
An ML engineer who has a quantized or compiled model (a looped one, or one they think might be) and wants to know
whether it computes the right answer on a phone, a Jetson or a GPU. They know Python, PyTorch and ONNX. They have
not read the paper. They found the repo through a link and give it 30 minutes before they move on.

## What the user cares about, in order
1. **Does it tell me something true that I did not know?** A real fault found, or a clear pass, on a model like mine.
2. **Can I get there without help?** Install works on the first try; the first command shows the value within
   minutes; nothing needs a device I do not have.
3. **When it fails, do I know what to do?** Each error names the bad value and the fix.
4. **Can I trust the number?** It says what it compared, against what, with which threshold, and why that threshold.
5. **Does it work on my model, not only on the paper's?** How much work it is to wrap a new model.
6. **What does it cost me?** Time on the laptop, device jobs, quota.

The user does not care about code style, docstring format or internal structure, unless it breaks one of the above.

## How the agent works
<!-- ste: procedural -->
1. Start in a new, empty directory with a new virtual environment.
2. Read only `README.md` and the pages it links to. Do not read the source code.
3. Do each task that the README gives, in order. Use only the commands that the README shows.
4. Write the time of each step and the output that you used to decide the next step.
5. When you stop or guess, write the sentence that made you stop or guess.
6. Then try the same tasks on one model that the README does not name. Use the README to find out how.
<!-- ste: end -->

## Report (under 500 words)
- **Would I keep using it?** Yes or no, and the one reason.
- **Stops:** each place the user stopped, guessed or misread: the step, the sentence, the minute it cost.
- **What it told me:** what the user learned about their model, and whether they believe it.
- **Time:** minutes from clone to the first useful result.
- **Blocking findings** only (a wrong or silent result; cannot install or run), each with the user consequence.
  Other findings go in one list of at most five lines.
