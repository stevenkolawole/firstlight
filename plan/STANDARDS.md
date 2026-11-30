# Code standards

Goal: one page of rules for FirstLight's code, each read from a source file of the projects we model on. The loop's
review agent checks a diff against this file. Sources were read on 2026-11-28 at `main` (XGrammar, FlashInfer,
XGBoost, MLC-LLM) and at tag v0.14.0 (TVM). A rule marked **ours** has no source file and is our own choice.
`~/workspace/guides/ENGINEERING.md` still governs runs, the loop, agents and documentation; its section 3 (written
for another codebase) is replaced by this file.

<!-- ste: procedural -->
## Size (this section wins when it disagrees with a section below)
- Write the minimum code that makes the check pass. Source: `~/workspace/CLAUDE.md`, Coding, rule 2.
- Do not add a flag, an option, a class, or a layer that no check uses. Source: same rule.
- Add a structure from the sections below only when the code needs it. One subcommand does not need a `cli/` directory. One entry does not need a registry. **ours**
- Change only the lines that the gap needs. Source: `~/workspace/CLAUDE.md`, Coding, rule 3.
- Before you write a new function, look for a function that does the same work. Source: `~/workspace/CLAUDE.md`, Coding, rule 5.
- Write a comment only to give a cause that the code cannot show. Source: `~/workspace/guides/ENGINEERING.md`, section 9.

## Layout
- Put the package in a top-level `firstlight/` directory. Do not use a `src/` directory. Source: `flashinfer/` in flashinfer-ai/flashinfer.
- Put the command line in the package: `firstlight/__main__.py` and one file for each subcommand in `firstlight/cli/`. Source: `python/mlc_llm/__main__.py`, `python/mlc_llm/cli/`.
- Keep three layers. `cli/` reads the flags. `interface/` holds one typed function for each subcommand. Other modules hold the work. Source: `python/mlc_llm/cli/convert_weight.py`, `python/mlc_llm/interface/convert_weight.py`.
- Export the public interface with explicit imports and an `__all__` list in `firstlight/__init__.py`. Source: `python/xgrammar/__init__.py`.
- Put an underscore before the name of a private module or function. Source: `python/xgrammar/_version.py`.
- Put the tests in a top-level `tests/` directory. Source: `tests/python/` in mlc-ai/xgrammar.

## Names
- Give a module a lowercase noun as its name: `check.py`, `reference.py`, `record.py`. Source: `python/xgrammar/compiler.py`, `grammar.py`, `matcher.py`.
- Give a class a CamelCase noun as its name. End the name of an error class with `Error`. Source: `python/xgrammar/exception.py`.
- Use only the terms of `docs/glossary.md` in names. **ours**
- Do not put an experiment number in a name. **ours** (workspace rule)
- Write subcommands as one lowercase word or in snake_case. Write flags in kebab-case with a short form for the most frequent flags. Source: `python/mlc_llm/__main__.py`, `python/mlc_llm/cli/convert_weight.py`.

## Command line
- Use `argparse`. Do not use `click` or `typer`. Source: all five projects.
- Use one entry point with a positional subcommand. Import the module of a subcommand only when the user selects it. Source: `python/mlc_llm/__main__.py`.
- Make the `type=` of a flag a function that raises `argparse.ArgumentTypeError` with the bad value in the message. Source: `python/mlc_llm/cli/convert_weight.py`.
- Give the flags to the interface function as keyword arguments. Source: `python/mlc_llm/cli/convert_weight.py`.

## Configuration and errors
- Use a `dataclasses.dataclass` with typed fields for a configuration. Source: `ConversionArgs` in `python/mlc_llm/interface/convert_weight.py`.
- Raise `ValueError`, `TypeError`, or `RuntimeError` first. Make a domain error a subclass of `RuntimeError` with a docstring of one line. Source: `python/xgrammar/exception.py`.
- Write the bad value in each error message. Source: `python/mlc_llm/interface/convert_weight.py` line 78.
- Keep each registry as a module-level `dict` of dataclass entries with the name as the key. Build the `choices` of a flag from the dict. Source: `MODELS` in `python/mlc_llm/model/model.py` line 147.

## Messages
- Use the standard `logging` module with `logger = logging.getLogger(__name__)` in each module. Source: `python/mlc_llm/support/logging.py`.
- Start the log output in the command line only. Do not start it in the library. Source: same file.
- Give the arguments of a log call as `%s` arguments. Source: `python/mlc_llm/interface/convert_weight.py` line 93.

## Records
- Write one JSON object on each line. Source: `python/tvm/autotvm/record.py` lines 94 to 108.
- Put a schema version and the toolchain version in each record. Source: same lines (`version`, `tvm_version`).
- Keep the record of a run that failed. Give it an error code. Source: same file (`error_no`).
- When the reader finds an old schema version, return no record and write one warning. Source: `decode` in the same file.
- Do not use `pickle` for a file that we release. **ours**

## Docstrings and types
- Start each module with a docstring of one line. Source: `python/xgrammar/grammar.py`.
- Write docstrings in the numpy style with `Parameters`, `Returns`, and `Raises`. Source: `python/xgrammar/grammar.py` lines 19 to 50, `python/tvm/rpc/client.py` lines 63 to 70.
- Start each file with `from __future__ import annotations` and write `X | None`. Source: `python-package/xgboost/core.py` line 5.
- Do not put a license header in a file. Source: XGrammar and MLC-LLM have none.

## Tests
- Give a test file the name `test_<topic>.py` and a test the name `test_<behavior>`. Source: `tests/python/test_grammar_matcher_basic.py` in mlc-ai/xgrammar.
- Keep the cases of a parametrized test in a list at module level. Source: same file, lines 24 to 35.
- Register a marker for each hardware need (`gpu`, `aihub`, `jetson`) in `conftest.py`. A test without its hardware must skip with a message. Source: `tests/conftest.py` in flashinfer-ai/flashinfer.
- Write the tolerance in each numeric comparison. Source: `tests/attention/test_batch_decode_kernels.py` line 228 in flashinfer-ai/flashinfer.
- A test that replays a target reads the value and the tolerance from `plan/targets.yaml`. **ours**

## Tools
- Set the line length to 100. Source: `pyproject.toml` of XGrammar, MLC-LLM, and TVM.
- Use `ruff` for the lint and the format, with the rules `E`, `F`, `I`, `UP`, `RUF`. Source: `pyproject.toml` of mlc-ai/mlc-llm.
- Use `mypy` with `strict = true`. Source: `pyproject.toml` of mlc-ai/xgrammar.
- Use the base hooks of `pre-commit-hooks` and `ruff-pre-commit`. Source: `.pre-commit-config.yaml` of mlc-ai/mlc-llm.
- Get the version from the git tags with `setuptools_scm`. Source: `pyproject.toml` of mlc-ai/xgrammar.
- Set the minimum Python version to 3.10. **ours** (the projects use 3.8 to 3.12)
- Use Sphinx with `napoleon` and `autodoc` for the documentation site. Source: `docs/conf.py` of mlc-ai/xgrammar.
<!-- ste: end -->

## Where the projects disagree
Line length is 100 in three projects and 88 in two. XGrammar formats with black, MLC-LLM and FlashInfer with ruff.
FlashInfer writes flags in snake_case, MLC-LLM in kebab-case. TVM and FlashInfer carry license headers. In each
case the rule above takes the choice of the project closest to a Python package with a command line (MLC-LLM), or
the majority.

## Not read
The continuous-integration workflows of XGrammar, FlashInfer and MLC-LLM, and the `conftest.py` of XGrammar and
XGBoost. Rules about the workflow layout wait for that read.

## Rules added by the loop
Each entry gives the date, the rule, and the review or correction it came from.

<!-- ste: procedural -->
- 2026-11-29. A test that replays a target must make sure that each set it reads has the recorded number of builds of each label. Source: review of the check function (the GPU tests did not count builds).
- 2026-11-29. A function that takes a label must raise `ValueError` for a label that is not in `docs/glossary.md`. Source: same review (`calibrate` ignored an unknown label).
- 2026-11-29. Put the bad value or the bad index in each error message. Source: same review.
- 2026-11-29. In a test of an error, match the bad value of the case. Do not match a word that the rest of the message can hold. Source: review of the iteration contract (the halt test matched `q_halt` in the list of outputs).
- 2026-11-29. A record that counts a result must say which code produced it. A skipped or partial run must not change the record of other results. Source: review of the host run (the slow-test record could be wiped by a skip and kept passes from older code).
- 2026-11-29. Before you report that two results disagree, find the code that made each reference and confirm what it ran. Source: a Maze finding that compared a one-cycle run with a one-cycle reference believed to be three-cycle, withdrawn after the code was read.
- 2026-11-30. A value that one command sets and another command reads must be computed the same way in both. A test of a fix must fail on the code before the fix. Source: the Khattab-modeled review (calibrate counted output agreement on scored positions, check on all, so a build failed its own threshold), and a first version of the test that passed on the old code.
- 2026-11-29. Start a job in its own command, after a test that stops with an error when a result is wrong. Do not put the start of a job in the same command as an edit or a test. Source: two extraction jobs started on Babel with code that had not passed its test; both were cancelled.
<!-- ste: end -->
