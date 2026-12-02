"""Run the shell commands of the documentation that need no device, network or GPU.

Each fenced block in README.md and docs/*.md is a command when its first word is `firstlight` or
`cp`, with an optional `.venv/bin/` prefix. A block is left out when it needs a device, the network,
an account, or a value that the reader fills in (see SKIP). The commands of one page run in order, in
a copy of the repository, so a `cp -r` step feeds the steps after it. A command that follows
"exit code 1" text must exit with 1; every other command must exit with 0. The first line of the
output block after a command must match the first line of its output.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PAGES = ["README.md", *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md"))]
FENCE = re.compile(r"^( *)```(\w*)\n(.*?)^\1```", re.S | re.M)
COMMAND = re.compile(r"^(\.venv/bin/)?(firstlight|cp)\b")
# A block with one of these needs a device, the network, an account or a reader's value.
SKIP = re.compile(
    r"\bdevice\b|fetch_graph|\bpip\b|git clone|qai-hub|\.\./|\btiny/|\b[A-Z]{4,}\b|--states"
)


def _dedent(text: str) -> str:
    lines = text.splitlines()
    pad = min((len(x) - len(x.lstrip()) for x in lines if x.strip()), default=0)
    return "\n".join(x[pad:] for x in lines)


def doc_commands() -> list[tuple[str, int, str, int, str]]:
    """Return (page, line, command, exit code, first output line) for each runnable block."""
    found = []
    for page in PAGES:
        text = (ROOT / page).read_text()
        blocks = list(FENCE.finditer(text))
        for i, m in enumerate(blocks):
            body = _dedent(m.group(3)).strip()
            if m.group(2) not in ("", "bash", "sh") or not COMMAND.match(body) or SKIP.search(body):
                continue
            command = re.sub(r"\\\n\s*", " ", body)
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            first = ""
            code = 0
            if nxt is not None and not COMMAND.match(_dedent(nxt.group(3)).strip()):
                first = _dedent(nxt.group(3)).strip().splitlines()[0]
                between = text[m.end() : nxt.start()]
                code = 1 if "exit code 1" in between else 0
            found.append((page, text[: m.start()].count("\n") + 1, command, code, first))
    return found


def _ids(cmds):
    return [f"{p}:{n}" for p, n, *_ in cmds]


COMMANDS = doc_commands()


def test_docs_have_runnable_commands():
    assert COMMANDS, "no runnable command found in the documentation"


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """A copy of the repository, so `cp -r` and `calibrate` steps leave the checkout unchanged."""
    dst = tmp_path_factory.mktemp("docs_commands") / "repo"
    shutil.copytree(
        ROOT, dst, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "docs/_build")
    )
    return dst


@pytest.mark.parametrize("page,line,command,code,first", COMMANDS, ids=_ids(COMMANDS))
def test_doc_command_runs(workdir, page, line, command, code, first):
    argv = re.sub(r"^\.venv/bin/", "", command)
    argv = (
        [sys.executable, "-m", "firstlight", *argv.split()[1:]]
        if argv.startswith("firstlight")
        else argv.split()
    )
    run = subprocess.run(argv, cwd=workdir, capture_output=True, text=True, timeout=300)
    assert run.returncode == code, f"{page}:{line}: {command}\n{run.stdout}\n{run.stderr}"
    if first:
        got = run.stdout.strip().splitlines()[0] if run.stdout.strip() else ""
        assert got == first, f"{page}:{line}: first output line differs\n{got}\n{first}"


STE_CHECK = Path.home() / ".claude/skills/simplified-technical-english/scripts/ste_check.py"
SECTION = re.compile(r"<!-- ste: procedural -->\n(.*?)<!-- ste: end -->", re.S)


def _procedural_sections():
    out = []
    for page in PAGES:
        text = (ROOT / page).read_text()
        for m in SECTION.finditer(text):
            body = FENCE.sub("", m.group(1))  # code and quoted output are outside STE
            out.append((page, text[: m.start()].count("\n") + 1, body))
    return out


SECTIONS = _procedural_sections()


@pytest.mark.skipif(not STE_CHECK.exists(), reason="the STE skill is not installed")
@pytest.mark.parametrize("page,line,body", SECTIONS, ids=[f"{p}:{n}" for p, n, _ in SECTIONS])
def test_procedural_section_passes_ste(page, line, body):
    run = subprocess.run(
        [sys.executable, str(STE_CHECK), "--mode", "procedural"],
        input=body,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, f"{page}:{line}\n{run.stdout}"
