"""The command line: ``firstlight check SPEC BUILD -i INPUTS -t THRESHOLD``. Exit code 0, 1 or 2."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np


def _cosine_value(text: str) -> float:
    """Return the number in ``text`` if it is from -1 to 1, the range of a cosine.

    Raises
    ------
    argparse.ArgumentTypeError
        If ``text`` is not a number from -1 to 1.
    """
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is None or not -1 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from -1 to 1.")
    return value


def main(argv: list[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv : list[str] | None
        The arguments after the program name, or None to read them from ``sys.argv``.

    Returns
    -------
    int
        0 when the build passes the check, 1 when it fails, 2 on an error.
    """
    parser = argparse.ArgumentParser(prog="firstlight")
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser(
        "check",
        help="Run the host run and the build for 2 iterations and do the check.",
        description="Run the graph of SPEC in fp32 and BUILD under ONNX Runtime for 2 iterations "
        "on the same inputs. Compare the check state after iteration 2 with the threshold.",
    )
    cmd.add_argument("spec", help="The spec file of the looped model.")
    cmd.add_argument("build", help="The ONNX graph of the build. It has the names of the graph.")
    cmd.add_argument("-i", "--inputs", required=True, help="An .npz file: one array per input.")
    cmd.add_argument("-t", "--threshold", required=True, type=_cosine_value, help="The threshold.")
    args = parser.parse_args(argv)

    import onnxruntime

    from . import Spec, check, cosine, host_run

    # ONNX Runtime 1.23.2 warns once for each unused initializer of a quantized graph (26 lines).
    onnxruntime.set_default_logger_severity(3)
    # Any error is exit code 2, so that a CI job can tell it from a build that fails the check.
    # ONNX Runtime 1.23.2's load errors are not subclasses of RuntimeError, so the catch is wide.
    try:
        spec = dataclasses.replace(Spec.load(args.spec), limit=2)
        with np.load(args.inputs) as z:
            inputs = {k: z[k] for k in z.files}
        reference = host_run(spec, inputs)
        build = host_run(dataclasses.replace(spec, graph=Path(args.build)), inputs)
        verdict = check(cosine(build.states[1], reference.states[1]), args.threshold)
    except Exception as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    n = len(reference.states[1])
    print(
        f"{'pass' if verdict.passed else 'fail'}  cosine {verdict.cosine:.4f}  "
        f"threshold {verdict.threshold:.4f}  margin {verdict.margin:+.4f}  "
        f"(iteration 2, {n} inputs)"
    )
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    sys.exit(main())
