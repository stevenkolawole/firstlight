"""The command line: ``firstlight check`` and ``firstlight calibrate``. Exit code 0, 1 or 2."""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np

# The paper set its thresholds on 65 phone builds and 29 L40S builds whose correct cosines
# spread from about 0.82 to 1.0; fewer builds, or builds closer together, give a narrower threshold.
FEW_BUILDS = 10
NARROW_SPREAD = 0.01
# The paper's correct builds never fell below about 0.82, so a build below this is rarely correct.
LOW_COSINE = 0.5
# The label rule of the paper (docs/glossary.md): the share of the reference's accuracy.
CORRECT_SHARE = 0.95
BROKEN_SHARE = 0.5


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


def _parsers() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """Return the parser of the program and the parser of each command."""
    parser = argparse.ArgumentParser(prog="firstlight")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check",
        help="Do the check on one build.",
        description="Run the graph of SPEC in fp32 and BUILD under ONNX Runtime for 2 iterations "
        "on the same inputs, or read the states of the build from --states. Compare the check "
        "state after iteration 2 with the threshold.",
    )
    calibrate = commands.add_parser(
        "calibrate",
        help="Set a threshold from builds that you know are correct.",
        description="Give the cosine of each correct build and the lowest cosine as the threshold.",
    )
    for cmd in (check, calibrate):
        cmd.add_argument("spec", help="The spec file of the looped model.")
        cmd.add_argument("-i", "--inputs", required=True, help="An .npz file: one array per input.")
    check.add_argument("build", nargs="?", help="The ONNX graph of the build.")
    check.add_argument("-t", "--threshold", type=_cosine_value, help="The threshold.")
    check.add_argument(
        "--states",
        help="An .npz file with the check state of the build after iterations 1 and 2, made on a "
        "device: arrays iteration_1 and iteration_2. With it, the build is not run.",
    )
    calibrate.add_argument("build", nargs="*", help="The ONNX graph of a correct build.")
    calibrate.add_argument(
        "--states", nargs="+", default=[], help="An .npz file of states for each correct build."
    )
    for cmd in (check, calibrate):
        cmd.add_argument(
            "--answers",
            help="An .npz file with one array: the correct answer of each input on axis 0. "
            "Also run to the limit of the spec and give the accuracy. calibrate then uses only "
            "the builds that are correct by their accuracy.",
        )
    return parser, {"check": check, "calibrate": calibrate}


def _read_states(path: str, reference: np.ndarray) -> np.ndarray:
    """Return the states of a build from a file, in the shape of the reference's (2, N, ...)."""
    with np.load(path) as z:
        out = []
        for k, want in (("iteration_1", reference[0]), ("iteration_2", reference[1])):
            if z[k].shape != want.shape:
                raise ValueError(
                    f"The array {k!r} in {path} has the shape {z[k].shape}, but the reference "
                    f"has {want.shape}: N inputs and the check state with no batch axis."
                )
            out.append(z[k])
    return np.array(out)


def _scores(states: np.ndarray, reference: np.ndarray) -> tuple[float, str]:
    """Return the cosine after iteration 2 and a line with iteration 1 and the lowest input."""
    from . import cosine

    n = len(states[1])
    lowest = min(cosine(states[1][i : i + 1], reference[1][i : i + 1]) for i in range(n))
    first = cosine(states[0], reference[0])
    line = f"iteration 1 cosine {first:.4f}  lowest input cosine {lowest:.4f} (iteration 2)"
    return cosine(states[1], reference[1]), line


def main(argv: list[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv : list[str] | None
        The arguments after the program name, or None to read them from ``sys.argv``.

    Returns
    -------
    int
        0 when the build passes the check, when no threshold is given, or after a calibration;
        1 when the build fails; 2 on an error.
    """
    argv = sys.argv[1:] if argv is None else argv
    parser, commands = _parsers()
    if not argv or argv[0] not in commands:
        parser.parse_args(argv)
    name, cmd = argv[0], commands[argv[0]]
    # parse_args on Python 3.10 drops an optional BUILD that comes after -i; this does not.
    args = cmd.parse_intermixed_args(argv[1:])
    answer_file = getattr(args, "answers", None)
    if name == "check" and (args.build is None) == (args.states is None):
        cmd.error("give one BUILD or --states, not both")
    if args.states and answer_file:
        cmd.error("--answers needs a build to run; --states gives no answers")
    if name == "calibrate" and not (args.build or args.states):
        cmd.error("give at least one BUILD or --states file")
    builds = args.build if name == "calibrate" else [args.build] if args.build else []
    files = args.states if name == "calibrate" else [args.states] if args.states else []

    import onnxruntime

    from . import Spec, calibrate, check, host_run

    # ONNX Runtime 1.23.2 warns once for each unused initializer of a quantized graph (26 lines).
    onnxruntime.set_default_logger_severity(3)
    # Any error is exit code 2, so that a CI job can tell it from a build that fails the check.
    # ONNX Runtime 1.23.2's load errors are not subclasses of RuntimeError, so the catch is wide.
    try:
        spec = Spec.load(args.spec)
        with np.load(args.inputs) as z:
            inputs = {k: z[k] for k in z.files}
        answers = None
        if answer_file:
            if spec.limit is None:
                raise ValueError(f"The spec {args.spec} gives no 'limit'; --answers needs one.")
            with np.load(answer_file) as z:
                answers = z[z.files[0]]
        else:
            spec = dataclasses.replace(spec, limit=2)
        reference = host_run(spec, inputs, answers)
        runs = [host_run(dataclasses.replace(spec, graph=Path(b)), inputs, answers) for b in builds]
        states = [r.states for r in runs] + [_read_states(f, reference.states) for f in files]
        scores = [_scores(s, reference.states) for s in states]
        for (score, _), source in zip(scores, [*builds, *files]):
            if not math.isfinite(score):
                raise ValueError(
                    f"The cosine of {source} is {score}: its hidden state holds a value that is "
                    "not finite (nan or inf)."
                )
    except Exception as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    n = len(reference.states[1])
    if name == "calibrate":
        sources = [*builds, *files]
        labels = ["correct"] * len(scores)
        if answers is not None:
            base = round(reference.accuracy[-1] * n)
            solved = [round(r.accuracy[-1] * n) for r in runs]
            labels = [
                "correct"
                if k >= CORRECT_SHARE * base
                else "broken"
                if k < BROKEN_SHARE * base
                else "degraded"
                for k in solved
            ]
            for (score, _), k, label, source in zip(scores, solved, labels, sources):
                print(f"cosine {score:.4f}  accuracy {k} of {n}  {label}  {source}")
            for k, label, source in zip(solved, labels, sources):
                if label != "correct":
                    print(
                        f"left out  {source}  ({label}: accuracy {k} of {n}, below "
                        f"{CORRECT_SHARE:.0%} of the reference's {base} of {n})"
                    )
        else:
            for (score, _), source in zip(scores, sources):
                print(f"cosine {score:.4f}  {source}")
        if "correct" not in labels:
            print(
                f"error: no build is correct by its accuracy: {', '.join(sources)}",
                file=sys.stderr,
            )
            return 2
        kept = [score for (score, _), label in zip(scores, labels) if label == "correct"]
        low = calibrate((score, "correct") for score in kept)
        high, count = max(kept), len(kept)
        # Rounded down, so that the printed threshold passes every build it came from.
        threshold = math.floor(low * 1e4) / 1e4
        print(
            f"threshold {threshold:.4f}  (builds: {count}; lowest {low:.6f}, "
            f"highest {high:.6f}; iteration 2, {n} inputs)"
        )
        risk = (
            "The threshold is only as wide as these builds: a correct build that differs more "
            "from fp32 than any of them can fail. See the threshold section of README.md."
        )
        warnings = []
        if count < FEW_BUILDS:
            noun = "build" if count == 1 else "builds"
            warnings.append(f"only {count} {noun} (fewer than {FEW_BUILDS}). {risk}")
        if high - low < NARROW_SPREAD:
            warnings.append(
                f"the cosines lie within {high - low:.4f} of each other "
                f"(less than {NARROW_SPREAD}). {risk}"
            )
        if low < LOW_COSINE:
            warnings.append(
                f"the lowest cosine, {low:.6f}, is below {LOW_COSINE}. A build this far from fp32 "
                "is rarely correct. Confirm its accuracy with check --answers before you use "
                "this threshold."
            )
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        return 0
    score, line = scores[0]
    if args.threshold is None:
        print(f"cosine {score:.4f}  (iteration 2, {n} inputs); no threshold given, so no verdict")
    else:
        verdict = check(score, args.threshold)
        print(
            f"{'pass' if verdict.passed else 'fail'}  cosine {verdict.cosine:.4f}  "
            f"threshold {verdict.threshold:.4f}  margin {verdict.margin:+.4f}  "
            f"(iteration 2, {n} inputs)"
        )
    print(line)
    if answers is not None:
        solved = [round(r.accuracy[-1] * n) for r in (reference, runs[0])]
        print(
            f"accuracy at iteration {spec.limit}: reference {solved[0]} of {n}, "
            f"build {solved[1]} of {n}"
        )
    return 0 if args.threshold is None or verdict.passed else 1


if __name__ == "__main__":
    sys.exit(main())
