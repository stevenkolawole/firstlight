"""The command line: ``check``, ``calibrate``, ``replay``, ``bench``, ``device``, ``repair``,
``energy``. Exit 0, 1 or 2."""

from __future__ import annotations

import argparse
import dataclasses
import json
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


def _share(text: str) -> float:
    """Return the number in ``text`` if it is from 0 to 1, the range of an output agreement.

    Raises
    ------
    argparse.ArgumentTypeError
        If ``text`` is not a number from 0 to 1.
    """
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is None or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from 0 to 1.")
    return value


def _label(solved: int, base: int) -> str:
    """Return the label of a build from the inputs it solves and the inputs the reference solves."""
    if solved >= CORRECT_SHARE * base:
        return "correct"
    return "broken" if solved < BROKEN_SHARE * base else "degraded"


def _agreement(reference: np.ndarray | None, build: np.ndarray | None) -> float | None:
    """Return the output agreement after iteration 2, or None when either run has no answers.

    Every position counts, with or without correct answers, so that a threshold from calibrate
    holds in check whichever options each is given.
    """
    if reference is None or build is None:
        return None
    return float((reference[1] == build[1]).mean())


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
    commands.add_parser(
        "replay",
        help="Give the misses of each signal on the paper's held-out builds.",
        description="Read the paper's records in the package. Set each threshold on the first "
        "phone set and on the L40S builds. Give the broken builds that each signal misses and "
        "the correct builds that it flags on the held-out phones and on the A100. With pricing, "
        "give the cost rule's median error per device, the FLOP estimate's shortfall, and the "
        "Sudoku-MLP accuracy within 100 ms and 1 s on each recorded device.",
    ).add_argument("what", nargs="?", choices=("check", "pricing"), default="check")
    bench = commands.add_parser(
        "bench",
        help="Give the misses of a detector on the builds of the benchmark.",
        description="Give the signals of each build to DETECTOR. Set the threshold at the lowest "
        "score of a correct build of the first phone set and of the L40S builds. Give the broken "
        "builds that the detector misses and the correct builds that it flags on the held-out "
        "phones and on the A100.",
    )
    bench.add_argument(
        "detector",
        help="module:function or file.py:function. The function gets a dict of signals and "
        "gives a score. A higher score means a correct build. Example: "
        "firstlight.bench:hidden_state_2.",
    )
    device = commands.add_parser(
        "device",
        help="Run a build on a device through Qualcomm AI Hub or TensorRT and write its states.",
        description="Compile BUILD for the device on Qualcomm AI Hub, or with TensorRT on this "
        "GPU. Run 2 iterations (or --iterations, AI Hub only) on the device. Write the file "
        "that check --states reads, and give "
        "the time of each iteration. The AI Hub job ids go to OUT.jobs.json; the TensorRT engine "
        "file goes to OUT.engine. If the command stops, run it again: it uses the jobs that "
        "finished, or the engine file. To use a different AI Hub account file, set "
        "QAIHUB_CLIENT_INI.",
    )
    repair = commands.add_parser(
        "repair",
        help="Continue a device run with fp32 iterations and give the accuracy.",
        description="Read the state after the last iteration of a device run from --states. Run "
        "K more iterations of the graph of SPEC in fp32 under ONNX Runtime from that state. Give "
        "the accuracy after each of them with --answers, and write the answers with -o.",
    )
    energy = commands.add_parser(
        "energy",
        help="Give the energy of one iteration of a build on this NVIDIA GPU.",
        description="Build BUILD with TensorRT on this GPU, or load --engine. Run -n iterations "
        "at batch size 1, 3 times, after 10 s of the same work. Read the GPU's total-energy "
        "counter (NVML) before and after each repeat, and give the energy and time of one "
        "iteration and the mean power. The energy is the whole card's, with no idle power "
        "subtracted. The engine file goes to <BUILD stem>_<precision>.engine in this folder.",
    )
    for cmd in (check, calibrate, device, repair, energy):
        cmd.add_argument("spec", help="The spec file of the looped model.")
        cmd.add_argument(
            "-i",
            "--inputs",
            help="An .npz file: one array per input. The default is inputs.npz next to SPEC.",
        )
    device.add_argument("build", help="The ONNX graph of one iteration to compile.")
    device.add_argument(
        "--device",
        required=True,
        help='The device name on AI Hub, e.g. "Samsung Galaxy S25". For tensorrt, a part of the '
        'GPU name, e.g. "L40S": the run stops on another GPU.',
    )
    device.add_argument(
        "-o", "--output", required=True, help="The .npz file of states to write for check."
    )
    device.add_argument(
        "--toolchain",
        choices=["qnn", "tflite", "tensorrt"],
        default="qnn",
        help="The toolchain that compiles the build (default: qnn).",
    )
    device.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="The number of iterations on the device, at least 2 (default: 2). Run the build "
        "to its limit before firstlight repair.",
    )
    device.add_argument(
        "--compile-job",
        help="The id of a finished AI Hub compile job of your account. The device runs its "
        "compiled model, and BUILD gives only the names and the order of the outputs.",
    )
    device.add_argument(
        "--precision",
        choices=["fp32", "fp16", "int8"],
        help="For tensorrt: the precision of the build. int8 needs a graph with QuantizeLinear "
        "nodes (explicit INT8).",
    )
    device.add_argument(
        "--engine",
        help="For tensorrt: an engine file to run in place of a build of BUILD. BUILD gives "
        "only the names.",
    )
    energy.add_argument("build", help="The ONNX graph of one iteration to build.")
    energy.add_argument(
        "--toolchain",
        required=True,
        help="The toolchain. Only tensorrt has an energy reader in this release.",
    )
    energy.add_argument(
        "--precision",
        choices=["fp32", "fp16", "int8"],
        help="The precision of the build. int8 needs a graph with QuantizeLinear nodes.",
    )
    energy.add_argument(
        "--engine",
        help="An engine file to run in place of a build of BUILD. BUILD gives only the names.",
    )
    energy.add_argument(
        "-n",
        "--iterations",
        type=int,
        default=10000,
        help="The iterations in each repeat (default: 10000). The paper's L40S windows lasted "
        "60 s or more.",
    )
    check.add_argument("build", nargs="?", help="The ONNX graph of the build.")
    check.add_argument(
        "-t",
        "--threshold",
        type=_cosine_value,
        help="The threshold. Get it from calibrate. Without it, check stops with exit code 2.",
    )
    check.add_argument(
        "--agreement",
        type=_share,
        help="The output agreement threshold: the build also fails when its output agreement "
        "after iteration 2 is below it.",
    )
    check.add_argument(
        "--states",
        help="An .npz file with the check state of the build after iterations 1 and 2, made on a "
        "device: arrays iteration_1 and iteration_2, and optionally predictions, the answers "
        "after iterations 1 and 2 for the output agreement. With it, the build is not run.",
    )
    check.add_argument(
        "--save-reference",
        help="An .npz file to write the reference to, with a record of the graph and the limit. "
        "Reference.load reads it back.",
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
    repair.add_argument(
        "--states", required=True, help="The states file that firstlight device wrote."
    )
    repair.add_argument(
        "-k", "--iterations", type=int, required=True, help="The number of fp32 iterations."
    )
    repair.add_argument(
        "--answers", help="An .npz file with one array: the correct answer of each input."
    )
    repair.add_argument("-o", "--output", help="An .npz file to write the answers to.")
    return parser, {
        "check": check,
        "calibrate": calibrate,
        "replay": commands.choices["replay"],
        "bench": bench,
        "device": device,
        "repair": repair,
        "energy": energy,
    }


def _recorded_toolchain(path: str) -> tuple[str, str] | None:
    """Return the toolchain and its version recorded with a states file, or None.

    The states file holds them as the arrays ``toolchain`` and ``toolchain_version``. A file from
    ``firstlight device`` also has them in the file ``<name>.jobs.json`` beside it.
    """
    with np.load(path) as z:
        if {"toolchain", "toolchain_version"} <= set(z.files):
            return str(z["toolchain"]), str(z["toolchain_version"])
    jobs = Path(path).with_name(f"{Path(path).stem}.jobs.json")
    if jobs.exists():
        record = json.loads(jobs.read_text())
        if record.get("toolchain") and record.get("toolchain_version"):
            return record["toolchain"], record["toolchain_version"]
    return None


def _same_toolchain(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """Return True when two (toolchain, version) pairs are one toolchain and release.

    Host runs under ONNX Runtime compare by name only: a new ONNX Runtime does not change the
    host's fp32 result enough to need a new threshold.
    """
    from .check import same_release

    return a[0] == b[0] and (a[0] == "onnxruntime" or same_release(a[1], b[1]))


def _read_states(
    path: str, reference: np.ndarray, answers: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the states of a build from a file, in the shape of the reference's (2, N, ...).

    Also return the build's answers after iterations 1 and 2 from the optional array
    ``predictions`` (its first two rows), in the shape of the reference's first two, or None when
    the file has none.
    """
    with np.load(path) as z:
        out = []
        for k, want in (("iteration_1", reference[0]), ("iteration_2", reference[1])):
            if z[k].shape != want.shape:
                raise ValueError(
                    f"The array {k!r} in {path} has the shape {z[k].shape}, but the reference "
                    f"has {want.shape}: N inputs and the check state with no batch axis."
                )
            out.append(z[k])
        if "predictions" not in z.files:
            return np.array(out), None
        if answers is None:
            raise ValueError(
                f"{path} has the array 'predictions', but the graph gives no output 'logits'."
            )
        given = z["predictions"]
        # A device run of more than 2 iterations gives the answers after each of them.
        if given.ndim < 1 or given.shape[0] < 2 or given.shape[1:] != answers.shape[1:]:
            raise ValueError(
                f"The array 'predictions' in {path} has the shape {given.shape}, but the "
                f"reference's answers after iterations 1 and 2 have {answers[:2].shape}."
            )
        return np.array(out), given[:2]


def _scores(states: np.ndarray, reference: np.ndarray) -> tuple[float, str]:
    """Return the cosine after iteration 2 and a line with iteration 1 and the lowest input."""
    from . import cosine

    n = len(states[1])
    # A state with inf gives inf / inf; the caller reports the cosine that is not finite.
    with np.errstate(invalid="ignore", over="ignore"):
        lowest = min(cosine(states[1][i : i + 1], reference[1][i : i + 1]) for i in range(n))
        first = cosine(states[0], reference[0])
        score = cosine(states[1], reference[1])
    line = f"iteration 1 cosine {first:.4f}  lowest input cosine {lowest:.4f} (iteration 2)"
    return score, line


def _print_replay() -> None:
    """Print the misses of each signal as a table, with one line for the check at the end."""
    from .replay import replay

    def cell(m, count):
        return "-" if m is None else f"{count(m)[0]} of {count(m)[1]}"

    rows = replay()
    head = ("signal", "broken missed, phones", "broken missed, A100", "correct flagged")
    lines = [head]
    for signal, sets in rows.items():
        phones, a100 = sets.get("phones"), sets.get("a100")
        tested = [m for m in (phones, a100) if m is not None and m.correct]
        flagged = (
            f"{sum(m.flagged for m in tested)} of {sum(m.correct for m in tested)}"
            if tested
            else "-"
        )
        missed = cell(phones, lambda m: (m.missed, m.broken))
        if signal == "host simulation":
            missed += " simulated"
        lines.append((signal, missed, cell(a100, lambda m: (m.missed, m.broken)), flagged))
    widths = [max(len(line[k]) for line in lines) for k in range(len(head))]
    for line in lines:
        print("  ".join(v.ljust(w) for v, w in zip(line, widths)).rstrip())
    sets = rows["hidden state, iteration 2"].values()
    broken, missed = sum(m.broken for m in sets), sum(m.missed for m in sets)
    print(
        f"the check caught {broken - missed} of {broken} broken builds and flagged "
        f"{sum(m.flagged for m in sets)} of {sum(m.correct for m in sets)} correct builds"
    )


def _bench(name: str) -> int:
    """Print the threshold and the misses of the detector NAME on each set; return the exit code."""
    from .bench import bench, load

    try:
        result = bench(load(name))
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    lines = [("set", "threshold", "broken missed", "correct flagged")]
    for part, scored in result.items():
        if scored is None:
            lines.append((part, "-", "-", "-"))
            continue
        t, m = scored
        lines.append((part, f"{t:.4f}", f"{m.missed} of {m.broken}", f"{m.flagged} of {m.correct}"))
    widths = [max(len(line[k]) for line in lines) for k in range(4)]
    for line in lines:
        print("  ".join(v.ljust(w) for v, w in zip(line, widths)).rstrip())
    return 0


def _device(args: argparse.Namespace) -> int:
    """Run the build on the device, print the time of each iteration, and return the exit code."""
    from . import Spec

    trt = args.toolchain == "tensorrt"
    wrong = ["--compile-job"] if trt else ["--precision", "--engine"]
    for flag in wrong:
        if getattr(args, flag[2:].replace("-", "_")) is not None:
            print(
                f"error: {flag} does not apply to the toolchain {args.toolchain}", file=sys.stderr
            )
            return 2
    if trt and args.iterations != 2:
        print("error: --iterations applies only to the AI Hub toolchains", file=sys.stderr)
        return 2
    try:
        spec = Spec.load(args.spec)
        with np.load(args.inputs) as z:
            inputs = {k: z[k] for k in z.files}
        if trt:
            from .trt import gpu_run

            gpu = gpu_run(
                spec, args.build, args.device, inputs, args.output, args.precision, args.engine
            )
        else:
            from .aihub import device_run

            run = device_run(
                spec,
                args.build,
                args.device,
                inputs,
                args.output,
                args.toolchain,
                compile_job=args.compile_job,
                iterations=args.iterations,
            )
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if trt:
        print(f"engine {gpu.engine}  tensorrt {gpu.toolchain_version} on {gpu.gpu}")
        for it, ms in enumerate(gpu.ms_per_iteration, start=1):
            print(f"iteration {it}: {ms:.3f} ms on the device, tensorrt {gpu.toolchain_version}")
        print(f"wrote {gpu.states} and {gpu.record}")
        from . import default_threshold

        known = spec.thresholds or default_threshold("tensorrt", gpu.toolchain_version)
        flag = "" if known else " -t T"
        print(
            f"check with: firstlight check {args.spec} -i {args.inputs} --states {gpu.states}{flag}"
        )
        return 0
    version = run.toolchain_version or "version not given by AI Hub"
    print(f"compile job {run.job_ids[0]}  {args.toolchain} {version} for {args.device}")
    for it, (ms, job) in enumerate(zip(run.ms_per_iteration, run.job_ids[1:]), start=1):
        tool = f"{args.toolchain} {version}"
        print(f"iteration {it}: {ms:.3f} ms on the device, {tool}  (inference job {job})")
    print(f"wrote {run.states} and {run.jobs}")
    from . import default_threshold

    known = spec.thresholds or (
        run.toolchain_version and default_threshold(args.toolchain, run.toolchain_version)
    )
    flag = "" if known else " -t T"
    print(f"check with: firstlight check {args.spec} -i {args.inputs} --states {run.states}{flag}")
    return 0


def _energy(args: argparse.Namespace) -> int:
    """Run the build on this GPU, print the energy of one iteration, and return the exit code."""
    from . import Spec

    if args.toolchain != "tensorrt":
        print(
            f"error: energy runs only with the toolchain tensorrt, not {args.toolchain!r}",
            file=sys.stderr,
        )
        return 2
    try:
        from .trt import gpu_energy

        spec = Spec.load(args.spec)
        with np.load(args.inputs) as z:
            inputs = {k: z[k] for k in z.files}
        run = gpu_energy(spec, args.build, inputs, args.precision, args.engine, args.iterations)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"engine {run.engine}  tensorrt {run.toolchain_version} on {run.gpu}")
    for r, (mj, ms, w) in enumerate(
        zip(run.mj_per_iteration, run.ms_per_iteration, run.watts), start=1
    ):
        print(
            f"repeat {r}: {mj:.2f} mJ per iteration  {ms:.3f} ms per iteration  {w:.1f} W  "
            f"({run.iterations} iterations)"
        )
    mj = sorted(run.mj_per_iteration)
    print(
        f"energy {float(np.median(mj)):.2f} mJ per iteration, median of {len(mj)} repeats "
        f"(spread {mj[0]:.2f} to {mj[-1]:.2f}); {float(np.median(run.ms_per_iteration)):.3f} ms, "
        f"{float(np.median(run.watts)):.1f} W"
    )
    return 0


def _repair(args: argparse.Namespace) -> int:
    """Continue the device run with fp32 iterations, print the accuracy, return the exit code."""
    import onnxruntime

    from . import Spec, repair

    onnxruntime.set_default_logger_severity(3)
    try:
        spec = Spec.load(args.spec)
        with np.load(args.inputs) as z:
            inputs = {k: z[k] for k in z.files}
        with np.load(args.states) as z:
            if missing := set(spec.states) - set(z.files):
                raise ValueError(
                    f"{args.states} has no state {sorted(missing)}. Write it with "
                    "firstlight device, which keeps the state after the last iteration."
                )
            states = {s: z[s] for s in spec.states}
            given = z["predictions"] if "predictions" in z.files else None
        answers = None
        if args.answers:
            with np.load(args.answers) as z:
                answers = z[z.files[0]]
        result = repair(spec, states, inputs, args.iterations, answers)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    n = len(result.predictions[0])
    if answers is not None:
        if given is not None:
            from .host import _accuracy

            solved = round(_accuracy(given[-1:], answers)[0] * n)
            print(f"device, {len(given)} iterations: {solved} of {n} correct")
        for k, acc in enumerate(result.accuracy, start=1):
            print(f"fp32 iteration {k}: {round(acc * n)} of {n} correct")
    if args.output:
        np.savez(args.output, predictions=result.predictions)
        print(f"wrote {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv : list[str] | None
        The arguments after the program name, or None to read them from ``sys.argv``.

    Returns
    -------
    int
        0 when the build passes the check, after a calibration or after a device run; 1 when
        the build fails; 2 on an error, or when check has no threshold.
    """
    argv = sys.argv[1:] if argv is None else argv
    parser, commands = _parsers()
    if not argv or argv[0] not in commands:
        parser.parse_args(argv)
    name, cmd = argv[0], commands[argv[0]]
    if name == "bench":
        return _bench(cmd.parse_args(argv[1:]).detector)
    if name == "replay":
        if cmd.parse_args(argv[1:]).what == "pricing":
            from .price import print_replay

            print_replay()
        else:
            _print_replay()
        return 0
    # parse_args on Python 3.10 drops an optional BUILD that comes after -i; this does not.
    args = cmd.parse_intermixed_args(argv[1:])
    if args.inputs is None:
        args.inputs = str(Path(args.spec).parent / "inputs.npz")
    if name == "device":
        return _device(args)
    if name == "energy":
        return _energy(args)
    if name == "repair":
        if not (args.answers or args.output):
            cmd.error("give --answers, -o, or both")
        return _repair(args)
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

    from . import DEFAULTS, Spec, calibrate, check, default_threshold, host_run
    from .check import paper_model, release_of

    # ONNX Runtime 1.23.2 warns once for each unused initializer of a quantized graph (26 lines).
    onnxruntime.set_default_logger_severity(3)
    # Any error is exit code 2, so that a CI job can tell it from a build that fails the check.
    # ONNX Runtime 1.23.2's load errors are not subclasses of RuntimeError, so the catch is wide.
    try:
        spec = Spec.load(args.spec)
        if name == "check":
            stored = spec.thresholds or {}
            # With -t, the spec's thresholds do not apply: they can be from another toolchain.
            from_spec = args.threshold is None and "cosine" in stored
            if args.threshold is None:
                args.threshold = stored.get("cosine")
            found = _recorded_toolchain(args.states) if args.states else None
            ran = found or (("onnxruntime", onnxruntime.__version__) if builds else None)
            if from_spec and "toolchain" in stored:
                if ran is None:
                    print(
                        f"warning: no toolchain recorded with {args.states}; its thresholds "
                        f"were set on {stored['toolchain']} {stored['version']}.",
                        file=sys.stderr,
                    )
                elif not _same_toolchain(ran, (stored["toolchain"], stored["version"])):
                    raise ValueError(
                        f"The thresholds in {args.spec} were set on {stored['toolchain']} "
                        f"{stored['version']}, but {args.states or builds[0]} was recorded with "
                        f"{ran[0]} {ran[1]}. Run calibrate on builds of that toolchain, or give -t."
                    )
            elif from_spec and args.states:
                print(
                    f"warning: the thresholds in {args.spec} do not record the toolchain they "
                    "were set on, so they are not compared with the states.",
                    file=sys.stderr,
                )
            default = None
            if args.threshold is None and found is not None:
                default = default_threshold(*found)
            if default is not None:
                args.threshold = default.cosine
                if paper_model(spec.graph) is None:
                    print(
                        f"note: the default threshold for {default.toolchain} {default.version} "
                        "was set on the paper's models and this graph is not one of them; "
                        "calibrate sets a threshold on your own builds.",
                        file=sys.stderr,
                    )
            if args.threshold is None:
                if found is not None:
                    where = (
                        f"no default threshold for {found[0]} {found[1]}, recorded with the states"
                    )
                elif args.states:
                    where = f"no toolchain recorded with {args.states}, so no default threshold"
                else:
                    where = "no default threshold for a build run under ONNX Runtime"
                known = ", ".join(f"{name} {release}" for name, release in DEFAULTS)
                raise ValueError(
                    f"The spec {args.spec} has no threshold, no -t is given, and there is {where} "
                    f"(defaults exist for {known}). Set the threshold with calibrate on builds "
                    "that you know are correct:\n  "
                    f"firstlight calibrate {args.spec} -i {args.inputs} BUILD [BUILD ...] "
                    "--answers ANSWERS.npz"
                )
            # The stored agreement threshold applies only when both runs give answers.
            stored_agreement = stored.get("agreement") if from_spec else None
            if default is not None:
                stored_agreement = default.agreement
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
        if getattr(args, "save_reference", None):
            reference.save(args.save_reference, spec)
        runs = [host_run(dataclasses.replace(spec, graph=Path(b)), inputs, answers) for b in builds]
        read = [_read_states(f, reference.states, reference.predictions) for f in files]
        states = [r.states for r in runs] + [r[0] for r in read]
        scores = [_scores(s, reference.states) for s in states]
        for (score, _), source in zip(scores, [*builds, *files]):
            if not math.isfinite(score):
                raise ValueError(
                    f"The cosine of {source} is {score}: its hidden state holds a value that is "
                    "not finite (nan or inf)."
                )
        predictions = [r.predictions for r in runs] + [r[1] for r in read]
        agreements = [_agreement(reference.predictions, p) for p in predictions]
        if getattr(args, "agreement", None) is not None and agreements[0] is None:
            raise ValueError(
                "--agreement needs the answers of the build: run the build with a graph that "
                "gives the output 'logits', or give the array 'predictions' in --states."
            )
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    n = len(reference.states[1])
    if name == "calibrate":
        sources = [*builds, *files]
        shown = ["n/a" if a is None else f"{a:.4f}" for a in agreements]
        labels = ["correct"] * len(scores)
        if answers is not None:
            base = round(reference.accuracy[-1] * n)
            solved = [round(r.accuracy[-1] * n) for r in runs]
            labels = [_label(k, base) for k in solved]
            for (score, _), a, k, label, source in zip(scores, shown, solved, labels, sources):
                print(f"cosine {score:.4f}  agreement {a}  accuracy {k} of {n}  {label}  {source}")
            for k, label, source in zip(solved, labels, sources):
                if label != "correct":
                    print(
                        f"left out  {source}  ({label}: accuracy {k} of {n}, below "
                        f"{CORRECT_SHARE:.0%} of the reference's {base} of {n})"
                    )
        else:
            for (score, _), a, source in zip(scores, shown, sources):
                print(f"cosine {score:.4f}  agreement {a}  {source}")
        if "correct" not in labels:
            print(
                f"error: no build is correct by its accuracy: {', '.join(sources)}",
                file=sys.stderr,
            )
            return 2
        kept = [score for (score, _), label in zip(scores, labels) if label == "correct"]
        agreed = [a for a, label in zip(agreements, labels) if label == "correct"]
        low = calibrate((score, "correct") for score in kept)
        high, count = max(kept), len(kept)
        warnings = []
        command = f"firstlight check {args.spec} BUILD -i {args.inputs}"
        if None in agreed and any(a is not None for a in agreed):
            warnings.append(
                f"no output agreement threshold: {agreed.count(None)} of the {count} correct "
                "builds give no answers (a --states file without the array predictions)."
            )
        if None not in agreed:
            a_low, a_high = min(agreed), max(agreed)
            # Rounded down, as the threshold below.
            a_threshold = math.floor(a_low * 1e4) / 1e4
            command += f" --agreement {a_threshold:.4f}"
            print(
                f"agreement threshold {a_threshold:.4f}  (builds: {count}; "
                f"lowest {a_low:.6f}, highest {a_high:.6f}; iteration 2, {n} inputs)"
            )
            # No spread warning for agreement: correct builds often agree on every position, so a
            # narrow spread is normal for it and the warning would fire on most calibrations.
            if a_low < LOW_COSINE:
                warnings.append(
                    f"the lowest output agreement, {a_low:.6f}, is below {LOW_COSINE}. Confirm "
                    "the accuracy of that build with check --answers."
                )
        # Rounded down, so that the printed threshold passes every build it came from.
        threshold = math.floor(low * 1e4) / 1e4
        raw = json.loads(Path(args.spec).read_text())
        raw["thresholds"] = {"cosine": threshold}
        if None not in agreed:
            raw["thresholds"]["agreement"] = a_threshold
        how = ["run"] * len(builds) + ["states"] * len(files)
        recorded = {
            found
            for f, lab in zip(files, labels[len(builds) :])
            if lab == "correct" and (found := _recorded_toolchain(f)) is not None
        }
        if "correct" in labels[: len(builds)]:
            recorded.add(("onnxruntime", onnxruntime.__version__))
        names = {name for name, _ in recorded}
        releases = {v if name == "onnxruntime" else release_of(v) for name, v in recorded}
        if len(names) > 1 or (names != {"onnxruntime"} and len(releases) > 1):
            print(
                "error: the correct builds were recorded with different toolchain versions: "
                + ", ".join(f"{name} {v}" for name, v in sorted(recorded)),
                file=sys.stderr,
            )
            return 2
        if recorded:
            versions = sorted({v for _, v in recorded})
            raw["thresholds"]["toolchain"] = names.pop()
            raw["thresholds"]["version"] = versions[0] if len(versions) == 1 else release_of(
                versions[0]
            )
        raw["thresholds"]["set_on"] = [
            {"file": f, "how": h} for f, h, lab in zip(sources, how, labels) if lab == "correct"
        ]
        try:
            Path(args.spec).write_text(json.dumps(raw, indent=1) + "\n")
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(
            f"threshold {threshold:.4f}  (builds: {count}; lowest {low:.6f}, "
            f"highest {high:.6f}; iteration 2, {n} inputs)  written to {args.spec}"
        )
        print(f"check with: {command} -t {threshold:.4f}")
        risk = (
            "The threshold is only as wide as these builds: a correct build that differs more "
            "from fp32 than any of them can fail. See the threshold section of README.md."
        )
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
    agreement, agree_at = agreements[0], args.agreement
    if agree_at is None and agreement is not None:
        agree_at = stored_agreement
    fails, label = [], None
    if not check(score, args.threshold).passed:
        fails.append("cosine")
    if agree_at is not None and agreement < agree_at:
        fails.append("output agreement")
    if answers is not None:
        solved = [round(r.accuracy[-1] * n) for r in (reference, runs[0])]
        label = _label(solved[1], solved[0])
        if label == "broken":
            fails.append("accuracy")
    first = f"cosine {score:.4f}  threshold {args.threshold:.4f}  margin "
    first += f"{score - args.threshold:+.4f}  (iteration 2, {n} inputs)"
    why = f"  fails on: {', '.join(fails)}" if fails else ""
    why = why or ("  accuracy: degraded" if label == "degraded" else "")
    print(f"{'fail' if fails else 'pass'}  {first}{why}")
    print(line)
    if agreement is None:
        print(
            "output agreement not available (no answers of the build: no 'logits', or no "
            "'predictions' in --states)"
        )
    else:
        agree = f"output agreement {agreement:.4f} (iteration 2, all positions)"
        if agree_at is not None:
            agree += f"  threshold {agree_at:.4f}  margin {agreement - agree_at:+.4f}"
        print(agree)
    if answers is not None:
        print(
            f"accuracy at iteration {spec.limit}: reference {solved[0]} of {n}, "
            f"build {solved[1]} of {n} ({label})"
        )
    if default is not None:
        agree = (
            "" if default.agreement is None else f", agreement threshold {default.agreement:.4f}"
        )
        print(
            f"threshold {default.cosine:.4f}{agree}: default for {default.toolchain} "
            f"{default.version} (set on {default.source})"
        )
    if from_spec:
        on = ", ".join(f"{b['file']} ({b['how']})" for b in stored.get("set_on", []))
        print(f"thresholds from {args.spec}, set on: {on or 'not recorded'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
