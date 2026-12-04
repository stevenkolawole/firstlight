"""Replay the paper's check-table targets through firstlight.check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from firstlight import Verdict, calibrate, check, cosine

DATA = Path(__file__).parents[1] / "firstlight" / "data"
TARGETS = {
    t["id"]: t
    for t in yaml.safe_load((Path(__file__).parents[1] / "plan" / "targets.yaml").read_text())[
        "targets"
    ]
}
# The research records label builds PASS, WARN and FAIL; the glossary calls them correct,
# degraded and broken.
LABEL = {"PASS": "correct", "WARN": "degraded", "FAIL": "broken"}


def builds(records, score, label):
    return [(score(r), LABEL[r[label]]) for r in records]


def phone_sets():
    first = json.loads((DATA / "phone_first_set.json").read_text())["builds"]
    held = json.loads((DATA / "phone_held_out.json").read_text())["rows"]
    return first, held


def gpu_sets():
    records = [
        r for r in json.loads((DATA / "gpu_builds.json").read_text())["rows"] if r.get("verdict")
    ]
    return [r for r in records if r["gpu"] == "l40s"], [r for r in records if r["gpu"] == "a100"]


def counts(scored):
    return {lab: sum(x == lab for _, x in scored) for lab in ("correct", "degraded", "broken")}


def misses(threshold, test):
    """Return (broken builds that pass, correct builds that fail) for a carried threshold."""
    broken = sum(check(s, threshold).passed for s, lab in test if lab == "broken")
    flagged = sum(not check(s, threshold).passed for s, lab in test if lab == "correct")
    return broken, flagged


def auroc(scored):
    pos = [s for s, lab in scored if lab == "correct"]
    neg = [s for s, lab in scored if lab == "broken"]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def test_cosine_is_one_for_equal_states_and_averages_over_inputs():
    ref = np.array([[1.0, 0.0], [0.0, 2.0]])
    dev = np.array([[1.0, 0.0], [2.0, 0.0]])
    assert cosine(ref, ref) == pytest.approx(1.0, abs=1e-12)
    assert cosine(dev, ref) == pytest.approx(0.5, abs=1e-12)


def test_cosine_flattens_each_input():
    ref = np.ones((3, 4, 5))
    assert cosine(-ref, ref) == pytest.approx(-1.0, abs=1e-12)


def test_cosine_rejects_states_of_different_shapes():
    with pytest.raises(ValueError, match="shape"):
        cosine(np.ones((2, 3)), np.ones((2, 4)))


def test_cosine_rejects_a_zero_state():
    with pytest.raises(ValueError, match="zero"):
        cosine(np.zeros((1, 3)), np.ones((1, 3)))


def test_check_passes_at_the_threshold_and_gives_the_margin():
    v = check(0.9, 0.9)
    assert v == Verdict(passed=True, cosine=0.9, threshold=0.9)
    assert v.margin == pytest.approx(0.0, abs=1e-12)
    assert not check(0.85, 0.9).passed


def test_calibrate_rejects_an_unknown_label():
    with pytest.raises(ValueError, match="PASS"):
        calibrate([(0.9, "correct"), (0.5, "PASS")])


def test_calibrate_rejects_a_set_with_no_correct_build():
    with pytest.raises(ValueError, match="correct"):
        calibrate([(0.5, "broken")])


def test_phone_threshold_is_the_lowest_cosine_of_a_correct_first_set_build():
    first, _ = phone_sets()
    t = TARGETS["phone_threshold"]
    scored = builds(first, lambda x: 1 - x["scores"]["cosdist_fp32_s2"], "label")
    assert counts(scored) == {"correct": 65, "degraded": 3, "broken": 12}
    threshold = calibrate(scored)
    assert threshold == pytest.approx(t["value"], abs=float(t["tolerance"]))


def test_gpu_threshold_is_the_lowest_cosine_of_a_correct_l40s_build():
    l40s, _ = gpu_sets()
    t = TARGETS["gpu_threshold"]
    scored = builds(l40s, lambda r: r["cos_l2"], "verdict")
    assert counts(scored) == {"correct": 29, "degraded": 5, "broken": 16}
    threshold = calibrate(scored)
    assert threshold == pytest.approx(t["value"], abs=float(t["tolerance"]))


def test_phone_threshold_carries_to_the_held_out_phones():
    first, held = phone_sets()
    v = TARGETS["heldout_phones"]["value"]
    threshold = calibrate(builds(first, lambda x: 1 - x["scores"]["cosdist_fp32_s2"], "label"))
    test = builds(held, lambda r: r["phi_s2_H"], "label")
    assert len(test) == v["builds"]
    assert sum(lab == "broken" for _, lab in test) == v["broken"]
    assert sum(lab == "correct" for _, lab in test) == v["correct"]
    assert misses(threshold, test) == (v["broken_missed"], v["correct_flagged"])


def test_gpu_threshold_carries_to_the_a100():
    l40s, a100 = gpu_sets()
    v = TARGETS["a100_transfer"]["value"]
    threshold = calibrate(builds(l40s, lambda r: r["cos_l2"], "verdict"))
    test = builds(a100, lambda r: r["cos_l2"], "verdict")
    assert counts(test) == {k: v[k] for k in ("correct", "degraded", "broken")}
    assert misses(threshold, test) == (v["broken_missed"], v["correct_flagged"])


def test_output_agreement_misses_broken_builds_at_a_carried_threshold():
    first, held = phone_sets()
    l40s, a100 = gpu_sets()
    v = TARGETS["output_agreement_baseline"]["value"]
    # The first set stores 1 - agreement under pred_agree_s2; the held-out set stores agreement.
    phone_threshold = calibrate(builds(first, lambda x: 1 - x["scores"]["pred_agree_s2"], "label"))
    gpu_threshold = calibrate(builds(l40s, lambda r: r["agree_loop2"], "verdict"))
    phone_missed, _ = misses(phone_threshold, builds(held, lambda r: r["pred_agree_s2"], "label"))
    a100_missed, _ = misses(gpu_threshold, builds(a100, lambda r: r["agree_loop2"], "verdict"))
    assert (phone_missed, a100_missed) == (v["phones_missed"], v["a100_missed"])


def test_one_iteration_separates_most_first_set_builds():
    first, _ = phone_sets()
    t = TARGETS["one_iteration_auroc"]
    got = auroc(builds(first, lambda x: 1 - x["scores"]["cosdist_fp32_s1"], "label"))
    assert got == pytest.approx(t["value"], abs=float(t["tolerance"]))


def test_the_defaults_are_the_thresholds_of_the_paper():
    from firstlight import DEFAULTS

    first, _ = phone_sets()
    l40s, _ = gpu_sets()
    key_of = {"qnn": ("qnn", "2.45.0"), "tensorrt": ("tensorrt", "10.13.3.9")}
    for name, key in (("qnn", "phone_threshold"), ("tensorrt", "gpu_threshold")):
        t = TARGETS[key]
        assert DEFAULTS[key_of[name]].cosine == pytest.approx(t["value"], abs=float(t["tolerance"]))
    phone = calibrate(builds(first, lambda x: 1 - x["scores"]["pred_agree_s2"], "label"))
    gpu = calibrate(builds(l40s, lambda r: r["agree_loop2"], "verdict"))
    assert DEFAULTS[("qnn", "2.45.0")].agreement == pytest.approx(phone, abs=1e-12)
    assert DEFAULTS[("tensorrt", "10.13.3.9")].agreement == pytest.approx(gpu, abs=1e-12)


# The job records of real AI Hub runs, with the default that each recorded version must get.
RECORDED_VERSIONS = [
    ("examples/hrm_maze_s25/device/s25_w8a8rope16.jobs.json", ("qnn", "2.45.0")),
    ("examples/tiny_looped/device/s25_qnn.jobs.json", ("qnn", "2.51.0")),
]


@pytest.mark.parametrize(("record", "default"), RECORDED_VERSIONS)
def test_the_default_matches_the_version_that_ai_hub_records(record, default):
    from firstlight import DEFAULTS, default_threshold

    job = json.loads((Path(__file__).parents[1] / record).read_text())
    got = default_threshold(job["toolchain"], job["toolchain_version"])
    assert got is (DEFAULTS[default] if default else None), job["toolchain_version"]


def test_two_versions_of_one_toolchain_have_their_own_defaults(monkeypatch):
    from firstlight import DEFAULTS, DefaultThreshold, default_threshold

    newer = DefaultThreshold("qnn", "2.99.0", 0.5, None, "a test entry")
    monkeypatch.setitem(DEFAULTS, ("qnn", "2.99.0"), newer)
    assert default_threshold("qnn", "2.99.0.260101000000") is newer
    assert default_threshold("qnn", "2.45.0.260326154327") is DEFAULTS[("qnn", "2.45.0")]
    assert default_threshold("qnn", "2.9.0") is None


def test_the_paper_graph_is_recognised_by_its_hash_and_another_graph_is_not():
    from firstlight.check import paper_model

    root = Path(__file__).parents[1] / "examples"
    assert paper_model(root / "deepthinking_maze" / "step.onnx") == "DeepThinking maze"
    assert paper_model(root / "tiny_looped" / "step.onnx") is None


def test_build_stamps_do_not_make_two_versions_of_one_release_differ():
    from firstlight.check import same_release

    assert same_release("2.51.0.260929181845", "2.51.0.261001000000")
    assert same_release("2.51.0", "2.51.0.260929181845")
    assert not same_release("10.13.3.9", "10.13.3.10")
    assert not same_release("2.51.0.260929181845", "2.45.0.260326154327")
