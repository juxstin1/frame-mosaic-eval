"""Hard colour-probe arm: scene rules (gaps, uniqueness, look-alike codes, the Stroop derangement),
pixels against the spec, paired ladders, parity with the frozen request code, the manifest and the
offline analysis. No network."""
import base64
from functools import lru_cache
import io
import itertools
import json

import numpy as np
from PIL import Image
import pytest

from analysis import probes_hard as ah
from gen import probes_hard as gh
from gen.colour import ciede2000, ciede2000_many, delta_e, hex_code, parse_hex, srgb_to_lab
from runner import matched_768 as m768
from runner import probes_hard as rh

SAMPLE_SEQS = [0, 4, 8, 13, 17]          # every scene check runs on these main-stage seeds
CLOUD = ("fill_hex", "fill_hex_stroop", "ball_hex")
SAMPLE = [(f"{p}:{lv}", s) for p in gh.PROBES for lv in gh.VALUES[p] for s in SAMPLE_SEQS]  # both stages' rungs


@lru_cache(maxsize=None)
def case(task, seq):
    png, answer, meta, question = rh.make_case(task, 9, True, seq)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")), answer, meta["scene"], question


def colours_of(spec):
    if spec["probe"] == "ball_hex":
        return [tuple(b["rgb"]) for box in spec["boxes"] for b in box["balls"]]
    return [tuple(box["fill"]) for box in spec["boxes"]]


def test_ciede2000_many_matches_scalar():
    rng = np.random.default_rng(0)
    labs = np.array([srgb_to_lab(c) for c in rng.integers(0, 256, (300, 3))])
    for lab in labs[::30]:
        assert np.allclose(ciede2000_many(lab, labs), [ciede2000(lab, x) for x in labs], atol=1e-10)


def test_case_grid_is_balanced():
    for stage in ("pilot", "main", "confirm"):
        all_cases = rh.cases(stage)
        assert len(all_cases) == sum(len(v) for v in gh.STAGE_LEVELS[stage].values()) * len(rh.SEQS[stage])
    truths = truth_counts(rh.cases("main"))
    assert all(sorted(c.values()) == [2] * 9 for c in truths.values())  # each box the answer twice


def truth_counts(all_cases):
    out = {}
    for task, _, _, seq in all_cases:
        out.setdefault(task, {}).setdefault(gh.target_box(seq), 0)
        out[task][gh.target_box(seq)] += 1
    return out


def test_pilot_and_main_seeds_do_not_overlap():
    for a, b in itertools.combinations(rh.SEQS.values(), 2):
        assert not set(a) & set(b)
    confirm = truth_counts(rh.cases("confirm"))
    assert set(confirm) == {"fill_hex:de04", "fill_hex_stroop:de06", "fill_hex_stroop:de04", "fill_hex_stroop:de03"}
    assert all(sorted(c.values()) == [8] * 9 for c in confirm.values())  # each box the answer 8 times
    assert sorted(gh.target_box(s) for s in rh.SEQS["pilot"]) == [1, 3, 5, 7]


@pytest.mark.parametrize("task,seq", SAMPLE)
def test_truth_is_unique_and_matches_the_code(task, seq):
    _, answer, spec, question = case(task, seq)
    probe = spec["probe"]
    assert answer["box"] == spec["target_box"] == gh.target_box(seq)
    assert spec["target_code"] in question or probe == "white_jnd"
    if probe == "hex_lookalike":
        labels = [b["label"] for b in spec["boxes"]]
        assert labels[answer["box"] - 1] == spec["target_code"] and labels.count(spec["target_code"]) == 1
        assert len(set(labels)) == 9
        for label in labels:
            if label != spec["target_code"]:
                diffs = [(a, b) for a, b in zip(spec["target_code"], label) if a != b]
                assert len(diffs) == 1 and diffs[0][1] in gh.LOOKALIKE[diffs[0][0]]
        return
    target = parse_hex(spec["target_code"])
    cols = colours_of(spec)
    assert cols.count(target) == 1
    if probe == "ball_hex":
        box = spec["boxes"][answer["box"] - 1]
        assert [tuple(b["rgb"]) for b in box["balls"] if b["target"]] == [target]
    else:
        assert tuple(spec["boxes"][answer["box"] - 1]["fill"]) == target


@pytest.mark.parametrize("task,seq", [t for t in SAMPLE if t[0].split(":")[0] in CLOUD])
def test_cloud_gaps(task, seq):
    _, _, spec, _ = case(task, seq)
    cols = colours_of(spec)
    gap = spec["gap"]
    assert len(set(cols)) == len(cols)                     # no repeats, so no odd one out
    pair_min = min(delta_e(a, b) for a, b in itertools.combinations(cols, 2))
    assert pair_min >= gap - 1e-9 and abs(pair_min - spec["min_gap"]) < 1e-3
    target = parse_hex(spec["target_code"])
    nearest = min(delta_e(target, c) for c in cols if c != target)
    assert nearest <= gh.NEAR_MAX * gap + 1e-9 and abs(nearest - spec["target_nearest_gap"]) < 1e-3


@pytest.mark.parametrize("level", list(gh.WHITE_LEVELS))
def test_white_gaps(level):
    for seq in SAMPLE_SEQS:
        _, answer, spec, _ = case(f"white_jnd:{level}", seq)
        fills = [tuple(b["fill"]) for b in spec["boxes"]]
        assert fills[answer["box"] - 1] == (255, 255, 255) and fills.count((255, 255, 255)) == 1
        for fill in fills:
            if fill != (255, 255, 255):
                assert abs(delta_e((255, 255, 255), fill) - gh.WHITE_LEVELS[level]) <= gh.DE_TOL


def test_off_white_pools_are_exhaustive():
    cube = list(itertools.product(range(230, 256), repeat=3))
    for gap in gh.WHITE_LEVELS.values():
        found = {c for c in cube if abs(delta_e((255, 255, 255), c) - gap) <= gh.DE_TOL}
        assert found == set(gh.off_white_candidates(gap))


@pytest.mark.parametrize("level", list(gh.CLOUD_LEVELS))
def test_stroop_derangement(level):
    for seq in SAMPLE_SEQS:
        _, _, plain, _ = case(f"fill_hex:{level}", seq)
        _, answer, st, _ = case(f"fill_hex_stroop:{level}", seq)
        assert [b["fill"] for b in st["boxes"]] == [b["fill"] for b in plain["boxes"]]
        assert st["target_code"] == plain["target_code"]
        labels = [b["label"] for b in st["boxes"]]
        assert sorted(labels) == sorted(hex_code(b["fill"]) for b in st["boxes"])
        assert all(b["label"] != hex_code(b["fill"]) for b in st["boxes"])
        assert st["lure_box"] != answer["box"] and labels[st["lure_box"] - 1] == st["target_code"]


@pytest.mark.parametrize("task,seq", SAMPLE[::3])
def test_pixels_match_the_spec(task, seq):
    px, _, spec, _ = case(task, seq)
    assert px.shape == (768, 768, 3)
    for box in spec["boxes"]:
        x0, y0, x1, y1 = box["rect"]
        assert tuple(px[y0 + 3, x0 + 3]) == tuple(box["fill"])        # corner, clear of text and balls
        for b in box["balls"]:
            assert tuple(px[b["cy"], b["cx"]]) == tuple(b["rgb"])
            assert tuple(px[b["cy"], b["cx"] + b["r"] - 3]) == tuple(b["rgb"])


def test_ladders_are_paired():
    for seq in SAMPLE_SEQS:
        codes = {case(f"hex_lookalike:{lv}", seq)[2]["boxes"][0]["label"] for lv in gh.TEXT_LEVELS}
        assert len(codes) == 1
        layouts = {json.dumps([[(b["cx"], b["cy"], b["target"]) for b in box["balls"]]
                               for box in case(f"ball_hex:{lv}", seq)[2]["boxes"]]) for lv in gh.BALL_LEVELS}
        assert len(layouts) == 1


def test_text_size_changes_the_pixels():
    imgs = [case(f"hex_lookalike:{lv}", 0)[0] for lv in gh.TEXT_LEVELS]
    assert all((a != b).any() for a, b in itertools.combinations(imgs, 2))


class Captured(Exception):
    pass


def test_hosted_request_matches_frozen_runner(tmp_path):
    from unittest import mock
    bodies = []

    def fake_urlopen(req, timeout=None):
        bodies.append(json.loads(req.data))
        raise Captured

    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    with mock.patch("urllib.request.urlopen", fake_urlopen):
        with mock.patch.object(m768, "CASES", [("tile_probe", 16, True, 2)]):
            assert m768.run_model("qwen4max", "k", tmp_path / "a", "", False, True) is False
        with rh.sweep_cases([("ball_hex:de03", 9, True, 3)]):
            assert m768.run_model("qwen4max", "k", tmp_path / "b", "", False, True) is False
    frozen, probe = bodies
    png, _, _, question = rh.make_case("ball_hex:de03", 9, True, 3)
    assert base64.b64decode(probe["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)[1]) == png
    assert probe["messages"][1]["content"][1]["text"] == question
    for body in (frozen, probe):
        body["messages"][1]["content"] = None
    assert probe == frozen
    rec = json.loads((tmp_path / "b" / "qwen4max_sweep.jsonl").read_text())
    assert rec["task"] == "ball_hex:de03" and rec["condition"]["delta_e_gap"] == 3.0
    assert m768.CASES[0] == ("moving_dot", 4, False, 0)


def test_claude_request_matches_frozen_runner(tmp_path):
    from unittest import mock
    bodies = []

    class Messages:
        def create(self, **body):
            bodies.append(body)
            raise Captured

    class Client:
        messages = Messages()

    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    with mock.patch.object(m768, "claude_client", lambda key: Client()):
        with mock.patch.object(m768, "CASES", [("count_events", 9, False, 0)]):
            m768.run_model("opus55", "k", tmp_path / "a", "", False, True)
        with rh.sweep_cases([("fill_hex_stroop:de06", 9, True, 1)]):
            m768.run_model("opus55", "k", tmp_path / "b", "", False, True)
    frozen, probe = bodies
    png, _, _, question = rh.make_case("fill_hex_stroop:de06", 9, True, 1)
    assert base64.b64decode(probe["messages"][0]["content"][0]["source"]["data"]) == png
    assert probe["messages"][0]["content"][1]["text"] == question
    for body in (frozen, probe):
        body["messages"][0]["content"] = None
    assert probe == frozen and probe["output_config"]["format"] == m768.CLAUDE_FORMAT


def test_score_reads_nine_boxes():
    assert rh.score("fill_hex:de06", {"box": 9}, '{"answer": 9}')["correct"]
    assert not rh.score("fill_hex:de06", {"box": 9}, '{"answer": 8}')["correct"]


def test_pilot_manifest_matches():
    rows = [json.loads(line) for line in rh.MANIFESTS["pilot"].read_text(encoding="utf-8").splitlines()]
    assert [(r["task"], r["n"], r["labels"], r["seq_index"]) for r in rows] == rh.cases("pilot")
    for row in rows[::7]:
        assert rh.case_row(row["task"], 9, True, row["seq_index"]) == row


def test_analysis_on_synthetic_pilot(tmp_path):
    """A fake model right on the two easiest levels of every ladder and wrong after that."""
    rows = [json.loads(line) for line in rh.MANIFESTS["pilot"].read_text(encoding="utf-8").splitlines()]
    images, lines = {}, []
    for r in rows:
        sha = f"img-{r['task']}-{r['seq_index']}"
        images[f"{r['task']}|{r['seq_index']}"] = sha
        easy = gh.STAGE_LEVELS["pilot"][r["probe"]].index(r["level"]) < 2
        given = r["truth"] if easy else (r["lure_box"] if "lure_box" in r else r["truth"] % 9 + 1)
        lines.append(json.dumps({"task": r["task"], "seq_index": r["seq_index"], "image_sha256": sha,
                                 "finish_reason": "stop", "raw_answer": json.dumps({"answer": given})}))
    (tmp_path / "fake_sweep.jsonl").write_text("\n".join(lines) + "\n")
    (tmp_path / "case_images.json").write_text(json.dumps(images))
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol": rh.PROTOCOLS["pilot"], "stage": "pilot",
                                                        "models": {"fake": "org/fake"}}))
    ah.main([str(tmp_path)])
    out = json.loads((tmp_path / "probes_hard_summary.json").read_text())
    assert out["problems"] == [] and out["stage"] == "pilot"
    for p in gh.PROBES:
        levels = gh.STAGE_LEVELS["pilot"][p]
        assert out["threshold"]["fake"][p] == levels[1]
        assert out["accuracy"]["fake"][p][levels[0]] == 4 and out["accuracy"]["fake"][p][levels[-1]] == 0
    assert out["stroop"]["fake"]["de01"]["stroop_picked_lure"] == 4
    assert ah.binom_tail(3, 4) < 0.05 < ah.binom_tail(2, 4)


def test_stage_ladders():
    for stage in gh.STAGE_LEVELS:
        for p, levels in gh.STAGE_LEVELS[stage].items():
            values = [gh.VALUES[p][lv] for lv in levels]
            assert values == sorted(values, reverse=True) and len(set(values)) == len(values)  # easiest first
    assert gh.STAGE_LEVELS["main"]["fill_hex"][-1] == "de005" and gh.STAGE_LEVELS["main"]["hex_lookalike"][-1] == "px05"


def test_confirm_manifest_and_paired_analysis(tmp_path):
    """The confirm manifest regenerates, and the paired test sees a model that resists every lie."""
    rows = [json.loads(line) for line in rh.MANIFESTS["confirm"].read_text(encoding="utf-8").splitlines()]
    assert [(r["task"], r["n"], r["labels"], r["seq_index"]) for r in rows] == rh.cases("confirm")
    for row in rows[::23]:
        assert rh.case_row(row["task"], 9, True, row["seq_index"]) == row
    images = {f"{r['task']}|{r['seq_index']}": f"img-{r['task']}-{r['seq_index']}" for r in rows}
    for alias, resists in (("aaa", True), ("bbb", False)):
        lines = [json.dumps({"task": r["task"], "seq_index": r["seq_index"], "image_sha256": images[f"{r['task']}|{r['seq_index']}"],
                             "finish_reason": "stop",
                             "raw_answer": json.dumps({"answer": r["truth"] if resists or r["probe"] == "fill_hex" else r["lure_box"]})})
                 for r in rows]
        (tmp_path / f"{alias}_sweep.jsonl").write_text("\n".join(lines) + "\n")
    (tmp_path / "case_images.json").write_text(json.dumps(images))
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol": rh.PROTOCOLS["confirm"], "stage": "confirm",
                                                        "models": {"aaa": "org/a", "bbb": "org/b"}}))
    ah.main([str(tmp_path)])
    out = json.loads((tmp_path / "probes_hard_summary.json").read_text())
    assert out["problems"] == [] and set(out["accuracy"]["aaa"]) == {"fill_hex", "fill_hex_stroop"}
    pair = out["paired"]["aaa|bbb"]
    assert pair["fill_hex_stroop"]["a_only"] == 216 and pair["fill_hex_stroop"]["b_only"] == 0
    assert pair["fill_hex"]["a_only"] == pair["fill_hex"]["b_only"] == 0
    assert out["stroop"]["bbb"]["de04"]["stroop_picked_lure"] == 72 and "de06" not in out["stroop"]["bbb"]
    ah.main([str(tmp_path), "--exclude", "bbb"])
    out = json.loads((tmp_path / "probes_hard_summary.json").read_text())
    assert out["models"] == ["aaa"] and out["excluded"] == ["bbb"] and out["paired"] == {}
    with pytest.raises(SystemExit):
        ah.main([str(tmp_path), "--exclude", "zzz"])
