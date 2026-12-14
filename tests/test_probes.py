"""Colour-probe arm: CIEDE2000, truth, Delta E levels, pixels against the spec, the Stroop
inversion, parity with the frozen request code, and the offline analysis. No network."""
import base64
from functools import lru_cache
import io
import json
import math

import numpy as np
from PIL import Image, ImageDraw
import pytest

from gen import probes as gp
from gen.colour import ciede2000, delta_e, hex_code, parse_hex
from gen.common import font
from runner import matched_768 as m768
from runner import probes as rp

ALL = rp.cases()
DE_PROBES = ("white_box", "stroop", "ball_red", "ball_hex")


@lru_cache(maxsize=None)
def case(task, seq):
    png, answer, meta, question = rp.make_case(task, 4, True, seq)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")), answer, meta["scene"], question


# Sharma, Wu and Dalal (2005), table 1: Lab pairs and their CIEDE2000.
SHARMA = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
          ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
          ((50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
          ((50, 0, 0), (50, -1, 2), 2.3669),
          ((50, 2.5, 0), (73, 25, -18), 27.1492),
          ((50, 2.5, 0), (61, -5, 29), 22.8977),
          ((50, 2.5, 0), (56, -27, -3), 31.9030),
          ((50, 2.5, 0), (58, 24, 15), 19.4535),
          ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]


@pytest.mark.parametrize("lab1,lab2,expected", SHARMA)
def test_ciede2000_matches_sharma(lab1, lab2, expected):
    assert ciede2000(lab1, lab2) == pytest.approx(expected, abs=1e-4)
    assert ciede2000(lab2, lab1) == pytest.approx(expected, abs=1e-4)


def test_case_grid_is_balanced():
    assert len(ALL) == 360 == len(set(ALL))
    assert {t for t, *_ in ALL} == {f"{p}:{lv}" for p in gp.PROBES for lv in gp.LEVELS[p]}
    assert len(gp.PROBES) == 6 and all(len(gp.LEVELS[p]) == 3 for p in gp.PROBES)
    for task in {t for t, *_ in ALL}:
        truths = [case(task, s)[1]["box"] for s in rp.SEQS]
        assert sorted(truths) == sorted([1, 2, 3, 4] * 5)  # every box is the answer 5 times


def box_pixels(img, box):
    x0, y0, x1, y1 = box["rect"]
    return img[y0:y1, x0:x1]


def is_colour(px, rgb):
    return np.all(px == np.array(rgb, dtype=np.uint8), axis=-1)


@pytest.mark.parametrize("task,_n,_labels,seq", ALL)
def test_truth_and_decoys(task, _n, _labels, seq):
    img, answer, spec, question = case(task, seq)
    probe, level = rp.split_task(task)
    truth = answer["box"]
    assert truth == spec["target_box"] == seq % 4 + 1
    boxes = {b["number"]: b for b in spec["boxes"]}
    if probe in ("hex_read", "hex_one_char"):
        assert [n for n, b in boxes.items() if b["label"] == "#FFFFFF"] == [truth]
        decoys = [b["label"] for n, b in boxes.items() if n != truth]
        assert len(set(decoys)) == 3
        diffs = [sum(a != b for a, b in zip(code, "#FFFFFF")) for code in decoys]
        assert all(d == 1 for d in diffs) if probe == "hex_one_char" else all(d >= 3 for d in diffs)
        assert all(len(c) == 7 and c[0] == "#" and int(c[1:], 16) >= 0 for c in decoys)
        assert all(b["fill"] == list(gp.HEX_FILL) and b["label_px"] == gp.TEXT_LEVELS[level] for b in boxes.values())
    elif probe in ("white_box", "stroop"):
        assert boxes[truth]["fill"] == [255, 255, 255] and boxes[truth]["label"] is None
        assert is_colour(box_pixels(img, boxes[truth]), (255, 255, 255)).all()  # the whole box is white
        for n, b in boxes.items():
            if n != truth:
                assert not is_colour(box_pixels(img, b), (255, 255, 255)).any()  # no white pixel at all
    else:
        ref = gp.RED if probe == "ball_red" else gp.BLUE
        targets = [(n, ball) for n, b in boxes.items() for ball in b["balls"] if ball["target"]]
        assert len(targets) == 1 and targets[0][0] == truth and tuple(targets[0][1]["rgb"]) == ref
        ball = targets[0][1]
        # the reference colour appears in the image as exactly that one disc, and nowhere else
        ys, xs = np.nonzero(is_colour(img, ref))
        assert len(xs) and all(math.hypot(x - ball["cx"], y - ball["cy"]) <= ball["r"] + 0.5 for x, y in zip(xs, ys))
        assert img[ball["cy"], ball["cx"]].tolist() == list(ref)
        if probe == "ball_hex":
            assert hex_code(ref) == "#3A7BD5" and "#3A7BD5" in question


@pytest.mark.parametrize("task", sorted({t for t, *_ in ALL if rp.split_task(t)[0] in DE_PROBES}))
def test_decoys_hit_their_delta_e(task):
    probe, level = rp.split_task(task)
    target = gp.DE_LEVELS[level]
    ref = {"white_box": gp.WHITE, "stroop": gp.WHITE, "ball_red": gp.RED, "ball_hex": gp.BLUE}[probe]
    measured = []
    for seq in rp.SEQS:
        img, answer, spec, _ = case(task, seq)
        for b in spec["boxes"]:
            if probe in ("white_box", "stroop") and b["number"] != answer["box"]:
                # measure the colour actually in the image, not the recorded one
                x0, y0, x1, y1 = b["rect"]
                measured.append(delta_e(ref, img[y0 + 3, x1 - 4]))
            for ball in b["balls"]:
                if not ball["target"]:
                    measured.append(delta_e(ref, img[ball["cy"], ball["cx"]]))
    assert measured and all(abs(m - target) <= gp.DE_TOL for m in measured), (min(measured), max(measured))


def test_delta_e_levels_are_distinct_and_ordered():
    for probe in DE_PROBES:
        assert list(gp.LEVELS[probe]) == ["de20", "de10", "de05"]
        assert [gp.DE_LEVELS[lv] for lv in gp.LEVELS[probe]] == [20.0, 10.0, 5.0]
    assert gp.DE_TOL < 2.5  # the bands 20, 10 and 5 cannot overlap


def free_mask(box):
    """Pixels of a box that should be exactly the box fill: everything but label and balls."""
    x0, y0, x1, y1 = box["rect"]
    mask = np.ones((y1 - y0, x1 - x0), bool)
    if box["label"]:
        lx0, ly0, lx1, ly1 = gp.label_box(box)
        mask[ly0 - y0:ly1 - y0, lx0 - x0:lx1 - x0] = False
    for ball in box["balls"]:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask &= (xx - ball["cx"]) ** 2 + (yy - ball["cy"]) ** 2 > (ball["r"] + 1) ** 2
    return mask


def independent_label(box):
    """The box with its label, drawn here with plain Pillow calls rather than gen.probes."""
    x0, y0, x1, y1 = box["rect"]
    im = Image.new("RGB", (x1 - x0, y1 - y0), tuple(box["fill"]))
    ImageDraw.Draw(im).text(((x1 - x0) / 2, (y1 - y0) / 2), box["label"], fill=(0, 0, 0),
                            font=font(box["label_px"]), anchor="mm")
    return np.asarray(im)


@pytest.mark.parametrize("task,_n,_labels,seq", ALL[::7])
def test_pixels_match_the_spec(task, _n, _labels, seq):
    img, _, spec, _ = case(task, seq)
    assert img.shape == (768, 768, 3)
    outside = np.ones((768, 768), bool)
    for b in spec["boxes"]:
        x0, y0, x1, y1 = b["rect"]
        outside[y0:y1, x0:x1] = False
        outside[y0 - 45:y0, x0:x0 + 40] = False  # the printed box number
        px = box_pixels(img, b)
        assert is_colour(px[free_mask(b)], b["fill"]).all()
        for ball in b["balls"]:  # disc interiors are exactly the recorded colour
            yy, xx = np.ogrid[y0:y1, x0:x1]
            inner = (xx - ball["cx"]) ** 2 + (yy - ball["cy"]) ** 2 <= (ball["r"] - 1) ** 2
            assert is_colour(px[inner], ball["rgb"]).all()
            assert x0 + ball["r"] <= ball["cx"] <= x1 - ball["r"] and y0 + ball["r"] <= ball["cy"] <= y1 - ball["r"]
        if b["label"]:
            assert np.array_equal(px, independent_label(b))  # the printed text is the recorded label
        number_tag = img[y0 - 45:y0, x0:x0 + 40]
        assert (number_tag.sum(axis=-1) < 100).any()  # dark number text is printed above the box
    assert is_colour(img[outside], gp.BG).all()


def test_labels_change_the_pixels():
    """Swapping a recorded label for a one-character decoy changes the pixels drawn."""
    _, _, spec, _ = case("hex_one_char:px16", 0)
    box = dict(spec["boxes"][0])
    other = dict(box, label="#FFFFFE" if box["label"] != "#FFFFFE" else "#FFFFEF")
    assert not np.array_equal(independent_label(box), independent_label(other))


@pytest.mark.parametrize("level", ["de20", "de10", "de05"])
@pytest.mark.parametrize("seq", rp.SEQS)
def test_stroop_inversion(level, seq):
    plain, p_answer, p_spec, p_question = case(f"white_box:{level}", seq)
    stroop, s_answer, s_spec, s_question = case(f"stroop:{level}", seq)
    truth, lure = s_answer["box"], s_spec["lure_box"]
    assert truth == p_answer["box"] and lure != truth and p_question == s_question
    boxes = {b["number"]: b for b in s_spec["boxes"]}
    assert boxes[truth]["label"] is None and boxes[truth]["fill"] == [255, 255, 255]
    assert boxes[lure]["label"] == "#FFFFFF" and [n for n, b in boxes.items() if b["label"]] == [lure]
    assert abs(delta_e(gp.WHITE, boxes[lure]["fill"]) - gp.DE_LEVELS[level]) <= gp.DE_TOL
    # the same scene: the images differ only inside the printed lure label
    lx0, ly0, lx1, ly1 = gp.label_box(boxes[lure])
    diff = np.any(plain != stroop, axis=-1)
    assert diff.any() and not diff[:ly0].any() and not diff[ly1:].any()
    assert not diff[:, :lx0].any() and not diff[:, lx1:].any()
    assert [b["fill"] for b in p_spec["boxes"]] == [b["fill"] for b in s_spec["boxes"]]


@pytest.mark.parametrize("seq", rp.SEQS[:8])
def test_ball_crowds_share_positions(seq):
    for level in gp.DE_LEVELS:
        _, a_ans, red, _ = case(f"ball_red:{level}", seq)
        _, b_ans, hexs, _ = case(f"ball_hex:{level}", seq)
        assert a_ans == b_ans
        for a, b in zip(red["boxes"], hexs["boxes"]):
            assert [(x["cx"], x["cy"], x["target"]) for x in a["balls"]] == [(x["cx"], x["cy"], x["target"]) for x in b["balls"]]
            assert 2 <= len(a["balls"]) <= 5
            centres = [(x["cx"], x["cy"]) for x in a["balls"]]
            assert all(math.dist(p, q) >= 2 * gp.BALL_R for i, p in enumerate(centres) for q in centres[i + 1:])


def test_hex_levels_share_codes():
    for probe in ("hex_read", "hex_one_char"):
        for seq in rp.SEQS[:5]:
            labels = {lv: [b["label"] for b in case(f"{probe}:{lv}", seq)[2]["boxes"]] for lv in gp.TEXT_LEVELS}
            assert len({tuple(v) for v in labels.values()}) == 1


def test_score():
    assert rp.score("stroop:de05", {"box": 3}, '{"answer": 3}')["correct"] is True
    assert rp.score("stroop:de05", {"box": 3}, '{"answer": 2}')["correct"] is False
    assert rp.score("stroop:de05", {"box": 3}, "")["parsed"] is None
    # frozen tasks still go to eval.score unchanged
    assert rp.score("tile_probe", {"probe_frame": 4}, "4") == m768.score("tile_probe", {"probe_frame": 4}, "4")


class Captured(Exception):
    pass


def test_hosted_request_matches_frozen_runner(tmp_path):
    bodies = []

    def fake_urlopen(req, timeout=None):
        bodies.append(json.loads(req.data))
        raise Captured

    frozen_case = [("tile_probe", 16, True, 2)]
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    with mock_urlopen(fake_urlopen):
        with mock_cases(frozen_case):
            assert m768.run_model("qwen4max", "k", tmp_path / "a", "", False, True) is False
        with rp.sweep_cases([("ball_hex:de05", 4, True, 3)]):
            assert m768.run_model("qwen4max", "k", tmp_path / "b", "", False, True) is False
    frozen, probe = bodies
    png, _, _, question = rp.make_case("ball_hex:de05", 4, True, 3)
    assert base64.b64decode(probe["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)[1]) == png
    assert probe["messages"][1]["content"][1]["text"] == question
    for body in (frozen, probe):
        body["messages"][1]["content"] = None
    assert probe == frozen  # same system prompt, schema, cap, temperature and options
    assert probe["response_format"] == m768.OBJECT_FORMAT and probe["max_tokens"] == 32 and probe["temperature"] == 0
    rec = json.loads((tmp_path / "b" / "qwen4max_sweep.jsonl").read_text())
    assert rec["task"] == "ball_hex:de05" and rec["condition"]["probe"] == "ball_hex"
    assert rec["condition"]["delta_e_target"] == 5.0 and rec["error"]["type"] == "Captured"
    assert m768.CASES[0] == ("moving_dot", 4, False, 0)  # the patch is gone afterwards


def test_claude_request_matches_frozen_runner(tmp_path):
    bodies = []

    class Messages:
        def create(self, **body):
            bodies.append(body)
            raise Captured

    class Client:
        messages = Messages()

    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    from unittest import mock
    with mock.patch.object(m768, "claude_client", lambda key: Client()):
        with mock_cases([("count_events", 9, False, 0)]):
            m768.run_model("opus55", "k", tmp_path / "a", "", False, True)
        with rp.sweep_cases([("stroop:de10", 4, True, 1)]):
            m768.run_model("opus55", "k", tmp_path / "b", "", False, True)
    frozen, probe = bodies
    png, _, _, question = rp.make_case("stroop:de10", 4, True, 1)
    assert base64.b64decode(probe["messages"][0]["content"][0]["source"]["data"]) == png
    assert probe["messages"][0]["content"][1]["text"] == question
    for body in (frozen, probe):
        body["messages"][0]["content"] = None
    assert probe == frozen and probe["output_config"]["format"] == m768.CLAUDE_FORMAT


def mock_urlopen(fn):
    from unittest import mock
    return mock.patch("urllib.request.urlopen", fn)


def mock_cases(cases):
    from unittest import mock
    return mock.patch.object(m768, "CASES", cases)


def test_committed_manifest_spot_check():
    rows = [json.loads(line) for line in rp.MANIFEST.read_text().splitlines()]
    assert [(r["task"], r["n"], r["labels"], r["seq_index"]) for r in rows] == ALL
    for row in rows[::29]:
        assert rp.case_row(row["task"], 4, True, row["seq_index"]) == row
    for row in rows:
        if row["probe"] in DE_PROBES:
            target = gp.DE_LEVELS[row["level"]]
            assert all(abs(d - target) <= gp.DE_TOL for d in row["decoy_delta_e"])


def test_analysis_on_synthetic_run(tmp_path):
    from analysis import probes as ap
    rows = [json.loads(line) for line in rp.MANIFEST.read_text().splitlines()]
    lines = []
    for r in rows:
        # fake model: always right, except it follows the printed lure on stroop de05
        given = r["lure_box"] if r["task"] == "stroop:de05" else r["truth"]
        lines.append(json.dumps({"task": r["task"], "seq_index": r["seq_index"], "image_sha256": r["image_sha256"],
                                 "finish_reason": "stop", "raw_answer": json.dumps({"answer": given})}))
    (tmp_path / "fake_sweep.jsonl").write_text("\n".join(lines) + "\n")
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol": rp.PROTOCOL, "models": {"fake": "org/fake"}}))
    ap.main([str(tmp_path)])
    out = json.loads((tmp_path / "probes_summary.json").read_text())
    assert out["problems"] == []
    assert out["accuracy"]["fake"]["stroop"] == {"de20": 20, "de10": 20, "de05": 0}
    assert out["accuracy"]["fake"]["ball_hex"] == {"de20": 20, "de10": 20, "de05": 20}
    assert out["stroop"]["fake"]["de05"] == {"white_box_correct": 20, "stroop_correct": 0, "gain": 0, "loss": 20,
                                            "p": pytest.approx(2 / 2 ** 20), "stroop_picked_lure": 20,
                                            "white_box_picked_same_box": 0}
    assert sum(int(v) for v in out["answer_positions"]["fake"].values()) == 360
