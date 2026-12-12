"""Round-2 runner: case grid, parity with the frozen matched-768 runner, manifest, estimate.

No network: every request is captured and stopped before it would leave the machine."""
import base64
import json
from unittest import mock

import pytest

from runner import matched_768 as m768
from runner import round2

FROZEN_SEQS = {seq for *_, seq in m768.CASES}


class Captured(Exception):
    pass


def test_layout_grid():
    cases = round2.cases("layout")
    assert len(cases) == 600 == len(set(cases))
    assert {seq for *_, seq in cases}.isdisjoint(FROZEN_SEQS)  # fresh scenes only
    # every scene appears under all four label x border settings, so contrasts are paired
    scenes = {}
    for task, n, labels, borders, seq in cases:
        scenes.setdefault((task, n, seq), set()).add((labels, borders))
    assert all(len(v) == 4 for v in scenes.values()) and len(scenes) == 150


@pytest.mark.parametrize("case", [("moving_dot", 16, True, 3), ("tile_probe", 36, False, 1),
                                  ("count_events", 64, True, 4), ("tile_probe", 25, True, 7)])
def test_no_border_case_is_byte_identical_to_frozen(case):
    mine = round2.make_case(*case, borders=False)
    frozen = m768.make_case(*case)
    assert mine[0] == frozen[0] and mine[1] == frozen[1] and mine[3] == frozen[3]
    assert mine[2]["condition"] == frozen[2]["condition"]


def test_borders_change_pixels_not_prompt_or_truth():
    plain = round2.make_case("moving_dot", 25, True, 6, borders=False)
    framed = round2.make_case("moving_dot", 25, True, 6, borders=True)
    assert plain[0] != framed[0]
    assert plain[1] == framed[1] and plain[3] == framed[3]
    assert framed[2]["condition"]["borders"] is True


def capture_hosted(alias, folder, cases, borders=None):
    bodies = []

    def fake_urlopen(req, timeout=None):
        bodies.append(json.loads(req.data))
        raise Captured

    with mock.patch("urllib.request.urlopen", fake_urlopen):
        if borders is None:
            with mock.patch.object(m768, "CASES", cases):
                ok = m768.run_model(alias, "test-key", folder, "http://127.0.0.1:9", False, True)
        else:
            with round2.sweep_cases([(t, n, lab, borders, s) for t, n, lab, s in cases], borders):
                ok = m768.run_model(alias, "test-key", folder, "http://127.0.0.1:9", False, True)
    assert ok is False and len(bodies) == 1
    return bodies[0]


def capture_claude(alias, folder, cases, borders=None):
    bodies = []

    class Messages:
        def create(self, **body):
            bodies.append(body)
            raise Captured

    class Client:
        messages = Messages()

    with mock.patch.object(m768, "claude_client", lambda key: Client()):
        if borders is None:
            with mock.patch.object(m768, "CASES", cases):
                ok = m768.run_model(alias, "test-key", folder, "", False, True)
        else:
            with round2.sweep_cases([(t, n, lab, borders, s) for t, n, lab, s in cases], borders):
                ok = m768.run_model(alias, "test-key", folder, "", False, True)
    assert ok is False and len(bodies) == 1
    return bodies[0]


def hosted_image(body):
    return base64.b64decode(body["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)[1])


def claude_image(body):
    return base64.b64decode(body["messages"][0]["content"][0]["source"]["data"])


@pytest.mark.parametrize("alias", ["qwen4max", "nemotron"])
def test_hosted_request_matches_frozen_runner(tmp_path, alias):
    case = [("tile_probe", 16, True, 2)]
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir(); (tmp_path / "c").mkdir()
    frozen = capture_hosted(alias, tmp_path / "a", case)
    plain = capture_hosted(alias, tmp_path / "b", case, borders=False)
    framed = capture_hosted(alias, tmp_path / "c", case, borders=True)
    assert plain == frozen
    assert frozen["response_format"] == m768.OBJECT_FORMAT and frozen["max_tokens"] == 32
    assert frozen["temperature"] == 0
    assert hosted_image(framed) == round2.make_case(*case[0], borders=True)[0]
    framed["messages"][1]["content"][0] = frozen["messages"][1]["content"][0]
    assert framed == frozen  # borders change the image and nothing else
    record = json.loads((tmp_path / "c" / f"{alias}_sweep.jsonl").read_text())
    assert record["condition"]["borders"] is True and record["error"]["type"] == "Captured"


@pytest.mark.parametrize("alias", ["opus55", "haiku55"])
def test_claude_request_matches_frozen_runner(tmp_path, alias):
    case = [("count_events", 9, False, 0)]
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    frozen = capture_claude(alias, tmp_path / "a", case)
    framed = capture_claude(alias, tmp_path / "b", case, borders=True)
    assert frozen["output_config"]["format"] == m768.CLAUDE_FORMAT
    assert claude_image(framed) == round2.make_case(*case[0], borders=True)[0]
    framed["messages"][0]["content"][0] = frozen["messages"][0]["content"][0]
    assert framed == frozen


def test_object_xy():
    assert round2.object_xy("count_events", 16, 5) is None
    for task in ("moving_dot", "tile_probe"):
        x, y = round2.object_xy(task, 36, 5)
        assert 0 < x < 1 and 0 < y < 1


def test_committed_manifest_spot_check():
    rows = [json.loads(line) for line in round2.manifest_path("layout").read_text().splitlines()]
    assert [(r["task"], r["n"], r["labels"], r["borders"], r["seq_index"]) for r in rows] == round2.cases("layout")
    for row in rows[::97]:  # a spread of cases; the live runner checks all of them
        case = (row["task"], row["n"], row["labels"], row["borders"], row["seq_index"])
        assert round2.case_row(*case) == row


def test_estimate(tmp_path):
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps({"usage_per_call": {"opus55|object": {"mean_input": 1000, "mean_output": 10},
                                                    "gemma|object": {"mean_input": 400, "mean_output": 12}}}))
    est = round2.estimate(["opus55", "gemma", "scout"], 600, usage)
    # (1000 * 4 + 10 * 20) / 1e6 * 600 * 1.25
    assert est["per_model"]["opus55"]["usd"] == pytest.approx(3.15)
    assert est["per_model"]["gemma"]["usd"] == 0
    assert est["per_model"]["scout"]["usd"] is None
    assert est["total_usd"] == pytest.approx(3.15)


def _protocol(folder, aliases, **changes):
    """A protocol.json with the fields runner.round2 writes and the analysis checks."""
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"protocol": round2.PROTOCOL, "record_protocol": m768.OBJECT_PROTOCOL, "arm": "layout",
           "response_format": m768.OBJECT_FORMAT, "claude_response_format": m768.CLAUDE_FORMAT,
           "models": {a: f"org/{a}" for a in aliases}, "system_prompt": m768.SYSTEM,
           "request_options": {a: {} for a in aliases}, "output_cap": 32, "temperature": 0,
           "input_size": [768, 768], "case_manifest_sha256": "a" * 64,
           "runner_sha256": {"round2": "r2", "matched_768": "m768"}}
    doc.update(changes)
    (folder / "protocol.json").write_text(json.dumps(doc))


def test_layout_analysis_on_synthetic_run(tmp_path):
    from analysis import round2_layout as lay
    rows = [json.loads(line) for line in round2.manifest_path("layout").read_text().splitlines()]
    right = [r for r in rows if r["labels"] and not r["borders"] and lay.right_edge(r)]
    assert right  # the fresh scenes do include right-edge objects
    for bd in (0, 1):
        (tmp_path / f"bd{bd}").mkdir()
        lines = []
        for r in rows:
            if r["borders"] != bool(bd):
                continue
            # fake model: reads the next frame on right-edge items when labels are on and borders off
            answer = r["truth"] + 1 if (r["labels"] and not r["borders"] and lay.right_edge(r)) else r["truth"]
            lines.append(json.dumps({"task": r["task"], "n": r["n"], "labels": r["labels"],
                                     "condition": {"borders": r["borders"]}, "seq_index": r["seq_index"],
                                     "image_sha256": r["image_sha256"], "finish_reason": "stop",
                                     "raw_answer": json.dumps({"answer": answer})}))
        (tmp_path / f"bd{bd}" / "fake_sweep.jsonl").write_text("\n".join(lines) + "\n")
    _protocol(tmp_path, ["fake"])
    lay.main([str(tmp_path)])
    out = json.loads((tmp_path / "round2_layout_summary.json").read_text())
    assert out["problems"] == []
    assert out["cells"]["fake"] == {"ts0bd0": 150, "ts0bd1": 150, "ts1bd0": 150 - len(right), "ts1bd1": 150}
    assert out["h1_pooled"]["gain"] == len(right) and out["h1_pooled"]["loss"] == 0
    assert out["h1_pooled"]["scene_sign_test"]["better_with_borders"] == len(right)
    assert out["borders_effect"]["fake"]["labels_off"]["gain"] == 0
    assert out["labels_with_borders"]["fake"]["gain"] == out["labels_with_borders"]["fake"]["loss"] == 0


def _fake_sweep(folder, rows, alias, bds=(0, 1), error_at=None):
    """Write a correct-answer sweep for alias; error_at stops it on that row, as run_model does."""
    for bd in bds:
        (folder / f"bd{bd}").mkdir(parents=True, exist_ok=True)
        lines = []
        for r in rows:
            if r["borders"] != bool(bd):
                continue
            rec = {"task": r["task"], "n": r["n"], "labels": r["labels"],
                   "condition": {"borders": r["borders"]}, "seq_index": r["seq_index"],
                   "image_sha256": r["image_sha256"], "finish_reason": "stop",
                   "raw_answer": json.dumps({"answer": r["truth"]})}
            if error_at is not None and len(lines) == error_at:
                rec["error"] = {"type": "HTTPError", "http_status": 529}
                lines.append(json.dumps(rec))
                break
            lines.append(json.dumps(rec))
        (folder / f"bd{bd}" / f"{alias}_sweep.jsonl").write_text("\n".join(lines) + "\n")


def test_layout_analysis_merges_a_rerun(tmp_path):
    from analysis import round2_layout as lay
    rows = [json.loads(line) for line in round2.manifest_path("layout").read_text().splitlines()]
    first, rerun = tmp_path / "run", tmp_path / "rerun"
    _fake_sweep(first, rows, "good")
    _fake_sweep(first, rows, "flaky", bds=(0,), error_at=40)  # stopped in the first half
    _protocol(first, ["good", "flaky"])
    runs, _, problems = lay.load(first)
    assert {p["model"] for p in problems} == {"flaky"} and len(runs["flaky"]) == 41
    _fake_sweep(rerun, rows, "flaky")
    _protocol(rerun, ["flaky"], runner_sha256={"round2": "other", "matched_768": "m768"})
    lay.main([str(first), str(rerun)])
    out = json.loads((first / "round2_layout_summary.json").read_text())
    assert out["problems"] == []
    assert out["cells"]["flaky"] == out["cells"]["good"] == {"ts0bd0": 150, "ts0bd1": 150, "ts1bd0": 150, "ts1bd1": 150}
    assert out["run_folders"] == [first.as_posix(), rerun.as_posix()]


@pytest.mark.parametrize("changes", [
    {"case_manifest_sha256": "0" * 64},
    {"models": {"flaky": "org/flaky-v2"}},
    {"output_cap": 4096},
    {"system_prompt": "Answer briefly."},
    {"protocol": "round2_layout_object_v2"},
    {"runner_sha256": {"round2": "r2", "matched_768": "changed"}},
])
def test_layout_analysis_refuses_a_rerun_with_another_protocol(tmp_path, changes):
    from analysis import round2_layout as lay
    rows = [json.loads(line) for line in round2.manifest_path("layout").read_text().splitlines()]
    first, rerun = tmp_path / "run", tmp_path / "rerun"
    _fake_sweep(first, rows, "flaky", bds=(0,), error_at=40)
    _protocol(first, ["flaky"])
    _fake_sweep(rerun, rows, "flaky")
    _protocol(rerun, ["flaky"], **changes)
    with pytest.raises(SystemExit, match="refusing to merge"):
        lay.main([str(first), str(rerun)])
    assert not (first / "round2_layout_summary.json").exists()


def test_layout_analysis_flags_a_missing_protocol(tmp_path):
    from analysis import round2_layout as lay
    rows = [json.loads(line) for line in round2.manifest_path("layout").read_text().splitlines()]
    first, rerun = tmp_path / "run", tmp_path / "rerun"
    _fake_sweep(first, rows, "good")
    _, _, problems = lay.load(first)  # a lone folder: listed, not silently accepted
    assert any("no protocol.json" in p["issue"] for p in problems)
    _protocol(first, ["good"])
    _fake_sweep(rerun, rows, "good")  # a rerun folder with no protocol.json cannot be merged
    with pytest.raises(SystemExit, match="no protocol.json"):
        lay.load([first, rerun])
    _protocol(rerun, [])  # and a model the folder's protocol.json does not list is a problem
    _, _, problems = lay.load([first, rerun])
    assert any("not listed" in p["issue"] for p in problems)


def test_live_run_keeps_going_when_one_model_fails(tmp_path, monkeypatch):
    """A model that errors in the borders-off half sits out the borders-on half; the rest run both."""
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    manifest = root / "proposals/round2/layout_cases.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("")
    key_file = tmp_path / ".env"
    key_file.write_text("DEEPINFRA_API_KEY=test-not-a-key\n")
    hosted = ["kimi", "qwen4max", "nemotron"]
    calls = []

    def fake_group(models, keys, sub, local_url, arm_cases, borders):
        calls.append((sub.name, list(models)))
        return {m: not (m == "qwen4max" and not borders) for m in models}

    catalog = io_json({"data": [{"id": m768.MODELS[m]} for m in hosted]})
    monkeypatch.setattr(round2, "ROOT", root)
    monkeypatch.setattr(round2, "manifest_path", lambda arm: manifest)
    monkeypatch.setattr(round2, "check_manifest", lambda arm: "sha")
    monkeypatch.setattr(round2, "run_group", fake_group)
    monkeypatch.setattr(round2.urllib.request, "urlopen", lambda *a, **k: catalog)
    monkeypatch.setattr("sys.argv", ["round2", "--models", *hosted, "--key-file", str(key_file),
                                     "--out", str(root / "results/r2")])
    with pytest.raises(SystemExit) as stop:
        round2.main()
    assert stop.value.code == 1
    assert calls == [("bd0", hosted), ("bd1", ["kimi", "nemotron"])]


def io_json(obj):
    import io

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    return Response(json.dumps(obj).encode())
