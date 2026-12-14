"""Round 2: frame borders x frame labels on fresh scenes at finer grid sizes.

Every request, decode and record still comes from runner.matched_768.run_model (the frozen
sweep code) with the {"answer": N} object schema, cap 32 and temperature 0. This module only
swaps in a different case list and draws tile borders where an arm asks for them, so a
record from this round is directly comparable with a matched-768 object record.

python -B -m runner.round2 --arm layout --dry-run
python -B -m runner.round2 --arm layout --estimate --models opus55 sonnet55 kimi
python -B -m runner.round2 --arm layout --write-manifest
python -B -m runner.round2 --arm layout --models opus55 sonnet55 --out results/round2_layout_v1

The replicate arm needs no new code: it is the original 150 object cases, run again with
python -B -m runner.matched_768 --answer-object --models ... --out results/round2_replicate_v1

No smoke tests or automatic retries. Existing results are never overwritten. A live run first
checks every regenerated image against the committed case manifest and stops on a mismatch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
from unittest import mock
import urllib.request

import numpy
import PIL
from PIL import Image

import gen.tasks
from gen.common import FRAME_SIZE, rng_for
from gen.tasks import TASKS
from mosaic.builder import Condition, build
from eval.questions import prompt
from eval.score import score
from runner import matched_768 as m768

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "proposals/round2"
TASK_NAMES = ["moving_dot", "tile_probe", "count_events"]
PROTOCOL = "round2_layout_object_v1"

# Seeds 0-4 are the matched-768 scenes; 5 and up are fresh scenes that no model has seen.
ARMS = {
    "layout": {"tasks": TASK_NAMES, "n": [16, 25, 36, 49, 64], "labels": [False, True],
               "borders": [False, True], "seqs": list(range(5, 15))},
}

# Models proposed for the layout arm: every model with a usable object-format run, minus the
# ones whose object runs were mostly cut off (mistral, qwen30, glmflash) and the two weakest
# hosted models (scout, gemini37f). Local Gemma 12B can be added when its server is up.
PANEL = ["opus55", "sonnet55", "haiku55", "kimi", "qwen4max", "qwen35", "hy4", "nemotron", "inkling2m"]

# USD per million tokens (input, output). Hosted prices are the DeepInfra catalog entries
# saved in results/*/protocol.json; Claude prices are Anthropic list prices as of 2026-11.
PRICES = {"opus55": (4.0, 20.0), "sonnet55": (2.0, 10.0), "haiku55": (0.10, 0.50),
          "kimi": (2.0, 10.0), "qwen4max": (1.413, 4.24), "qwen35": (0.45, 3.0),
          "hy4": (0.834, 2.501), "nemotron": (0.15, 0.5), "inkling2m": (0.075, 0.3),
          "dsflash41": (0.2, 0.6), "mimo26pro": (0.43, 0.87), "gemma26": (0.07, 0.34),
          "glmflash": (0.15, 0.5), "qwen38": (0.2, 2.5), "qwen30": (0.15, 0.6),
          "mistral": (0.075, 0.2), "scout": (0.1, 0.3), "gemini37f": (0.75, 3.75),
          "gemma": (0.0, 0.0)}
MARGIN = 1.25  # finer grids and borders change token counts little; this covers it
USAGE_SOURCE = ROOT / "analysis/round2_review.json"


def cases(arm):
    spec = ARMS[arm]
    return list(itertools.product(spec["tasks"], spec["n"], spec["labels"], spec["borders"], spec["seqs"]))


def make_case(task, n, labels, seq, borders=False):
    """matched_768.make_case with one more knob; byte-identical to it when borders is False."""
    frames, answer, _ = TASKS[task](n, rng_for(task, n, seq, 0), FRAME_SIZE)
    cond = Condition(n=n, timestamps=labels, borders=borders, align=48)
    images, meta = build(frames, cond)
    im = images[0].resize((768, 768), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), answer, meta, prompt(task, cond)


def object_xy(task, n, seq):
    """Where the answer object sits inside its own frame, as (x, y) in 0-1, or None for counts.

    Used to test whether objects near a tile's right edge get read as the next frame."""
    if task == "count_events":
        return None
    if task == "moving_dot":
        _, answer, _ = TASKS[task](n, rng_for(task, n, seq, 0), FRAME_SIZE)
        x, y = answer["positions_norm"][answer["change_frame"] - 1]
        return [round(x, 4), round(y, 4)]
    seen = []
    real = gen.tasks.draw_shape

    def spy(d, name, x, y, r, colour):
        if name == "star" and tuple(colour) == (220, 30, 30):
            seen.append((x / FRAME_SIZE, y / FRAME_SIZE))
        return real(d, name, x, y, r, colour)

    with mock.patch.object(gen.tasks, "draw_shape", spy):
        TASKS[task](n, rng_for(task, n, seq, 0), FRAME_SIZE)
    assert len(seen) == 1, seen
    return [round(seen[0][0], 4), round(seen[0][1], 4)]


def case_row(task, n, labels, borders, seq, xy_cache=None):
    png, answer, meta, question = make_case(task, n, labels, seq, borders)
    key = (task, n, seq)  # the scene, shared by all four label x border settings
    if xy_cache is None or key not in xy_cache:
        xy = object_xy(task, n, seq)
        if xy_cache is not None:
            xy_cache[key] = xy
    else:
        xy = xy_cache[key]
    return {"task": task, "n": n, "labels": labels, "borders": borders, "seq_index": seq,
            "truth": score(task, answer, "")["truth"], "object_xy": xy,
            "condition_key": Condition(n=n, timestamps=labels, borders=borders, align=48).key(),
            "image_sha256": hashlib.sha256(png).hexdigest(),
            "prompt_sha256": hashlib.sha256(question.encode()).hexdigest()}


def manifest_rows(arm):
    cache = {}
    return [case_row(*case, xy_cache=cache) for case in cases(arm)]


def manifest_path(arm):
    return MANIFEST_DIR / f"{arm}_cases.jsonl"


def write_manifest(arm):
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows(arm))
    manifest_path(arm).write_text(text, encoding="utf-8")
    return manifest_path(arm), hashlib.sha256(text.encode()).hexdigest()


def check_manifest(arm):
    """Regenerate every image and compare with the committed manifest; raise on any drift."""
    saved = manifest_path(arm).read_text(encoding="utf-8")
    fresh = "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows(arm))
    if fresh != saved:
        raise ValueError(f"{manifest_path(arm).name} no longer matches the generated cases")
    return hashlib.sha256(saved.encode()).hexdigest()


def estimate(models, calls_per_model, usage_path=USAGE_SOURCE):
    """Cost from the measured mean object-format tokens per call in the matched-768 runs."""
    usage = json.loads(Path(usage_path).read_text(encoding="utf-8"))["usage_per_call"]
    rows, total = {}, 0.0
    for alias in models:
        tokens = usage.get(alias + "|object")
        if tokens is None or alias not in PRICES:
            rows[alias] = {"usd": None, "note": "no measured object-format usage or no price"}
            continue
        p_in, p_out = PRICES[alias]
        per_call = (tokens["mean_input"] * p_in + tokens["mean_output"] * p_out) / 1e6
        usd = round(per_call * calls_per_model * MARGIN, 2)
        rows[alias] = {"usd": usd, "calls": calls_per_model, "mean_input": tokens["mean_input"],
                       "mean_output": tokens["mean_output"]}
        total += usd
    return {"per_model": rows, "total_usd": round(total, 2), "margin": MARGIN}


@contextmanager
def sweep_cases(arm_cases, borders):
    """Point matched_768.run_model at one border setting of this round's cases."""
    selected = [(t, n, lab, seq) for t, n, lab, bd, seq in arm_cases if bd == borders]
    with mock.patch.object(m768, "CASES", selected), \
         mock.patch.object(m768, "make_case", partial(make_case, borders=borders)):
        yield selected


def run_group(models, keys, folder, local_url, arm_cases, borders):
    with sweep_cases(arm_cases, borders):
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            futures = [pool.submit(m768.run_model, name, keys["claude" if name in m768.CLAUDE else "hosted"],
                                   folder, local_url, False, True) for name in models]
            return {name: future.result() for name, future in zip(models, futures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=list(ARMS), default="layout")
    parser.add_argument("--models", nargs="+", choices=list(m768.MODELS), default=PANEL)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/frame-mosaic-eval/.env")
    parser.add_argument("--local-url", default="http://127.0.0.1:8098")
    parser.add_argument("--local-receipt", type=Path, default=ROOT / "logs/gemma_matched768_server.json")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--estimate", action="store_true")
    action.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.models))
    arm_cases = cases(args.arm)
    if args.write_manifest:
        path, digest = write_manifest(args.arm)
        print(json.dumps({"manifest": path.relative_to(ROOT).as_posix(), "rows": len(arm_cases), "sha256": digest}))
        return
    if args.estimate:
        print(json.dumps(estimate(selected, len(arm_cases)), indent=2))
        return
    if args.dry_run:
        print(json.dumps({"arm": args.arm, "protocol": PROTOCOL, "models": selected,
                          "calls_per_model": len(arm_cases), "total_calls": len(arm_cases) * len(selected),
                          "smoke_calls": 0, "output_cap": 32, "response_format": "answer object",
                          "manifest_sha256": check_manifest(args.arm),
                          "estimate_usd": estimate(selected, len(arm_cases))["total_usd"]}))
        return
    if args.out is None:
        parser.error("--out is required for a live sweep; choose a new directory")
    folder = args.out.resolve()
    if not folder.is_relative_to(ROOT / "results"):
        parser.error("--out must be a new directory under results/")
    if folder.exists():
        parser.error("output already exists; results will not be overwritten")
    manifest_sha = check_manifest(args.arm)
    hosted = [m for m in selected if m != "gemma" and m not in m768.CLAUDE]
    claude = [m for m in selected if m in m768.CLAUDE]
    keys = {"hosted": m768.read_key(args.key_file) if hosted else "",
            "claude": m768.read_key(args.key_file, name="ANTHROPIC_API_KEY") if claude else ""}
    local = None
    if "gemma" in selected:
        local = json.loads(args.local_receipt.read_text())
        if local["alias"] != m768.MODELS["gemma"]:
            parser.error("local server receipt alias differs from selected Gemma model")
        with urllib.request.urlopen(args.local_url.rstrip("/") + "/v1/models", timeout=10) as response:
            served = json.load(response)
        if m768.MODELS["gemma"] not in [m["id"] for m in served["data"]]:
            parser.error("verified Gemma alias is not served at --local-url")
    catalog = {}
    if hosted:
        with urllib.request.urlopen("https://api.deepinfra.com/v1/openai/models", timeout=20) as response:
            current = {item["id"]: item for item in json.load(response)["data"]}
        catalog = {name: current[m768.MODELS[name]] for name in hosted}
    if claude:
        client = m768.claude_client(keys["claude"])
        catalog.update({name: client.models.retrieve(m768.MODELS[name]).to_dict(mode="json") for name in claude})
    folder.mkdir(parents=True)
    spec = ARMS[args.arm]
    sources = {"round2": Path(__file__).read_bytes(), "matched_768": Path(m768.__file__).read_bytes()}
    manifest = {"protocol": PROTOCOL, "record_protocol": m768.OBJECT_PROTOCOL, "arm": args.arm,
                "response_format": m768.OBJECT_FORMAT, "claude_response_format": m768.CLAUDE_FORMAT,
                "models": {m: m768.MODELS[m] for m in selected}, "system_prompt": m768.SYSTEM,
                "request_options": {m: m768.MODEL_OPTIONS.get(m, {}) for m in selected},
                "smoke_per_model": 0, "sweep_per_model": len(arm_cases), "seed": 0, **spec,
                "output_cap": 32, "temperature": 0, "input_size": [768, 768],
                "case_manifest": manifest_path(args.arm).relative_to(ROOT).as_posix(),
                "case_manifest_sha256": manifest_sha, "server": local, "provider_catalog": catalog,
                "runner_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
                "deviations": {m: m768.DEVIATIONS[m] for m in claude},
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "versions": {"python": platform.python_version(), "pillow": PIL.__version__, "numpy": numpy.__version__}}
    if any(m in m768.CONFIGURED_ALIASES for m in selected):
        manifest["config_sha256"] = hashlib.sha256(m768.CONFIG_SOURCE).hexdigest()
        (folder / "models.toml").write_bytes(m768.CONFIG_SOURCE)
    (folder / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name, source in sources.items():
        (folder / f"{name}_source.py").write_bytes(source)
    outcomes, failed = {}, []
    for borders in spec["borders"]:
        sub = folder / f"bd{int(borders)}"
        sub.mkdir()
        # A model that stopped on an error is rerun later into a new folder (both halves), so it
        # sits out the rest of this run; the others carry on instead of losing their second half.
        group = [m for m in selected if m not in failed]
        outcomes[sub.name] = run_group(group, keys, sub, args.local_url, arm_cases, borders) if group else {}
        failed += [m for m, ok in outcomes[sub.name].items() if not ok]
        print(json.dumps({"completed": sub.name, "outcomes": outcomes[sub.name]}), flush=True)
    if failed:
        print(json.dumps({"failed": failed,
                          "rerun": "python -B -m runner.round2 --models " + " ".join(failed)
                                   + " --out results/<new folder>; then give analysis.round2_layout"
                                   " both folders, oldest first"}), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
