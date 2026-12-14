"""Round 2, colour-probe arm: six four-box colour and hex-reading probes, three levels each.

The probes themselves are drawn by gen/probes.py (read its docstring for the six designs). Every
request, decode and record comes from runner.matched_768.run_model, the frozen sweep code, with
the {"answer": N} object schema, cap 32, temperature 0 and the frozen system prompt; this module
only swaps in the probe case list, the probe images and prompts, and a scorer that knows the probe
truth (the answer box number). The frozen files are not edited.

python -B -m runner.probes --dry-run
python -B -m runner.probes --estimate
python -B -m runner.probes --write-manifest
python -B -m runner.probes --preview /some/folder         # one PNG per probe and level, no calls
python -B -m runner.probes --models opus55 sonnet55 --out results/round2_probes_v1

No smoke tests or automatic retries. Existing results are never overwritten. A live run first
regenerates every image and checks it against the committed case manifest, and stops on drift.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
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

from eval import score as frozen_score
from gen import probes as gp
from runner import matched_768 as m768
from runner.round2 import PANEL, estimate

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "proposals/round2/probes_cases.jsonl"
PROTOCOL = "round2_colour_probes_object_v1"
N_BOXES = gp.N_BOXES
SEQS = list(range(20))  # 20 scenes per probe and level; each box is the answer 5 times


def task_name(probe, level):
    return f"{probe}:{level}"


def split_task(task):
    probe, _, level = task.partition(":")
    return probe, level


def cases():
    """(task, n, labels, seq) tuples in matched_768.CASES form. n is the box count; labels is True
    because every box has its number printed above it."""
    return [(task_name(p, lv), N_BOXES, True, seq)
            for p in gp.PROBES for lv in gp.LEVELS[p] for seq in SEQS]


def make_case(task, n, labels, seq):
    """matched_768.make_case's return shape: (png bytes, answer, meta, question)."""
    probe, level = split_task(task)
    if n != N_BOXES or labels is not True:
        raise ValueError((task, n, labels))
    spec = gp.scene(probe, level, seq)
    buf = io.BytesIO()
    gp.render(spec).save(buf, format="PNG")
    level_value = gp.LEVELS[probe][level]
    condition = {"arm": "colour_probes", "probe": probe, "level": level, "n_boxes": N_BOXES, "grid": [2, 2],
                 "box_numbers": True, "borders": False, "render": "direct 768x768, no resize",
                 ("delta_e_target" if level.startswith("de") else "label_px"): level_value}
    meta = {"condition": condition, "image_wh": [[gp.SIZE, gp.SIZE]], "scene": spec}
    return buf.getvalue(), {"box": spec["target_box"]}, meta, gp.prompt(probe)


def score(task, answer, raw, reasoning=False):
    """eval.score.score for the frozen tasks; for a probe, the first integer against the box."""
    if ":" not in task:
        return frozen_score.score(task, answer, raw, reasoning)
    raw = frozen_score.final_answer(raw) if reasoning else (raw or "")
    truth = answer["box"]
    nums = frozen_score._ints(raw.strip())
    if not nums:
        return {"parsed": None, "truth": truth, "correct": False, "within1": False, "partial": 0.0}
    return {"parsed": nums[0], "truth": truth, "correct": nums[0] == truth,
            "within1": abs(nums[0] - truth) <= 1, "partial": float(nums[0] == truth)}


def case_row(task, n, labels, seq):
    png, answer, meta, question = make_case(task, n, labels, seq)
    spec = meta["scene"]
    probe, level = split_task(task)
    row = {"task": task, "probe": probe, "level": level, "n": n, "labels": labels, "seq_index": seq,
           "truth": answer["box"], "image_sha256": hashlib.sha256(png).hexdigest(),
           "prompt_sha256": hashlib.sha256(question.encode()).hexdigest(),
           "box_labels": [b["label"] for b in spec["boxes"]],
           "box_fills": [gp.hex_code(b["fill"]) for b in spec["boxes"]]}
    if "lure_box" in spec:
        row["lure_box"] = spec["lure_box"]
    if probe in ("white_box", "stroop"):
        row["decoy_delta_e"] = [b["delta_e"] for b in spec["boxes"] if "delta_e" in b]
    if probe in ("ball_red", "ball_hex"):
        row["balls_per_box"] = [len(b["balls"]) for b in spec["boxes"]]
        row["decoy_pool"] = spec["decoy_pool"]
        row["decoy_delta_e"] = sorted({ball["delta_e"] for b in spec["boxes"] for ball in b["balls"]
                                       if not ball["target"]})
    return row


def manifest_text():
    return "".join(json.dumps(case_row(*c), sort_keys=True) + "\n" for c in cases())


def write_manifest():
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    text = manifest_text()
    MANIFEST.write_text(text, encoding="utf-8")
    return MANIFEST, hashlib.sha256(text.encode()).hexdigest()


def check_manifest():
    """Regenerate every image and compare with the committed manifest; raise on any drift."""
    saved = MANIFEST.read_text(encoding="utf-8")
    if manifest_text() != saved:
        raise ValueError(f"{MANIFEST.name} no longer matches the generated cases")
    return hashlib.sha256(saved.encode()).hexdigest()


@contextmanager
def sweep_cases(selected=None):
    """Point matched_768.run_model at the probe cases, images, prompts and truth."""
    selected = cases() if selected is None else selected
    with mock.patch.object(m768, "CASES", selected), mock.patch.object(m768, "make_case", make_case), \
         mock.patch.object(m768, "score", score):
        yield selected


def write_previews(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for probe in gp.PROBES:
        for level in gp.LEVELS[probe]:
            spec = gp.scene(probe, level, 0)
            path = folder / f"{probe}_{level}_seq0.png"
            gp.render(spec).save(path)
            written.append(path.name)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(m768.MODELS), default=PANEL)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/frame-mosaic-eval/.env")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--estimate", action="store_true")
    action.add_argument("--write-manifest", action="store_true")
    action.add_argument("--preview", type=Path, metavar="FOLDER")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.models))
    arm_cases = cases()
    if args.write_manifest:
        path, digest = write_manifest()
        print(json.dumps({"manifest": path.relative_to(ROOT).as_posix(), "rows": len(arm_cases), "sha256": digest}))
        return
    if args.preview:
        print(json.dumps({"preview": write_previews(args.preview)}))
        return
    if args.estimate:
        print(json.dumps(estimate(selected, len(arm_cases)), indent=2))
        return
    if args.dry_run:
        print(json.dumps({"arm": "colour_probes", "protocol": PROTOCOL, "models": selected,
                          "probes": {p: list(gp.LEVELS[p]) for p in gp.PROBES}, "seqs_per_level": len(SEQS),
                          "calls_per_model": len(arm_cases), "total_calls": len(arm_cases) * len(selected),
                          "smoke_calls": 0, "output_cap": 32, "response_format": "answer object",
                          "manifest_sha256": check_manifest(),
                          "estimate_usd": estimate(selected, len(arm_cases))["total_usd"]}))
        return
    if args.out is None:
        parser.error("--out is required for a live sweep; choose a new directory")
    if "gemma" in selected:
        parser.error("the local Gemma server is not wired into the probe arm; leave gemma out")
    folder = args.out.resolve()
    if not folder.is_relative_to(ROOT / "results"):
        parser.error("--out must be a new directory under results/")
    if folder.exists():
        parser.error("output already exists; results will not be overwritten")
    manifest_sha = check_manifest()
    hosted = [m for m in selected if m not in m768.CLAUDE]
    claude = [m for m in selected if m in m768.CLAUDE]
    keys = {"hosted": m768.read_key(args.key_file) if hosted else "",
            "claude": m768.read_key(args.key_file, name="ANTHROPIC_API_KEY") if claude else ""}
    catalog = {}
    if hosted:
        with urllib.request.urlopen("https://api.deepinfra.com/v1/openai/models", timeout=20) as response:
            current = {item["id"]: item for item in json.load(response)["data"]}
        catalog = {name: current[m768.MODELS[name]] for name in hosted}
    if claude:
        client = m768.claude_client(keys["claude"])
        catalog.update({name: client.models.retrieve(m768.MODELS[name]).to_dict(mode="json") for name in claude})
    folder.mkdir(parents=True)
    sources = {"probes": Path(__file__).read_bytes(), "gen_probes": Path(gp.__file__).read_bytes(),
               "gen_colour": (ROOT / "gen/colour.py").read_bytes(), "matched_768": Path(m768.__file__).read_bytes()}
    protocol = {"protocol": PROTOCOL, "record_protocol": m768.OBJECT_PROTOCOL, "arm": "colour_probes",
                "response_format": m768.OBJECT_FORMAT, "claude_response_format": m768.CLAUDE_FORMAT,
                "models": {m: m768.MODELS[m] for m in selected}, "system_prompt": m768.SYSTEM,
                "request_options": {m: m768.MODEL_OPTIONS.get(m, {}) for m in selected},
                "smoke_per_model": 0, "sweep_per_model": len(arm_cases), "seed": 0,
                "probes": {p: gp.LEVELS[p] for p in gp.PROBES}, "seqs": SEQS, "delta_e_tolerance": gp.DE_TOL,
                "output_cap": 32, "temperature": 0, "input_size": [gp.SIZE, gp.SIZE],
                "case_manifest": MANIFEST.relative_to(ROOT).as_posix(), "case_manifest_sha256": manifest_sha,
                "provider_catalog": catalog,
                "runner_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
                "deviations": {m: m768.DEVIATIONS[m] for m in claude},
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "versions": {"python": platform.python_version(), "pillow": PIL.__version__, "numpy": numpy.__version__}}
    if any(m in m768.CONFIGURED_ALIASES for m in selected):
        protocol["config_sha256"] = hashlib.sha256(m768.CONFIG_SOURCE).hexdigest()
        (folder / "models.toml").write_bytes(m768.CONFIG_SOURCE)
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    for name, source in sources.items():
        (folder / f"{name}_source.py").write_bytes(source)
    with sweep_cases(arm_cases):
        with ThreadPoolExecutor(max_workers=len(selected)) as pool:
            futures = [pool.submit(m768.run_model, name, keys["claude" if name in m768.CLAUDE else "hosted"],
                                   folder, "", False, True) for name in selected]
            outcomes = {name: future.result() for name, future in zip(selected, futures)}
    print(json.dumps({"completed": outcomes}), flush=True)
    failed = [m for m, ok in outcomes.items() if not ok]
    if failed:
        print(json.dumps({"failed": failed, "rerun": "python -B -m runner.probes --models " + " ".join(failed)
                          + " --out results/<new folder>"}), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
