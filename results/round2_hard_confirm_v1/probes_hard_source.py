"""Round 2, hard colour-probe arm: five nine-box probes, each a ladder run on past the point where
models are expected to fail. Scenes are drawn by gen/probes_hard.py (its docstring has the designs).

Same frozen request code as every other arm: runner.matched_768.run_model with the {"answer": N}
object schema, cap 32, temperature 0 and the frozen system prompt. This module only swaps in the
case list, images, prompts and a scorer that knows the answer box. The frozen files are not edited.

Two stages. The pilot (--pilot) runs four scenes per level on separate seeds (900-906) to find
where the ladders should stop; its data are reported as a pilot and never pooled with the main
run. The main run uses seeds 0-17 (each box is the answer twice per level) and its own manifest,
written after the pilot has fixed the levels.

python -B -m runner.probes_hard --pilot --dry-run
python -B -m runner.probes_hard --pilot --write-manifest
python -B -m runner.probes_hard --preview /some/folder
python -B -m runner.probes_hard --pilot --models opus55 haiku55 --out results/round2_hard_pilot_v1
python -B -m runner.probes_hard --stage confirm --models opus55 sonnet55 --out results/round2_hard_confirm_v1

The manifests record a hash of the decoded pixels, not of the PNG file, so the check holds across
Pillow builds (PNG compression differs between them; the pixels do not). Each run folder also gets
case_images.json, the PNG hash of every image actually sent. No smoke tests, no retries, no
overwriting.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
from unittest import mock
import urllib.request

import numpy
import PIL
from PIL import Image

from gen import probes_hard as gh
from runner import matched_768 as m768
from runner.probes import score
from runner.round2 import PANEL, estimate

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = {"pilot": ROOT / "proposals/round2/probes_hard_pilot_cases.jsonl",
             "confirm": ROOT / "proposals/round2/probes_hard_confirm_cases.jsonl",
             "main": ROOT / "proposals/round2/probes_hard_cases.jsonl"}
PROTOCOLS = {"pilot": "round2_colour_probes_hard_pilot_v1", "main": "round2_colour_probes_hard_object_v1",
             "confirm": "round2_colour_probes_hard_confirm_v1"}
# confirm: 72 fresh scenes per level, so each box is the answer 8 times.
SEQS = {"pilot": [900, 902, 904, 906], "main": list(range(18)), "confirm": list(range(100, 172))}
N_BOXES = gh.N_BOXES


def task_name(probe, level):
    return f"{probe}:{level}"


def split_task(task):
    probe, _, level = task.partition(":")
    return probe, level


def cases(stage="main"):
    levels = gh.STAGE_LEVELS[stage]
    return [(task_name(p, lv), N_BOXES, True, seq) for p in gh.PROBES for lv in levels.get(p, []) for seq in SEQS[stage]]


def make_case(task, n, labels, seq):
    """matched_768.make_case's return shape: (png bytes, answer, meta, question)."""
    probe, level = split_task(task)
    if n != N_BOXES or labels is not True:
        raise ValueError((task, n, labels))
    spec = gh.scene(probe, level, seq)
    buf = io.BytesIO()
    gh.render(spec).save(buf, format="PNG")
    condition = {"arm": "colour_probes_hard", "probe": probe, "level": level, "n_boxes": N_BOXES,
                 "grid": [gh.GRID, gh.GRID], "box_numbers": True, "borders": False,
                 "render": "direct 768x768, no resize", "target_code": spec["target_code"]}
    if probe == "hex_lookalike":
        condition["label_px"] = gh.TEXT_LEVELS[level]
    else:
        condition["delta_e_gap"] = spec["gap"]
    meta = {"condition": condition, "image_wh": [[gh.SIZE, gh.SIZE]], "scene": spec}
    return buf.getvalue(), {"box": spec["target_box"]}, meta, gh.prompt(spec)


def pixel_sha256(png):
    return hashlib.sha256(Image.open(io.BytesIO(png)).convert("RGB").tobytes()).hexdigest()


def case_row(task, n, labels, seq):
    png, answer, meta, question = make_case(task, n, labels, seq)
    spec = meta["scene"]
    probe, level = split_task(task)
    row = {"task": task, "probe": probe, "level": level, "n": n, "labels": labels, "seq_index": seq,
           "truth": answer["box"], "target_code": spec["target_code"], "pixel_sha256": pixel_sha256(png),
           "prompt_sha256": hashlib.sha256(question.encode()).hexdigest(),
           "box_labels": [b["label"] for b in spec["boxes"]],
           "box_fills": [gh.hex_code(b["fill"]) for b in spec["boxes"]]}
    for key in ("gap", "min_gap", "target_nearest_gap", "lure_box"):
        if key in spec:
            row[key] = spec[key]
    if probe == "ball_hex":
        row["balls_per_box"] = [len(b["balls"]) for b in spec["boxes"]]
        row["ball_colours"] = [[gh.hex_code(x["rgb"]) for x in b["balls"]] for b in spec["boxes"]]
    if probe == "white_jnd":
        row["decoy_delta_e"] = [b["delta_e"] for b in spec["boxes"] if "delta_e" in b]
    return row


def manifest_text(stage):
    return "".join(json.dumps(case_row(*c), sort_keys=True) + "\n" for c in cases(stage))


def write_manifest(stage):
    path = MANIFESTS[stage]
    path.parent.mkdir(parents=True, exist_ok=True)
    text = manifest_text(stage)
    path.write_text(text, encoding="utf-8")
    return path, hashlib.sha256(text.encode()).hexdigest()


def check_manifest(stage):
    """Regenerate every image and compare with the committed manifest; raise on any drift."""
    path = MANIFESTS[stage]
    if not path.exists():
        raise ValueError(f"{path.name} has not been written yet; run --write-manifest first")
    saved = path.read_text(encoding="utf-8")
    if manifest_text(stage) != saved:
        raise ValueError(f"{path.name} no longer matches the generated cases")
    return hashlib.sha256(saved.encode()).hexdigest()


@contextmanager
def sweep_cases(selected):
    """Point matched_768.run_model at the hard-probe cases, images, prompts and truth."""
    with mock.patch.object(m768, "CASES", selected), mock.patch.object(m768, "make_case", make_case), \
         mock.patch.object(m768, "score", score):
        yield selected


def write_previews(folder, seq=4):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for probe in gh.PROBES:
        for level in gh.LEVELS[probe]:
            path = folder / f"{probe}_{level}_seq{seq}.png"
            gh.render(gh.scene(probe, level, seq)).save(path)
            written.append(path.name)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(m768.MODELS), default=PANEL)
    parser.add_argument("--pilot", action="store_true", help="the pilot stage: seeds 900-906, its own manifest")
    parser.add_argument("--stage", choices=list(SEQS), help="pilot, main (default) or confirm")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/frame-mosaic-eval/.env")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--estimate", action="store_true")
    action.add_argument("--write-manifest", action="store_true")
    action.add_argument("--preview", type=Path, metavar="FOLDER")
    args = parser.parse_args()
    stage = args.stage or ("pilot" if args.pilot else "main")
    selected = list(dict.fromkeys(args.models))
    arm_cases = cases(stage)
    if args.write_manifest:
        path, digest = write_manifest(stage)
        print(json.dumps({"manifest": path.relative_to(ROOT).as_posix(), "rows": len(arm_cases), "sha256": digest}))
        return
    if args.preview:
        print(json.dumps({"preview": write_previews(args.preview)}))
        return
    if args.estimate:
        print(json.dumps(estimate(selected, len(arm_cases)), indent=2))
        return
    if args.dry_run:
        print(json.dumps({"arm": "colour_probes_hard", "stage": stage, "protocol": PROTOCOLS[stage], "models": selected,
                          "probes": gh.STAGE_LEVELS[stage], "seqs": SEQS[stage],
                          "calls_per_model": len(arm_cases), "total_calls": len(arm_cases) * len(selected),
                          "smoke_calls": 0, "output_cap": 32, "response_format": "answer object",
                          "manifest_sha256": check_manifest(stage),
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
    manifest_sha = check_manifest(stage)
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
    sources = {"probes_hard": Path(__file__).read_bytes(), "gen_probes_hard": Path(gh.__file__).read_bytes(),
               "gen_colour": (ROOT / "gen/colour.py").read_bytes(), "matched_768": Path(m768.__file__).read_bytes()}
    protocol = {"protocol": PROTOCOLS[stage], "stage": stage, "record_protocol": m768.OBJECT_PROTOCOL,
                "arm": "colour_probes_hard", "response_format": m768.OBJECT_FORMAT,
                "claude_response_format": m768.CLAUDE_FORMAT,
                "models": {m: m768.MODELS[m] for m in selected}, "system_prompt": m768.SYSTEM,
                "request_options": {m: m768.MODEL_OPTIONS.get(m, {}) for m in selected},
                "smoke_per_model": 0, "sweep_per_model": len(arm_cases), "seed": 0,
                "probes": {p: {lv: gh.VALUES[p][lv] for lv in levels} for p, levels in gh.STAGE_LEVELS[stage].items()},
                "seqs": SEQS[stage],
                "white_delta_e_tolerance": gh.DE_TOL, "near_max": gh.NEAR_MAX,
                "output_cap": 32, "temperature": 0, "input_size": [gh.SIZE, gh.SIZE],
                "case_manifest": MANIFESTS[stage].relative_to(ROOT).as_posix(), "case_manifest_sha256": manifest_sha,
                "provider_catalog": catalog,
                "runner_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
                "deviations": {m: m768.DEVIATIONS[m] for m in claude},
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "versions": {"python": platform.python_version(), "pillow": PIL.__version__, "numpy": numpy.__version__}}
    if any(m in m768.CONFIGURED_ALIASES for m in selected):
        protocol["config_sha256"] = hashlib.sha256(m768.CONFIG_SOURCE).hexdigest()
        (folder / "models.toml").write_bytes(m768.CONFIG_SOURCE)
    images = {f"{t}|{s}": hashlib.sha256(make_case(t, n, lab, s)[0]).hexdigest() for t, n, lab, s in arm_cases}
    (folder / "case_images.json").write_text(json.dumps(images, indent=1, sort_keys=True) + "\n", encoding="utf-8")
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
        print(json.dumps({"failed": failed, "rerun": "python -B -m runner.probes_hard --stage " + stage + " "
                          + "--models " + " ".join(failed) + " --out results/<new folder>"}), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
