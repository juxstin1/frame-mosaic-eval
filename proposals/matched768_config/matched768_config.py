"""Single entry point for matched-768 sweeps, offline summaries and receipt audits.

python -B -m runner.matched_768 --models mistral scout gemma --out results/new_run
python -B -m runner.matched_768 --models haiku55 sonnet55 --mode direct --out results/new_claude_run
python -B -m runner.matched_768 --models opus55 --mode thinking --out results/new_opus_run
python -B -m runner.matched_768 --summarize

No smoke tests or automatic retries. Existing results are never overwritten.
Keys come from the private key file: DEEPINFRA_API_KEY for hosted open models,
ANTHROPIC_API_KEY for Claude (official `anthropic` SDK, no refusal fallbacks, since a
fallback would score another model's answer). Claude protocol differences are listed in
runner/models.toml and written into protocol.json and every record. Each new run
archives the configuration and its SHA256; model settings do not require code edits.
"""
import argparse
import base64
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import tomllib
import urllib.request

import numpy
import PIL
from PIL import Image

from gen.common import FRAME_SIZE, rng_for
from gen.tasks import TASKS
from mosaic.builder import Condition, build
from eval.questions import prompt
from eval.score import score, apply_truncation_rule

ROOT = Path(__file__).resolve().parents[2]  # proposals/matched768_config/ -> repo root
CONFIG_PATH = ROOT / "runner/models.toml"
ANTHROPIC_API = "https://api.anthropic.com"
FINISH = {"end_turn": "stop", "max_tokens": "length"}  # Claude stop_reason -> finish_reason
CASES = list(itertools.product(["moving_dot", "tile_probe", "count_events"],
                              [4, 9, 16, 36, 64], [False, True], range(5)))


def load_config(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Model configuration must be saved inside the repo")
    source = path.read_bytes()
    return tomllib.loads(source.decode("utf-8-sig")), source


def resolve_plan(config, alias, mode="direct", answer_format=None):
    model = config["models"][alias]
    if mode not in model or mode not in config["modes"]:
        raise ValueError(f"{alias} does not support mode {mode}; choose a configured mode")
    provider = model["provider"]
    if provider not in ("deepinfra", "anthropic", "local"):
        raise ValueError(f"Unsupported provider: {provider}")
    fmt = answer_format or model.get("answer_format", "integer")
    if fmt not in ("integer", "object"):
        raise ValueError("Answer format must be integer or object")
    schema = deepcopy(config["formats"][fmt]["schema"])
    expected = {"type": "integer"} if fmt == "integer" else {
        "type": "object", "properties": {"answer": {"type": "integer"}},
        "required": ["answer"], "additionalProperties": False}
    if schema != expected:
        raise ValueError("Configured schema is incompatible with the frozen scorer")
    options = deepcopy(model[mode])
    if set(options) - {"reasoning_effort", "thinking", "output_config", "chat_template_kwargs"}:
        raise ValueError("Mode options may only set reasoning controls; core request fields cannot be overridden")
    if "format" in options.get("output_config", {}):
        raise ValueError("Set answer_format instead of overriding output_config.format")
    cap = config["modes"][mode]["max_tokens"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("max_tokens must be a positive integer")
    response_format = ({"type": "json_schema", "schema": schema} if provider == "anthropic" else
                       {"type": "json_schema", "json_schema": {"name": "integer_answer", "strict": True, "schema": schema}})
    return {"model": model["id"], "provider": provider, "mode": mode, "answer_format": fmt,
            "protocol": config["protocols"][mode][fmt], "response_format": response_format,
            "system_prompt": config["modes"][mode]["system"], "max_tokens": cap,
            "temperature": model.get("temperature", None if provider == "anthropic" else 0),
            "request_options": options, "deviations": model.get("notes", [])}


def request_body(plan, png, question):
    image = base64.b64encode(png).decode()
    body = {"model": plan["model"], "max_tokens": plan["max_tokens"]}
    if plan["provider"] == "anthropic":
        body.update(system=plan["system_prompt"], messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
            {"type": "text", "text": question}]}],
            output_config={"format": plan["response_format"], **plan["request_options"].get("output_config", {})})
        body.update({k: deepcopy(v) for k, v in plan["request_options"].items() if k != "output_config"})
    else:
        body.update(messages=[{"role": "system", "content": plan["system_prompt"]},
                              {"role": "user", "content": [
                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                                  {"type": "text", "text": question}]}],
                    stream=False, response_format=plan["response_format"])
        body.update(deepcopy(plan["request_options"]))
    if plan["temperature"] is not None:
        body["temperature"] = plan["temperature"]
    return body


def make_case(task, n, labels, seq):
    frames, answer, _ = TASKS[task](n, rng_for(task, n, seq, 0), FRAME_SIZE)
    cond = Condition(n=n, timestamps=labels, align=48)
    images, meta = build(frames, cond)
    im = images[0].resize((768, 768), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), answer, meta, prompt(task, cond)


def read_key(path, required=True, name="DEEPINFRA_API_KEY"):
    value = ""
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            field, sep, content = line.partition("=")
            if sep and field.strip() == name:
                value = content.strip().strip("\"'")
    else:
        value = os.environ.get(name, "").strip()
    if required and not value:
        raise ValueError(f"Missing {name} in private key file or environment")
    return value


def claude_client(key):
    import anthropic  # only needed when a Claude model is selected
    # Explicit base_url so an ANTHROPIC_BASE_URL in the environment cannot redirect the eval.
    return anthropic.Anthropic(api_key=key, base_url=ANTHROPIC_API, max_retries=0, timeout=300)


def run_model(alias, key, folder, local_url, plan, config_hash):
    model = plan["model"]
    claude = plan["provider"] == "anthropic"
    cap = plan["max_tokens"]
    client = claude_client(key) if claude else None
    endpoint = (local_url.rstrip("/") + "/v1/chat/completions" if plan["provider"] == "local"
                else "https://api.deepinfra.com/v1/openai/chat/completions")
    with (folder / (alias + "_sweep.jsonl")).open("x", encoding="utf-8") as fh:
        for index, (task, n, labels, seq) in enumerate(CASES, 1):
            png, answer, meta, question = make_case(task, n, labels, seq)
            body = request_body(plan, png, question)
            rec = {**deepcopy(plan), "config_sha256": config_hash,
                   "phase": "sweep", "task": task, "n": n, "labels": labels,
                   "seq_index": seq, "base_seed": 0, "condition": meta["condition"],
                   "source_image_wh": meta["image_wh"], "image_wh": [[768, 768]],
                   "image_sha256": hashlib.sha256(png).hexdigest(),
                   "prompt": question,
                   "time_utc": datetime.now(timezone.utc).isoformat()}
            rec["request_parameters"] = {k: v for k, v in body.items() if k not in ("messages", "system")}
            start = time.perf_counter()
            try:
                if claude:
                    message = client.messages.create(**body)
                    result = message.to_dict(mode="json")
                    rec["request_id"] = message._request_id
                    raw = "".join(block.text for block in message.content if block.type == "text")
                    finish = FINISH.get(message.stop_reason, message.stop_reason)
                else:
                    headers = {"Content-Type": "application/json"}
                    if plan["provider"] != "local":
                        headers["Authorization"] = "Bearer " + key
                    req = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers=headers)
                    with urllib.request.urlopen(req, timeout=300 if cap > 32 else 90) as response:
                        result = json.load(response)
                    choice = result["choices"][0]
                    raw = choice["message"].get("content") or ""
                    finish = choice.get("finish_reason")
                rec["response"] = result
                rec["latency_s"] = round(time.perf_counter() - start, 3)
                rec.update(raw_answer=raw, finish_reason=finish, **score(task, answer, raw))
                rec["hit_output_cap"] = finish == "length"
                apply_truncation_rule(rec)
                if result.get("model") != model:
                    raise ValueError("Returned model identity does not match request")
                # Decode the entire integer, never the first digit in an explanation.
                try:
                    value = json.loads(raw)
                    if plan["answer_format"] == "object":  # Require exactly {"answer": integer}.
                        value = value["answer"] if type(value) is dict and list(value) == ["answer"] else None
                    valid = type(value) is int and rec["finish_reason"] == "stop"
                except ValueError:
                    valid = False
                rec["single_integer"] = valid
                if valid:
                    rec.update(parsed=value, correct=value == rec["truth"],
                               within1=abs(value - rec["truth"]) <= 1,
                               partial=float(value == rec["truth"]))
                else:
                    rec.update(parsed=None, correct=False, within1=False, partial=0.0)
            except Exception as exc:
                rec["error"] = {"type": type(exc).__name__,
                                "http_status": getattr(exc, "status_code", None) or getattr(exc, "code", None)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(json.dumps({"model": alias, "done": index - 1, "error": rec["error"]}), flush=True)
                return False
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if index % 10 == 0:
                print(json.dumps({"model": alias, "done": index, "total": len(CASES)}), flush=True)
    return True


def audit(key_file, forbidden):
    keys = [k.encode() for k in (read_key(key_file, False), read_key(key_file, False, "ANTHROPIC_API_KEY")) if k]
    terms = [word.lower().encode() for word in forbidden]
    hits = []
    count = 0
    for path in ROOT.rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            count += 1
            if any(t in raw.lower() for t in terms) or any(k in raw for k in keys):
                hits.append(path.relative_to(ROOT).as_posix())
    objects = subprocess.run(["git", "cat-file", "--batch", "--batch-all-objects"], cwd=ROOT,
                             input=b"", capture_output=True, check=True).stdout
    object_hit = any(t in objects.lower() for t in terms) or any(k in objects for k in keys)
    print(json.dumps({"files_scanned": count, "file_hits": hits, "decompressed_git_object_hit": object_hit}))
    if hits or object_hit:
        raise SystemExit(1)


def summarize_protocols():
    """Display actual saved schemas, including historical mislabeled Claude runs."""
    lines = ["# Saved runs by actual answer format", "",
             "Generated from saved JSONL response schemas and raw answers. Historical records are not rewritten.",
             "Haiku and Sonnet object runs retain a legacy bare-integer protocol label; the explicit Format",
             "and Label check columns below expose that discrepancy. Never group these runs by protocol name alone.",
             "Scores include cutoffs as wrong. Incomplete rows are progress only, not final benchmark scores.", "",
             "| Run / model | Mode or request | Format | Cap | Recorded protocol | Label check | Correct | Cutoffs | Status |",
             "| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- |"]
    for path in sorted((ROOT / "results").glob("*/*_sweep.jsonl")):
        raw = path.read_text(encoding="utf-8")
        chunks = raw.splitlines()
        if raw and not raw.endswith("\n"):
            chunks = chunks[:-1]
        rows = [json.loads(line) for line in chunks]
        if not rows or not all(r.get("protocol", "").startswith("matched768_") and "response_format" in r for r in rows):
            continue
        manifest_path = path.parent / "protocol.json"
        manifest = json.loads(manifest_path.read_text())
        assert hashlib.sha256((path.parent / "runner_source.py").read_bytes()).hexdigest() == manifest["runner_sha256"]
        if "config_sha256" in manifest:
            assert hashlib.sha256((path.parent / "models.toml").read_bytes()).hexdigest() == manifest["config_sha256"]
        schemas = [r["response_format"].get("schema", r["response_format"].get("json_schema", {}).get("schema")) for r in rows]
        assert all(s == schemas[0] for s in schemas), path.name
        fmt = schemas[0]["type"]
        assert fmt in ("integer", "object")
        saved_cases = {(r["task"], r["n"], r["labels"], r["seq_index"]) for r in rows}
        assert len(saved_cases) == len(rows) and saved_cases <= set(CASES)
        assert len(rows) <= len(CASES)
        correct = cutoffs = errors = 0
        for r in rows:
            if "error" in r:
                errors += 1
                continue
            assert r["response"]["model"] == r["model"]
            if "choices" in r["response"]:
                choice = r["response"]["choices"][0]
                answer = choice["message"].get("content") or ""
                finish = choice["finish_reason"]
            else:
                answer = "".join(b["text"] for b in r["response"]["content"] if b["type"] == "text")
                reason = r["response"]["stop_reason"]
                finish = FINISH.get(reason, reason)
            assert answer == r["raw_answer"] and finish == r["finish_reason"]
            try:
                value = json.loads(answer)
                if fmt == "object":
                    value = value["answer"] if type(value) is dict and list(value) == ["answer"] else None
                valid = type(value) is int and finish == "stop"
            except ValueError:
                valid = False
            hit = valid and value == r["truth"]
            assert r["correct"] == hit and r["single_integer"] == valid
            correct += hit
            cutoffs += finish == "length"
        protocols = sorted({r["protocol"] for r in rows})
        caps = sorted({r["max_tokens"] for r in rows})
        options = [json.dumps(r.get("request_options", {}), sort_keys=True) for r in rows]
        option = options[0] if len(set(options)) == 1 else "mixed; inspect JSONL"
        label = "MISMATCH: object saved as integer" if fmt == "object" and any("integer_schema" in p for p in protocols) else "consistent"
        status = "API error" if errors else "complete" if len(rows) == 150 else "incomplete"
        relative = path.relative_to(ROOT).as_posix()
        format_label = '`{"answer": integer}`' if fmt == "object" else "bare integer"
        lines.append(f"| [{path.parent.name}/{path.stem}](../{relative}) | `{option}` | {format_label} | "
                     f"{','.join(map(str, caps))} | `{','.join(protocols)}` | {label} | "
                     f"{correct}/{len(rows)} ({correct / len(rows):.1%}) | {cutoffs} | {status} |")
    lines += ["", "A matching effort label across providers does not establish equal thinking time or token allocation.",
              "The Mistral wrapper control is complete; its brace-and-whitespace cutoffs prevent a clean",
              "vision comparison against Haiku or Sonnet. See [paired control](wrapper768.md).", "",
              "Regenerate without model calls: `python -B -m runner.matched_768 --summarize-protocols`.", ""]
    (ROOT / "analysis/protocol_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote analysis/protocol_summary.md; formats derived from saved schemas; historical labels preserved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["mistral", "scout"], help="Aliases from runner/models.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--mode", choices=["direct", "thinking"])
    parser.add_argument("--answer-format", choices=["integer", "object"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/frame-mosaic-eval/.env")
    parser.add_argument("--local-url", default="http://127.0.0.1:8098")
    parser.add_argument("--local-receipt", type=Path, default=ROOT / "logs/gemma_matched768_server.json")
    parser.add_argument("--thinking-on", action="store_true", help="Compatibility alias for --mode thinking")
    parser.add_argument("--answer-object", action="store_true", help="Compatibility alias for --answer-format object")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--summarize", action="store_true")
    action.add_argument("--summarize-thinking", type=Path, metavar="RESULTS_DIR")
    action.add_argument("--summarize-wrapper", action="store_true", help="Offline Mistral integer vs answer-object comparison")
    action.add_argument("--watch-thinking", type=Path, metavar="RESULTS_DIR", help="Wait for saved results and generate the separate table; no model calls")
    action.add_argument("--audit", action="store_true")
    action.add_argument("--summarize-protocols", action="store_true", help="Summarize saved runs using their actual response schema, not just the protocol name")
    parser.add_argument("--forbid", nargs="*", default=[])
    args = parser.parse_args()
    if args.summarize_protocols:
        summarize_protocols()
        return
    if args.summarize_wrapper:
        from analysis.wrapper768 import summarize
        summarize()
        return
    if args.watch_thinking:
        from analysis.thinking768 import watch
        watch(args.watch_thinking)
        audit(args.key_file, args.forbid)
        return
    if args.summarize_thinking:
        from analysis.thinking768 import summarize
        summarize(args.summarize_thinking)
        return
    if args.summarize:
        from analysis.matched768 import main as summarize
        summarize()
        return
    if args.audit:
        audit(args.key_file, args.forbid)
        return
    selected = list(dict.fromkeys(args.models))
    if args.thinking_on and args.mode == "direct":
        parser.error("--thinking-on conflicts with --mode direct")
    if args.answer_object and args.answer_format == "integer":
        parser.error("--answer-object conflicts with --answer-format integer")
    mode = args.mode or ("thinking" if args.thinking_on else "direct")
    answer_format = args.answer_format or ("object" if args.answer_object else None)
    try:
        config, config_source = load_config(args.config)
        plans = {alias: resolve_plan(config, alias, mode, answer_format) for alias in selected}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    config_hash = hashlib.sha256(config_source).hexdigest()
    hosted = [m for m in selected if plans[m]["provider"] == "deepinfra"]
    claude = [m for m in selected if plans[m]["provider"] == "anthropic"]
    local_models = [m for m in selected if plans[m]["provider"] == "local"]
    if args.dry_run:
        print(json.dumps({"models": selected, "calls_per_model": len(CASES),
                          "total_calls": len(CASES) * len(selected), "smoke_calls": 0,
                          "config": args.config.resolve().relative_to(ROOT).as_posix(),
                          "config_sha256": config_hash, "input_size": [768, 768],
                          "effective_runs": plans}, indent=2))
        return
    if args.out is None:
        parser.error("--out is required for a live sweep; choose a new directory")
    folder = args.out.resolve()
    if not folder.is_relative_to(ROOT / "results"):
        parser.error("--out must be a new directory under results/")
    if folder.exists():
        parser.error("output already exists; results will not be overwritten")
    keys = {"deepinfra": read_key(args.key_file) if hosted else "", "local": "",
            "anthropic": read_key(args.key_file, name="ANTHROPIC_API_KEY") if claude else ""}
    local = None
    if local_models:
        local = json.loads(args.local_receipt.read_text())
        if len(local_models) != 1 or local["alias"] != plans[local_models[0]]["model"]:
            parser.error("local server receipt alias differs from selected local model")
        with urllib.request.urlopen(args.local_url.rstrip("/") + "/v1/models", timeout=10) as response:
            served = json.load(response)
        if plans[local_models[0]]["model"] not in [m["id"] for m in served["data"]]:
            parser.error("verified local alias is not served at --local-url")
    catalog = {}
    if hosted:
        with urllib.request.urlopen("https://api.deepinfra.com/v1/openai/models", timeout=20) as response:
            current = {item["id"]: item for item in json.load(response)["data"]}
        catalog = {name: current[plans[name]["model"]] for name in hosted}
        if mode == "thinking":
            for name, item in catalog.items():
                tags = item.get("metadata", {}).get("tags", [])
                if "reasoning" not in tags:
                    parser.error(name + " is not tagged as reasoning-capable in the current catalog")
    if claude:
        client = claude_client(keys["anthropic"])
        catalog.update({name: client.models.retrieve(plans[name]["model"]).to_dict(mode="json") for name in claude})
    folder.mkdir(parents=True)
    source = Path(__file__).read_bytes()
    manifest = {"effective_runs": plans, "mode": mode,
                "protocols": {m: plans[m]["protocol"] for m in selected},
                "response_formats": {m: plans[m]["response_format"] for m in selected},
                "models": {m: plans[m]["model"] for m in selected}, "system_prompt": config["modes"][mode]["system"],
                "request_options": {m: plans[m]["request_options"] for m in selected},
                "config_path": args.config.resolve().relative_to(ROOT).as_posix(),
                "config_snapshot": "models.toml", "config_sha256": config_hash,
                "smoke_per_model": 0, "sweep_per_model": 150, "seed": 0,
                "tasks": ["moving_dot", "tile_probe", "count_events"], "n": [4, 9, 16, 36, 64],
                "seqs": list(range(5)), "labels": [False, True], "output_cap": config["modes"][mode]["max_tokens"],
                "temperatures": {m: plans[m]["temperature"] for m in selected},
                "input_size": [768, 768], "server": local, "provider_catalog": catalog,
                "runner_sha256": hashlib.sha256(source).hexdigest(),
                "versions": {"python": platform.python_version(), "pillow": PIL.__version__, "numpy": numpy.__version__}}
    if claude:
        import anthropic
        manifest.update(claude_endpoint=ANTHROPIC_API, deviations={m: plans[m]["deviations"] for m in claude})
        manifest["versions"]["anthropic"] = anthropic.__version__
    (folder / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (folder / "runner_source.py").write_bytes(source)
    (folder / "models.toml").write_bytes(config_source)
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futures = [pool.submit(run_model, name, keys[plans[name]["provider"]], folder, args.local_url, plans[name], config_hash)
                   for name in selected]
        outcomes = {name: future.result() for name, future in zip(selected, futures)}
    print(json.dumps({"completed": outcomes}), flush=True)
    if not all(outcomes.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
