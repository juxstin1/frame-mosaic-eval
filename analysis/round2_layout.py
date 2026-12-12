"""Offline analysis of a round-2 layout run (frame borders x frame labels on fresh scenes).

Run: python -B -m analysis.round2_layout results/round2_layout_v1 [results/<rerun> ...]
Writes round2_layout_summary.json into the first folder. No model calls, no network.
When a model stopped on an error and was rerun into a new folder, pass the folders oldest first:
a model found in a later folder replaces that model's records from earlier folders, whole.
Folders are merged only when their protocol.json files agree on the run protocol (case manifest,
prompts, response format, output cap, request code) and on each shared model's id and options;
otherwise the analysis stops instead of mixing runs.

The hypotheses and tests below are fixed before any round-2 result exists
(docs/round2_plan.md has the reasoning):
- H1, primary: with frame labels on, tile borders cut the share of right-edge items answered
  wrong (answer object in the right third of its frame, moving_dot and tile_probe). Test:
  exact McNemar on scene-paired outcomes (borders off vs on), pooled over models, plus a sign
  test over scenes as a check that does not treat models as independent.
- H2: frame labels still help once borders are on. Per model, exact McNemar on label-off vs
  label-on with borders on, Holm across models.
- H3: accuracy by grid size (16, 25, 36, 49, 64), per model and setting, to place the drop.
- Borders overall: per model, exact McNemar on borders off vs on within each label setting,
  Holm across models.
Grading is the strict object decode of runner/matched_768.py, recomputed here from raw output;
cutoffs and invalid output count as wrong and stay in every denominator.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from analysis.round2_review import holm, mcnemar, strict_value
from runner.round2 import ARMS, cases, manifest_path

RIGHT_EDGE = 0.67  # object centre in the right third of its own frame
SIZES = ARMS["layout"]["n"]


def case_key(row):
    return row["task"], row["n"], row["labels"], row["borders"], row["seq_index"]


# protocol.json fields (written by runner.round2) that every merged folder must share.
SAME_PROTOCOL = ("protocol", "record_protocol", "arm", "response_format", "claude_response_format",
                 "system_prompt", "output_cap", "temperature", "input_size", "case_manifest_sha256")


def read_protocol(results_dir):
    path = Path(results_dir) / "protocol.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def protocol_conflicts(first, later):
    """Ways a later folder's protocol.json differs from the first folder's; empty when they match."""
    out = [f"{field}: {first.get(field)!r} vs {later.get(field)!r}"
           for field in SAME_PROTOCOL if first.get(field) != later.get(field)]
    # the request and decode code; round2.py's own hash is covered by the fields above
    a = first.get("runner_sha256", {}).get("matched_768")
    b = later.get("runner_sha256", {}).get("matched_768")
    if a != b:
        out.append(f"runner_sha256.matched_768: {a!r} vs {b!r}")
    for alias in first.get("models", {}).keys() & later.get("models", {}).keys():
        for field in ("models", "request_options"):
            a, b = first.get(field, {}).get(alias), later.get(field, {}).get(alias)
            if a != b:
                out.append(f"{field}.{alias}: {a!r} vs {b!r}")
    return out


def load(results_dirs, arm="layout"):
    """Return ({alias: {case: record}}, manifest {case: row}, problems list).

    results_dirs is one run folder or a list of them, oldest first; a model's records in a later
    folder replace all of that model's records from earlier ones (a rerun covers both halves).
    Raises SystemExit when folders are to be merged and any lacks protocol.json or differs from
    the first folder's (protocol_conflicts); a lone folder without one is listed as a problem."""
    if isinstance(results_dirs, (str, Path)):
        results_dirs = [results_dirs]
    results_dirs = [Path(d) for d in results_dirs]
    manifest = {case_key(r): r for r in map(json.loads, manifest_path(arm).read_text().splitlines())}
    protocols = {d: read_protocol(d) for d in results_dirs}
    missing_protocol = [d.as_posix() for d, p in protocols.items() if p is None]
    if missing_protocol and len(results_dirs) > 1:
        raise SystemExit("refusing to merge: no protocol.json in " + ", ".join(missing_protocol)
                         + "; cannot check these runs used the same protocol")
    first = protocols[results_dirs[0]]
    for d in results_dirs[1:]:
        conflicts = protocol_conflicts(first, protocols[d])
        if conflicts:
            raise SystemExit(f"refusing to merge {d.as_posix()} into {results_dirs[0].as_posix()}: "
                             "protocol.json differs on " + "; ".join(conflicts))
    runs, problems = {}, []
    if missing_protocol:
        problems.append({"model": None, "issue": f"no protocol.json in {missing_protocol[0]}; "
                                                  "run protocol not checked"})
    for results_dir in results_dirs:
        found, found_problems = defaultdict(dict), defaultdict(list)
        for sub in sorted(results_dir.glob("bd*")):
            for path in sorted(sub.glob("*_sweep.jsonl")):
                alias = path.name[: -len("_sweep.jsonl")]
                found[alias]  # a model whose file exists counts as present in this folder
                for line in path.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(line)
                    key = (rec["task"], rec["n"], rec["labels"], rec["condition"]["borders"], rec["seq_index"])
                    expected = manifest.get(key)
                    if expected is None or rec["image_sha256"] != expected["image_sha256"]:
                        found_problems[alias].append({"model": alias, "case": key,
                                                      "issue": "image or case not in manifest"})
                        continue
                    found[alias][key] = rec
        declared = (protocols[results_dir] or {}).get("models")
        for alias, recs in found.items():
            if declared is not None and alias not in declared:
                found_problems[alias].append({"model": alias, "issue": f"not listed in {results_dir.as_posix()}"
                                                                        "/protocol.json"})
            runs[alias] = recs
            problems = [p for p in problems if p["model"] != alias] + found_problems[alias]
    for alias, recs in runs.items():
        missing = len(manifest) - len(recs)
        if missing:
            problems.append({"model": alias, "issue": f"{missing} of {len(manifest)} cases missing"})
        errors = sum("error" in rec for rec in recs.values())
        if errors:
            problems.append({"model": alias, "issue": f"{errors} call(s) stopped on an error; rerun this model"})
    return dict(runs), manifest, problems


def correct(rec, truth):
    """Strict object decode; errors, cutoffs and invalid output are wrong."""
    if rec is None or "error" in rec or rec.get("finish_reason") != "stop":
        return False
    return strict_value(rec.get("raw_answer", ""), True) == truth


def paired(recs, manifest, a_filter, b_filter, pair_key):
    """Discordant counts between condition a and condition b on the same scene."""
    a, b = {}, {}
    for key, row in manifest.items():
        ok = correct(recs.get(key), row["truth"])
        if a_filter(row):
            a[pair_key(row)] = ok
        if b_filter(row):
            b[pair_key(row)] = ok
    shared = a.keys() & b.keys()
    gain = sum(b[k] and not a[k] for k in shared)
    loss = sum(a[k] and not b[k] for k in shared)
    return {"pairs": len(shared), "a_correct": sum(a[k] for k in shared),
            "b_correct": sum(b[k] for k in shared), "gain": gain, "loss": loss, "p": mcnemar(gain, loss)}


def right_edge(row):
    return row["object_xy"] is not None and row["object_xy"][0] > RIGHT_EDGE


def summarize(runs, manifest):
    out = {"models": sorted(runs), "cells": {}, "borders_effect": {}, "labels_with_borders": {},
           "by_size": {}, "h1_right_edge_labels_on": {}}
    scene = lambda r: (r["task"], r["n"], r["seq_index"], r["labels"])
    scene_b = lambda r: (r["task"], r["n"], r["seq_index"], r["borders"])
    for alias in out["models"]:
        recs = runs[alias]
        out["cells"][alias] = {
            f"ts{int(lab)}bd{int(bd)}": sum(correct(recs.get(k), r["truth"]) for k, r in manifest.items()
                                            if r["labels"] == lab and r["borders"] == bd)
            for lab in (False, True) for bd in (False, True)}
        out["borders_effect"][alias] = {
            f"labels_{'on' if lab else 'off'}": paired(recs, manifest,
                                                       lambda r, lab=lab: r["labels"] == lab and not r["borders"],
                                                       lambda r, lab=lab: r["labels"] == lab and r["borders"], scene)
            for lab in (False, True)}
        out["labels_with_borders"][alias] = paired(recs, manifest, lambda r: r["borders"] and not r["labels"],
                                                   lambda r: r["borders"] and r["labels"], scene_b)
        out["by_size"][alias] = {
            f"ts{int(lab)}bd{int(bd)}": {n: sum(correct(recs.get(k), r["truth"]) for k, r in manifest.items()
                                                if r["n"] == n and r["labels"] == lab and r["borders"] == bd)
                                         for n in SIZES}
            for lab in (False, True) for bd in (False, True)}
        out["h1_right_edge_labels_on"][alias] = paired(
            recs, manifest, lambda r: r["labels"] and not r["borders"] and right_edge(r),
            lambda r: r["labels"] and r["borders"] and right_edge(r), scene)
    for family in ("labels_off", "labels_on"):
        adj = holm([out["borders_effect"][m][family]["p"] for m in out["models"]])
        for m, p in zip(out["models"], adj):
            out["borders_effect"][m][family]["p_holm"] = p
    adj = holm([out["labels_with_borders"][m]["p"] for m in out["models"]])
    for m, p in zip(out["models"], adj):
        out["labels_with_borders"][m]["p_holm"] = p
    # H1 pooled over models, and a sign test over scenes (net gain summed across models)
    per_model = out["h1_right_edge_labels_on"].values()
    gain, loss = sum(x["gain"] for x in per_model), sum(x["loss"] for x in per_model)
    net = defaultdict(int)
    for alias in out["models"]:
        recs = runs[alias]
        for key, row in manifest.items():
            if row["labels"] and right_edge(row):
                s = (row["task"], row["n"], row["seq_index"])
                net[s] += (1 if row["borders"] else -1) * correct(recs.get(key), row["truth"])
    better, worse = sum(v > 0 for v in net.values()), sum(v < 0 for v in net.values())
    out["h1_pooled"] = {"right_edge_scenes": len(net), "pairs": sum(x["pairs"] for x in per_model),
                        "gain": gain, "loss": loss, "p": mcnemar(gain, loss),
                        "scene_sign_test": {"better_with_borders": better, "worse_with_borders": worse,
                                            "p": mcnemar(better, worse)}}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -B -m analysis.round2_layout results/<round2 layout run> [results/<rerun> ...]")
    results_dir = Path(argv[0])
    runs, manifest, problems = load(argv)
    if set(manifest) != set(cases("layout")):
        raise SystemExit("manifest does not match the layout arm")
    summary = summarize(runs, manifest)
    summary["problems"] = problems
    summary["run_folders"] = [Path(a).as_posix() for a in argv]
    (results_dir / "round2_layout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"models": summary["models"], "h1_pooled": summary["h1_pooled"],
                      "problems": len(problems)}))


if __name__ == "__main__":
    main()
