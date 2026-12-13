"""Offline analysis of a round-2 colour-probe run (runner/probes.py). No model calls, no network.

Run: python -B -m analysis.probes results/round2_probes_v1 [results/<rerun> ...]
Writes probes_summary.json into the first folder. Folders after the first are reruns of models
that stopped on an error; a model found in a later folder replaces its earlier records whole, and
folders are merged only when their protocol.json files agree (same checks as round2_layout).

Fixed before any result exists:
- Accuracy per probe and level (20 scenes each), per model. Chance is 1 in 4.
- Stroop: the stroop and white_box cases with the same level and seq are the same image except
  for the "#FFFFFF" printed on one off-white box. Per model, exact McNemar on that pairing (Holm
  across models), and the share of stroop answers that pick the printed lure box.
- Ball crowds: ball_red and ball_hex with the same seq share ball positions; reported side by side.
- Answer position: how often each box number is given, since every box is the truth equally often.
Grading is the strict object decode of runner/matched_768.py, recomputed from raw output; errors,
cutoffs and invalid output count as wrong and stay in every denominator.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from analysis.round2_layout import protocol_conflicts, read_protocol
from analysis.round2_review import holm, mcnemar, strict_value
from gen.probes import LEVELS, PROBES
from runner.probes import MANIFEST, cases


def case_key(row):
    return row["task"], row["seq_index"]


def load(results_dirs):
    if isinstance(results_dirs, (str, Path)):
        results_dirs = [results_dirs]
    results_dirs = [Path(d) for d in results_dirs]
    manifest = {case_key(r): r for r in map(json.loads, MANIFEST.read_text(encoding="utf-8").splitlines())}
    protocols = {d: read_protocol(d) for d in results_dirs}
    missing = [d.as_posix() for d, p in protocols.items() if p is None]
    if missing and len(results_dirs) > 1:
        raise SystemExit("refusing to merge: no protocol.json in " + ", ".join(missing))
    for d in results_dirs[1:]:
        conflicts = protocol_conflicts(protocols[results_dirs[0]], protocols[d])
        if conflicts:
            raise SystemExit(f"refusing to merge {d.as_posix()}: protocol.json differs on " + "; ".join(conflicts))
    runs, problems = {}, []
    if missing:
        problems.append({"model": None, "issue": f"no protocol.json in {missing[0]}; run protocol not checked"})
    for d in results_dirs:
        for path in sorted(d.glob("*_sweep.jsonl")):
            alias = path.name[: -len("_sweep.jsonl")]
            recs, mine = {}, []
            for line in path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                key = (rec["task"], rec["seq_index"])
                if key not in manifest or rec["image_sha256"] != manifest[key]["image_sha256"]:
                    mine.append({"model": alias, "case": list(key), "issue": "image or case not in manifest"})
                    continue
                recs[key] = rec
            runs[alias] = recs
            problems = [p for p in problems if p["model"] != alias] + mine
    for alias, recs in runs.items():
        if len(recs) < len(manifest):
            problems.append({"model": alias, "issue": f"{len(manifest) - len(recs)} of {len(manifest)} cases missing"})
        errors = sum("error" in r for r in recs.values())
        if errors:
            problems.append({"model": alias, "issue": f"{errors} call(s) stopped on an error; rerun this model"})
    return runs, manifest, problems


def answer(rec):
    if rec is None or "error" in rec or rec.get("finish_reason") != "stop":
        return None
    return strict_value(rec.get("raw_answer", ""), True)


def summarize(runs, manifest):
    models = sorted(runs)
    out = {"models": models, "accuracy": {}, "stroop": {}, "ball_crowds": {}, "answer_positions": {}}
    for alias in models:
        recs = runs[alias]
        got = {k: answer(recs.get(k)) for k in manifest}
        ok = {k: got[k] == row["truth"] for k, row in manifest.items()}
        out["accuracy"][alias] = {p: {lv: sum(ok[(f"{p}:{lv}", s)] for s in range(20)) for lv in LEVELS[p]}
                                  for p in PROBES}
        st = {}
        for lv in LEVELS["stroop"]:
            pairs = [((f"white_box:{lv}", s), (f"stroop:{lv}", s)) for s in range(20)]
            gain = sum(ok[b] and not ok[a] for a, b in pairs)
            loss = sum(ok[a] and not ok[b] for a, b in pairs)
            lure = sum(got[b] == manifest[b]["lure_box"] for _, b in pairs)
            lure_box_on_plain = sum(got[a] == manifest[b]["lure_box"] for a, b in pairs)
            st[lv] = {"white_box_correct": sum(ok[a] for a, _ in pairs), "stroop_correct": sum(ok[b] for _, b in pairs),
                      "gain": gain, "loss": loss, "p": mcnemar(gain, loss),
                      "stroop_picked_lure": lure, "white_box_picked_same_box": lure_box_on_plain}
        gain, loss = sum(v["gain"] for v in st.values()), sum(v["loss"] for v in st.values())
        st["all_levels"] = {"gain": gain, "loss": loss, "p": mcnemar(gain, loss),
                            "stroop_picked_lure": sum(v["stroop_picked_lure"] for v in st.values()),
                            "white_box_picked_same_box": sum(v["white_box_picked_same_box"] for v in st.values())}
        out["stroop"][alias] = st
        out["ball_crowds"][alias] = {lv: {"ball_red": out["accuracy"][alias]["ball_red"][lv],
                                          "ball_hex": out["accuracy"][alias]["ball_hex"][lv]}
                                     for lv in LEVELS["ball_red"]}
        out["answer_positions"][alias] = dict(sorted(Counter(str(v) for v in got.values()).items()))
    for m, p in zip(models, holm([out["stroop"][m]["all_levels"]["p"] for m in models])):
        out["stroop"][m]["all_levels"]["p_holm"] = p
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -B -m analysis.probes results/<probe run> [results/<rerun> ...]")
    runs, manifest, problems = load(argv)
    if set(manifest) != {(t, s) for t, _, _, s in cases()}:
        raise SystemExit("manifest does not match the probe arm")
    summary = summarize(runs, manifest)
    summary["problems"] = problems
    summary["run_folders"] = [Path(a).as_posix() for a in argv]
    (Path(argv[0]) / "probes_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"models": summary["models"], "problems": len(problems)}))


if __name__ == "__main__":
    main()
