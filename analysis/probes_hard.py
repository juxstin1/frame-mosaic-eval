"""Offline analysis of a hard colour-probe run (runner/probes_hard.py). No model calls, no network.

Run: python -B -m analysis.probes_hard results/<run> [results/<rerun> ...]
Writes probes_hard_summary.json into the first folder. Later folders are reruns of models that
stopped on an error; a model found in a later folder replaces its earlier records whole, and
folders merge only when their protocol.json files agree (same checks as round2_layout).

Fixed before any result exists:
- Accuracy per model, probe and level. Chance is 1 in 9.
- Above chance: exact one-sided binomial test against 1/9 at each level, p < 0.05.
- Threshold: the hardest level of a ladder at which the model is still above chance with every
  easier level also above chance (None if even the easiest level is not). Levels are in the
  order gen.probes_hard.STAGE_LEVELS lists them for the run's stage, easiest first.
- Stroop: fill_hex and fill_hex_stroop with the same level and seq share their fills; per level,
  both accuracies and how often the stroop answer is the lure box (the decoy labelled #T).
- Answer position: how often each box number is given (every box is the truth equally often).
- Paired: for every pair of models, exact two-sided McNemar on each probe's cases pooled over its
  levels. For the confirm stage the one confirmatory test, fixed before that run, is Opus 5.5 vs
  Sonnet 5.5 on fill_hex_stroop (de06, de04, de03 pooled, 216 paired scenes), alpha 0.05; the
  unlabelled fill_hex at de04 is a check, not a second test.
Grading is the strict object decode used by analysis.probes; errors, cutoffs and invalid output
count as wrong and stay in every denominator.
"""
from collections import Counter
import json
from math import comb
from pathlib import Path
import sys

from itertools import combinations

from analysis.probes import answer
from analysis.round2_layout import protocol_conflicts, read_protocol
from analysis.round2_review import mcnemar
from gen.probes_hard import N_BOXES, PROBES, STAGE_LEVELS
from runner.probes_hard import MANIFESTS

CHANCE = 1 / N_BOXES
ALPHA = 0.05


def binom_tail(k, n, p=CHANCE):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def load(results_dirs):
    results_dirs = [Path(d) for d in results_dirs]
    protocols = {d: read_protocol(d) for d in results_dirs}
    missing = [d.as_posix() for d, p in protocols.items() if p is None]
    if missing:
        raise SystemExit("no protocol.json in " + ", ".join(missing))
    for d in results_dirs[1:]:
        conflicts = protocol_conflicts(protocols[results_dirs[0]], protocols[d])
        if conflicts:
            raise SystemExit(f"refusing to merge {d.as_posix()}: protocol.json differs on " + "; ".join(conflicts))
    stage = (protocols[results_dirs[0]] or {}).get("stage", "main")
    manifest = {(r["task"], r["seq_index"]): r
                for r in map(json.loads, MANIFESTS[stage].read_text(encoding="utf-8").splitlines())}
    runs, problems = {}, []
    for d in results_dirs:
        images = json.loads((d / "case_images.json").read_text(encoding="utf-8"))
        for path in sorted(d.glob("*_sweep.jsonl")):
            alias = path.name[: -len("_sweep.jsonl")]
            recs, mine = {}, []
            for line in path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                key = (rec["task"], rec["seq_index"])
                if key not in manifest or rec["image_sha256"] != images.get(f"{key[0]}|{key[1]}"):
                    mine.append({"model": alias, "case": list(key), "issue": "image or case not in this run"})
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
    return runs, manifest, problems, stage


def summarize(runs, manifest, stage="main"):
    LEVELS = STAGE_LEVELS[stage]
    seqs = sorted({s for _, s in manifest})
    models = sorted(runs)
    out = {"models": models, "chance": CHANCE, "scenes_per_level": len(seqs), "accuracy": {}, "above_chance": {},
           "threshold": {}, "stroop": {}, "answer_positions": {}, "paired": {}}
    oks = {}
    for alias in models:
        recs = runs[alias]
        got = {k: answer(recs.get(k)) for k in manifest}
        ok = {k: got[k] == row["truth"] for k, row in manifest.items()}
        acc, above, thresh = {}, {}, {}
        oks[alias] = ok
        for p in [p for p in PROBES if p in LEVELS]:
            acc[p], above[p] = {}, {}
            for lv in LEVELS[p]:
                k = sum(ok[(f"{p}:{lv}", s)] for s in seqs)
                acc[p][lv] = k
                above[p][lv] = {"p": binom_tail(k, len(seqs)), "above": binom_tail(k, len(seqs)) < ALPHA}
            hardest = None
            for lv in LEVELS[p]:
                if not above[p][lv]["above"]:
                    break
                hardest = lv
            thresh[p] = hardest
        out["accuracy"][alias], out["above_chance"][alias], out["threshold"][alias] = acc, above, thresh
        out["stroop"][alias] = {
            lv: {"fill_hex_correct": acc["fill_hex"][lv], "stroop_correct": acc["fill_hex_stroop"][lv],
                 "stroop_picked_lure": sum(got[(f"fill_hex_stroop:{lv}", s)] == manifest[(f"fill_hex_stroop:{lv}", s)]["lure_box"]
                                           for s in seqs)}
            for lv in LEVELS.get("fill_hex", []) if lv in LEVELS.get("fill_hex_stroop", [])}
        out["answer_positions"][alias] = dict(sorted(Counter(str(v) for v in got.values()).items()))
    for a, b in combinations(models, 2):
        out["paired"][f"{a}|{b}"] = {}
        for p in [p for p in PROBES if p in LEVELS]:
            keys = [k for k in manifest if k[0].split(":")[0] == p]
            ga = sum(oks[a][k] and not oks[b][k] for k in keys)
            gb = sum(oks[b][k] and not oks[a][k] for k in keys)
            out["paired"][f"{a}|{b}"][p] = {"pairs": len(keys), "a_only": ga, "b_only": gb, "p": mcnemar(ga, gb)}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    excluded = []
    while "--exclude" in argv:  # --exclude ALIAS: leave out a model whose runs never completed
        i = argv.index("--exclude")
        excluded.append(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        raise SystemExit("usage: python -B -m analysis.probes_hard results/<run> [results/<rerun> ...] [--exclude ALIAS]")
    runs, manifest, problems, stage = load(argv)
    unknown = [m for m in excluded if m not in runs]
    if unknown:
        raise SystemExit("no runs to exclude for " + ", ".join(unknown))
    runs = {m: r for m, r in runs.items() if m not in excluded}
    problems = [p for p in problems if p["model"] not in excluded]
    summary = summarize(runs, manifest, stage)
    summary.update(problems=problems, stage=stage, run_folders=[Path(a).as_posix() for a in argv], excluded=excluded)
    (Path(argv[0]) / "probes_hard_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"models": summary["models"], "stage": stage, "problems": len(problems)}))


if __name__ == "__main__":
    main()
