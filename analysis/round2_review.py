"""Offline review of the selected matched-768 runs, written to plan the next eval round.

Run: python -B -m analysis.round2_review
Reads only table_cells.selected_path from analysis/run_index.json (plus the two verified
thinking runs, kept separate), verifies every JSONL hash, and writes
analysis/round2_review.json. No model calls, no network. docs/round2_plan.md reads it.

Statistical choices (stated before results, as HANDOFF.md asks):
- Estimand: accuracy over the fixed 150-case design (3 tasks x 5 grid sizes x 2 label settings x
  5 scene sequences). Every call stays in the denominator; invalid output and cutoffs are wrong.
- Resampling unit: the scene-sequence group (task, n, seq), i.e. 75 groups, each carrying its
  label-off and label-on calls together, because the two label settings reuse one scene.
- Stratification: groups are resampled within their (task, n) stratum, 5 per stratum, because the
  design fixes those cells. Percentile intervals from 4,000 resamples, fixed seed.
- Paired tests: exact two-sided McNemar (binomial on discordant pairs). Holm correction within each
  family (format effect across models; label effect across models). Small discordant counts are
  reported as such, not as evidence of no effect.
- Pairs between models use the same 150 cases, so model-vs-model counts are paired too.
"""
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["moving_dot", "tile_probe", "count_events"]
SIZES = [4, 9, 16, 36, 64]
CASES = list(itertools.product(TASKS, SIZES, [False, True], range(5)))
GROUPS = list(itertools.product(TASKS, SIZES, range(5)))
THINKING = {  # verified complete thinking runs (HANDOFF.md); compared with the integer cells only
    "glmflash": "results/deepinfra_thinking4096_matched768_v1/glmflash_sweep.jsonl",
    "nemotron": "results/deepinfra_thinking4096_matched768_v1/nemotron_sweep.jsonl",
}
B = 4000
SEED = 20261211


def read_rows(path):
    return [json.loads(l) for l in (ROOT / path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def key(r):
    return r["task"], r["n"], r["labels"], r["seq_index"]


def strict_value(raw, schema_object):
    """Strict decode used by runner/matched_768.py: whole output must be an int (or {"answer": int})."""
    try:
        v = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if schema_object:
        v = v["answer"] if type(v) is dict and list(v) == ["answer"] else None
    return v if type(v) is int else None


def load():
    index = json.loads((ROOT / "analysis/run_index.json").read_text(encoding="utf-8"))
    hashes = {r["path"]: r["jsonl_sha256"] for r in index["runs"]}
    cells = {}
    for c in index["table_cells"]:
        if c["status"] != "selected":
            continue
        path = c["selected_path"]
        got = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if got != hashes[path]:
            raise ValueError(f"hash mismatch for {path}")
        rows = read_rows(path)
        by = {key(r): r for r in rows}
        if set(by) != set(CASES) or len(rows) != 150:
            raise ValueError(f"incomplete case coverage in {path}")
        cells[(c["model_alias"], c["answer_format"])] = by
    thinking = {}
    for alias, path in THINKING.items():
        got = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if got != hashes[path]:
            raise ValueError(f"hash mismatch for {path}")
        by = {key(r): r for r in read_rows(path)}
        if set(by) != set(CASES):
            raise ValueError(f"incomplete thinking run {path}")
        thinking[alias] = by
    return cells, thinking


def outcome(r):
    if r.get("finish_reason") == "length":
        return "cutoff"
    if not r.get("single_integer"):
        return "invalid"
    return "correct" if r["correct"] else "wrong"


def vec(by):
    return np.array([bool(by[c]["correct"]) for c in CASES])


# index arrays for the stratified group bootstrap
_GROUP_OF_CASE = np.array([GROUPS.index((t, n, s)) for t, n, _, s in CASES])
_STRATUM_GROUPS = [[GROUPS.index((t, n, s)) for s in range(5)] for t in TASKS for n in SIZES]


def _boot_weights(rng):
    """Weights per group (how many times each of the 75 groups is drawn) for B resamples."""
    w = np.zeros((B, len(GROUPS)))
    for groups in _STRATUM_GROUPS:
        draws = rng.integers(0, 5, size=(B, 5))
        for j, g in enumerate(groups):
            w[:, g] = (draws == j).sum(axis=1)
    return w


_W = _boot_weights(np.random.default_rng(SEED))
_CASE_W = _W[:, _GROUP_OF_CASE]  # B x 150


def boot_ci(values):
    """values: per-case array (150). Returns (mean, lo, hi) as a fraction, stratified group bootstrap."""
    values = np.asarray(values, dtype=float)
    stats = (_CASE_W * values).sum(axis=1) / _CASE_W.sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def mcnemar(b, c):
    """Exact two-sided McNemar p for discordant counts b (gain) and c (loss)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def grid_pos(frame, n):
    g = int(round(math.sqrt(n)))
    return divmod(frame - 1, g)  # (row, col), 0-based


def error_type(r):
    """Classify a valid wrong answer for the frame-index tasks and the count task."""
    v, t, n, task = r["parsed"], r["truth"], r["n"], r["task"]
    if task == "count_events":
        return "over" if v > t else "under"
    if not 1 <= v <= n:
        return "out_of_range"
    if abs(v - t) == 1:
        return "off_by_one"
    (tr, tc), (vr, vc) = grid_pos(t, n), grid_pos(v, n)
    g = int(round(math.sqrt(n)))
    if (vr, vc) == (tc, tr):
        return "transposed"  # column-major reading of the right cell
    if vc == tc and abs(vr - tr) == 1:
        return "adjacent_row"
    if vr == tr:
        return "same_row_other"
    if g > 2 and (vr, vc) == (tr, g - 1 - tc):
        return "mirrored_col"
    return "other"


def main():
    cells, thinking = load()
    models = sorted({m for m, _ in cells})
    out = {"design": {"cases_per_run": 150, "scene_groups": 75, "bootstrap": B, "seed": SEED}}

    # 1. headline scores with uncertainty, and outcome breakdown
    head = {}
    for (m, f), by in sorted(cells.items()):
        mean, lo, hi = boot_ci(vec(by))
        oc = Counter(outcome(by[c]) for c in CASES)
        head[f"{m}|{f}"] = {"correct": int(vec(by).sum()), "ci95": [round(lo * 150), round(hi * 150)],
                            "invalid": oc["invalid"], "cutoff": oc["cutoff"], "wrong_valid": oc["wrong"]}
    out["headline"] = head

    # 2. grader check: stored `correct` matches an independent strict decode on every record
    mismatches = []
    for (m, f), by in cells.items():
        for c in CASES:
            r = by[c]
            v = strict_value(r.get("raw_answer", ""), f == "object")
            strict_ok = v is not None and r.get("finish_reason") == "stop" and v == r["truth"]
            if strict_ok != bool(r["correct"]):
                mismatches.append([m, f, *c])
    out["strict_regrade_mismatches"] = mismatches

    # 3. paired format effect (integer -> object), every model with both cells
    fmt = {}
    for m in models:
        if (m, "integer") not in cells or (m, "object") not in cells:
            continue
        a, b = cells[(m, "integer")], cells[(m, "object")]
        trans = Counter((outcome(a[c]), outcome(b[c])) for c in CASES)
        gain = sum(1 for c in CASES if not a[c]["correct"] and b[c]["correct"])
        loss = sum(1 for c in CASES if a[c]["correct"] and not b[c]["correct"])
        valid_both = [c for c in CASES if outcome(a[c]) in ("correct", "wrong") and outcome(b[c]) in ("correct", "wrong")]
        vg = sum(1 for c in valid_both if not a[c]["correct"] and b[c]["correct"])
        vl = sum(1 for c in valid_both if a[c]["correct"] and not b[c]["correct"])
        d, lo, hi = boot_ci(vec(b).astype(float) - vec(a).astype(float))
        fmt[m] = {"integer": int(vec(a).sum()), "object": int(vec(b).sum()), "gain": gain, "loss": loss,
                  "delta_ci95": [round(lo * 150), round(hi * 150)], "p": mcnemar(gain, loss),
                  "valid_both": len(valid_both), "valid_both_gain": vg, "valid_both_loss": vl,
                  "p_valid_both": mcnemar(vg, vl),
                  "transitions": {f"{x}->{y}": k for (x, y), k in sorted(trans.items())}}
    for m, p in zip(fmt, holm([fmt[m]["p_valid_both"] for m in fmt])):
        fmt[m]["p_valid_both_holm"] = p
    out["format_effect"] = fmt

    # 4. paired label effect per model and format (75 scene pairs)
    lab = {}
    for (m, f), by in sorted(cells.items()):
        off = [by[(t, n, False, s)]["correct"] for t, n, s in GROUPS]
        on = [by[(t, n, True, s)]["correct"] for t, n, s in GROUPS]
        g = sum(1 for x, y in zip(off, on) if not x and y)
        l = sum(1 for x, y in zip(off, on) if x and not y)
        per_task = {}
        for task in TASKS:
            idx = [i for i, (t, _, _) in enumerate(GROUPS) if t == task]
            per_task[task] = [int(sum(off[i] for i in idx)), int(sum(on[i] for i in idx))]
        lab[f"{m}|{f}"] = {"off": int(sum(off)), "on": int(sum(on)), "gain": g, "loss": l,
                           "p": mcnemar(g, l), "per_task_off_on_of_25": per_task}
    keys = list(lab)
    for k, p in zip(keys, holm([lab[k]["p"] for k in keys])):
        lab[k]["p_holm"] = p
    out["label_effect"] = lab

    # 5. task x grid-size accuracy (correct of 10 per cell) for the object format, plus integer
    grid = {}
    for (m, f), by in sorted(cells.items()):
        grid[f"{m}|{f}"] = {t: [int(sum(by[(t, n, lb, s)]["correct"] for lb in (False, True) for s in range(5)))
                                for n in SIZES] for t in TASKS}
    out["task_by_size"] = grid

    # 6. item difficulty across object-format models (who solves each case)
    obj = [m for m in models if (m, "object") in cells]
    solved = {c: [m for m in obj if cells[(m, "object")][c]["correct"]] for c in CASES}
    hard = []
    for c in CASES:
        if len(solved[c]) <= len(obj) // 3:
            answers = Counter(str(cells[(m, "object")][c]["parsed"]) for m in obj)
            hard.append({"case": list(c), "truth": cells[(obj[0], "object")][c]["truth"],
                         "solved_by": len(solved[c]), "of": len(obj), "answers": dict(answers.most_common(4))})
    out["hard_items_object"] = sorted(hard, key=lambda h: (h["solved_by"], h["case"]))
    out["solve_count_histogram_object"] = dict(sorted(Counter(len(v) for v in solved.values()).items()))

    # 7. error typology for valid wrong answers (all selected cells)
    et = defaultdict(Counter)
    for (m, f), by in cells.items():
        for c in CASES:
            r = by[c]
            if outcome(r) == "wrong":
                et[r["task"]][error_type(r)] += 1
                et[f"{r['task']}|n{r['n']}"][error_type(r)] += 1
    out["error_types"] = {k: dict(v.most_common()) for k, v in sorted(et.items())}

    # 8. ceiling: how many object-format runs are within 5 calls of perfect
    out["near_ceiling_object"] = sorted(m for m in obj if vec(cells[(m, "object")]).sum() >= 145)

    # 9. top-model pairwise (object format), paired counts and exact p
    top = sorted(obj, key=lambda m: -vec(cells[(m, "object")]).sum())[:6]
    pairs = {}
    for a, b in itertools.combinations(top, 2):
        va, vb = vec(cells[(a, "object")]), vec(cells[(b, "object")])
        only_a, only_b = int((va & ~vb).sum()), int((vb & ~va).sum())
        pairs[f"{a} vs {b}"] = {"only_a": only_a, "only_b": only_b, "both_wrong": int((~va & ~vb).sum()),
                                "p": mcnemar(only_a, only_b)}
    out["top_pairs_object"] = pairs

    # 10. thinking runs vs integer cells (configuration bundle, not isolated thinking)
    th = {}
    for m, by in thinking.items():
        base = cells[(m, "integer")]
        g = sum(1 for c in CASES if not base[c]["correct"] and by[c]["correct"])
        l = sum(1 for c in CASES if base[c]["correct"] and not by[c]["correct"])
        toks = [((by[c].get("response") or {}).get("usage") or {}).get("completion_tokens") for c in CASES]
        toks = [t for t in toks if isinstance(t, int)]
        th[m] = {"integer": int(vec(base).sum()), "thinking": int(vec(by).sum()), "gain": g, "loss": l,
                 "p": mcnemar(g, l), "median_completion_tokens": float(np.median(toks)) if toks else None,
                 "by_size_thinking_of_30": [int(sum(by[(t, n, lb, s)]["correct"] for t in TASKS for lb in (False, True) for s in range(5))) for n in SIZES],
                 "by_size_integer_of_30": [int(sum(base[(t, n, lb, s)]["correct"] for t in TASKS for lb in (False, True) for s in range(5))) for n in SIZES]}
    out["thinking_bundle"] = th

    # 12. where the answer object sits inside its frame vs. which way the answer misses.
    # Object positions are regenerated from the seeded scene (no model data involved).
    from runner.round2 import object_xy
    xy = {(t, n, s): object_xy(t, n, s) for t in ("moving_dot", "tile_probe") for n in SIZES for s in range(5)}
    third = lambda x: "left" if x < 1 / 3 else "right" if x > 0.67 else "middle"
    edge = defaultdict(lambda: {"calls": 0, "plus1": 0, "minus1": 0, "correct": 0})
    for (m, f), by in cells.items():
        if f != "object":
            continue
        for c in CASES:
            t, n, lb, s = c
            if t == "count_events":
                continue
            r = by[c]
            cell = edge[f"{t}|labels_{'on' if lb else 'off'}|{third(xy[(t, n, s)][0])}"]
            cell["calls"] += 1
            cell["correct"] += bool(r["correct"])
            v = strict_value(r.get("raw_answer", ""), True) if r.get("finish_reason") == "stop" else None
            if v is not None:
                cell["plus1"] += v == r["truth"] + 1
                cell["minus1"] += v == r["truth"] - 1
    out["edge_effect_object"] = {k: {**v, "plus1_rate": round(v["plus1"] / v["calls"], 3),
                                     "minus1_rate": round(v["minus1"] / v["calls"], 3)}
                                 for k, v in sorted(edge.items())}
    out["edge_scene_counts"] = Counter(f"{t}|{third(p[0])}" for (t, _, _), p in sorted(xy.items()))

    # 11. usage per call (for cost estimates of the next round)
    usage = {}
    for (m, f), by in sorted(cells.items()):
        ins, outs = [], []
        for c in CASES:
            u = (by[c].get("response") or {}).get("usage") or {}
            i = u.get("prompt_tokens", u.get("input_tokens"))
            o = u.get("completion_tokens", u.get("output_tokens"))
            if isinstance(i, int):
                ins.append(i)
            if isinstance(o, int):
                outs.append(o)
        usage[f"{m}|{f}"] = {"mean_input": round(float(np.mean(ins)), 1) if ins else None,
                             "mean_output": round(float(np.mean(outs)), 2) if outs else None,
                             "n_usage": len(ins)}
    out["usage_per_call"] = usage

    (ROOT / "analysis/round2_review.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(cells), "strict_mismatches": len(mismatches),
                      "hard_items": len(hard)}))
    return out


if __name__ == "__main__":
    main()
