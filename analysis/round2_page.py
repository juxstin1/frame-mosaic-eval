"""Build docs/round2_results.html from the saved round-2 summaries. No model calls, no network.

Run: python -B -m analysis.round2_page
Reads the summary JSON files the round-2 analyses write (run them first), the replicate folders
and the run index's selected original runs, and the token counts saved in every round-2 record.
Writes results/round2_replicate_v1/replicate_summary.json on the way. Same look as docs/results.html.
"""
from html import escape as E
import json
from pathlib import Path

from analysis.probes import answer
from analysis.probes_hard import binom_tail, load as load_hard
from analysis.round2_review import holm, mcnemar, strict_value
from runner.round2 import PRICES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/round2_results.html"
R = ROOT / "results"
CLAUDE = ("opus55", "sonnet55", "haiku55")
ALL = ("opus55", "sonnet55", "haiku55", "kimi", "qwen4max", "qwen35", "hy4", "nemotron", "inkling2m")
HARD_PROBES = {"hex_lookalike": "Reading look-alike codes", "fill_hex": "Matching a colour code",
               "fill_hex_stroop": "Same, with lying labels", "ball_hex": "Ball with a given colour",
               "white_jnd": "Spotting pure white"}
HARD_MAX = {"hex_lookalike": 90, "fill_hex": 90, "fill_hex_stroop": 90, "ball_hex": 90, "white_jnd": 72}
LEVEL_TEXT = {"px12": "12 px", "px10": "10 px", "px08": "8 px", "px06": "6 px", "px05": "5 px",
              "de12": "12", "de10": "10", "de06": "6", "de04": "4", "de03": "3", "de02": "2", "de01": "1",
              "de005": "0.5"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_ids():
    ids = {}
    for p in sorted(R.glob("round2_*/protocol.json")):
        ids.update(load(p).get("models", {}))
    return ids


def name_cell(alias, ids):
    return f'<th scope="row"><span class="mid">{E(ids.get(alias, alias))}</span><span class="alias">{E(alias)}</span></th>'


def num(k, n=None, bold=True):
    inner = f"<b>{k}</b>" if bold else str(k)
    return f'<td class="num">{inner}{f"/{n}" if n else ""}</td>'


def p_text(p):
    if p < 0.0001:
        return f"{p:.0e}".replace("e-0", "e-")
    return f"{p:.2g}" if p < 0.01 else f"{p:.2f}"


def bar_path(x, y, w, h, r=4):
    r = min(r, w, h / 2)
    return f"M{x:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}a{r},{r} 0 0 1 {-r},{r}h{-(w - r):.1f}z"


def bars(rows, total, step, label, ref=None, series=None, legend=None):
    """Horizontal bars from one baseline. rows: [(name, [values...], tooltip)]; one bar per series."""
    nser = len(rows[0][1])
    label_w, plot_w, bar, gap, top = 210, 620, 12, 2, 8
    band = max(28, nser * (bar + gap) + 14)
    height = top + band * len(rows) + 28
    x = lambda v: label_w + v / total * plot_w
    out = [f'<svg class="chart" viewBox="0 0 {label_w + plot_w + 40} {height}" role="img" aria-label="{E(label)}">']
    t = 0
    while t <= total:
        out.append(f'<line class="{"base" if t == 0 else "grid"}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" '
                   f'y2="{height - 22}"/><text class="tick" x="{x(t):.1f}" y="{height - 6}" text-anchor="middle">{t}</text>')
        t += step
    if ref is not None:
        rv, rname = ref
        out.append(f'<line class="ref" x1="{x(rv):.1f}" x2="{x(rv):.1f}" y1="{top - 2}" y2="{height - 22}"/>'
                   f'<text class="reflabel" x="{x(rv) + 4:.1f}" y="{height - 24}">{E(rname)}</text>')
    for i, (name, values, tip) in enumerate(rows):
        y0 = top + i * band + (band - nser * bar - (nser - 1) * gap) / 2
        out.append(f'<g class="lane"><title>{E(tip)}</title><rect class="hit" x="0" y="{top + i * band}" '
                   f'width="{label_w + plot_w + 40}" height="{band}"/>')
        out.append(f'<text class="mlabel" x="{label_w - 10}" y="{y0 + (nser * bar + (nser - 1) * gap) / 2 + 4:.1f}" '
                   f'text-anchor="end">{E(name)}</text>')
        for j, v in enumerate(values):
            y = y0 + j * (bar + gap)
            w = x(v) - label_w
            cls = (series or ["s1", "s2"])[j]
            if w > 0:
                out.append(f'<path class="{cls}" d="{bar_path(label_w, y, w, bar)}"/>')
            out.append(f'<text class="val" x="{x(v) + 5:.1f}" y="{y + bar - 2}">{v}</text>')
        out.append("</g>")
    out.append("</svg>")
    leg = ""
    if legend:
        leg = '<div class="legend">' + "".join(f'<span style="--c: var(--series-{k + 1})">{E(t)}</span>'
                                               for k, t in enumerate(legend)) + "</div>"
    return leg + "".join(out)


def replicate_summary():
    idx = load(ROOT / "analysis/run_index.json")
    sel = {c["model_alias"]: c["selected_path"] for c in idx["table_cells"]
           if c["answer_format"] == "object" and c["status"] == "selected"}
    rows = {}
    for m in ALL:
        new = R / ("round2_replicate_v1" if m in CLAUDE else "round2_replicate_v1b") / f"{m}_sweep.jsonl"
        a = {(r["task"], r["n"], r["labels"], r["seq_index"]): r for r in map(json.loads, open(ROOT / sel[m], encoding="utf-8"))}
        b = {(r["task"], r["n"], r["labels"], r["seq_index"]): r for r in map(json.loads, open(new, encoding="utf-8"))}
        keys = sorted(set(a) & set(b))
        ans = lambda r: None if "error" in r else strict_value(r.get("raw_answer", ""), True)
        g = sum(bool(b[k].get("correct")) and not a[k].get("correct") for k in keys)
        lost = sum(bool(a[k].get("correct")) and not b[k].get("correct") for k in keys)
        rows[m] = {"original": sel[m], "replicate": new.relative_to(ROOT).as_posix(), "cases": len(keys),
                   "answers_changed": sum(ans(a[k]) != ans(b[k]) for k in keys),
                   "correct_before": sum(bool(a[k].get("correct")) for k in keys),
                   "correct_now": sum(bool(b[k].get("correct")) for k in keys), "gained": g, "lost": lost,
                   "p": mcnemar(g, lost)}
    (R / "round2_replicate_v1/replicate_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def spend():
    total = {"claude": 0.0, "deepinfra": 0.0}
    for p in R.glob("round2_*/**/*_sweep.jsonl"):
        m = p.name.split("_sweep")[0]
        for line in open(p, encoding="utf-8"):
            u = (json.loads(line).get("response") or {}).get("usage") or {}
            i = u.get("input_tokens", u.get("prompt_tokens", 0))
            o = u.get("output_tokens", u.get("completion_tokens", 0))
            total["claude" if m in CLAUDE else "deepinfra"] += (i * PRICES[m][0] + o * PRICES[m][1]) / 1e6
    return total


def main():
    ids = model_ids()
    hard = load(R / "round2_hard_v1/probes_hard_summary.json")
    layout = load(R / "round2_layout_v1/round2_layout_summary_8models.json")
    easy = load(R / "round2_probes_v1/probes_summary.json")
    confirm_path = R / "round2_hard_confirm_v1/probes_hard_summary.json"
    confirm = load(confirm_path) if confirm_path.exists() else None
    rep = replicate_summary()
    cost = spend()

    # ---- hard test -----------------------------------------------------------------------
    htot = {m: sum(sum(v.values()) for v in hard["accuracy"][m].values()) for m in hard["models"]}
    horder = sorted(hard["models"], key=lambda m: -htot[m])
    lure = {m: sum(v["stroop_picked_lure"] for v in hard["stroop"][m].values()) for m in horder}
    hard_rows = [(m, [htot[m]], f"{m}: {htot[m]}/432 · " + ", ".join(
        f"{HARD_PROBES[p]} {sum(hard['accuracy'][m][p].values())}/{HARD_MAX[p]}" for p in HARD_PROBES)) for m in horder]
    hard_chart = bars(hard_rows, 432, 48, "Hard colour test: correct answers out of 432 per model",
                      ref=(48, "guessing: 48"), series=["s1"])
    lure_rows = [(m, [lure[m]], f"{m}: picked the box carrying the lying label on {lure[m]} of 90 scenes")
                 for m in horder]
    lure_chart = bars(lure_rows, 90, 10, "Lying-label scenes where the model picked the lying box, out of 90",
                      ref=(10, "by chance: 10"), series=["s2"])
    hard_table = "".join(
        f"<tr>{name_cell(m, ids)}{num(htot[m], 432)}"
        + "".join(num(sum(hard['accuracy'][m][p].values()), HARD_MAX[p], False) for p in HARD_PROBES)
        + num(lure[m], 90, False) + "</tr>" for m in horder)
    level_rows = []
    for p in HARD_PROBES:
        levels = list(hard["accuracy"][horder[0]][p])
        head = "".join(f'<th class="num">{E(LEVEL_TEXT[lv])}</th>' for lv in levels)
        body = "".join(f"<tr>{name_cell(m, ids)}" + "".join(num(hard["accuracy"][m][p][lv], None, False) for lv in levels)
                       + "</tr>" for m in horder)
        unit = "text height" if p == "hex_lookalike" else "colour gap (CIEDE2000)"
        level_rows.append(f'<h3>{E(HARD_PROBES[p])}, by {unit}, of 18</h3><div class="plate"><table><thead><tr>'
                          f'<th>Model</th>{head}</tr></thead><tbody>{body}</tbody></table></div>')
    adj = []
    for a, b in zip(horder, horder[1:]):
        key = f"{a}|{b}" if f"{a}|{b}" in hard["paired"] else f"{b}|{a}"
        d = hard["paired"][key]
        a_only = sum(v["a_only" if key.startswith(a + "|") else "b_only"] for v in d.values())
        b_only = sum(v["b_only" if key.startswith(a + "|") else "a_only"] for v in d.values())
        adj.append((a, b, a_only, b_only, mcnemar(a_only, b_only)))
    adj_holm = holm([x[4] for x in adj])
    adj_rows = "".join(f'<tr><td>{E(a)} vs {E(b)}</td><td class="num">{ga}</td><td class="num">{gb}</td>'
                       f'<td class="num">{p_text(p)}</td><td class="num">{p_text(ph)}</td></tr>'
                       for (a, b, ga, gb, p), ph in zip(adj, adj_holm))

    # ---- confirm -------------------------------------------------------------------------
    if confirm:
        st = confirm["paired"]["opus55|sonnet55"]["fill_hex_stroop"]
        ck = confirm["paired"]["opus55|sonnet55"]["fill_hex"]
        acc = confirm["accuracy"]
        runs, man, _, _ = load_hard([ROOT / d for d in confirm["run_folders"]])
        cmodels = [m for m in ALL if m in confirm["models"]]
        stroop_keys = [k for k in man if k[0].startswith("fill_hex_stroop:")]
        lying = {m: sum(acc[m]["fill_hex_stroop"].values()) for m in cmodels}
        picked = {m: sum(answer(runs[m][k]) == man[k]["lure_box"] for k in stroop_keys) for m in cmodels}
        cutoffs = {m: sum(runs[m][k].get("finish_reason") == "length" for k in stroop_keys) for m in cmodels}
        others = [m for m in cmodels if m not in CLAUDE]
        above = dict(zip(others, holm([binom_tail(lying[m], len(stroop_keys)) for m in others])))
        resisting = [m for m in others if above[m] < 0.05]
        corder = sorted(cmodels, key=lambda m: -lying[m])

        def vs_sonnet(m):
            if m == "sonnet55":
                return '<td class="num">-</td>'
            key = f"{m}|sonnet55" if f"{m}|sonnet55" in confirm["paired"] else f"sonnet55|{m}"
            d = confirm["paired"][key]["fill_hex_stroop"]
            mine, theirs = (d["a_only"], d["b_only"]) if key.startswith(m + "|") else (d["b_only"], d["a_only"])
            return f'<td class="num">{mine} vs {theirs}<span class="pct">p {p_text(d["p"])}</span></td>'

        c_rows = "".join(
            f"<tr>{name_cell(m, ids)}" + "".join(num(acc[m]["fill_hex_stroop"][lv], 72, False) for lv in ("de06", "de04", "de03"))
            + num(lying[m], 216) + num(picked[m], 216, False) + num(acc[m]["fill_hex"]["de04"], 72, False)
            + (f'<td class="num">{p_text(above[m])}</td>' if m in above else '<td class="num">-</td>')
            + vs_sonnet(m) + "</tr>" for m in corder)
        c_chart = bars([(m, [lying[m], picked[m]], f"{m}: right on {lying[m]} of 216 lying-label scenes, "
                         f"picked the lying box on {picked[m]}") for m in corder], 216, 24,
                       "Lying-label scenes, out of 216: right answers and picks of the lying box",
                       ref=(24, "chance: 24"), legend=["Right answer", "Picked the lying box"])
        verdict = ("confirmed" if st["p"] < 0.05 and st["a_only"] > st["b_only"]
                   else "reversed" if st["p"] < 0.05 else "not confirmed")
        if ck["p"] < 0.05:
            check = "so part of the gap may be about seeing colour rather than resisting the label"
        else:
            check = "no real difference, so the gap is about the labels, not about seeing colour"
        confirm_find = (f"<li><b>Follow-up on lying labels: {verdict}.</b> On 216 fresh scenes Opus 5.5 was right where "
                        f"Sonnet 5.5 was wrong {st['a_only']} times, the reverse {st['b_only']} times "
                        f"(p = {p_text(st['p'])}); Opus picked the lying box {picked['opus55']} times, Sonnet {picked['sonnet55']}.</li>")
        if others:
            best = max(others, key=lambda m: lying[m])
            if resisting:
                said = (f"{len(resisting)} of the {len(others)} other models score above chance after correction "
                        f"({', '.join(resisting)}); the best, {best}, gets {lying[best]} of 216")
            else:
                said = (f"none of the {len(others)} other models scores above chance after correction; "
                        f"the best, {best}, gets {lying[best]} of 216")
            confirm_find += (f"<li><b>The other models follow the label.</b> On the same scenes {said}, against "
                             f"Sonnet's {lying['sonnet55']}. They pick the lying box {min(picked[m] for m in others)} to "
                             f"{max(picked[m] for m in others)} times, yet without labels at gap 4 they score "
                             f"{min(acc[m]['fill_hex']['de04'] for m in others)} to {max(acc[m]['fill_hex']['de04'] for m in others)} of 72.</li>")
        reruns = [f for f in confirm["run_folders"][1:]]
        confirm_html = f"""
<section>
  <h2>Follow-up: who can ignore a lying label?</h2>
  <p class="lede">The main run hinted that Opus 5.5 ignores a wrong printed code more often than Sonnet 5.5
  (12 scenes vs 2), but that was spotted after looking, so it was tested again on 216 fresh lying-label scenes
  at the gaps where they differed, with the test written down and pushed before the run. Result:
  <b>{verdict}</b>. Opus was right on {st['a_only']} scenes where Sonnet was wrong, Sonnet on {st['b_only']}
  where Opus was wrong (exact McNemar p = {p_text(st['p'])}). On the same kind of scenes without labels (gap 4)
  they differ on {ck['a_only'] + ck['b_only']} scenes ({ck['a_only']} vs {ck['b_only']}, p = {p_text(ck['p'])}):
  {check}.</p>
  {'<p class="lede">The same scenes were then given to the other models, with the rule fixed in advance: a model resists the label at all only if its lying-label score is above chance (24 of 216), one-sided exact test, Holm-corrected over the ' + str(len(others)) + ' models.</p>' if others else ''}
  <div class="plate">{c_chart}</div>
  <div class="plate"><table><thead><tr><th>Model</th><th class="num">Lying labels, gap 6</th><th class="num">Gap 4</th>
    <th class="num">Gap 3</th><th class="num">All lying-label scenes</th><th class="num">Picked the lying box</th>
    <th class="num">No labels, gap 4 (check)</th><th class="num">Above chance: corrected p</th>
    <th class="num">Paired with Sonnet: only this right vs only Sonnet right</th></tr></thead><tbody>{c_rows}</tbody></table></div>
  {'<p class="meta">Left out: ' + ", ".join(E(m) for m in confirm.get("excluded", [])) + '. DeepInfra stopped its run twice (timeouts, after 56 and then 10 answers); the plan allowed one rerun, then leaving the model out.</p>' if confirm.get("excluded") else ''}
  <p class="meta">Calls that hit the 32-token cap count as wrong: {', '.join(f"{m} {cutoffs[m]}" for m in corder if cutoffs[m]) or 'none'}.
  288 calls per model, 72 scenes per step. Folders {', '.join(f"<code>{E(f)}</code>" for f in confirm["run_folders"])};
  plan in <code>docs/round2_plan.md</code> section 8.</p>
</section>"""
    else:
        confirm_html = confirm_find = ""

    # ---- layout ---------------------------------------------------------------------------
    lorder = sorted(layout["models"], key=lambda m: -sum(layout["cells"][m].values()))
    h1 = layout["h1_right_edge_labels_on"]
    h1_rows = [(m, [h1[m]["a_correct"], h1[m]["b_correct"]],
                f"{m}: right-edge items with labels on, {h1[m]['a_correct']}/24 without borders, {h1[m]['b_correct']}/24 with")
               for m in lorder]
    h1_chart = bars(h1_rows, 24, 4, "Right-edge items with frame labels on: correct out of 24, without and with borders",
                    legend=["Without borders", "With borders"])
    hp = layout["h1_pooled"]
    lay_rows = "".join(
        f"<tr>{name_cell(m, ids)}{num(sum(layout['cells'][m].values()), 600)}"
        f'<td class="num">{layout["cells"][m]["ts0bd0"]} → {layout["cells"][m]["ts0bd1"]}</td>'
        f'<td class="num">{layout["cells"][m]["ts1bd0"]} → {layout["cells"][m]["ts1bd1"]}</td>'
        f'<td class="num">{h1[m]["a_correct"]} → {h1[m]["b_correct"]}</td>'
        f'<td class="num">{layout["labels_with_borders"][m]["a_correct"]} → {layout["labels_with_borders"][m]["b_correct"]}'
        f'<span class="pct">Holm p {p_text(layout["labels_with_borders"][m]["p_holm"])}</span></td></tr>'
        for m in lorder)

    # ---- easy probes, replicate ------------------------------------------------------------
    etot = {m: sum(sum(v.values()) for v in easy["accuracy"][m].values()) for m in easy["models"]}
    eorder = sorted(easy["models"], key=lambda m: -etot[m])
    easy_rows = "".join(f"<tr>{name_cell(m, ids)}{num(etot[m], 360)}"
                        f"{num(easy['accuracy'][m]['ball_red']['de05'], 20, False)}"
                        f"{num(easy['accuracy'][m]['ball_hex']['de05'], 20, False)}"
                        f"{num(easy['stroop'][m]['all_levels']['stroop_picked_lure'], 60, False)}</tr>" for m in eorder)
    rorder = sorted(rep, key=lambda m: rep[m]["answers_changed"])
    rep_rows = "".join(f"<tr>{name_cell(m, ids)}{num(rep[m]['answers_changed'], 150)}"
                       f'<td class="num">{rep[m]["correct_before"]} → {rep[m]["correct_now"]}</td>'
                       f'<td class="num">{p_text(rep[m]["p"])}</td></tr>' for m in rorder)

    sonnet_haiku = next(x for x in adj if {x[0], x[1]} == {"sonnet55", "haiku55"})
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Frame Mosaic: round 2 results</title>
<style>
{STYLE}
</style>
</head>
<body>
<main>
<header>
  <h1>Frame Mosaic: round 2 results</h1>
  <p class="lede">Nine vision models, run on 13 December 2026: a layout test (do borders between tiles stop
  off-by-one mistakes?), a repeat of the original test, an easy colour test, and a hard colour test built
  after the easy one turned out too easy. Every call used the same request code, the same
  <code>{{"answer": N}}</code> format and the same 32-token cap.</p>
  <p class="meta">Spend, from the token counts saved with every answer: Claude ${cost['claude']:.2f},
  DeepInfra ${cost['deepinfra']:.2f}, total ${cost['claude'] + cost['deepinfra']:.2f} (including failed partial runs and a pilot).
  Full write-up and every deviation: <code>docs/round2_plan.md</code> sections 5 to 8. Hover a bar for its numbers;
  every chart has a table.</p>
</header>

<section>
  <h2>What we found</h2>
  <ul class="finds">
    <li><b>Borders fix the off-by-one mistakes.</b> With frame labels on, adding borders between tiles fixed
    {hp['gain']} answers on objects near a tile's right edge and broke {hp['loss']}, across 8 models
    (p = {p_text(hp['p'])}); {hp['scene_sign_test']['better_with_borders']} scenes improved and
    {hp['scene_sign_test']['worse_with_borders']} got worse.</li>
    <li><b>The hard colour test spreads the models out</b>, from {htot[horder[0]]} to {htot[horder[-1]]} out of 432.
    The clearest gap is Sonnet 5.5 over Haiku 5.5 ({sonnet_haiku[2]} scenes vs {sonnet_haiku[3]}).</li>
    <li><b>Only Opus and Sonnet resist a lying label.</b> Every other model picks the box carrying the
    wrong printed code on {min(lure[m] for m in horder if m not in ('opus55', 'sonnet55'))} to
    {max(lure[m] for m in horder if m not in ('opus55', 'sonnet55'))} of 90 scenes.</li>
    {confirm_find}
    <li><b>The easy colour test was too easy:</b> Opus and Sonnet scored 360/360, and no model fell for its trick.</li>
    <li><b>Repeat runs are stable:</b> no model's score changed by more than chance.</li>
  </ul>
</section>

<section>
  <h2>Hard colour test</h2>
  <p class="lede">Nine boxes per picture (a guess is right 1 time in 9). Five ladders, each run past the point
  where models fail: hex codes that differ by one look-alike character (8 and B, 0 and D) printed down to 5 px;
  finding the box filled with a given hex colour among near colours, down to a gap of 0.5; the same with every
  box labelled with a wrong code; finding the one ball of a given colour; and spotting pure white among
  off-whites. Targets are random colours with no brightest, middle or odd-one-out shortcut.
  18 fresh pictures per step, 432 calls per model.</p>
  <div class="plate">{hard_chart}</div>
  <div class="plate"><table><thead><tr><th>Model</th><th class="num">Total</th>
    {"".join(f'<th class="num">{E(t)}</th>' for t in HARD_PROBES.values())}
    <th class="num">Picked the lying box</th></tr></thead><tbody>{hard_table}</tbody></table></div>
  <h3>Lying labels</h3>
  <p class="lede">In the lying-label scenes every box carries a hex code that is not its own colour, and one wrong box
  carries the code the question asks for. How often each model chose that box:</p>
  <div class="plate">{lure_chart}</div>
  <h3>Which neighbours in the ranking really differ</h3>
  <p class="meta">Paired over the same 432 pictures: the scenes only the higher model got right, the scenes only the
  lower one got right, and an exact McNemar test, with Holm's correction over the 8 comparisons. Only a corrected p
  below 0.05 counts as a real difference.</p>
  <div class="plate"><table><thead><tr><th>Pair</th><th class="num">Only the higher right</th>
    <th class="num">Only the lower right</th><th class="num">p</th><th class="num">Corrected p</th></tr></thead>
    <tbody>{adj_rows}</tbody></table></div>
  <details><summary>Every step of every ladder</summary>{"".join(level_rows)}</details>
  <p class="meta">Folders <code>results/round2_hard_v1</code>, <code>_v1b</code> (DeepInfra models) and <code>_v1c</code>
  (Qwen4-Max rerun after a timeout). A 4-picture pilot (<code>results/round2_hard_pilot_v1</code>) set the steps and is
  not pooled. Opus hit the 32-token cap on 3 calls, counted wrong.</p>
</section>
{confirm_html}
<section>
  <h2>Layout test: borders and frame labels</h2>
  <p class="lede">Earlier runs suggested many off-by-one answers come from tiles with no borders, where a tile's frame
  label sits right beside the previous tile's right edge. This round showed every scene with and without borders and
  with and without labels, on fresh scenes, 600 calls per model. The main question was fixed in advance: with labels
  on, do borders fix answers about objects in the right third of their tile?</p>
  <div class="plate">{h1_chart}</div>
  <div class="plate"><table><thead><tr><th>Model</th><th class="num">Total</th>
    <th class="num">Labels off: without → with borders (of 150)</th><th class="num">Labels on: without → with borders</th>
    <th class="num">Right edge, labels on (of 24)</th><th class="num">Labels off → on, borders on</th></tr></thead>
    <tbody>{lay_rows}</tbody></table></div>
  <p class="meta">Qwen4-Max is missing: DeepInfra stopped its layout run four times (timeouts, a rate limit, a server
  error), so it is left out rather than scored on a partial run. Folders <code>results/round2_layout_v1</code> to
  <code>_v1d</code>; eight-model summary <code>round2_layout_summary_8models.json</code>.</p>
</section>

<section>
  <h2>Easy colour test</h2>
  <p class="lede">Four boxes per picture, six tests at three steps each, 360 calls per model. It turned out too easy,
  which is why the hard test exists. Most of its misses were the two ball tests at the smallest gap; in about half
  of those scenes the target was the only colour that appeared once, a shortcut found afterwards.</p>
  <div class="plate"><table><thead><tr><th>Model</th><th class="num">Total</th><th class="num">Red ball, smallest gap</th>
    <th class="num">#3A7BD5 ball, smallest gap</th><th class="num">Fell for the printed #FFFFFF</th></tr></thead>
    <tbody>{easy_rows}</tbody></table></div>
  <p class="meta">Folders <code>results/round2_probes_v1</code>, <code>_v1b</code> (Haiku rerun after a timeout) and
  <code>_v1c</code> (DeepInfra models).</p>
</section>

<section>
  <h2>Repeat of the original test</h2>
  <p class="lede">The original 150 questions, run again unchanged, against each model's original run in the published table.</p>
  <div class="plate"><table><thead><tr><th>Model</th><th class="num">Answers that changed</th>
    <th class="num">Correct: original → now</th><th class="num">p (change in score)</th></tr></thead>
    <tbody>{rep_rows}</tbody></table></div>
  <p class="meta">Claude models take no temperature setting, so their repeat is not at temperature 0. Folders
  <code>results/round2_replicate_v1</code> and <code>_v1b</code>.</p>
</section>
</main>
</body>
</html>
"""
    OUT.write_text(page, encoding="utf-8")
    print(json.dumps({"page": OUT.relative_to(ROOT).as_posix(), "bytes": len(page.encode()), "confirm": bool(confirm)}))


STYLE = """:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10); --chip: #f0efec;
  --series-1: #2a78d6; --series-2: #eb6834;
}
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10); --chip: #262624;
  --series-1: #3987e5; --series-2: #d95926; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1280px; margin: 0 auto; padding: 40px 20px 72px; display: grid; gap: 40px; }
section, header { display: grid; gap: 12px; min-width: 0; }
h1 { font-size: clamp(1.7rem, 3.5vw, 2.4rem); line-height: 1.15; margin: 0; }
h2 { font-size: 1.3rem; margin: 0; }
h3 { font-size: 1.05rem; margin: 8px 0 0; }
p, ul { margin: 0; }
.lede { max-width: 85ch; color: var(--ink-2); }
.meta { color: var(--ink-2); font-size: 0.9rem; max-width: 95ch; }
.finds { padding-left: 1.1em; display: grid; gap: 6px; max-width: 95ch; }
code { font: 0.85em ui-monospace, "Cascadia Mono", Consolas, monospace; background: var(--chip);
  padding: 1px 4px; border-radius: 4px; overflow-wrap: anywhere; }
.plate { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 16px; overflow-x: auto; }
.legend { display: flex; gap: 20px; flex-wrap: wrap; font-size: 0.9rem; color: var(--ink-2); margin-bottom: 8px; }
.legend span::before { content: ""; display: inline-block; width: 12px; height: 12px; border-radius: 3px;
  margin-right: 6px; vertical-align: -1px; background: var(--c); }
.chart { display: block; width: 100%; min-width: 720px; height: auto; font-size: 12px; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .base { stroke: var(--axis); stroke-width: 1; }
.chart .ref { stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 6 4; }
.chart .tick { fill: var(--muted); }
.chart .reflabel { fill: var(--ink-2); }
.chart .mlabel { fill: var(--ink-2); }
.chart .val { fill: var(--ink-2); font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }
.chart .s1 { fill: var(--series-1); } .chart .s2 { fill: var(--series-2); }
.chart .hit { fill: transparent; }
.chart .lane:hover .hit { fill: var(--grid); opacity: 0.5; }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
th, td { text-align: left; vertical-align: top; padding: 7px 10px; border-bottom: 1px solid var(--grid); }
thead th { color: var(--ink-2); font-weight: 600; border-bottom: 1px solid var(--axis); }
tbody th { font-weight: 600; min-width: 180px; }
.mid { display: block; overflow-wrap: anywhere; }
.alias { display: block; color: var(--muted); font-weight: 400; font: 0.8rem ui-monospace, Consolas, monospace; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
thead th.num { white-space: normal; min-width: 70px; }
.pct { display: block; color: var(--muted); font-size: 0.8rem; }
details summary { cursor: pointer; font-weight: 600; }
details[open] { display: grid; gap: 10px; }"""


if __name__ == "__main__":
    main()
