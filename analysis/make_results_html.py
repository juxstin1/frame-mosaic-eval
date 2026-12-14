"""Build docs/results.html from analysis/run_index.json and the saved sweep JSONL files.

    python -B -m analysis.make_results_html

Offline; makes no model calls. Which run fills which cell comes only from the index:
table_cells for the direct-answer table, and index runs that requested reasoning (or whose
records say thinking cannot be disabled) for the thinking-on table. Every number on the page
is recomputed here from the JSONL records and checked against the index. The build stops,
writing nothing, if a selected file changed since indexing or a recount disagrees with it.
"""
import collections
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "analysis/run_index.json"
OUT = ROOT / "docs/results.html"
FORMATS = ("integer", "object")
FORMAT_NAME = {"integer": "Bare integer", "object": '{"answer": N} wrapper', "unspecified": "no schema"}
FINISH = {"end_turn": "stop", "max_tokens": "length"}  # Anthropic stop_reason -> finish_reason
BLOCKED = {"refusal", "content_filter"}
E = html.escape


def case(r):
    return r["task"], r["n"], r["labels"], r["seq_index"]


def read_jsonl(path):
    data = path.read_bytes()
    text = data.decode("utf-8")
    lines = text.splitlines()
    trailing = bool(text) and not text.endswith("\n")
    if trailing:
        lines = lines[:-1]  # a line still being written is not a record
    return hashlib.sha256(data).hexdigest(), [json.loads(x) for x in lines if x.strip()], trailing


def schema_type(r):
    rf = r.get("response_format") or {}
    schema = rf.get("schema") or (rf.get("json_schema") or {}).get("schema")
    return schema["type"] if schema else "unspecified"


def reply(r):
    resp = r["response"]
    if "choices" in resp:
        choice = resp["choices"][0]
        return choice["message"].get("content") or "", choice["finish_reason"]
    text = "".join(b["text"] for b in resp["content"] if b["type"] == "text")
    return text, FINISH.get(resp["stop_reason"], resp["stop_reason"])


def parse(raw, fmt):
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    if fmt == "object":
        value = value["answer"] if type(value) is dict and list(value) == ["answer"] else None
    return value if type(value) is int else None


def reasoned(r):
    resp, usage = r["response"], r["response"].get("usage") or {}
    if "choices" in resp:
        tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        return bool(resp["choices"][0]["message"].get("reasoning_content")) or tokens > 0
    tokens = (usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0
    return tokens > 0 or any(b["type"] in ("thinking", "redacted_thinking") for b in resp["content"])


def flat(options, prefix=""):
    out = []
    for k, v in (options or {}).items():
        out += flat(v, f"{prefix}{k}.") if isinstance(v, dict) else [f"{prefix}{k}={v}"]
    return out


def provider(folder):
    p = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    if p.get("claude_endpoint"):
        return "Anthropic API", p
    if p.get("server"):
        return "Local llama.cpp", p
    owners = {c.get("owned_by") for c in (p.get("provider_catalog") or {}).values() if isinstance(c, dict)}
    if owners == {"deepinfra"}:
        return "DeepInfra", p
    if folder.name.startswith("deepinfra_"):
        return "DeepInfra", p | {"_provider_from_folder": True}
    return "not recorded", p


def summarize(run, reference, problems):
    path = ROOT / run["path"]
    sha, rows, trailing = read_jsonl(path)
    s = {"run": run, "path": run["path"], "alias": run["model_alias"], "stale": sha != run["jsonl_sha256"]}
    s["provider"], protocol = provider(path.parent)
    s["provider_from_folder"] = protocol.get("_provider_from_folder", False)
    if s["stale"]:
        return s
    ok = [r for r in rows if "error" not in r]
    errors = []
    for r in rows:
        if "error" in r:
            e = r["error"]
            e = json.loads(e) if isinstance(e, str) and e.startswith("{") else e
            errors.append(" ".join(str(x) for x in (e.get("type"), e.get("http_status")) if x) if isinstance(e, dict) else str(e))
    fmts = {schema_type(r) for r in rows}
    s.update(records=len(rows), unique=len({case(r) for r in rows}), errors=errors, trailing=trailing,
             expected=run["expected_cases"], formats=fmts, fmt=next(iter(fmts)) if len(fmts) == 1 else "mixed",
             caps={r["max_tokens"] for r in rows}, temps={r.get("temperature") for r in rows},
             models=sorted({r["model"] for r in rows}),
             options=sorted({json.dumps(r.get("request_options"), sort_keys=True) for r in rows}),
             deviations=list(dict.fromkeys(d for r in rows for d in r.get("deviations") or [])),
             server_thinking=(protocol.get("server") or {}).get("thinking"))
    s["answered"] = len(ok)
    s["correct"] = s["cutoffs"] = s["blocked"] = s["blocked_correct"] = s["invalid"] = s["reasoning"] = 0
    s["block_kinds"], s["input_mismatch"], s["model_mismatch"] = collections.Counter(), 0, 0
    for r in ok:
        raw, finish = reply(r)
        value = parse(raw, s["fmt"])
        valid = value is not None and finish == "stop"
        correct = valid and value == r["truth"]
        if (raw, finish, valid, correct) != (r["raw_answer"], r["finish_reason"], r["single_integer"], r["correct"]):
            problems.append(f"{run['path']} {case(r)}: recount disagrees with the saved record")
        s["correct"] += correct
        s["invalid"] += not valid
        s["cutoffs"] += finish == "length"
        s["reasoning"] += reasoned(r)
        s["model_mismatch"] += r["response"].get("model") != r["model"]
        if finish in BLOCKED:
            s["blocked"] += 1
            s["blocked_correct"] += parse(raw, s["fmt"]) == r["truth"]
            details = r["response"].get("stop_details") or {}
            s["block_kinds"][f"{finish}" + (f", {details['category']}" if details.get("category") else "")] += 1
        ref = reference.get(case(r))
        s["input_mismatch"] += ref is None or any(r[f] != ref[f] for f in ("image_sha256", "prompt", "truth", "condition"))
    s["complete"] = (s["records"] == s["unique"] == s["expected"]) and not errors and not trailing
    recount = {"records": s["records"], "unique_cases": s["unique"], "correct": s["correct"], "cutoffs": s["cutoffs"],
               "invalid_answers": s["invalid"], "request_errors": len(errors), "trailing_partial_record": trailing}
    for k, v in recount.items():
        if run.get(k) != v:
            problems.append(f"{run['path']}: {k} recounted {v}, index says {run.get(k)}")
    return s


def off_requested(s):
    opts = [json.loads(o) or {} for o in s["options"]]
    return any(o.get("reasoning_effort") == "none" or (o.get("thinking") or {}).get("type") == "disabled"
               for o in opts) or s["server_thinking"] is False


def thinking_mode(s):
    # A changed file can't be read for settings, so fall back to the index's recorded options.
    opts = [json.loads(o) or {} for o in s["options"]] if not s["stale"] else [s["run"].get("requested_options") or {}]
    return any(o.get("reasoning_effort") not in (None, "none") for o in opts) or \
        any("thinking cannot be disabled" in d for d in s.get("deviations", []))


def setting(s):
    parts = sorted({p for o in s["options"] for p in flat(json.loads(o))})
    if s["server_thinking"] is False:
        parts.append("server thinking=false")
    return ", ".join(parts) or "none sent"


def notes(s, cap_mode, reasoning_note=True):
    """Row notes for one run; each is derived from the records or the index."""
    if s["stale"]:
        return ["file changed after the index snapshot (hash differs); re-index before scoring"]
    out = []
    if not s["complete"]:
        why = f"; stopped on request error ({', '.join(s['errors'])})" if s["errors"] else ""
        out.append(f"partial run: {s['unique']} of {s['expected']} cases recorded{why}; not scored out of {s['expected']}")
    if s.get("provider_from_folder"):
        out.append("provider taken from the folder name: this run's protocol.json records none")
    if s["reasoning"] and reasoning_note:
        out.append(f"reasoning returned on {s['reasoning']}/{s['answered']} calls"
                   + (f" despite {setting(s)}" if off_requested(s) else f" (requested: {setting(s)})"))
    if s["temps"] == {None}:
        why = next((d for d in s["deviations"] if d.startswith("temperature")), "")
        out.append(f"no temperature set (null in all {s['records']} records)" + (f": runner says “{why}”" if why else ""))
    if s["caps"] != {cap_mode}:
        out.append(f"different cap: {', '.join(map(str, sorted(s['caps'])))} tokens (most runs in this table: {cap_mode})")
    for d in s["deviations"]:
        if "thinking cannot be disabled" in d:
            out.append(f"runner: “{d}”")
    if s["blocked"]:
        kinds = "; ".join(f"{k}: {v}" for k, v in s["block_kinds"].items())
        out.append(f"{s['blocked']} answers blocked by the provider ({kinds}), counted wrong; "
                   f"{s['blocked_correct']} of them held the correct answer")
    other = s["invalid"] - s["cutoffs"] - s["blocked"]
    if other:
        out.append(f"{other} invalid answers that were not cutoffs or blocks, counted wrong")
    if s["model_mismatch"]:
        out.append(f"response reported a different model ID on {s['model_mismatch']} calls")
    if s["input_mismatch"]:
        out.append(f"{s['input_mismatch']} records differ from the reference inputs")
    return out


def pct(k, n):
    return f"{k / n:.1%}"


def score_cells(s, kind):
    if kind == "none":
        return '<td class="na" colspan="3">no run in the index</td>'
    if s["stale"]:
        return '<td class="na" colspan="3">file changed since index</td>'
    if kind == "partial":
        return f'<td class="na" colspan="3">partial: {s["unique"]} of {s["expected"]} recorded</td>'
    return (f'<td class="num"><b>{s["correct"]}</b>/{s["expected"]} <span class="pct">{pct(s["correct"], s["expected"])}</span></td>'
            f'<td class="num">{s["cutoffs"]}</td><td class="num">{s["blocked"]}</td>')


def notes_html(per_format):
    """per_format: list of (label or None, [notes]); notes shared by every format are merged."""
    lists = [n for _, n in per_format]
    shared = [n for n in lists[0] if all(n in other for other in lists[1:])] if len(lists) > 1 else []
    items = [f"<li>{'Both formats: ' if len(lists) > 1 else ''}{E(n)}</li>" for n in shared]
    for label, ns in per_format:
        items += [f"<li>{E(label + ': ') if label else ''}{E(n)}</li>" for n in ns if n not in shared]
    return f"<ul>{''.join(items)}</ul>" if items else ""


def bar_path(x, y, w, h, r=4):
    r = min(r, w, h / 2)
    return f"M{x:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}a{r},{r} 0 0 1 {-r},{r}h{-(w - r):.1f}z"


def chart(rows, total):
    label_w, plot_w, band, bar, gap, top = 250, 600, 32, 11, 2, 8
    height = top + band * len(rows) + 28
    x = lambda v: label_w + v / total * plot_w
    out = [f'<svg class="chart" viewBox="0 0 {label_w + plot_w + 24} {height}" role="img" '
           f'aria-label="Correct answers out of {total} per model, bare integer and wrapper formats">']
    for t in range(0, total + 1, 25):
        out.append(f'<line class="{"base" if t == 0 else "grid"}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{height - 22}"/>'
                   f'<text class="tick" x="{x(t):.1f}" y="{height - 6}" text-anchor="middle">{t}</text>')
    for i, (name, cells) in enumerate(rows):
        y0 = top + i * band + (band - 2 * bar - gap) / 2
        out.append(f'<text class="mlabel" x="{label_w - 10}" y="{y0 + bar + gap / 2 + 4:.1f}" text-anchor="end">{E(name)}</text>')
        for j, fmt in enumerate(FORMATS):
            kind, s = cells[fmt]
            y = y0 + j * (bar + gap)
            tip = f"{name} · {FORMAT_NAME[fmt]}: "
            if kind == "score" and not s["stale"]:
                tip += f"{s['correct']}/{total} correct, {s['cutoffs']} cutoffs, {s['blocked']} blocked"
                w = x(s["correct"]) - label_w
                mark = f'<path class="s{j + 1}" d="{bar_path(label_w, y, w, bar)}"/>' if w > 0 else \
                    f'<text class="zero" x="{label_w + 4}" y="{y + bar - 2}">0</text>'
            else:
                text = {"none": "no run", "partial": f"partial: {s['unique'] if s else 0} of {total} recorded, not scored"}.get(kind, "")
                text = "file changed since index" if s and s["stale"] else text
                tip += text
                mark = f'<text class="gapnote" x="{label_w + 4}" y="{y + bar - 2}">{E(text)}</text>'
            out.append(f'<g class="lane"><title>{E(tip)}</title><rect class="hit" x="0" y="{y - 1}" '
                       f'width="{label_w + plot_w}" height="{bar + 2}"/>{mark}</g>')
    out.append("</svg>")
    return "".join(out)


def main():
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    _, ref_rows, _ = read_jsonl(ROOT / index["reference_path"])
    reference = {case(r): r for r in ref_rows if "error" not in r}
    problems = []
    runs = {r["path"]: summarize(r, reference, problems) for r in index["runs"]}

    # Direct table: index table_cells, one row per model in index order.
    cells = {}
    for c in index["table_cells"]:
        cells.setdefault(c["model_alias"], {})[c["answer_format"]] = c
    direct, moved, shown = [], [], set()
    for alias, by_fmt in cells.items():
        row = {}
        for fmt in FORMATS:
            c = by_fmt.get(fmt)
            if c is None:
                row[fmt] = ("none", None)
                continue
            path = c["selected_path"] or c["candidate_path"]
            s = runs.get(path)
            if s is None:
                problems.append(f"{alias}/{fmt}: {path} is not among the index runs")
                continue
            if c["selected_path"]:
                if s["stale"]:
                    problems.append(f"{path}: selected file changed since the index snapshot; re-index")
                    continue
                if not (s["complete"] and s["run"]["selected_for_main_table"] and s["fmt"] == fmt
                        and s["caps"] == {c["requested_max_tokens"]}):
                    problems.append(f"{path}: selected cell is not a complete {fmt} run at cap {c['requested_max_tokens']}")
                row[fmt] = ("score", s)
            else:
                row[fmt] = ("partial", s)
        if any(s and thinking_mode(s) for _, s in row.values()):
            moved.append((alias, row))
        else:
            direct.append((alias, row))
            shown.update(s["path"] for _, s in row.values() if s)
    thinking = [s for s in runs.values() if s["path"] not in shown and thinking_mode(s)]
    shown.update(s["path"] for s in thinking)

    if problems:
        print("Not writing docs/results.html:", *problems, sep="\n  ", file=sys.stderr)
        sys.exit(1)

    expected = {r["expected_cases"] for r in index["runs"]}
    if len(expected) != 1:
        sys.exit(f"Not writing docs/results.html: index runs disagree on expected_cases {sorted(expected)}")
    total = expected.pop()
    direct_caps = collections.Counter(c for _, row in direct for kind, s in row.values() if kind == "score" for c in s["caps"])
    direct_cap = direct_caps.most_common(1)[0][0]
    think_caps = collections.Counter(c for s in thinking if not s["stale"] for c in s["caps"])
    think_cap = think_caps.most_common(1)[0][0]

    def name(row):
        models = sorted({m for _, s in row.values() if s and not s["stale"] for m in s["models"]})
        return " / ".join(models)

    # Direct table rows.
    body = []
    for alias, row in direct:
        provs = sorted({s["provider"] for _, s in row.values() if s})
        sets = list(dict.fromkeys(setting(s) for _, s in row.values() if s and not s["stale"]))
        per = [(FORMAT_NAME[f] if len(row) > 1 else None, notes(s, direct_cap) if s else []) for f, (_, s) in row.items()]
        others = [r for r in runs.values() if r["alias"] == alias and r["path"] not in shown]
        if others:
            n = len(others)
            per.append((None, [f"{n} other attempt{'s' if n > 1 else ''} for this model listed under Other attempts, not merged"]))
        body.append(f'<tr><th scope="row"><span class="mid">{E(name(row))}</span><span class="alias">{E(alias)}</span></th>'
                    f'<td>{E(", ".join(provs))}</td><td><code class="nowrap">{"</code><br><code class=nowrap>".join(map(E, sets))}</code></td>'
                    + "".join(score_cells(s, k) for k, s in row.values()) + f'<td class="notes">{notes_html(per)}</td></tr>')
    moved_note = "".join(
        f"<p class=\"meta\"><code>{E(alias)}</code> ({E(name(row))}) is in the thinking-on table, not here: "
        + E("; ".join(dict.fromkeys(d for _, s in row.values() if s for d in s["deviations"] if "thinking" in d)))
        + ".</p>" for alias, row in moved)

    # Thinking table rows: one per run, grouped by model in index order.
    order = list(dict.fromkeys(r["model_alias"] for r in index["runs"]))
    thinking.sort(key=lambda s: order.index(s["alias"]))
    tbody = []
    for s in thinking:
        if s["stale"]:
            tbody.append(f'<tr><th scope="row"><span class="alias">{E(s["alias"])}</span></th><td>{E(s["provider"])}</td>'
                         f'<td colspan="7" class="na">{E(s["path"])}</td><td class="notes">{notes_html([(None, notes(s, think_cap))])}</td></tr>')
            continue
        kind = "score" if s["complete"] else "partial"
        tbody.append(f'<tr><th scope="row"><span class="mid">{E(" / ".join(s["models"]))}</span><span class="alias">{E(s["alias"])}</span></th>'
                     f'<td>{E(s["provider"])}</td><td>{E(FORMAT_NAME.get(s["fmt"]) or s["fmt"])}</td>'
                     f'<td class="num">{", ".join(map(str, sorted(s["caps"])))}</td><td><code class="nowrap">{E(setting(s))}</code></td>'
                     + score_cells(s, kind) + f'<td class="num">{s["reasoning"]}/{s["answered"]}</td>'
                     f'<td class="notes">{notes_html([(None, notes(s, think_cap, reasoning_note=False))])}</td></tr>')

    # Every other index run, and result files the index does not cover.
    audit = []
    for s in runs.values():
        if s["path"] in shown:
            continue
        r = s["run"]
        counts = "file changed since index" if s["stale"] else (
            f"{s['unique']} of {s['expected']} recorded; {s['correct']} correct of those; "
            f"{len(s['errors'])} request error{'' if len(s['errors']) == 1 else 's'}")
        fmt = "" if s["stale"] else FORMAT_NAME.get(s["fmt"]) or s["fmt"]
        audit.append(f'<tr><td><code class="nowrap">{E(s["alias"])}</code></td><td>{E(fmt)}</td><td>{E(r["status"])}</td>'
                     f'<td>{E(counts)}</td><td><code class="path">{E(s["path"])}</code></td>'
                     f'<td class="notes">{E(" ".join([r["selection_reason"]] + r.get("notes", [])))}</td></tr>')
    indexed = set(runs) | {d["path"] for d in index.get("separate_diagnostics", [])} | {index["reference_path"]}
    uncovered = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*.jsonl")
                       if p.relative_to(ROOT).as_posix() not in indexed)
    diagnostics = "".join(f"<li><code>{E(d['path'])}</code>: {E(d['purpose'])}</li>" for d in index.get("separate_diagnostics", []))

    chart_rows = [(name(row).split(" / ")[0].split("/")[-1], row) for _, row in direct]
    verified = sum(not s["stale"] for s in runs.values())
    page = TEMPLATE.format(
        scope=E(index["scope"]), updated=E(index.get("updated_utc") or index["created_utc"]),
        n_models=len(direct), n_think=len(thinking), n_runs=len(runs), verified=verified, total=total, direct_cap=direct_cap, think_cap=think_cap,
        policy="".join(f"<li>{E(p)}</li>" for p in index["selection_policy"]),
        chart=chart(chart_rows, total), direct="".join(body), moved=moved_note, thinking="".join(tbody),
        audit="".join(audit), diagnostics=diagnostics,
        uncovered="".join(f"<li><code>{E(p)}</code></li>" for p in uncovered),
        n_uncovered=len(uncovered), int_name=E(FORMAT_NAME["integer"]), obj_name=E(FORMAT_NAME["object"]))
    OUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT).as_posix()}: {len(direct)} direct models, {len(thinking)} thinking runs, "
          f"{len(audit)} other attempts, {len(uncovered)} result files outside the index; "
          f"{verified}/{len(runs)} index runs hash-verified and recounted")
    for s in runs.values():
        if s["stale"]:
            print(f"  changed since index, not scored: {s['path']}")


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Frame Mosaic: matched-768 results</title>
<style>
:root {{
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10); --chip: #f0efec;
  --series-1: #2a78d6; --series-2: #eb6834;
}}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) {{
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10); --chip: #262624;
  --series-1: #3987e5; --series-2: #d95926; }} }}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10); --chip: #262624;
  --series-1: #3987e5; --series-2: #d95926; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 1280px; margin: 0 auto; padding: 40px 20px 72px; display: grid; gap: 36px; }}
section {{ display: grid; gap: 12px; min-width: 0; }}
h1 {{ font-size: clamp(1.7rem, 3.5vw, 2.4rem); line-height: 1.15; margin: 0; }}
h2 {{ font-size: 1.3rem; margin: 0; }}
p, ul {{ margin: 0; }}
.lede {{ max-width: 80ch; color: var(--ink-2); }}
.meta {{ color: var(--ink-2); font-size: 0.9rem; max-width: 90ch; }}
code {{ font: 0.85em ui-monospace, "Cascadia Mono", Consolas, monospace; background: var(--chip);
  padding: 1px 4px; border-radius: 4px; overflow-wrap: anywhere; }}
.plate {{ background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 16px; overflow-x: auto; }}
.legend {{ display: flex; gap: 20px; flex-wrap: wrap; font-size: 0.9rem; color: var(--ink-2); margin-bottom: 8px; }}
.legend span::before {{ content: ""; display: inline-block; width: 12px; height: 12px; border-radius: 3px;
  margin-right: 6px; vertical-align: -1px; background: var(--c); }}
.chart {{ display: block; width: 100%; min-width: 720px; height: auto; font-size: 12px; }}
.chart .grid {{ stroke: var(--grid); stroke-width: 1; }}
.chart .base {{ stroke: var(--axis); stroke-width: 1; }}
.chart .tick, .chart .gapnote, .chart .zero {{ fill: var(--muted); }}
.chart .gapnote {{ font-style: italic; }}
.chart .zero {{ fill: var(--ink-2); font-weight: 600; }}
.chart .mlabel {{ fill: var(--ink-2); }}
.chart .s1 {{ fill: var(--series-1); }} .chart .s2 {{ fill: var(--series-2); }}
.chart .hit {{ fill: transparent; }}
.chart .lane:hover .hit {{ fill: var(--grid); opacity: 0.5; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; }}
th, td {{ text-align: left; vertical-align: top; padding: 7px 10px; border-bottom: 1px solid var(--grid); }}
thead th {{ color: var(--ink-2); font-weight: 600; border-bottom: 1px solid var(--axis); white-space: nowrap; }}
thead tr.group th {{ border-bottom: none; padding-bottom: 0; }}
thead tr.group th.fmt {{ text-align: center; border-bottom: 2px solid var(--c); }}
tbody th {{ font-weight: 600; min-width: 180px; }}
.mid {{ display: block; overflow-wrap: anywhere; }}
.alias {{ display: block; color: var(--muted); font-weight: 400; font: 0.8rem ui-monospace, Consolas, monospace; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.pct {{ display: block; color: var(--muted); font-size: 0.8rem; }}
.na {{ color: var(--muted); font-style: italic; text-align: center; }}
.notes {{ color: var(--ink-2); min-width: 280px; max-width: 520px; }}
.notes ul {{ padding-left: 1.1em; display: grid; gap: 3px; }}
.nowrap {{ white-space: nowrap; }}
details summary {{ cursor: pointer; font-weight: 600; }}
.cols {{ columns: 2 360px; font-size: 0.85rem; padding-left: 1.1em; }}
</style>
</head>
<body>
<main>
<section>
  <h1>Frame Mosaic: matched 768&nbsp;&times;&nbsp;768 results</h1>
  <p class="lede">{n_models} models in the direct-answer table and {n_think} runs in the thinking-on table, all on the same
  {total} matched cases. Direct answers are scored in two answer formats. Cutoffs, invalid answers and
  provider blocks count as wrong in the {total}-case denominator. Partial runs are shown as partial and never merged into a {total}.</p>
  <p class="meta">Scope (from the run index): {scope} Index updated {updated}. {verified} of {n_runs} indexed runs
  hash-verified and recounted from their JSONL records by <code>analysis/make_results_html.py</code>.</p>
</section>

<section>
  <h2>Correct answers by format</h2>
  <div class="plate">
    <div class="legend"><span style="--c: var(--series-1)">{int_name}</span><span style="--c: var(--series-2)">{obj_name}</span></div>
    {chart}
  </div>
  <p class="meta">Correct out of {total}, direct-answer runs only. Hover a bar for counts. Rows with no bar carry a label saying why.</p>
</section>

<section>
  <h2>Direct answers (no thinking requested)</h2>
  <p class="meta">One complete run per model and format, chosen by the index's <code>table_cells</code>. Output cap {direct_cap} tokens
  unless a note says otherwise. Blocked = the provider stopped the answer (for example Anthropic <code>stop_reason: refusal</code>).</p>
  <div class="plate"><table>
    <thead>
      <tr class="group"><th></th><th></th><th></th><th class="fmt" colspan="3" style="--c: var(--series-1)">{int_name}</th>
        <th class="fmt" colspan="3" style="--c: var(--series-2)">{obj_name}</th><th></th></tr>
      <tr><th>Model</th><th>Provider</th><th>Requested reasoning setting</th>
        <th class="num">Correct</th><th class="num">Cutoffs</th><th class="num">Blocked</th>
        <th class="num">Correct</th><th class="num">Cutoffs</th><th class="num">Blocked</th><th>Notes</th></tr>
    </thead>
    <tbody>{direct}</tbody>
  </table></div>
  {moved}
</section>

<section>
  <h2>Thinking on</h2>
  <p class="meta">One row per run: index runs that requested reasoning, or whose records say thinking cannot be disabled.
  Most runs here have a {think_cap}-token cap, which covers reasoning plus answer. Reasoning returned counts calls with
  reasoning text, reasoning-token counts or thinking blocks in the response; it does not observe internal computation.</p>
  <div class="plate"><table>
    <thead><tr><th>Model</th><th>Provider</th><th>Format</th><th class="num">Cap</th><th>Requested reasoning setting</th>
      <th class="num">Correct</th><th class="num">Cutoffs</th><th class="num">Blocked</th><th class="num">Reasoning returned</th><th>Notes</th></tr></thead>
    <tbody>{thinking}</tbody>
  </table></div>
</section>

<section>
  <h2>Other attempts</h2>
  <p class="meta">Indexed runs not used in either table: failed or partial attempts and superseded runs. Listed for audit, never pooled.</p>
  <div class="plate"><table>
    <thead><tr><th>Model</th><th>Format</th><th>Index status</th><th>Records</th><th>File</th><th>Index reason and notes</th></tr></thead>
    <tbody>{audit}</tbody>
  </table></div>
</section>

<section>
  <h2>Selection rules (from the run index)</h2>
  <ul class="meta">{policy}</ul>
  <p class="meta">Separate diagnostics in the index, not scored here:</p>
  <ul class="meta">{diagnostics}</ul>
  <details><summary>{n_uncovered} result files under results/ that the index does not cover</summary>
    <ul class="cols">{uncovered}</ul></details>
</section>

<section>
  <h2>Rebuild</h2>
  <p class="meta"><code>python -B -m analysis.make_results_html</code> reads <code>analysis/run_index.json</code> and the JSONL files it
  names, makes no model calls, and rewrites this page. It refuses to write if a selected file changed after indexing or a recount
  disagrees with the index.</p>
</section>
</main>
</body>
</html>
"""

if __name__ == "__main__":
    main()
