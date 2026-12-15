"""Recompute the paper evidence from saved responses; no inference or network calls.

All new intervals and contrasts are retrospective unless explicitly labelled otherwise.
Run via: python -B -m analysis.paper_site
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np

from analysis import probes, probes_hard, round2_layout as layout, round2_review as review

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261214
BOOTSTRAPS = 10000
PANEL = ['opus55', 'sonnet55', 'haiku55', 'kimi', 'qwen4max', 'qwen35', 'hy4', 'nemotron', 'inkling2m']
NAMES = {'opus55': 'Opus 5.5', 'sonnet55': 'Sonnet 5.5', 'haiku55': 'Haiku 5.5',
         'kimi': 'Kimi K3.1 Pro', 'qwen4max': 'Qwen4-Max', 'qwen35': 'Qwen3.5-397B',
         'hy4': 'Hy4', 'nemotron': 'Nemotron 3.5 VL', 'inkling2m': 'Inkling 2 Mini',
         'gemma': 'Gemma 4 12B', 'gemma26': 'Gemma 4 26B', 'mistral': 'Mistral Small 3.2',
         'scout': 'Llama 4 Scout', 'qwen30': 'Qwen3-VL-30B', 'qwen38': 'Qwen3.8-27B',
         'glmflash': 'GLM-5.3-Flash', 'dsflash41': 'DeepSeek V4.1 Flash',
         'mimo26pro': 'MiMo V2.6 Pro'}
FOLDERS = {
    'layout': ['round2_layout_v1', 'round2_layout_v1b', 'round2_layout_v1c', 'round2_layout_v1d'],
    'easy': ['round2_probes_v1', 'round2_probes_v1b', 'round2_probes_v1c'],
    'hard': ['round2_hard_v1', 'round2_hard_v1b', 'round2_hard_v1c'],
    'confirm': ['round2_hard_confirm_v1', 'round2_hard_confirm_v1b', 'round2_hard_confirm_v1c'],
}
MANIFEST = {'layout': 'layout', 'easy': 'probes', 'hard': 'probes_hard', 'confirm': 'probes_hard_confirm'}


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def wilson(k, n):
    """Two-sided 95% Wilson interval; descriptive binomial reference, not a cluster CI."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError('invalid binomial count')
    z = 1.959963984540054
    p = k / n
    den = 1 + z*z/n
    centre = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0.0, centre-half), min(1.0, centre+half)]


def bootstrap(values, groups, strata=None):
    """Percentile CI of the mean, sampling whole equal-sized groups within strata.

    values can include fixed-panel averages. Models are never resampled as independent scenes.
    Each group must have equal size so the denominator remains fixed in every replicate.
    """
    values = np.asarray(values, dtype=float)
    groups = list(groups)
    require(len(values) == len(groups) and len(values) > 0, 'bootstrap input shape')
    grouped = defaultdict(list)
    for i, g in enumerate(groups):
        grouped[g].append(i)
    require(len({len(v) for v in grouped.values()}) == 1, 'unequal bootstrap groups')
    bins = defaultdict(list)
    for g, ii in grouped.items():
        bins[strata[g] if strata is not None else 'all'].append(float(values[ii].mean()))
    rng = np.random.default_rng(SEED)
    totals = np.zeros(BOOTSTRAPS)
    for vv in bins.values():
        arr = np.array(vv)
        totals += arr[rng.integers(len(arr), size=(BOOTSTRAPS, len(arr)))].sum(axis=1)
    lo, hi = np.percentile(totals / len(grouped), [2.5, 97.5])
    return {'estimate': float(values.mean()), 'ci95': [float(lo), float(hi)], 'groups': len(grouped)}


def paired(a, b):
    """Condition B minus A, with all intended observations in the denominator."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    require(a.shape == b.shape and len(a) > 0, 'paired input shape')
    gain = int((~a & b).sum())
    loss = int((a & ~b).sum())
    return {'n': len(a), 'a': int(a.sum()), 'b': int(b.sum()), 'gain': gain, 'loss': loss,
            'delta': float(b.mean()-a.mean()), 'p': review.mcnemar(gain, loss)}


def cutoff_audit(records):
    """Describe observed cap terminations without inferring hidden reasoning."""
    cut = [r for r in records if r.get('finish_reason') == 'length']
    tokens, reasoning = [], []
    for r in cut:
        usage = r['response'].get('usage', {})
        tokens.append(usage.get('completion_tokens', usage.get('output_tokens')))
        details = usage.get('completion_tokens_details') or usage.get('output_tokens_details') or {}
        reasoning.append(details.get('reasoning_tokens', details.get('thinking_tokens')))
    return {'n':len(cut), 'reported_32_tokens':tokens.count(32),
            'digits_only':sum(bool(re.fullmatch(r'[0-9]+', r.get('raw_answer','').strip())) for r in cut),
            'empty':sum(not r.get('raw_answer','').strip() for r in cut),
            'reported_zero_reasoning':reasoning.count(0),
            'missing_reasoning_count':reasoning.count(None)}


def sequence_sign_test(values):
    """Two-sided sign test on per-sequence score differences; discard ties."""
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    return {'positive':positive, 'negative':negative, 'ties':len(values)-positive-negative,
            'n':len(values), 'p':review.mcnemar(positive, negative),
            'status':'retrospective', 'unit':'sequence ID; summed correctness over three labelled gaps'}


def raw_value(r, fmt='object'):
    if 'error' in r or r.get('finish_reason') != 'stop':
        return None
    return review.strict_value(r.get('raw_answer', ''), fmt == 'object')


def label_transition_counts(runs, manifest):
    """Retrospective matched transitions, without inferring latent visual ability."""
    levels = sorted({task.split(':')[1] for task, _ in manifest if task.startswith('fill_hex:')}
                    & {task.split(':')[1] for task, _ in manifest if task.startswith('fill_hex_stroop:')})
    result = {}
    for model, records in runs.items():
        result[model] = {}
        for level in levels:
            seqs = sorted(s for task, s in manifest if task == 'fill_hex:'+level)
            transitions = Counter()
            for seq in seqs:
                a, b = ('fill_hex:'+level, seq), ('fill_hex_stroop:'+level, seq)
                require(b in manifest and a in records and b in records, 'incomplete label pairing')
                for field in ('box_fills','target_code','truth','prompt_sha256'):
                    require(manifest[a][field] == manifest[b][field], 'label transition input mismatch: '+field)
                require(manifest[b]['lure_box'] != manifest[b]['truth'], 'lure equals truth')
                before = 'correct' if state(records[a]) == 'correct' else 'noncorrect'
                after = state(records[b])
                if raw_value(records[b]) == manifest[b]['lure_box']:
                    after = 'lure'
                transitions[before+'->'+after] += 1
            good = sum(v for k,v in transitions.items() if k.startswith('correct->'))
            bad = len(seqs)-good
            override = transitions['correct->lure']
            after_failure = transitions['noncorrect->lure']
            result[model][level] = {
                'n':len(seqs), 'plain_correct':good, 'plain_noncorrect':bad,
                'labelled_correct':transitions['correct->correct']+transitions['noncorrect->correct'],
                'correct_to_lure':override, 'noncorrect_to_lure':after_failure,
                'lure_total':override+after_failure,
                'override_rate':override/good if good else None,
                'lure_after_failure_rate':after_failure/bad if bad else None,
                'transitions':dict(transitions), 'status':'retrospective'}
    return result


def state(r, fmt='object'):
    if 'error' in r:
        return 'error'
    if r.get('finish_reason') == 'length':
        return 'cutoff'
    v = raw_value(r, fmt)
    if v is None:
        return 'invalid'
    return 'correct' if v == r['truth'] else 'wrong'


def check_record(r, truth, fmt='object'):
    require(r['truth'] == truth, 'truth differs from manifest')
    require(bool(r.get('correct')) == (state(r, fmt) == 'correct'), 'stored correctness mismatch')
    require(r['max_tokens'] == 32 and r['image_wh'] == [[768, 768]], 'cap or image size mismatch')
    response = r.get('response') or {}
    require(response.get('model') == r['model'], 'response model mismatch')
    if response.get('choices'):
        c = response['choices'][0]
        raw, finish = c['message'].get('content') or '', c['finish_reason']
    else:
        raw = ''.join(c['text'] for c in response['content'] if c['type'] == 'text')
        finish = {'end_turn': 'stop', 'max_tokens': 'length'}.get(response['stop_reason'], response['stop_reason'])
    require(raw == r['raw_answer'] and finish == r['finish_reason'], 'response extraction mismatch')


def verify_protocol(folder, manifest, sources):
    p = read(folder / 'protocol.json')
    # The runners hash read_text().encode(): universal newlines, unlike snapshot byte hashes.
    manifest_sha = hashlib.sha256((ROOT / manifest).read_text(encoding='utf-8').encode()).hexdigest()
    require(manifest_sha == p['case_manifest_sha256'], f'manifest hash mismatch: {folder}')
    for name, sha in p['runner_sha256'].items():
        snap = folder / f'{name}_source.py'
        require(digest(snap) == sha, f'snapshot mismatch: {snap}')
        sources.add(snap.as_posix())
    if p.get('config_sha256'):
        require(digest(folder / 'models.toml') == p['config_sha256'], f'config mismatch: {folder}')
        sources.add((folder / 'models.toml').as_posix())
    sources.update([manifest.as_posix(), (folder / 'protocol.json').as_posix()])
    return p


def load_arm(arm, sources):
    dirs = [Path('results') / d for d in FOLDERS[arm]]
    manifest_path = Path('proposals/round2') / f'{MANIFEST[arm]}_cases.jsonl'
    protocols = {d: verify_protocol(d, manifest_path, sources) for d in dirs}
    if arm == 'layout':
        runs, man, problems = layout.load([ROOT / d for d in dirs])
    elif arm == 'easy':
        runs, man, problems = probes.load([ROOT / d for d in dirs])
    else:
        runs, man, problems, stage = probes_hard.load([ROOT / d for d in dirs])
        require(stage == ('main' if arm == 'hard' else 'confirm'), 'hard stage mismatch')
    excluded = ['qwen4max'] if arm in ('layout', 'confirm') else []
    runs = {m: rr for m, rr in runs.items() if m not in excluded}
    expected = set(PANEL) - set(excluded) - ({'haiku55'} if arm == 'confirm' else set())
    require(set(runs) == expected, f'missing or unexpected model: {arm}')
    require(not [p for p in problems if p['model'] not in excluded], f'incomplete selected {arm}')
    selected = {}
    for d in dirs:
        for path in sorted((ROOT / d).glob('bd*/*_sweep.jsonl' if arm == 'layout' else '*_sweep.jsonl')):
            m = path.name.removesuffix('_sweep.jsonl')
            if m in excluded:
                continue
            key = (m, path.parent.name) if arm == 'layout' else (m, '')
            selected[key] = path.relative_to(ROOT)
    image_sets = defaultdict(set)
    for (m, _), path in selected.items():
        rr = rows(path)
        keys = [(r['task'], r['n'], r['labels'], r['condition']['borders'], r['seq_index'])
                if arm == 'layout' else (r['task'], r['seq_index']) for r in rr]
        require(len(keys) == len(set(keys)), f'duplicate cases: {path}')
        folder = path.parent.parent if arm == 'layout' else path.parent
        protocol = protocols[folder]
        for k, r in zip(keys, rr):
            require(r == runs[m][k], 'selected file differs from selected run')
            check_record(r, man[k]['truth'])
            require(hashlib.sha256(r['prompt'].encode()).hexdigest() == man[k]['prompt_sha256'], 'prompt hash mismatch')
            require(r['model'] == protocol['models'][m], 'protocol model mismatch')
            require(r.get('request_options', {}) == protocol['request_options'][m], 'request options mismatch')
            require(r['system_prompt'] == protocol['system_prompt'], 'system prompt mismatch')
            require(r['temperature'] == (None if r['model'].startswith('claude-') else 0), 'temperature mismatch')
            image_sets[k].add(r['image_sha256'])
        sources.add(path.as_posix())
        if arm in ('hard', 'confirm'):
            sources.add((folder / 'case_images.json').as_posix())
    require(all(len(v) == 1 for v in image_sets.values()), f'images differ across models: {arm}')
    return runs, man, {'arm': arm, 'models': len(runs), 'cases_per_model': len(man),
                      'responses': len(runs)*len(man), 'excluded': excluded,
                      'selected_files': [p.as_posix() for p in selected.values()]}


def build_data():
    cells, _ = review.load()
    index = read('analysis/run_index.json')
    entries = {v['path']: v for v in index['runs']}
    sources = {'analysis/run_index.json'}
    baseline, formats, identities = {}, {}, {}
    for c in index['table_cells']:
        if c.get('status') != 'selected':
            continue
        path = c['selected_path']
        sources.add(path)
        folder = Path(path).parent
        protocol = read(folder / 'protocol.json')
        entry = entries[path]
        require(digest(path) == entry['jsonl_sha256'], 'baseline indexed response hash mismatch')
        require(digest(folder / 'runner_source.py') == protocol['runner_sha256'], 'baseline snapshot mismatch')
        if entry.get('config_sha256'):
            require(digest(folder / 'models.toml') == entry['config_sha256'], 'baseline config mismatch')
            sources.add((folder / 'models.toml').as_posix())
        if entry.get('launch_source_path'):
            require(digest(entry['launch_source_path']) == entry['launch_source_sha256_at_indexing'], 'baseline launcher mismatch')
            sources.add(entry['launch_source_path'])
        sources.update([(folder / 'protocol.json').as_posix(), (folder / 'runner_source.py').as_posix()])
        m, fmt = c['model_alias'], c['answer_format']
        by = cells[m, fmt]
        for k, r in by.items():
            check_record(r, cells['opus55', 'object'][k]['truth'], fmt)
            require(r['model'] == entry['model'], 'baseline indexed model mismatch')
            if 'request_options' in r:
                require(r['request_options'] == entry.get('requested_options'), 'baseline indexed options mismatch')
            for field in ('image_sha256', 'prompt', 'system_prompt', 'truth', 'condition', 'base_seed'):
                require(r[field] == cells['opus55', 'object'][k][field], 'baseline inputs differ')
        vv = np.array([state(by[k], fmt) == 'correct' for k in review.CASES])
        mean, lo, hi = review.boot_ci(vv)
        baseline[f'{m}|{fmt}'] = {'correct': int(vv.sum()), 'n': 150, 'ci95': [lo, hi],
                                  'wilson': wilson(int(vv.sum()), 150),
                                  'bootstrap_boundary': int(vv.sum()) in (0, 150),
                                  'states': dict(Counter(state(r, fmt) for r in by.values()))}
        baseline[f'{m}|{fmt}']['cutoff_audit'] = cutoff_audit(by.values())
        r0 = next(iter(by.values()))
        identities[m] = {'name': NAMES.get(m, m), 'id': r0['model'],
                         'options': r0.get('request_options', {}), 'temperature': r0['temperature']}
    for m in sorted({m for m, f in cells if (m, 'object') in cells and (m, 'integer') in cells}):
        a, b = cells[m, 'integer'], cells[m, 'object']
        trans = Counter((state(a[k], 'integer'), state(b[k])) for k in review.CASES)
        aa = np.array([state(a[k], 'integer') == 'correct' for k in review.CASES])
        bb = np.array([state(b[k]) == 'correct' for k in review.CASES])
        d = paired(aa, bb)
        _, lo, hi = review.boot_ci(bb.astype(float)-aa)
        d.update(ci95=[lo, hi], rescued_invalid=sum(v for (x, y), v in trans.items() if x in ('invalid', 'cutoff') and y == 'correct'),
                 lost_invalid=sum(v for (x, y), v in trans.items() if x == 'correct' and y in ('invalid', 'cutoff')),
                 valid_gain=trans['wrong', 'correct'], valid_loss=trans['correct', 'wrong'],
                 transitions={f'{a}->{b}': n for (a, b), n in trans.items()})
        require(d['b']-d['a'] == d['rescued_invalid']-d['lost_invalid']+d['valid_gain']-d['valid_loss'], 'format reconciliation')
        formats[m] = d

    loaded = {arm: load_arm(arm, sources) for arm in FOLDERS}
    lr, lm, li = loaded['layout']
    ls = layout.summarize(lr, lm)
    old = read('results/round2_layout_v1/round2_layout_summary_8models.json')
    require(all(json.loads(json.dumps(ls[k])) == old[k] for k in ls), 'layout summary changed')
    right = sorted({(r['task'], r['n'], r['seq_index']) for r in lm.values() if layout.right_edge(r)})
    delta = []
    for t, n, s in right:
        delta.append(np.mean([int(layout.correct(rr[t, n, True, True, s], lm[t, n, True, True, s]['truth']))
                              - int(layout.correct(rr[t, n, True, False, s], lm[t, n, True, False, s]['truth']))
                              for rr in lr.values()]))
    ls['scene_bootstrap'] = bootstrap(delta, right)
    ls['h1_pooled']['inference_note'] = 'Unclustered pooled McNemar is diagnostic; use scene sign test and scene bootstrap for the fixed panel.'
    ls['full_labels_on'] = {'gain': sum(v['labels_on']['gain'] for v in ls['borders_effect'].values()),
                            'loss': sum(v['labels_on']['loss'] for v in ls['borders_effect'].values()),
                            'model_scene_pairs': len(lr)*150, 'scenes': 150}
    ls['task_size'] = {m: {task: {str(n): {f'ts{int(lab)}bd{int(bd)}':
        sum(layout.correct(rr[k], v['truth']) for k, v in lm.items()
            if v['task'] == task and v['n'] == n and v['labels'] == lab and v['borders'] == bd)
        for lab in (False, True) for bd in (False, True)} for n in layout.SIZES} for task in review.TASKS}
        for m, rr in lr.items()}

    rep = {}
    for m in PANEL:
        path = f'results/round2_replicate_{"v1" if m in PANEL[:3] else "v1b"}/{m}_sweep.jsonl'
        rr = rows(path)
        folder = Path(path).parent
        rp = read(folder / 'protocol.json')
        require(digest(folder / 'runner_source.py') == rp['runner_sha256'], 'replicate snapshot mismatch')
        sources.update([(folder / 'protocol.json').as_posix(), (folder / 'runner_source.py').as_posix()])
        require(len(rr) == 150 and len({review.key(r) for r in rr}) == 150, 'replicate duplicate/missing')
        before, after = cells[m, 'object'], {review.key(r): r for r in rr}
        require(set(before) == set(after), 'replicate coverage mismatch')
        for k, r in after.items():
            check_record(r, before[k]['truth'])
            for field in ('image_sha256', 'prompt', 'system_prompt', 'truth', 'condition', 'model', 'request_options', 'temperature'):
                require(r.get(field) == before[k].get(field), f'replicate mismatch: {m}, {field}')
        a = np.array([state(before[k]) == 'correct' for k in review.CASES])
        b = np.array([state(after[k]) == 'correct' for k in review.CASES])
        d = paired(a, b)
        d['answers_changed'] = sum(raw_value(before[k]) != raw_value(after[k]) for k in review.CASES)
        _, lo, hi = review.boot_ci(b.astype(float)-a)
        d['ci95'] = [lo, hi]
        rep[m] = d
        sources.add(path)
    for m, p in zip(rep, review.holm([x['p'] for x in rep.values()])):
        rep[m]['p_holm'] = p

    er, em, ei = loaded['easy']
    easy = probes.summarize(er, em)
    hr, hm, hi = loaded['hard']
    hard = probes_hard.summarize(hr, hm, 'main')
    cr, cm, ci = loaded['confirm']
    confirm = probes_hard.summarize(cr, cm, 'confirm')
    for obj, file in [(easy, 'results/round2_probes_v1/probes_summary.json'),
                      (hard, 'results/round2_hard_v1/probes_hard_summary.json'),
                      (confirm, 'results/round2_hard_confirm_v1/probes_hard_summary.json')]:
        old = read(file)
        require(all(obj[k] == old[k] for k in obj), f'summary differs: {file}')
    hard['label_transitions'] = label_transition_counts(hr, hm)
    confirm['label_transitions'] = label_transition_counts(cr, cm)
    for obj in (hard, confirm):
        for m, levels in obj['label_transitions'].items():
            for level, counts in levels.items():
                old = obj['stroop'][m][level]
                require((counts['plain_correct'], counts['labelled_correct'], counts['lure_total']) ==
                        (old['fill_hex_correct'], old['stroop_correct'], old['stroop_picked_lure']),
                        'label transitions fail aggregate reconciliation')
    sk = sorted(k for k in cm if k[0].startswith('fill_hex_stroop:'))
    seqs = sorted({k[1] for k in cm})
    for s in seqs:
        plain, labelled = cm['fill_hex:de04', s], cm['fill_hex_stroop:de04', s]
        for field in ('box_fills', 'target_code', 'truth', 'prompt_sha256'):
            require(plain[field] == labelled[field], f'label control mismatch: {field}')
    strata = {}
    for s in seqs:
        truths = {r['truth'] for k, r in cm.items() if k[1] == s}
        require(len(truths) == 1, 'answer position differs across confirm conditions')
        strata[s] = next(iter(truths))
    require(dict(Counter(strata.values())) == {box: 8 for box in range(1,10)}, 'unbalanced confirm positions')
    cmstats = {}
    for m, rr in cr.items():
        ok = np.array([state(rr[k]) == 'correct' for k in sk])
        pick = sum(raw_value(rr[k]) == cm[k]['lure_box'] for k in sk)
        a = np.array([state(rr['fill_hex:de04', s]) == 'correct' for s in seqs])
        b = np.array([state(rr['fill_hex_stroop:de04', s]) == 'correct' for s in seqs])
        effect = paired(a, b)
        effect.update(bootstrap(b.astype(float)-a, seqs, strata))
        loss_to_lure = int(sum(a[i] and raw_value(rr['fill_hex_stroop:de04', s]) == cm['fill_hex_stroop:de04', s]['lure_box']
                               for i, s in enumerate(seqs)))
        loss_kinds = Counter()
        for i, s in enumerate(seqs):
            if not a[i] or b[i]:
                continue
            r = rr['fill_hex_stroop:de04', s]
            kind = state(r)
            if kind == 'wrong':
                kind = 'lure' if raw_value(r) == cm['fill_hex_stroop:de04', s]['lure_box'] else 'other_wrong'
            loss_kinds[kind] += 1
        require(sum(loss_kinds.values()) == effect['loss'], 'label loss decomposition mismatch')
        cmstats[m] = {'correct': int(ok.sum()), 'lure': pick, 'cutoffs': sum(rr[k]['finish_reason'] == 'length' for k in sk),
                      'ci': bootstrap(ok, [k[1] for k in sk], strata), 'wilson': wilson(int(ok.sum()), len(sk)),
                      'gap4': effect, 'correct_to_lure_gap4': loss_to_lure,
                      'gap4_loss_breakdown': dict(loss_kinds),
                      'accuracy_bootstrap_boundary': int(ok.sum()) in (0,len(sk)),
                      'conditional_lure_gap4': loss_to_lure / int(a.sum()) if a.sum() else None,
                      'above_chance_p': probes_hard.binom_tail(int(ok.sum()), len(sk))}
    others = [m for m in cmstats if m not in PANEL[:3]]
    # Preserve the six-model planned family: the uncompleted test contributes p=1.
    adjusted = review.holm([cmstats[m]['above_chance_p'] for m in others] + [1.0])
    for m, p in zip(others, adjusted):
        cmstats[m]['above_chance_holm6'] = p
    for m, p in zip(cmstats, review.holm([v['gap4']['p'] for v in cmstats.values()])):
        cmstats[m]['gap4']['p_holm7'] = p
    oa = np.array([state(cr['sonnet55'][k]) == 'correct' for k in sk])
    ob = np.array([state(cr['opus55'][k]) == 'correct' for k in sk])
    contrast = paired(oa, ob)
    contrast.update(bootstrap(ob.astype(float)-oa, [k[1] for k in sk], strata))
    sequence_differences = [sum(int(state(cr['opus55'][k]) == 'correct')-
                               int(state(cr['sonnet55'][k]) == 'correct') for k in sk if k[1] == s)
                            for s in seqs]
    contrast['sequence_sign_test'] = sequence_sign_test(sequence_differences)
    # Interaction: difference in label penalties between models at the fully paired gap 4.
    interaction = []
    for s in seqs:
        def penalty(m):
            return int(state(cr[m]['fill_hex_stroop:de04', s]) == 'correct') - int(state(cr[m]['fill_hex:de04', s]) == 'correct')
        interaction.append(penalty('opus55')-penalty('sonnet55'))
    contrast['gap4_interaction'] = bootstrap(interaction, seqs, strata)
    confirm['model_details'] = cmstats
    confirm['opus_minus_sonnet'] = contrast
    confirm['inference_note'] = 'Retain the prespecified call-level McNemar and binomial tests; new sequence-group intervals are retrospective sensitivity estimates.'

    examples = []
    for s in seqs:
        plain, labelled = ('fill_hex:de04', s), ('fill_hex_stroop:de04', s)
        if all(state(cr[m][plain]) == 'correct' for m in ('opus55', 'sonnet55')) and state(cr['opus55'][labelled]) == 'correct' and raw_value(cr['sonnet55'][labelled]) == cm[labelled]['lure_box']:
            examples.append({'seq': s, 'truth': cm[labelled]['truth'], 'lure': cm[labelled]['lure_box'],
                             'manifest': cm[labelled], 'plain_manifest': cm[plain],
                             'answers': {m: {'plain': raw_value(rr[plain]), 'labelled': raw_value(rr[labelled])} for m, rr in cr.items()}})
    confirm['example'] = examples[0] if examples else None
    hard['totals'] = {m: sum(sum(v.values()) for v in hard['accuracy'][m].values()) for m in hr}
    hard['all_pairwise'] = {}
    hard['pairwise_inference_note'] = 'Retrospective. Call-level exact p-values and Holm36 are unclustered diagnostics; ci95 resamples sequence groups and is not multiplicity-adjusted.'
    for a, b in combinations(sorted(hr), 2):
        kk = sorted(hm)
        d = paired([state(hr[a][k]) == 'correct' for k in kk], [state(hr[b][k]) == 'correct' for k in kk])
        vals = np.array([int(state(hr[b][k]) == 'correct')-int(state(hr[a][k]) == 'correct') for k in kk])
        d.update(bootstrap(vals, [k[1] for k in kk]))
        hard['all_pairwise'][f'{a}|{b}'] = d
    for key, p in zip(hard['all_pairwise'], review.holm([v['p'] for v in hard['all_pairwise'].values()])):
        hard['all_pairwise'][key]['p_holm36'] = p

    inventory = [{'arm': 'matched768', 'models': len({m for m, _ in cells}), 'model_format_runs': len(cells),
                  'cases_per_model': 150, 'responses': sum(len(v) for v in cells.values()), 'excluded': []},
                 li, {'arm': 'repeat', 'models': len(rep), 'cases_per_model': 150, 'responses': 150*len(rep), 'excluded': []}, ei, hi, ci]
    all_files = sorted(sources)
    data = {'schema_version': 1, 'analysis_date': '2026-12-14', 'seed': SEED, 'bootstrap_replicates': BOOTSTRAPS,
            'inventory': inventory, 'selected_responses': sum(v['responses'] for v in inventory),
            'baseline': baseline, 'formats': formats, 'layout': ls, 'repeat': rep, 'easy': easy,
            'hard': hard, 'confirm': confirm, 'identities': identities,
            'audit': {'selected_score_mismatches': 0, 'selected_cross_model_image_mismatches': 0,
                      'legacy_summaries_reconciled': ['layout', 'easy', 'hard', 'confirm'],
                      'source_sha256': {p: digest(p) for p in all_files},
                      'note': 'New hashes snapshot current bytes; only baseline index and archived protocol hashes provide prior hash anchors.'}}
    return data


if __name__ == '__main__':
    result = build_data()
    print(json.dumps({'responses': result['selected_responses'], 'inventory': result['inventory'],
                      'confirm': result['confirm']['model_details'], 'contrast': result['confirm']['opus_minus_sonnet']}, indent=2))
