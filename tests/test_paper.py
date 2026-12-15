"""Numerical regression and publication-artifact checks for the offline paper report."""
from copy import deepcopy
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest

from analysis.paper_data import ROOT, bootstrap, build_data, check_record, label_transition_counts, paired, rows, wilson


@pytest.fixture(scope='module')
def evidence():
    return build_data()


def test_paired_direction_and_exact_probability():
    # Four gains and one loss, with one shared success and one shared failure.
    d = paired([0, 0, 0, 0, 1, 1, 0], [1, 1, 1, 1, 0, 1, 0])
    assert (d['gain'], d['loss'], d['a'], d['b']) == (4, 1, 2, 5)
    assert d['delta'] == pytest.approx(3/7)
    assert d['p'] == pytest.approx(0.375)


def test_wilson_retains_uncertainty_at_boundaries():
    assert wilson(0, 216)[1] > 0.017
    assert wilson(10, 10)[0] == pytest.approx(.7224672, abs=1e-6)
    assert wilson(30, 30)[0] < .9
    with pytest.raises(ValueError):
        wilson(11, 10)


def test_bootstrap_keeps_shared_condition_group_together():
    # Each complete group has mean zero; resampling individual entries would add variance.
    b = bootstrap([-1, 1, -1, 1], ['a', 'a', 'b', 'b'])
    assert b == {'estimate': 0.0, 'ci95': [0.0, 0.0], 'groups': 2}
    with pytest.raises(ValueError, match='unequal'):
        bootstrap([1, 0, 1], ['a', 'a', 'b'])


def test_regrading_rejects_score_or_response_tampering():
    r = rows('results/round2_hard_confirm_v1/opus55_sweep.jsonl')[0]
    check_record(r, r['truth'])
    changed = deepcopy(r)
    changed['correct'] = not r['correct']
    with pytest.raises(ValueError, match='correctness'):
        check_record(changed, changed['truth'])
    changed = deepcopy(r)
    changed['raw_answer'] = '{"answer": true}'
    changed['correct'] = False
    with pytest.raises(ValueError, match='extraction'):
        check_record(changed, changed['truth'])


def test_selected_denominators_and_exclusions(evidence):
    assert evidence['selected_responses'] == 20544
    assert [x['responses'] for x in evidence['inventory']] == [5250, 4800, 1350, 3240, 3888, 2016]
    assert evidence['inventory'][0]['models'] == 18
    assert evidence['inventory'][0]['model_format_runs'] == 35
    assert 'qwen4max' not in evidence['layout']['models']
    assert 'qwen4max' not in evidence['confirm']['models']
    assert 'qwen4max' in evidence['hard']['models']
    assert 'haiku55' not in evidence['confirm']['models']


def test_paired_findings_and_new_label_control(evidence):
    c = evidence['confirm']['model_details']
    assert (c['opus55']['correct'], c['sonnet55']['correct']) == (176, 93)
    assert (c['sonnet55']['gap4']['a'], c['sonnet55']['gap4']['b']) == (70, 27)
    assert c['sonnet55']['correct_to_lure_gap4'] == 41
    assert c['opus55']['correct_to_lure_gap4'] == 1
    assert c['opus55']['gap4_loss_breakdown'] == {'lure': 1, 'other_wrong': 5, 'cutoff': 4}
    assert c['sonnet55']['gap4_loss_breakdown'] == {'lure': 41, 'other_wrong': 2}
    for v in c.values():
        assert sum(v['gap4_loss_breakdown'].values()) == v['gap4']['loss']
    x = evidence['confirm']['opus_minus_sonnet']
    assert (x['gain'], x['loss']) == (89, 6)
    assert x['gap4_interaction']['estimate'] == pytest.approx(33/72)
    assert x['ci95'][0] > .30
    h1 = evidence['layout']['h1_pooled']
    assert (h1['gain'], h1['loss']) == (43, 0)
    assert h1['scene_sign_test']['better_with_borders'] == 14
    assert h1['scene_sign_test']['p'] == pytest.approx(2/2**14)


def test_format_decomposition_has_no_dropped_outcomes(evidence):
    for d in evidence['baseline'].values():
        assert sum(d['states'].values()) == 150
    for d in evidence['formats'].values():
        assert sum(d['transitions'].values()) == 150
        assert d['b']-d['a'] == d['rescued_invalid']-d['lost_invalid']+d['valid_gain']-d['valid_loss']
    assert evidence['formats']['kimi']['rescued_invalid'] == 137
    assert len(evidence['hard']['all_pairwise']) == 36


def test_override_counts_require_paired_evidence(evidence):
    hard=evidence['hard']['label_transitions']
    assert (hard['sonnet55']['de03']['correct_to_lure'],hard['sonnet55']['de03']['noncorrect_to_lure'])==(14,1)
    assert (hard['opus55']['de01']['correct_to_lure'],hard['opus55']['de01']['noncorrect_to_lure'])==(6,9)
    assert (hard['opus55']['de005']['correct_to_lure'],hard['opus55']['de005']['noncorrect_to_lure'])==(5,13)
    assert hard['kimi']['de12']['correct_to_lure']==8
    assert hard['haiku55']['de12']['correct_to_lure']==15
    assert sum(v['correct_to_lure'] for v in hard['haiku55'].values())==58
    for arm in ('hard','confirm'):
        for model,levels in evidence[arm]['label_transitions'].items():
            for level,v in levels.items():
                assert sum(v['transitions'].values())==v['n']
                assert v['plain_correct']+v['plain_noncorrect']==v['n']
                assert v['correct_to_lure']+v['noncorrect_to_lure']==v['lure_total']
                assert v['lure_total']==evidence[arm]['stroop'][model][level]['stroop_picked_lure']
    c=evidence['confirm']['label_transitions']
    assert c['opus55']['de04']['override_rate']==pytest.approx(1/72)
    assert c['sonnet55']['de04']['override_rate']==pytest.approx(41/70)
    assert c['kimi']['de04']['override_rate']==1


def test_label_transitions_reject_unmatched_inputs_and_cutoff_lures():
    rr={(r['task'],r['seq_index']):r for r in rows('results/round2_hard_confirm_v1/opus55_sweep.jsonl')}
    manifest={(r['task'],r['seq_index']):r for r in rows('proposals/round2/probes_hard_confirm_cases.jsonl')}
    keys=[('fill_hex:de04',100),('fill_hex_stroop:de04',100)]
    records={k:deepcopy(rr[k]) for k in keys}; sub={k:deepcopy(manifest[k]) for k in keys}
    labelled=records[keys[1]]
    labelled['raw_answer']=json.dumps({'answer':sub[keys[1]]['lure_box']})
    labelled['finish_reason']='length'
    result=label_transition_counts({'test':records},sub)['test']['de04']
    assert result['lure_total']==0
    assert result['transitions']=={'correct->cutoff':1}
    sub[keys[1]]['target_code']='#000000'
    with pytest.raises(ValueError,match='label transition input mismatch'):
        label_transition_counts({'test':records},sub)


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.refs, self.ids = [], set()
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            assert attrs['id'] not in self.ids, 'duplicate HTML id'
            self.ids.add(attrs['id'])
        if tag in ('a', 'img'):
            ref = attrs.get('href' if tag == 'a' else 'src')
            if ref:
                self.refs.append(ref)
        if tag == 'img':
            assert attrs.get('alt'), 'missing image alternative text'


def test_export_matches_fresh_calculation(evidence):
    path = ROOT / 'docs/paper/data.json'
    exported = json.loads(path.read_text(encoding='utf-8'))
    assert exported == json.loads(json.dumps(evidence))


def test_html_links_and_no_machine_paths():
    folder = ROOT / 'docs/paper'
    pages = {p.name: Page(p.read_text(encoding='utf-8')) for p in folder.glob('*.html')}
    assert set(pages) == {'index.html', 'evidence.html', 'methods.html'}
    for filename, page in pages.items():
        for ref in page.refs:
            u = urlsplit(ref)
            if u.scheme or u.netloc:
                continue
            target = folder / unquote(u.path) if u.path else folder / filename
            assert target.exists(), f'broken local link: {filename}: {ref}'
            if u.fragment and target.name in pages:
                assert u.fragment in pages[target.name].ids
    for path in folder.rglob('*'):
        if path.suffix in ('.html', '.json', '.svg', '.md', '.csv'):
            text = path.read_text(encoding='utf-8')
            assert not re.search(r'(?i)(?<![a-z])[a-z]:[/\\]|/users/|api[_-]?key\s*[:=]', text), path.name
    assert len(list((folder / 'figures').glob('*.pdf'))) == 9
