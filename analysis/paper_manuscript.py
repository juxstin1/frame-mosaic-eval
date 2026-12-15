"""Build an eight-page manuscript and a six-page supplement from verified local evidence.

Run: python -B -m analysis.paper_manuscript [--no-pdf]
Canonical prose lives in docs/paper/manuscript/*.template.md. Numerical substitutions
and tables read docs/paper/data.json; neither raw runs nor earlier reports are rewritten.
"""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import re

import markdown

from analysis.paper_data import NAMES, PANEL, ROOT, digest, require

OUT = ROOT / 'docs/paper/manuscript'
DATA_PATH = ROOT / 'docs/paper/data.json'
TOKEN = re.compile(r'\{\{([a-z0-9_]+)\}\}')

REFERENCES = [
    {'key':'kim2024grid', 'type':'misc', 'author':'Kim, Wonkyun and Choi, Changin and Lee, Wonseok and Rhee, Wonjong',
     'year':'2024', 'title':'An Image Grid Can Be Worth a Video: Zero-shot Video Question Answering Using a VLM',
     'url':'https://arxiv.org/abs/2403.18406', 'eprint':'2403.18406',
     'display':'W. Kim, C. Choi, W. Lee, and W. Rhee. An Image Grid Can Be Worth a Video: Zero-shot Video Question Answering Using a VLM. arXiv:2403.18406, 2024.'},
    {'key':'westerhoff2026scam', 'type':'misc',
     'author':'Westerhoff, Justus and Purelku, Erblina and Hackstein, Jakob and Loos, Jonas and Pinetzki, Leo and Rodner, Erik and Hufe, Lorenz',
     'year':'2026', 'title':'SCAM: A Real-World Typographic Robustness Evaluation for Multimodal Foundation Models',
     'url':'https://arxiv.org/abs/2504.04893v7', 'eprint':'2504.04893', 'note':'Version 7; originally submitted in 2025',
     'display':'J. Westerhoff et al. SCAM: A Real-World Typographic Robustness Evaluation for Multimodal Foundation Models. arXiv:2504.04893v7, 2026 (initial version 2025).'},
    {'key':'teker2026stroop', 'type':'misc', 'author':'Teker, Nurbüke and Xiao, Rui and Akata, Zeynep and Wu, Shuchen',
     'year':'2026', 'title':'Feature Competition and Its Representational Origins in Vision-Language Models: Evidence from the Stroop Paradigm',
     'url':'https://arxiv.org/abs/2610.12650', 'eprint':'2610.12650',
     'display':'N. Teker, R. Xiao, Z. Akata, and S. Wu. Feature Competition and Its Representational Origins in Vision–Language Models: Evidence from the Stroop Paradigm. arXiv:2610.12650, 2026.'},
    {'key':'mcnemar1947', 'type':'article', 'author':'McNemar, Quinn', 'year':'1947',
     'title':'Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages',
     'journal':'Psychometrika', 'volume':'12', 'number':'2', 'pages':'153--157', 'doi':'10.1007/BF02295996',
     'url':'https://doi.org/10.1007/BF02295996',
     'display':'Q. McNemar. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika 12(2):153–157, 1947.'},
    {'key':'holm1979', 'type':'article', 'author':'Holm, Sture', 'year':'1979',
     'title':'A Simple Sequentially Rejective Multiple Test Procedure', 'journal':'Scandinavian Journal of Statistics',
     'volume':'6', 'number':'2', 'pages':'65--70', 'url':'https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf',
     'display':'S. Holm. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2):65–70, 1979.'},
    {'key':'lakens2017equivalence', 'type':'article', 'author':'Lakens, Daniël', 'year':'2017',
     'title':'Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses',
     'journal':'Social Psychological and Personality Science', 'volume':'8', 'number':'4', 'pages':'355--362',
     'doi':'10.1177/1948550617697177', 'url':'https://doi.org/10.1177/1948550617697177',
     'display':'D. Lakens. Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. Social Psychological and Personality Science 8(4):355–362, 2017.'},
    {'key':'sharma2005ciede2000', 'type':'article', 'author':'Sharma, Gaurav and Wu, Wencheng and Dalal, Edul N.',
     'year':'2005', 'title':'The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations',
     'journal':'Color Research and Application', 'volume':'30', 'number':'1', 'pages':'21--30',
     'doi':'10.1002/col.20070', 'url':'https://doi.org/10.1002/col.20070',
     'display':'G. Sharma, W. Wu, and E. N. Dalal. The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations. Color Research and Application 30(1):21–30, 2005.'},
    {'key':'wilson1927', 'type':'article', 'author':'Wilson, Edwin B.', 'year':'1927',
     'title':'Probable Inference, the Law of Succession, and Statistical Inference',
     'journal':'Journal of the American Statistical Association', 'volume':'22', 'number':'158', 'pages':'209--212',
     'doi':'10.2307/2276774', 'url':'https://www.jstor.org/stable/2276774',
     'display':'E. B. Wilson. Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association 22(158):209–212, 1927.'},
    {'key':'goh2021multimodal', 'type':'article', 'year':'2021',
     'author':'Goh, Gabriel and Cammarata, Nick and Voss, Chelsea and Carter, Shan and Petrov, Michael and Schubert, Ludwig and Radford, Alec and Olah, Chris',
     'title':'Multimodal Neurons in Artificial Neural Networks', 'journal':'Distill',
     'doi':'10.23915/distill.00030', 'url':'https://distill.pub/2021/multimodal-neurons/',
     'display':'G. Goh et al. Multimodal Neurons in Artificial Neural Networks. Distill, 2021. doi:10.23915/distill.00030.'},
    {'key':'anthropic2026sonnet', 'type':'misc', 'year':'2026', 'author':'{Anthropic}',
     'title':'Claude Sonnet 5.5: Overview', 'url':'https://platform.claude.com/docs/en/models/sonnet-5-5/overview',
     'note':'Documentation accessed 14 December 2026',
     'display':'Anthropic. Claude Sonnet 5.5: Overview. Platform documentation, accessed 14 December 2026.'},
]

CSS = '''
*{box-sizing:border-box}body{margin:0;background:#eceeea;color:#202d3c;font:16px/1.55 Georgia,"Times New Roman",serif}
.toolbar{position:sticky;top:0;z-index:1;background:#fffefb;border-bottom:1px solid #d7ddd6;padding:14px 22px;display:flex;justify-content:center;gap:24px;flex-wrap:wrap;font:13px system-ui,sans-serif}a{color:#006e65;text-underline-offset:2px}.sheet{max-width:880px;margin:24px auto;padding:42px 56px;background:#fff;box-shadow:0 2px 10px #1c302911}.sheet h1{font-size:33px;line-height:1.16;margin:0 0 12px;font-weight:650}.sheet h2{font-size:22px;line-height:1.2;margin:22px 0 12px}.sheet h3{font-size:17px;line-height:1.25;margin:16px 0 10px}.byline{font:12px/1.5 system-ui,sans-serif;color:#65716c;margin:17px 0 22px}p{margin:11px 0}.page-label{font:10px system-ui,sans-serif;color:#65716c;letter-spacing:.08em;text-transform:uppercase;margin:0 0 20px}figure{margin:18px 0}figure img{display:block;width:100%;height:auto}figcaption,.caption{font:12px/1.4 system-ui,sans-serif;color:#4a555c;margin:8px 0 15px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}.pair img{width:100%}table{width:100%;border-collapse:collapse;font:12px/1.35 system-ui,sans-serif;margin:16px 0}th{border-top:1.5px solid #243247;border-bottom:1px solid #aebbb8;text-align:left}td,th{padding:7px 6px;vertical-align:top}tbody tr:last-child td{border-bottom:1px solid #aebbb8}tbody tr:nth-child(even){background:#f6f8f5}code{font:11.5px/1.4 Consolas,monospace;overflow-wrap:anywhere}pre{background:#f1f3ee;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px;border-left:2px solid #687e78}blockquote{border-left:2px solid #687e78;margin:12px 0;padding-left:15px}.refs{font-size:12px;line-height:1.35;padding-left:20px}.refs li{margin:5px 0}.config-table{font-size:11px}.nowrap{white-space:nowrap}
@media(max-width:650px){.sheet{margin:12px 0;padding:25px 18px}.sheet h1{font-size:28px}table{font-size:10px}td,th{padding:5px 3px}.pair{grid-template-columns:1fr}.toolbar{position:static;gap:14px}code{font-size:10px}}
@media print{
@page{size:A4;margin:14mm 15mm 16mm}
body{background:#fff;font-size:10.5pt;line-height:1.25;color:#111}.toolbar{display:none}.sheet{max-width:none;box-shadow:none;padding:0;margin:0;break-after:page}.sheet:last-child{break-after:auto}.page-label{font-size:8pt;margin-bottom:3mm}.sheet h1{font-size:23pt;line-height:1.1;margin:0 0 3mm}.sheet h2{font-size:13pt;margin:4mm 0 2mm;break-after:avoid}.sheet h3{font-size:11pt;margin:3mm 0 2mm;break-after:avoid}.byline{font-size:8.5pt;margin:3mm 0 4mm}p{margin:2.5mm 0;orphans:3;widows:3}figure{margin:3mm 0;break-inside:avoid}figure img{width:100%;max-height:91mm;object-fit:contain}.format-figure img{max-height:118mm}.hard-figure img{max-height:94mm}figcaption,.caption{font-size:8.5pt;line-height:1.2;margin:2mm 0 3mm}table{font-size:8.7pt;line-height:1.18;margin:2.5mm 0;break-inside:avoid}th,td{padding:1.8mm 1.5mm}thead{display:table-header-group}code{font-size:8.2pt;line-height:1.18}.format-tables th,.format-tables td{padding:1.3mm 1.5mm}.config-table table{font-size:8pt}.config-table code{font-size:7.7pt}.refs{font-size:8.3pt;line-height:1.2;margin:2mm 0;padding-left:5mm}.refs li{margin:1.4mm 0}blockquote{margin:2mm 0;padding-left:3mm}pre{font-size:8.5pt;padding:2mm}.pair{grid-template-columns:1fr 1fr}.pair img{max-height:83mm}.pair-figure{break-inside:avoid}a{color:#111;text-decoration:none}}
'''


def load_verified_data():
    data = json.loads(DATA_PATH.read_text(encoding='utf-8'))
    for path, sha in data['audit']['source_sha256'].items():
        require(digest(path) == sha, f'Stale evidence source: {path}; rerun analysis.paper_site')
    require(data['selected_responses'] == sum(x['responses'] for x in data['inventory']), 'inventory mismatch')
    return data


def md_table(headers, rows):
    clean = lambda x: str(x).replace('|', '&#124;').replace('\n', ' ')
    lines = ['| '+' | '.join(map(clean, headers))+' |', '| '+' | '.join(['---']*len(headers))+' |']
    lines += ['| '+' | '.join(map(clean, row))+' |' for row in rows]
    return '\n'.join(lines)


def values_and_claims(d):
    values, claims = {}, {}

    def add(key, value, paths, fmt=None):
        values[key] = fmt(value) if fmt else str(value)
        claims[key] = {'value':value, 'display':values[key], 'evidence_paths':paths}

    def at(key, *path, fmt=None):
        value = d
        for part in path:
            value = value[part]
        add(key, value, ['/'+ '/'.join(map(str,path))], fmt)

    count = lambda x: f'{x:,}'
    points = lambda x: f'{100*x:.1f}'
    ci = lambda x: '–'.join(f'{100*v:.1f}' for v in x)
    pformat = lambda x: f'{x:.2e}'
    at('total_responses','selected_responses',fmt=count)
    at('edge_gain','layout','h1_pooled','gain')
    at('edge_loss','layout','h1_pooled','loss')
    at('edge_better','layout','h1_pooled','scene_sign_test','better_with_borders')
    at('edge_scene_p','layout','h1_pooled','scene_sign_test','p',fmt=pformat)
    at('edge_difference_pp','layout','scene_bootstrap','estimate',fmt=points)
    at('edge_ci_pp','layout','scene_bootstrap','ci95',fmt=ci)
    for alias in ('opus55','sonnet55','kimi'):
        short = alias.replace('55','')
        for field, path in [('confirm',['correct']),('plain',['gap4','a']),('labelled',['gap4','b']),
                            ('losses',['gap4','loss']),('lure_losses',['correct_to_lure_gap4'])]:
            at(f'{short}_{field}', 'confirm','model_details',alias,*path)
        add(f'{short}_layout',sum(d['layout']['cells'][alias].values()),[f'/layout/cells/{alias}'])
        at(f'{short}_override_percent','confirm','label_transitions',alias,'de04','override_rate',fmt=points)
    for token, field in [('confirm_gain','gain'),('confirm_loss','loss'),('confirm_p','p'),
                         ('confirm_difference_pp','delta'),('confirm_ci_pp','ci95')]:
        fmt = pformat if field == 'p' else points if field == 'delta' else ci if field == 'ci95' else None
        at(token,'confirm','opus_minus_sonnet',field,fmt=fmt)
    at('interaction_pp','confirm','opus_minus_sonnet','gap4_interaction','estimate',fmt=points)
    for field in ('positive','negative','ties','p'):
        at('sequence_sign_'+field,'confirm','opus_minus_sonnet','sequence_sign_test',field,
           fmt=pformat if field=='p' else None)
    at('interaction_ci_pp','confirm','opus_minus_sonnet','gap4_interaction','ci95',fmt=ci)
    for alias in ('kimi','haiku55','sonnet55','mistral'):
        short = alias.replace('55','')
        for token, field in [('integer','a'),('object','b'),('rescued','rescued_invalid'),('lost_invalid','lost_invalid')]:
            at(f'{short}_{token}','formats',alias,field)
    add('mimo_change',d['formats']['mimo26pro']['b']-d['formats']['mimo26pro']['a'],['/formats/mimo26pro'],lambda x:f'{x:+d}')
    at('full_border_gain','layout','full_labels_on','gain')
    at('full_border_loss','layout','full_labels_on','loss')
    net = d['layout']['full_labels_on']['gain']-d['layout']['full_labels_on']['loss']
    add('full_border_net',net,['/layout/full_labels_on'])
    add('full_border_pp',net/1200,['/layout/full_labels_on'],points)
    add('hard_min',min(d['hard']['totals'].values()),['/hard/totals'])
    add('hard_max',max(d['hard']['totals'].values()),['/hard/totals'])
    for m,short in [('haiku55','haiku'),('opus55','opus')]:
        add(short+'_hard_overrides',sum(v['correct_to_lure'] for v in d['hard']['label_transitions'][m].values()),
            [f'/hard/label_transitions/{m}'])
    add('source_hash_count',len(d['audit']['source_sha256']),['/audit/source_sha256'])
    pretty = lambda m: NAMES.get(m,m)
    inventory_labels = [('Formats','35 model–format cells','75 scene groups; two label settings'),
        ('Fresh layout','8 models × 600 calls','150 scenes; four settings'),('Repeat','9 models × 150 calls','Reuses original cases'),
        ('Easy colour','9 models × 360 calls','20 sequence IDs'),('Hard colour','9 models × 432 calls','18 sequence IDs'),
        ('Label follow-up','7 models × 288 calls','72 fresh sequence IDs')]
    values['inventory_table'] = md_table(['Experiment','Selected coverage','Responses','Shared structure'],
        [[a,b,f"{v['responses']:,}",c] for (a,b,c),v in zip(inventory_labels,d['inventory'])])
    values['difficulty_table'] = md_table(['Model','Gap 6 /72','Gap 4 /72','Gap 3 /72','All labelled /216'],
        [[pretty(m)]+[d['confirm']['accuracy'][m]['fill_hex_stroop'][lv] for lv in ('de06','de04','de03')]+[d['confirm']['model_details'][m]['correct']]
         for m in ('opus55','sonnet55')])
    values['loss_table'] = md_table(['Model','Correct → wrong','To misleading code','Other wrong box','Token cutoff'],
        [[pretty(m),d['confirm']['model_details'][m]['gap4']['loss']]+[d['confirm']['model_details'][m]['gap4_loss_breakdown'].get(k,0)
          for k in ('lure','other_wrong','cutoff')] for m in ('opus55','sonnet55','kimi')])
    values['model_table'] = '<div class="config-table" markdown="1">\n\n'+md_table(['Model','Saved identifier','Additional options','Temp.','Round 2'],
        [[pretty(m),'`'+v['id']+'`','`'+json.dumps(v['options'],separators=(',',':'))+'`',v['temperature'] if v['temperature'] is not None else 'None','Yes' if m in PANEL else 'No']
         for m,v in d['identities'].items()])+'\n\n</div>'
    format_rows = []
    for m in d['identities']:
        a,b = d['baseline'].get(m+'|integer'), d['baseline'].get(m+'|object')
        f = d['formats'].get(m)
        format_rows.append([pretty(m),a['correct'] if a else '—',b['correct'] if b else '—',
                           a['states'].get('cutoff',0) if a else '—',b['states'].get('cutoff',0) if b else '—',
                           f"{f['valid_gain']} / {f['valid_loss']}" if f else '—'])
    values['format_table'] = md_table(['Model','Integer','Object','Integer cap','Object cap','Valid gains / losses'],format_rows)
    values['cutoff_table'] = md_table(['Model / format','Cutoffs','32 tokens','Digits only','Zero reasoning / missing'],
        [[pretty(m)+' / '+fmt, *[d['baseline'][m+'|'+fmt]['cutoff_audit'][k] for k in ('n','reported_32_tokens','digits_only')],
          str(d['baseline'][m+'|'+fmt]['cutoff_audit']['reported_zero_reasoning'])+' / '+
          str(d['baseline'][m+'|'+fmt]['cutoff_audit']['missing_reasoning_count'])]
         for m,fmt in [('kimi','integer'),('haiku55','integer'),('sonnet55','integer'),('mistral','object'),('qwen30','object')]])
    values['format_reconciliation'] = ('For every paired model, the exact reconciliation is: **score change = rescued invalid answers − '
        'new invalid answers + valid gains − valid losses**. For Kimi this is 137 − 0 + 0 − 0 = 137. '
        'For Mistral it is 0 − 68 + 3 − 2 = −67. The verification checks this identity across all 17 pairs.')
    layout_rows = []
    for m in PANEL:
        if m not in d['layout']['cells']:
            continue
        v = d['layout']['cells'][m]; edge=d['layout']['h1_right_edge_labels_on'][m]
        layout_rows.append([pretty(m),v['ts0bd0'],v['ts0bd1'],v['ts1bd0'],v['ts1bd1'],f"{edge['a_correct']} → {edge['b_correct']}"])
    values['layout_table'] = md_table(['Model','Neither','Borders','Labels','Both','Right-edge: borders off → on'],layout_rows)
    values['repeat_table'] = md_table(['Model','Original','Repeat','Answers changed','Gained / lost'],
        [[pretty(m),v['a'],v['b'],v['answers_changed'],f"{v['gain']} / {v['loss']}"] for m,v in d['repeat'].items()])
    families = ['hex_lookalike','fill_hex','fill_hex_stroop','ball_hex','white_jnd']
    values['hard_table'] = md_table(['Model','Codes','Fill','Mislabel','Ball','White','Total','Lure'],
        [[pretty(m)]+[sum(d['hard']['accuracy'][m][p].values()) for p in families]+[d['hard']['totals'][m],
          sum(v['stroop_picked_lure'] for v in d['hard']['stroop'][m].values())] for m in PANEL])
    values['hard_override_examples'] = md_table(['Model','Gap','Plain correct /18','Labelled correct /18','Lure after correct','Lure after noncorrect'],
        [[pretty(m),gap,*[d['hard']['label_transitions'][m][lv][k] for k in
                         ('plain_correct','labelled_correct','correct_to_lure','noncorrect_to_lure')]]
         for m,lv,gap in [('sonnet55','de03','3'),('kimi','de12','12'),('haiku55','de12','12'),
                         ('opus55','de03','3'),('opus55','de01','1'),('opus55','de005','0.5')]])
    values['easy_totals'] = '; '.join(f'{pretty(m)} {sum(sum(v.values()) for v in d["easy"]["accuracy"][m].values())}' for m in PANEL)
    values['confirm_table'] = md_table(['Model','Gap 6','Gap 4','Gap 3','All /216','Lure /216','No label /72'],
        [[pretty(m)]+[d['confirm']['accuracy'][m]['fill_hex_stroop'][lv] for lv in ('de06','de04','de03')]+
         [d['confirm']['model_details'][m]['correct'],d['confirm']['model_details'][m]['lure'],d['confirm']['model_details'][m]['gap4']['a']]
         for m in PANEL if m in d['confirm']['model_details']])
    e = d['confirm']['example']
    for key, value in [('seq',e['seq']),('target',e['manifest']['target_code']),('truth',e['truth']),('lure',e['lure'])]:
        add('example_'+key,value,['/confirm/example'])
    for m in ('opus55','sonnet55'):
        for cond in ('plain','labelled'):
            at('example_'+m.replace('55','')+'_'+cond,'confirm','example','answers',m,cond)
    # Pull the displayed question from its actual saved request, never reconstruct it from prose.
    selected = next(v for v in d['inventory'] if v['arm']=='confirm')['selected_files']
    opus_path = next(p for p in selected if p.endswith('/opus55_sweep.jsonl'))
    requests = [json.loads(line) for line in (ROOT/opus_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    pair = [r for r in requests if r['seq_index']==e['seq'] and r['task'] in ('fill_hex:de04','fill_hex_stroop:de04')]
    require(len(pair)==2 and pair[0]['prompt']==pair[1]['prompt'], 'example prompt pairing')
    values['example_prompt'] = '\n'.join('> '+line if line else '>' for line in pair[0]['prompt'].splitlines())
    claims['example_prompt']={'value':pair[0]['prompt'],'display':values['example_prompt'],'source_file':opus_path,'case':e['seq']}
    values['example_pair'] = '<div class="pair pair-figure"><img src="../figures/example_plain.png" alt="Nine numbered colour boxes without colour-code overlays"><img src="../figures/example_labelled.png" alt="The same boxes with misleading colour-code overlays"></div>'
    figs = {
        'format':('01_format_decomposition','Figure 3. Object-minus-integer score decomposition on 150 matched cases per format. Red bars count net transitions involving invalid output or a cutoff; teal bars count net correctness transitions among cases valid in both formats. The components sum to the total score change.','format-figure'),
        'layout':('02_layout_borders','Figure 4. Correct responses on 24 targeted right-edge scenes with frame-number labels. Each model receives the same paired scenes. Across all labelled scenes the intervention repairs 99 responses and breaks 40.',''),
        'conflict':('03_misleading_labels','Figure 1. Outcomes on 216 fresh misleading-label cases per completed model. Each response is correct, a choice of the misleading target-code box, or another outcome. The final category includes invalid answers and token cutoffs. The dotted line is the 24-success expectation under uniform guessing.',''),
        'override':('08_override_on_solved_scenes','Figure 2. Previously correct gap-4 answers redirected to the misleading box. Numerators count correct-to-lure transitions; denominators count correct no-label answers, shown beside each bar. Each model received 72 pairs. This retrospective conditional description complements the full-denominator accuracies.',''),
        'hard_transitions':('09_hard_label_transitions','Figure S1. Exploratory hard-set transitions, 18 paired scenes per gap. The line counts correct no-label answers. Bars partition labelled lure choices by whether the same scene was answered correctly without labels. Lure choices after a plain failure are compatible with fallback, but do not establish a fallback mechanism.','hard-figure'),
        'penalty':('04_paired_label_penalty','Figure 4. Correct answers on 72 matched gap-4 scenes before and after adding misleading colour-code labels. The no-colour-code condition retains box numbers. Fills, truth, and question match within each pair; the treatment adds visible text as well as semantic conflict.',''),
        'hard':('05_hard_probe_profile','Figure S1. Hard discovery-set profiles. Cell numerators are correct counts and denominators are the number of calls in each family. Colour represents accuracy. The mixture and difficulty levels are specific to this benchmark.','hard-figure')}
    for key,(stem,caption,cls) in figs.items():
        values['figure_'+key] = f'<figure class="{cls}"><img src="../figures/{stem}.svg" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'
    values['references'] = '<ol class="refs">'+''.join(f'<li id="ref-{i}"><a href="{escape(r["url"])}">{escape(r["display"])}</a></li>' for i,r in enumerate(REFERENCES,1))+'</ol>'
    table_paths = {'inventory_table':'/inventory','difficulty_table':'/confirm/accuracy','loss_table':'/confirm/model_details',
                  'model_table':'/identities','format_table':'/baseline','cutoff_table':'/baseline','layout_table':'/layout','repeat_table':'/repeat',
                  'hard_table':'/hard','hard_override_examples':'/hard/label_transitions','easy_totals':'/easy/accuracy','confirm_table':'/confirm'}
    for key,path in table_paths.items():
        claims[key] = {'display':values[key], 'evidence_paths':[path], 'type':'derived_table_or_list'}
    return values, claims


def fill_template(template, values):
    keys = set(TOKEN.findall(template))
    require(keys <= values.keys(), 'Unknown manuscript tokens: '+', '.join(sorted(keys-values.keys())))
    text = TOKEN.sub(lambda m:values[m[1]],template)
    require('{{' not in text, 'Unresolved manuscript token')
    # Reference lists are local to the main manuscript; supplement prose has no numeric citations.
    text = re.sub(r'\[(\d+(?:,\s*\d+)*)\](?!\()',
                  lambda m:', '.join(f'[{n}](#ref-{n})' for n in re.findall(r'\d+',m[1])),text)
    return text


def render_html(text, stem, expected_pages):
    pieces=text.split('<!-- pagebreak -->')
    require(len(pieces)==expected_pages, f'{stem}: expected {expected_pages} source pages')
    sheets=[]
    for i,piece in enumerate(pieces,1):
        body=markdown.markdown(piece,extensions=['tables','fenced_code','md_in_html'])
        sheets.append(f'<section class="sheet" id="page-{i}"><div class="page-label">Working draft · {"Manuscript" if stem=="manuscript" else "Supplement"} · {i}/{len(pieces)}</div>{body}</section>')
    title='Presentation Sensitivity in Vision–Language Evaluation'+(' — Supplement' if stem=='supplement' else '')
    nav='<nav class="toolbar" aria-label="Manuscript files"><a href="../index.html">Evidence overview</a><a href="manuscript.html">Manuscript</a><a href="supplement.html">Supplement</a>'+f'<a href="{stem}.pdf">Download PDF</a><a href="{stem}.md">Markdown</a><a href="references.bib">BibTeX</a></nav>'
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head><body>{nav}<main>'+''.join(sheets)+'</main></body></html>'


def write_references():
    bib=[]
    for r in REFERENCES:
        fields=',\n'.join('  '+key+' = {'+value+'}' for key,value in r.items() if key not in ('key','type','display'))
        bib.append('@'+r['type']+'{'+r['key']+',\n'+fields+'\n}')
    (OUT/'references.bib').write_text('\n\n'.join(bib)+'\n',encoding='utf-8',newline='\n')
    (OUT/'references.json').write_text(json.dumps({'checked_date':'2026-12-14','references':REFERENCES},indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')


def export_pdfs():
    from playwright.sync_api import sync_playwright
    from pypdf import PdfReader
    review_dir=ROOT/'build/manuscript-review'
    review_dir.mkdir(parents=True,exist_ok=True)
    results={}
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1200,'height':1000})
        errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        for stem,expected in [('manuscript',8),('supplement',6)]:
            page.goto((OUT/f'{stem}.html').as_uri())
            page.wait_for_function('Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)')
            require(not page.evaluate('document.documentElement.scrollWidth>innerWidth'),f'{stem}: desktop overflow')
            page.screenshot(path=str(review_dir/f'{stem}-desktop.png'))
            page.emulate_media(media='print')
            page.pdf(path=str(OUT/f'{stem}.pdf'),prefer_css_page_size=True,print_background=True)
            page.emulate_media(media='screen')
            page.set_viewport_size({'width':390,'height':844})
            require(not page.evaluate('document.documentElement.scrollWidth>innerWidth'),f'{stem}: mobile overflow')
            page.screenshot(path=str(review_dir/f'{stem}-mobile.png'))
            page.set_viewport_size({'width':1200,'height':1000})
            reader=PdfReader(OUT/f'{stem}.pdf')
            page_text=[p.extract_text() or '' for p in reader.pages]
            results[stem]={'pages':len(reader.pages),'expected_pages':expected,
                           'page_text_characters':[len(t) for t in page_text],
                           'blank_pages':sum(not t.strip() for t in page_text),
                           'page_errors':list(errors), 'desktop_and_mobile_overflow':False}
        browser.close()
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-pdf',action='store_true',help='Generate text and HTML only; requires a later PDF build before delivery.')
    args=parser.parse_args()
    d=load_verified_data()
    values,claims=values_and_claims(d)
    content_hash=digest(DATA_PATH)
    for stem,pages in [('manuscript',8),('supplement',6)]:
        template=(OUT/f'{stem}.template.md').read_text(encoding='utf-8')
        text=fill_template(template,values)
        (OUT/f'{stem}.md').write_text(text,encoding='utf-8',newline='\n')
        (OUT/f'{stem}.html').write_text(render_html(text,stem,pages),encoding='utf-8',newline='\n')
    write_references()
    ledger={'schema_version':1,'analysis_date':'2026-12-14','evidence_file':'docs/paper/data.json',
            'evidence_sha256':content_hash,'raw_source_count':len(d['audit']['source_sha256']),
            'claims':claims, 'template_sha256':{p.name:digest(p) for p in OUT.glob('*.template.md')}}
    (OUT/'claims.json').write_text(json.dumps(ledger,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    pdf_results={} if args.no_pdf else export_pdfs()
    require(digest(DATA_PATH)==content_hash,'Evidence JSON changed during manuscript build')
    for path,sha in d['audit']['source_sha256'].items():
        require(digest(path)==sha,'Raw source changed during manuscript build: '+path)
    result={'documents':pdf_results,'source_hashes_unchanged':True,'claims':len(claims),'references':len(REFERENCES)}
    (OUT/'build-report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result))
    for stem, report in pdf_results.items():
        require(report['pages']==report['expected_pages'] and not report['blank_pages'],
                f'{stem}: PDF pagination failed; inspect build-report.json')


if __name__=='__main__':
    main()
