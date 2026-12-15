"""Build the three offline paper pages and downloadable evidence.

    python -B -m analysis.paper_site

Uses saved responses only. Does not modify historical results, run models, or contact a provider.
"""
import csv
from html import escape as E
import json
from pathlib import Path
import platform

import numpy as np
import PIL

from analysis.paper_data import ROOT, NAMES, PANEL, build_data, digest, require
from analysis.paper_figures import build_figures

OUT = ROOT / 'docs/paper'

CSS = '''
:root{--ink:#243247;--muted:#586572;--paper:#f6f4ef;--teal:#00796f;--red:#b64b3c;--line:#d8dcda;--wash:#e9efeb}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--teal);text-underline-offset:3px}a:hover{color:var(--red)}a:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid var(--teal);outline-offset:4px}
header{background:#fffdf8;border-bottom:1px solid var(--line)}.top{max-width:1200px;margin:auto;padding:23px 32px;display:flex;align-items:center;justify-content:space-between;gap:20px}
.brand{font-weight:750;font-size:15px;letter-spacing:.07em;text-transform:uppercase;color:var(--ink);text-decoration:none}nav{display:flex;gap:25px;flex-wrap:wrap}nav a{font-size:14px;text-decoration:none}nav a[aria-current=page]{font-weight:800;border-bottom:2px solid var(--teal)}
main{max-width:1200px;margin:auto;padding:58px 32px 70px}.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-weight:750;font-size:12px;color:var(--teal)}h1,h2,h3{line-height:1.16;letter-spacing:-.025em;font-weight:500;font-family:Georgia,"Times New Roman",serif}h1{font-size:clamp(38px,5.1vw,66px);max-width:920px;margin:20px 0 23px}h2{font-size:34px;margin:0 0 20px}h3{font-size:24px;margin:28px 0 12px}.lead{font-size:21px;line-height:1.55;max-width:850px}.meta{font-size:13px;color:var(--muted)}.measure{max-width:850px}
.hero{padding-bottom:36px;border-bottom:1px solid var(--line)}.verdict{background:var(--wash);border-left:4px solid var(--teal);padding:22px 26px;margin:30px 0}.verdict p:first-child{margin-top:0}.verdict p:last-child{margin-bottom:0}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:25px;margin:35px 0 0}.metric{border-top:2px solid var(--ink);padding-top:14px}.metric strong{display:block;font:42px/1.1 Georgia,serif}.metric span{font-size:14px;color:var(--muted)}
section{padding:45px 0 5px;scroll-margin-top:20px}p{margin:14px 0}.kicker{font:700 12px system-ui;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin-bottom:13px}.split{display:grid;grid-template-columns:1.1fr .9fr;gap:35px}.note{border-top:2px solid var(--red);padding:12px 0;color:var(--muted);font-size:15px}.note strong{color:var(--ink)}
figure{margin:27px 0 35px;background:white;border:1px solid var(--line);padding:20px}figure img{display:block;width:100%;height:auto}figcaption{font-size:14px;color:var(--muted);margin:18px 4px 0;line-height:1.55}.downloads{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:11px;font:12px system-ui}.downloads a{font-weight:700}.caption-copy{margin-left:auto}
button{border:1px solid var(--line);border-radius:3px;background:#fff;color:var(--ink);padding:8px 12px;cursor:pointer;font:13px system-ui}button:hover{background:var(--wash)}.toolbar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:24px 0}select{padding:9px;border:1px solid var(--line);background:#fff;color:var(--ink);font:14px system-ui}label{font-size:14px}
.table-wrap{overflow:auto;margin:20px 0 30px;border:1px solid var(--line);background:#fff}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45}th,td{padding:12px 15px;text-align:left;border-bottom:1px solid #e8eae7;vertical-align:top}thead th{background:#edf0eb;font-weight:700;white-space:normal}tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}tbody th{font-weight:650}tbody tr:hover{background:#f8faf6}td.num,th.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}code{font:13px ui-monospace,Consolas,monospace;overflow-wrap:anywhere}pre{background:#e9ece7;padding:18px;overflow:auto;font-size:13px}details{margin:18px 0;border-top:1px solid var(--line);padding:14px 0}summary{cursor:pointer;font-weight:700}.pill{display:inline-block;border:1px solid var(--line);padding:3px 8px;font-size:12px;font-weight:700;white-space:nowrap}.ok{color:var(--teal)}.limited{color:var(--red)}.toc{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;margin:28px 0}.draft{background:white;padding:26px;border-left:3px solid var(--ink)}.stimuli{display:grid;grid-template-columns:1fr 1fr;gap:18px}.stimuli img{width:100%;border:1px solid var(--line)}.stimuli p{font-size:13px}.references li{margin:12px 0}footer{padding:25px 32px;border-top:1px solid var(--line);font-size:12px;color:var(--muted);max-width:1200px;margin:auto}.print{margin-left:auto}.empty{color:var(--muted)}
@media(max-width:700px){.top{align-items:flex-start;flex-direction:column;padding:20px}nav{gap:20px}main{padding:30px 18px}h2{font-size:29px}.lead{font-size:19px}.metrics{gap:12px}.metric strong{font-size:32px}.metric span{font-size:12px}.split,.stimuli{grid-template-columns:1fr}figure{padding:7px}th,td{padding:10px}.caption-copy{margin-left:0}}
@media print{body{background:white;font-size:10pt}header,footer,.toolbar,.toc,.downloads{display:none}main{padding:0;max-width:none}h1{font-size:30pt}h2{font-size:22pt}section{padding-top:22px}figure,.verdict,.metrics{break-inside:avoid}figure{border:0;padding:0}figcaption{font-size:9pt}table{font-size:9pt}.table-wrap{overflow:visible}a{color:inherit}details>*{display:block}.hero{padding-bottom:15px}.lead{font-size:14pt}}
'''

JS = '''
document.querySelectorAll('[data-copy]').forEach(b=>b.addEventListener('click',async()=>{
 const t=document.getElementById(b.dataset.copy).innerText;
 try{await navigator.clipboard.writeText(t);b.textContent='Copied';}catch(e){b.textContent='Select caption to copy';}
}));
document.querySelectorAll('[data-print]').forEach(b=>b.addEventListener('click',()=>window.print()));
const dataEl=document.getElementById('capacity-data');
if(dataEl){const data=JSON.parse(dataEl.textContent);const model=document.getElementById('model');const task=document.getElementById('task');const setting=document.getElementById('setting');
 function update(){const rows=data[model.value][task.value];document.getElementById('capacity-rows').innerHTML=Object.entries(rows).map(([n,v])=>`<tr><th scope="row">${n} frames</th><td class="num">${v[setting.value]} / 10</td><td class="num">${v[setting.value]*10}%</td></tr>`).join('');document.getElementById('capacity-status').textContent=`${model.options[model.selectedIndex].text}; ${task.options[task.selectedIndex].text}; ${setting.options[setting.selectedIndex].text}. Ten scenes in each row.`;}
 [model,task,setting].forEach(x=>x.addEventListener('change',update));update();}
'''

CAPTIONS = {
 '01_format_decomposition': 'Figure 1. Object-minus-integer changes on the original 150 cases. The red component counts gains and losses involving an invalid answer or cutoff; the teal component counts correctness changes among cases valid in both formats. The two components sum to the total score change. Valid-in-both cases are a diagnostic subset, not a replacement denominator.',
 '02_layout_borders': 'Figure 2. Adding tile borders on 24 fresh right-edge scenes with frame labels. Each model sees the same scenes. Across the fixed eight-model panel, 43 responses change from wrong to correct and none change from correct to wrong. At the scene level, 14 improve and none worsen; 10 tie. The scene sign test is two-sided p = 0.000122. Qwen4-Max is excluded because no layout attempt completed.',
 '03_misleading_labels': 'Figure 3. Fresh misleading-label follow-up: 216 labelled scenes per completed model, with 72 at each CIEDE2000 gap (6, 4 and 3). Correct responses, choices of the box carrying the misleading target code, and other outcomes partition every response. Invalid answers and token cutoffs remain in the denominator. Uniform guessing would yield 24 correct on average. Qwen4-Max is excluded after two incomplete attempts; Haiku was not in this follow-up.',
 '04_paired_label_penalty': 'Figure 4. Adding misleading colour-code labels to the same 72 colour scenes at gap 4, with the same question and answer positions. The no-label condition still has box-number labels. Counts are recomputed from raw answers; all cutoffs count as wrong. This retrospective paired contrast isolates the effect of adding the labels as rendered, including text occlusion and semantic conflict; it does not isolate a cognitive mechanism.',
 '05_hard_probe_profile': 'Figure 5. Correct responses by hard-probe family. Four families contain 90 calls each and pure-white detection contains 72, for 432 per model. Colours encode percentages and cells show counts. Difficulty levels and repeated sequence IDs share structure, so the 432 calls are not 432 independent draws of all scene properties. These scores describe the tested mixture, not a universal model ranking.',
 '06_grid_size': 'Figure 6. Layout accuracy at 16, 25, 36, 49 and 64 frames. Each point contains 30 calls: three tasks and 10 scenes per task under one label/border setting. Lines only connect tested sizes. The plot does not establish a maximum readable frame count, and 30/30 does not establish population accuracy above 90%. Consult the task explorer to avoid hiding task-specific failures.',
 '07_repeat_changes': 'Figure 7. Decoded-answer changes between the selected original object-format run and one repeat on the same 150 cases, images, prompts, model IDs and saved request options. Changes range from 1 to 25 per model. Invalid or cut-off outputs decode to no answer. Two runs measure one observed disagreement rate, not a stable estimate of provider randomness or future reliability.'}


CAPTIONS.update({
 '08_override_on_solved_scenes': 'Figure 8. Correct no-label answers redirected to the misleading box at gap 4. Each model receives 72 pairs; the denominator beside each bar is its number of correct no-label answers. These conditional rates are retrospective descriptions of observed transitions, not estimates of latent visual ability.',
 '09_hard_label_transitions': 'Figure 9. Exploratory hard-set pairs, 18 scenes per gap. Lines count correct no-label answers. Stacked bars partition lure choices into those after correct and noncorrect plain answers. Opus also overrides previously correct answers at narrow gaps; the plot does not establish an exclusive fallback policy.'})


def name(m):
    return E(NAMES.get(m, m))


def pct(v):
    return f'{100*v:.1f}%'


def pp(v):
    return f'{100*v:+.1f}'


def interval(v):
    return f'{100*v[0]:.1f} to {100*v[1]:.1f}'


def ptext(p):
    return f'{p:.2g}' if p >= .001 else f'{p:.2e}'


def table(headers, rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join(f'<th scope="col">{E(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<th scope="row">{c}</th>' if i == 0 else f'<td>{c}</td>' for i,c in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'


def figure(key):
    caption = E(CAPTIONS[key])
    return f'''<figure id="{key}"><img src="figures/{key}.svg" alt="{caption}" loading="lazy">
<figcaption id="cap-{key}">{caption}</figcaption><div class="downloads"><span>Download figure</span>
<a href="figures/{key}.svg" download>SVG</a><a href="figures/{key}.pdf" download>PDF</a><a href="figures/{key}.png" download>PNG</a>
<button class="caption-copy" data-copy="cap-{key}">Copy caption</button></div></figure>'''


def page(filename, title, body):
    links = [('index.html','Findings'), ('evidence.html','Explore the evidence'), ('methods.html','Methods & claims'),
             ('manuscript/manuscript.html','Manuscript')]
    nav = ''.join(f'<a href="{f}"'+(' aria-current="page"' if f == filename else '')+f'>{label}</a>' for f,label in links)
    text = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)} | Frame Mosaic</title><meta name="description" content="Offline analysis of frame mosaics, answer formats, colour probes and misleading labels."><style>{CSS}</style></head>
<body><header><div class="top"><a class="brand" href="index.html">Frame Mosaic / Research notes</a><nav aria-label="Paper pages">{nav}</nav></div></header>
<main>{body}</main><footer>Analysis dated 14 December 2026 · Saved experimental responses · Local, offline pages · <a href="data.json">Derived data and source hashes</a> · <a href="README.md">Reproduction</a></footer>
<script>{JS}</script></body></html>'''
    (OUT / filename).write_text(text, encoding='utf-8', newline='\n')


def overview(d):
    c = d['confirm']; diff = c['opus_minus_sonnet']; l = d['layout']['scene_bootstrap']
    return f'''
<div class="hero"><div class="eyebrow">Paper evidence review · 14 December 2026</div>
<h1>Correct colour answers can become text-directed errors.</h1>
<p class="lead">The clearest result is a paired transition: adding misleading labels redirects answers that were correct on the same scene without labels. The paper now leads with that finding, supported by the format and layout experiments.</p>
<div class="metrics"><div class="metric"><strong>{d['selected_responses']:,}</strong><span>selected responses across six analyses</span></div>
<div class="metric"><strong>43 → 0</strong><span>right-edge responses repaired versus broken by borders</span></div>
<div class="metric"><strong>41 / 70</strong><span>Sonnet?s previously correct answers redirected to the lure at gap 4</span></div></div></div>
<div class="verdict"><p><strong>Enough data to write a bounded empirical paper: yes.</strong> The large effects do not need another broad model sweep before drafting. We have controlled images, saved requests and responses, a layout intervention, one repeat, a harder probe set, and a follow-up fixed before its run.</p>
<p><strong>Enough to claim a universal visual capacity limit or a general cause of text bias: no.</strong> The evidence concerns these synthetic images and deployed configurations. Publication still needs careful positioning against prior work, a reproducible supplement, and claims that respect the controls we actually ran.</p></div>
<div class="toolbar"><a href="evidence.html">Explore every result →</a><a href="methods.html#readiness">See what is sufficient and what is missing →</a><button class="print" data-print>Print / save PDF</button></div>
<section id="override"><div class="kicker">Central finding / paired answers</div><h2>Override is observable; fallback is a hypothesis.</h2>
<p>At gap 4, Sonnet switches to the misleading box on <strong>41/70</strong> previously correct scenes, Kimi on <strong>47/47</strong>, and Opus on <strong>1/72</strong>. Across all 72 pairs, their accuracies change 70?27, 47?0, and 72?62 respectively. These are retrospective transitions within matched scenes.</p>
{figure('08_override_on_solved_scenes')}
<p>The exploratory hard ladder adds a difficulty axis. Opus overrides six of eight plain successes at gap 1 and all five at gap 0.5. Sonnet, Kimi and Haiku exhibit overrides at wider gaps. The records support differences in when overrides appear; a policy of using labels only when vision fails would go beyond them.</p>
<p><a href="manuscript/manuscript.html">Read the revised manuscript ?</a> ? <a href="manuscript/CONTROL_PLAN.md">Concrete follow-up plan ?</a></p></section>
<section id="format"><div class="kicker">Finding 01 / response protocol</div><h2>A bad score can begin after the image was read.</h2>
<div class="measure"><p>Changing the required response from a bare integer to <code>{{"answer": N}}</code> rescues Kimi from 0 to 137 correct, Haiku from 3 to 124, and Sonnet from 0 to 135. Most of these rescued cases previously failed the output rule or hit the 32-token cap. Mistral moves the other way, from 88 to 21.</p>
<p>That is evidence that <strong>measured task performance depends strongly on the answer protocol</strong>. It is not evidence that the wrapper makes a model see better. The prose still requests an integer, while the schema requires an object; a schema-consistent prompt control was not run.</p></div>{figure('01_format_decomposition')}</section>
<section id="layout"><div class="kicker">Finding 02 / spatial presentation</div><h2>Some apparent frame errors were boundary errors.</h2>
<div class="measure"><p>In the original mosaics, an object near a tile’s right edge could sit beside the next tile’s number. The fresh layout experiment added borders while preserving the scene pairing. On the 24 targeted right-edge scenes, borders repaired 43 responses across eight models and broke none.</p>
<p>The fixed-panel improvement is <strong>{100*l['estimate']:.1f} percentage points</strong> (retrospective scene-bootstrap 95% interval {interval(l['ci95'])} percentage points). More importantly, 14 scenes improved and none worsened when models were kept together as one panel. This is not 192 independent scene replications.</p>
<p><strong>The effect is strongest in that targeted subset.</strong> Across all 150 scenes with frame labels, borders repair 99 responses but break 40, a net gain of 59/1,200 model–scene pairs (+4.9 points). Hy4 gains eight and loses eight overall. Borders are helpful on average here, not harmless in every case.</p>
<p>Paper claim: <strong>tile boundaries reduced right-edge errors in the tested mosaics.</strong> The causal interpretation belongs to the border intervention as rendered; borders can change local pixels and visual grouping together.</p></div>{figure('02_layout_borders')}</section>
<section id="labels"><div class="kicker">Finding 03 / competing visual cues</div><h2>The models can find a colour, then choose its false label.</h2>
<div class="measure"><p>The fresh follow-up uses nine coloured boxes, with one wrong box carrying the target hex code. Opus scores 176/216 and Sonnet 93/216. On paired scenes, Opus alone is correct 89 times and Sonnet alone six times: the prespecified exact McNemar test gives p = {ptext(diff['p'])}.</p>
<p>The difference is <strong>{pp(diff['delta'])} percentage points</strong>, with a retrospective interval of {interval(diff['ci95'])} points when all three levels of the same sequence ID are resampled together. The five completed DeepInfra models score 0–19/216; none exceeds the prespecified chance criterion after retaining the planned six-model correction family.</p></div>{figure('03_misleading_labels')}
<div class="split"><div><h3>The more revealing comparison</h3><p>At gap 4, Sonnet goes from <strong>70/72 to 27/72</strong> when labels are added to the same scenes. Of its 43 losses, <strong>41 become choices of the misleading label</strong>. Opus goes from 72/72 to 62/72, with just one loss becoming a misleading-label choice.</p>
<p>The difference between their label penalties is <strong>45.8 percentage points</strong> (retrospective paired bootstrap interval {interval(diff['gap4_interaction']['ci95'])}). This directly compares how adding labels changes each model’s performance at the same difficulty.</p></div>
<aside class="note"><strong>What this does not establish</strong><p>Near-equal no-label scores are not proof of equal colour perception. Text also covers part of the fill. Neutral text, correctly matched codes, arbitrary strings, and a stronger instruction to ignore codes were not tested. The result supports susceptibility to the rendered misleading labels, not a unique internal mechanism.</p><p>Qwen4-Max never completed this follow-up. Haiku was not included. Neither has a follow-up score.</p></aside></div>{figure('04_paired_label_penalty')}</section>
<section id="capacity"><div class="kicker">Finding 04 / limits of the benchmark</div><h2>We have a presentation result, not a universal frame limit.</h2>
<div class="measure"><p>The easy colour probes put Opus and Sonnet at 360/360. The harder probes spread model scores from 115 to 295 out of 432. This is a useful shift away from ceiling effects, but it is also a different task mixture. A 64-frame mosaic and a nine-box colour task measure different things.</p>
<p>Opus scores 596/600 in the layout study. When a model remains near the ceiling at the largest tested grid, a maximum readable frame count has not been found. Each task-by-size-by-setting cell has just ten scenes; perfect performance there is still imprecise.</p>
<p>Meanwhile, identical saved inputs and options produce 1–25 changed decoded answers in one repeat per model. Small ranking differences deserve caution even when aggregate scores look stable.</p></div>{figure('06_grid_size')}</section>
<section id="draft"><div class="kicker">Drafting aid / original text</div><h2>A defensible paper angle</h2>
<p><strong>Working title:</strong> <em>Presentation Sensitivity in Vision?Language Evaluation: When Misleading Labels Override Correct Colour Answers</em></p>
<div class="draft" id="draft-abstract"><p>Misleading text can redirect an answer that was correct without labels. On 72 matched colour scenes, Sonnet changes from 70 to 27 correct: 41 of its 70 previously correct answers become choices of the misleading target-code box. Kimi redirects all 47 plain successes; Opus redirects one of 72, with nine other losses comprising wrong answers and cutoffs. The decomposition is retrospective; the parent experiment prospectively compared Opus and Sonnet on 216 fresh labelled cases. An exploratory difficulty ladder shows that Opus also overrides correct answers as colour differences narrow. Supporting format and layout experiments distinguish output validity and frame-boundary effects. The main result is the measured replacement of correct colour answers by responses directed to misleading text.</p></div>
<div class="downloads"><button data-copy="draft-abstract">Copy draft abstract</button><a href="methods.html#related">Related work and novelty boundaries →</a></div>
<p class="meta">This is a proposed framing for the current evidence, not a claim of journal or conference acceptance.</p></section>'''


def evidence(d):
    c = d['confirm']; details = c['model_details']; order = sorted(details, key=lambda m: -details[m]['correct'])
    inventory = table(['Analysis','Selected configurations','Responses','Sampling structure'], [
        ['Matched-768 formats','35 model × format runs; 18 models','5,250','75 scene groups; labels off/on; models share cases'],
        ['Fresh layout','8 models × 600','4,800','150 scenes × four label/border settings'],
        ['Repeat','9 models × 150','1,350','Reuses original cases; one repeat'],
        ['Easy colour probes','9 models × 360','3,240','20 sequence IDs; six probes × three levels'],
        ['Hard colour probes','9 models × 432','3,888','18 sequence IDs; shared ladders and paired fills'],
        ['Fresh label follow-up','7 models × 288','2,016','72 sequence IDs; three labelled levels plus one control']])
    ct = table(['Model','Correct /216','Misleading box /216','Cutoffs /216','Accuracy 95% Wilson interval','Chance p, Holm family of 6'],
        [[name(m),str(details[m]['correct']),str(details[m]['lure']),str(details[m]['cutoffs']),interval(details[m]['wilson'])+'%',
          ptext(details[m]['above_chance_holm6']) if 'above_chance_holm6' in details[m] else 'Not in this test family'] for m in order])
    gt = table(['Model','No labels → labels /72','Label penalty, pp','95% paired interval, pp','Gains / losses','Lost to misleading box'],
        [[name(m),f"{details[m]['gap4']['a']} → {details[m]['gap4']['b']}",pp(details[m]['gap4']['delta']),interval(details[m]['gap4']['ci95']),
          f"{details[m]['gap4']['gain']} / {details[m]['gap4']['loss']}",str(details[m]['correct_to_lure_gap4'])] for m in order])
    lt = table(['Model','Losses to misleading box','Losses to other wrong boxes','Losses to cutoff','Losses to invalid output'],
        [[name(m)]+[str(details[m]['gap4_loss_breakdown'].get(k,0)) for k in ['lure','other_wrong','cutoff','invalid']] for m in order])
    rt = table(['Model','Original → repeat /150','Answers changed','Gained / lost correct','Score delta, pp','Paired 95% interval, pp'],
        [[name(m),f"{v['a']} → {v['b']}",str(v['answers_changed']),f"{v['gain']} / {v['loss']}",pp(v['delta']),interval(v['ci95'])] for m,v in d['repeat'].items()])
    ft = table(['Model','Integer → object /150','Rescued invalid','Lost to invalid','Valid-in-both gains / losses','Total delta'],
        [[name(m),f"{v['a']} → {v['b']}",str(v['rescued_invalid']),str(v['lost_invalid']),f"{v['valid_gain']} / {v['valid_loss']}",f"{v['b']-v['a']:+d}"] for m,v in d['formats'].items()])
    bt = table(['Model / format','Correct /150','Valid but wrong','Invalid (not cutoff)','Cutoff','95% accuracy interval'],
        [[name(key.split('|')[0])+' / '+key.split('|')[1],str(v['correct']),str(v['states'].get('wrong',0)),str(v['states'].get('invalid',0)),str(v['states'].get('cutoff',0)),interval(v['wilson'] if v['bootstrap_boundary'] else v['ci95'])+('% (Wilson reference)' if v['bootstrap_boundary'] else '% (scene bootstrap)')] for key,v in sorted(d['baseline'].items())])
    models = [m for m in PANEL if m in d['layout']['models']]
    opts = ''.join(f'<option value="{m}">{name(m)}</option>' for m in models)
    e = c['example']; example = ''
    if e:
        at = table(['Model','No-label answer','Misleading-label answer'], [[name(m),str(v['plain']),str(v['labelled'])] for m,v in e['answers'].items()])
        example = f'''<h3>One traceable example</h3><p>Gap 4, sequence {e['seq']}; correct box <strong>{e['truth']}</strong>, misleading code in box <strong>{e['lure']}</strong>. This is the lowest sequence ID meeting a declared illustrative rule: both Opus and Sonnet solve the no-label scene; Opus solves the labelled scene; Sonnet chooses its misleading code. It illustrates a failure mode, not its prevalence.</p>
<div class="stimuli"><div><img src="figures/example_plain.png" alt="Nine numbered colour boxes without colour-code labels"><p>No colour-code labels</p></div><div><img src="figures/example_labelled.png" alt="The same nine colour boxes with mismatched colour-code labels"><p>Misleading colour-code labels</p></div></div>
<p class="meta">RGB pixels regenerated from the generator and verified against the saved pixel hashes. Saved target: <code>{E(e['manifest']['target_code'])}</code>. Display scaling and monitor colour management may affect human appearance.</p>{at}'''
    return f'''<div class="hero"><div class="eyebrow">Evidence notebook / counts, contrasts, and examples</div><h1>Read the counts behind the claims.</h1>
<p class="lead">All headline counts below are recomputed from saved raw answers. Incomplete retries are excluded as whole model runs. A response is an observation; it is not automatically an independent scene.</p></div>
<div class="toc"><a href="#inventory">Coverage</a><a href="#confirm">Fresh follow-up</a><a href="#hard">Hard probes</a><a href="#layout">Frame-size explorer</a><a href="#repeat">Repeat</a><a href="#format">Answer format</a></div>
<div class="toolbar"><a href="data.json" download>Download all derived data (JSON)</a><a href="confirm.csv" download>Follow-up table (CSV)</a><a href="formats.csv" download>Format table (CSV)</a><button class="print" data-print>Print / save PDF</button></div>
<section id="inventory"><h2>20,544 selected responses, several different designs</h2>{inventory}<p class="meta">Not counted here: historical coarse sweeps, pilot probes, thinking configurations, failed or superseded attempts. The 1,350 repeat responses reuse the original cases; they do not add new scenes. Denominators remain fixed for every selected completed run.</p></section>
<section id="confirm"><h2>The fresh misleading-label follow-up</h2>{figure('03_misleading_labels')}{ct}
<p class="meta">Wilson intervals are marginal binomial reference intervals, not simultaneous intervals or guarantees about new tasks. The main cross-model effect uses a sequence-group bootstrap in the findings page. A zero observed success rate can have a positive upper bound; we do not report a zero-width bootstrap interval as proof of impossibility.</p>
<h3>The paired label effect at gap 4</h3>{gt}<p>Every completed model loses correct answers when misleading labels are added at gap 4, and none gains a correct answer on this pairing. The paired contrasts are retrospective. Exact McNemar p-values corrected over these seven model contrasts and their bootstrap intervals are included in <a href="data.json">data.json</a>.</p>
<h3>Where the lost answers went</h3>{lt}<p>Opus’s ten losses contain four token cutoffs, one misleading-label choice, and five other wrong choices. Sonnet’s 43 losses contain 41 misleading-label choices and two other wrong choices, with no cutoffs. The label-penalty contrast measures scored task success, including the cap; it is not a pure measure of label-following. Treating Opus’s four gap-4 cutoffs as correct would make its penalty smaller, not erase its advantage.</p>
<p>The five completed DeepInfra models are numerically below the uniform-guessing expectation of 24/216, and they choose the misleading box 183–215 times. This is a directed error pattern, not evidence of merely random answers. We retain the planned above-chance test rather than retroactively changing the confirmatory alternative.</p>
<p>The input question and the fills are identical within these pairs. The treatment adds mismatched codes to every box. That jointly introduces visible text, coverage of coloured pixels, and semantic conflict; neutral-text controls are still absent.</p>{example}</section>
<section id="hard"><h2>The hard set separates behaviours better than the easy set.</h2>{figure('05_hard_probe_profile')}{figure('09_hard_label_transitions')}
<p><a href="label_transitions.csv" download>All paired label transitions (CSV)</a>. On the hard set, Haiku makes 58 correct-to-lure transitions out of 62 plain successes. Opus makes 17 out of 67. The latter has 22 additional lure choices after plain failures. Counts describe paired answers; a plain failure does not establish that colour information was unavailable.</p>
<p>The easy set yields 360/360 for both Opus and Sonnet, while no model selects its pure-white text lure. The hard set changes several things together: four boxes become nine, target colours vary, decoys get closer, and codes become easier to confuse. Therefore the easy-to-hard difference is not an isolated estimate of the effect of any one change.</p>
<p>Opus and Sonnet score 295 and 281 out of 432 in the hard discovery set. The original paired aggregate comparison is 37 versus 23 discordant responses (p ≈ 0.09). That does not prove equivalence. The targeted follow-up establishes a gap on misleading labels at gaps 6, 4 and 3; it does not establish dominance on every probe.</p>
<p class="meta">The older report compares adjacent models after ranking them. The new data export includes all 36 model pairs with a complete-family Holm adjustment, plus sequence-group intervals. Those are retrospective diagnostics, not new confirmatory tests. The main text avoids significance-based model “tiers.”</p></section>
<section id="layout"><h2>How performance changes with grid size</h2>{figure('06_grid_size')}
<div class="toolbar"><label>Model <select id="model">{opts}</select></label><label>Task <select id="task"><option value="moving_dot">First red frame</option><option value="tile_probe">Find the red star</option><option value="count_events">Count yellow-star frames</option></select></label>
<label>Presentation <select id="setting"><option value="ts1bd1">Frame labels + borders</option><option value="ts1bd0">Frame labels only</option><option value="ts0bd1">Borders only</option><option value="ts0bd0">Neither</option></select></label></div>
<p id="capacity-status" class="meta" aria-live="polite"></p><div class="table-wrap"><table><thead><tr><th>Grid size</th><th class="num">Correct</th><th class="num">Accuracy</th></tr></thead><tbody id="capacity-rows"></tbody></table></div>
<noscript>The interactive table needs JavaScript. All values are available in data.json under layout.task_size.</noscript>
<p>There are only ten scenes per task, grid size, and presentation setting. For 10/10, a 95% Wilson reference interval is about 72%–100%. Even 30/30 pooled across three tasks has a lower Wilson bound of about 88.6%. Neither certifies a population success rate above 90%.</p></section>
<section id="repeat"><h2>One repeat shows answer instability.</h2>{figure('07_repeat_changes')}{rt}<p>Aggregate score changes do not survive the nine-model Holm correction. That means this repeat does not demonstrate a score shift; it does not establish stable individual answers. Temperature is 0 where supported, omitted for Claude, and the models retain different reasoning controls. Provider execution and model updates are not experimentally isolated.</p></section>
<section id="format"><h2>Decomposing the answer-format effect</h2>{ft}<details><summary>All 35 original selected model-format cells</summary>{bt}</details>
<p class="meta">Rescued invalid plus valid gains minus lost invalid minus valid losses equals the total delta in every row. The validity categories treat output-cap terminations as wrong even if a usable answer appears in truncated text. The 95% baseline intervals resample 75 scene groups within task × grid-size strata, keeping both frame-label settings together. At 0/150 or 150/150 the displayed Wilson reference interval avoids a misleading zero-width bootstrap interval; it does not model within-scene dependence.</p></section>
<script type="application/json" id="capacity-data">{json.dumps(d['layout']['task_size']).replace('<','\\u003c')}</script>'''


def methods(d):
    identities = table(['Alias','Saved model identifier','Saved request options','Temperature'],
        [[E(m),'<code>'+E(v['id'])+'</code>','<code>'+E(json.dumps(v['options']))+'</code>',str(v['temperature']) if v['temperature'] is not None else 'Omitted'] for m,v in sorted(d['identities'].items())])
    claims = table(['Proposed claim','Assessment','What supports it / what limits it'], [
        ['Answer format changes measured success','Supported in this protocol','35 selected model-format runs; paired transitions identify output-validity contributions. No schema-consistent prose control.'],
        ['Borders reduce right-edge errors','Supported in the targeted design','Fresh paired scenes; 14 improved, 0 worsened, 10 tied across the fixed panel. Only 24 targeted scenes.'],
        ['Opus outperforms Sonnet on these misleading labels','Supported by the fixed follow-up','176 vs 93 /216; prespecified paired test. Scope: these gaps, images, prompts and deployed settings.'],
        ['Adding misleading labels lowers gap-4 accuracy','Supported retrospectively','Identical fills and questions; 72 paired scenes per model. Semantic conflict and visual text coverage are not separated.'],
        ['The five completed DeepInfra models cannot resist labels','Too strong','None met the prespecified above-chance rule. This does not prove an intrinsic inability across prompts or tasks.'],
        ['The models have equal colour perception','Not established','72/72 versus 70/72 with p=0.50 does not prove equivalence; the check covers gap 4 only.'],
        ['A universal frame-capacity limit is known','Not established','Largest tested grid is 64; strongest model remains near ceiling. Ten scenes per task/size/setting.'],
        ['This is the first demonstration of text overriding vision','Not established','Typographic robustness and visual Stroop effects already have direct prior work.'],
        ['We have enough to draft an empirical paper','Yes, with bounded claims','The remaining work is synthesis and publication validation; a larger claim requires a focused new control.']])
    return f'''<div class="hero"><div class="eyebrow">Methods, provenance, and claim boundaries</div><h1>Enough evidence for which claim?</h1><p class="lead">A large response count helps only when the design answers the question. This page separates completed evidence, remaining publication work, and experiments needed for stronger claims.</p></div>
<div class="toc"><a href="#readiness">Readiness</a><a href="#statistics">Statistics</a><a href="#audit">Audit</a><a href="#models">Model configurations</a><a href="#related">Related work</a></div>
<section id="readiness"><h2>Start writing; keep the claim bounded.</h2>{claims}
<h3>Remaining work for the current paper</h3><p><strong>No additional model run is a blocker to drafting the bounded paper.</strong> The author should select the main contribution and target venue, then review the narrative, figure captions, and source citations. The offline numerical checks are handled by the generator; human acceptance of the scientific framing remains separate.</p>
<p>The existing source repository also contains older prose with overstrong null-result interpretations and a legacy derived summary with machine-specific absolute paths. The new pages use repository-relative provenance and corrected wording. Those historical publication artifacts need a targeted cleanup before another public release; this task does not rewrite history or push anything.</p>
<h3>If a stronger claim is essential, collect the corresponding control.</h3>
{table(['Stronger claim','Exact additional artifact','Inputs / acceptance criterion','Owner and next action'], [
 ['Semantic conflict, separated from text coverage','A paired neutral / truthful / misleading-label control protocol','Same scenes, font, placement, cap and model options; independent fresh seeds; primary misleading-minus-neutral contrast with a paired interval.','Assistant drafts protocol; author approves scope and paid budget before inference.'],
 ['Reliable capacity at a chosen grid size','A capacity protocol with a prespecified target accuracy','Choose a target such as 90%, tasks and interval rule; choose sample size before running. At 10/10 the current data cannot certify 90%.','Author specifies practical threshold; assistant designs the focused experiment.'],
 ['Repeatability of model rankings','A repeated-call protocol for the same selected cases','Several independent runs per case, timestamps and provider IDs; report within-case variation, not only leaderboard means.','Assistant prepares protocol only if ranking stability is a central claim.'],
 ['Answer schema improves task success independently of prompt conflict','A schema-consistent prompt control','Cross response schema with matching prose; keep images, caps and saved request options fixed.','Assistant drafts the matched design; author decides whether the format result is central.']])}
<p class="meta">These are optional extensions for stronger claims, not an instruction to launch another sweep. A new hypothesis and stopping rule should be fixed before new results are inspected.</p></section>
<section id="statistics"><h2>Statistical choices in this report</h2>
<p><strong>Scoring:</strong> decode the complete raw response as exactly an integer or an object with the sole integer field <code>answer</code>, as appropriate. A call is correct only if the finish reason is <code>stop</code> and the value equals the saved truth. Booleans, extra fields, prose, errors, and token cutoffs do not earn credit. Invalid and cutoff observations stay in selected-run denominators.</p>
<p><strong>Selection:</strong> the baseline uses only the run index’s selected paths. Round 2 uses the saved folder order; a later attempt replaces a model’s earlier attempt whole. Qwen4-Max is excluded from layout and the confirmatory follow-up because no permitted attempt completed. Its completed hard, easy, and repeat runs remain eligible. Pilots and partial attempts are not concatenated into complete runs.</p>
<p><strong>Prespecified evidence:</strong> retain the original layout scene sign test and the follow-up Opus–Sonnet exact two-sided McNemar test. For the six planned DeepInfra chance tests, an uncompleted Qwen4-Max test contributes p=1 to a six-test Holm family. The older page used the five completed tests; this makes no difference to the present all-negative decision, but the planned family is more faithful.</p>
<p><strong>Retrospective estimates:</strong> this analysis adds label-penalty contrasts, a gap-4 difference in label penalties, format decomposition, and interval estimates after results were available. They are labelled exploratory or retrospective, never presented as preregistered discoveries.</p>
<p><strong>Intervals:</strong> baseline and repeat effects use the existing 4,000-replicate bootstrap over 75 scene groups, stratified by task and grid size (seed 20261211). New effects use 10,000 percentile bootstrap replicates (seed 20261214). The confirmatory follow-up resamples its 72 sequence IDs within the nine answer-position strata, retaining all three labelled gaps together. The gap-4 effect retains the no-label and labelled pair. The layout interval resamples its 24 right-edge scenes with all eight models held together. The hard-set pairwise diagnostics resample 18 sequence IDs, retaining the full probe/level structure.</p>
<p><strong>Scope of uncertainty:</strong> these intervals describe variation across the sampled synthetic scene design for a fixed model panel. They do not include uncertainty from model choice, training data, provider changes or future prompts. A single generated scene family is not a sample of all natural images.</p>
<p><strong>Boundary proportions:</strong> nonparametric bootstrap intervals collapse at 0% or 100% when every observation is identical. The displayed per-model follow-up accuracy intervals and boundary baseline cells therefore use Wilson’s binomial interval as a clearly labelled reference. The data export retains bootstrap values with boundary flags; a zero-width interval is not proof of a zero population rate. The main paired effect intervals retain group structure. Reusing a deterministic bootstrap seed across contrasts gives reproducibility, not independent uncertainty estimates.</p>
<p><strong>Multiple comparisons:</strong> new gap-4 label effects report Holm correction across seven completed models. The data export includes all 36 hard-set model pairs rather than only neighbours chosen after seeing ranks; their exact McNemar p-values still treat paired calls as exchangeable independent units, so sequence-group intervals are supplied and these p-values remain diagnostic. Do not turn non-significant contrasts into equivalence claims or model tiers.</p>
<p><strong>Interpretation of colour gaps:</strong> CIEDE2000 describes the rendered colour differences, not a measured human threshold in this experiment. For colour-cloud probes, the target’s nearest neighbour is allowed up to 1.5 times the nominal gap. Display, resizing, and provider image preprocessing can affect visible differences.</p></section>
<section id="audit"><h2>What was checked, and what was not</h2>
<div class="verdict"><p><strong>Passed in this build:</strong> regrading all {d['selected_responses']:,} selected responses; selected coverage and duplicate checks; cross-model input-image equality in each selected round-2 arm; saved prompt hashes and truths; response model identifiers and request options; archived round-2 source hashes and manifest hashes; reproduction of the four existing round-2 numerical summaries.</p>
<p>The baseline response hashes are checked against the existing run index. New hashes in <a href="data.json">data.json</a> record the current input bytes; they do not retroactively prove that previously unanchored files were never changed.</p></div>
<p>Manifest hashes reproduce the runner’s newline-normalized text hashing. Archived source snapshots and raw response files use byte hashes. The paper does not use local absolute paths in generated provenance.</p>
<p>Stored requests are evidence of what was sent. They do not verify hidden provider preprocessing, parameter enforcement, unchanged weights behind a model ID, or a common vision-token budget. The output cap is 32, but reasoning controls differ across models. A missing reasoning counter is unknown, not zero.</p>
<h3>Offline reproduction</h3><pre><code>python -B -m analysis.paper_site
python -B -m pytest -p no:cacheprovider tests/test_paper.py -q</code></pre>
<p>The command writes only the new paper pages, figures, JSON, CSV and reproduction notes under <code>docs/paper/</code>. It reads historical sources without rewriting them. Run with the existing project environment; no model key, server or GPU is required.</p>
<p><strong>Historical image-test environment:</strong> the layout and easy-probe manifests hash encoded PNG bytes. The original runs used Pillow 11.0.0; Pillow 12.2 uses different PNG compression on this machine. Their two historical manifest-regeneration tests therefore require the archived Pillow version. The new paper analysis validates saved records directly, and its two regenerated example images match decoded-pixel hashes under Pillow 12.2. The experiment notes already document the encoding distinction.</p>
<p><strong>Dependency choice:</strong> the existing NumPy + Matplotlib stack (BSD-style / Matplotlib open-source licences, no service fees, local CPU) supplies calculations and static SVG/PNG/PDF exports. An alternative is adding SciPy’s BSD-licensed statistical routines; that would add a dependency without changing the exact small tests needed here. We keep the installed stack and test the statistics against known cases.</p>
<p class="meta">Build environment: Python {E(platform.python_version())}, NumPy {E(np.__version__)}, Pillow {E(PIL.__version__)}. Rendering the two example images includes an RGB-pixel comparison to the saved manifest. Raw input hashes are checked again after the build.</p></section>
<section id="models"><h2>These are comparisons of deployed configurations.</h2><p>The identifiers below are read from saved responses. They are not a claim that these providers still serve the same weights today. Request options differ, and Claude sampling temperature is omitted.</p>{identities}</section>
<section id="related"><h2>Position the contribution carefully.</h2>
<p>Using a grid of frames for video questions and finding vulnerability to text inside images both predate this experiment. The plausible contribution here is a controlled, auditable set of presentation interventions, their failure decomposition, and the fresh targeted follow-up. A full literature review is still required before a novelty claim.</p>
<ol class="references"><li><a href="https://arxiv.org/abs/2403.18406">Kim et al. (2024), An Image Grid Can Be Worth a Video</a>. Establishes the image-grid approach to video question answering. Our synthetic localization and counting tasks are not a substitute for its natural-video evaluation.</li>
<li><a href="https://arxiv.org/abs/2504.04893">Westerhoff et al., SCAM: A Real-World Typographic Robustness Evaluation for Multimodal Foundation Models</a> (2025; revised 2026). Direct prior work on misleading text embedded in images. This rules out treating the general phenomenon as newly discovered here.</li>
<li><a href="https://arxiv.org/abs/2610.12650">Teker et al. (2026), Feature Competition and Its Representational Origins in Vision Language Models</a>. A close visual Stroop comparison studying text–colour conflict and internal representations. Our saved response study cannot make the same representation-level claims.</li>
<li><a href="https://lakens.github.io/statistical_inferences/09-equivalencetest.html">Lakens, Equivalence Testing and Interval Hypotheses</a>. Explains why a non-significant difference is not evidence of equivalence, and why meaningful equivalence bounds must be specified.</li></ol>
<p class="meta">Sources checked on 14 December 2026. This is a focused positioning check, not an exhaustive systematic review.</p></section>'''


def examples(d):
    from gen.probes_hard import scene, render
    import hashlib
    e = d['confirm']['example']
    if not e:
        return
    for probe, key, filename in [('fill_hex','plain_manifest','example_plain.png'),
                                 ('fill_hex_stroop','manifest','example_labelled.png')]:
        im = render(scene(probe, 'de04', e['seq']))
        require(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest() == e[key]['pixel_sha256'], 'example pixels changed')
        im.save(OUT / 'figures' / filename)


def exports(d):
    (OUT / 'data.json').write_text(json.dumps(d, indent=2, ensure_ascii=True)+'\n', encoding='utf-8', newline='\n')
    for file, heads, rr in [
        ('confirm.csv', ['model','correct_of_216','lure_of_216','plain_of_72','labelled_of_72','label_penalty_pp','ci_low_pp','ci_high_pp','correct_to_lure'],
         [[m,v['correct'],v['lure'],v['gap4']['a'],v['gap4']['b'],100*v['gap4']['delta'],100*v['gap4']['ci95'][0],100*v['gap4']['ci95'][1],v['correct_to_lure_gap4']] for m,v in d['confirm']['model_details'].items()]),
        ('formats.csv',['model','integer_of_150','object_of_150','rescued_invalid','lost_invalid','valid_gain','valid_loss'],
         [[m,v['a'],v['b'],v['rescued_invalid'],v['lost_invalid'],v['valid_gain'],v['valid_loss']] for m,v in d['formats'].items()]),
        ('label_transitions.csv',['arm','model','level','pairs','plain_correct','labelled_correct','correct_to_lure','noncorrect_to_lure','conditional_override_rate'],
          [[arm,m,lv,v['n'],v['plain_correct'],v['labelled_correct'],v['correct_to_lure'],v['noncorrect_to_lure'],v['override_rate']] for arm in ('hard','confirm') for m,levels in d[arm]['label_transitions'].items() for lv,v in levels.items()]),
         ('repeat.csv',['model','original_of_150','repeat_of_150','changed_answers','gained','lost'],
         [[m,v['a'],v['b'],v['answers_changed'],v['gain'],v['loss']] for m,v in d['repeat'].items()])]:
        with (OUT / file).open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f, lineterminator='\n'); w.writerow(heads); w.writerows(rr)
    (OUT / 'captions.md').write_text('# Figure captions\n\n'+'\n\n'.join(CAPTIONS.values())+'\n', encoding='utf-8', newline='\n')
    (OUT / 'README.md').write_text('''# Paper evidence pages

Open `index.html` locally. The pages work without a server or external assets.

- `index.html`: synthesis, claim scope, draft abstract.
- `evidence.html`: full tables, paired control, example stimuli, frame-size explorer.
- `methods.html`: statistics, audit, limitations, model options, related work.
- `figures/`: nine figure sets in SVG, PDF and PNG, plus two verified example PNGs.
- `data.json`: all derived statistics and repository-relative input SHA-256 values.
- `confirm.csv`, `formats.csv`, `repeat.csv`, `label_transitions.csv`: reusable tables.
- `captions.md`: original captions for the figures.
- `manuscript/`: eight-page manuscript, six-page supplement, editable templates, and BibTeX.

Build the manuscript with `python -B -m analysis.paper_manuscript` after building these pages.

Regenerate from the repository root: `python -B -m analysis.paper_site`.
Validate: `python -B -m pytest -p no:cacheprovider tests/test_paper.py -q`.
Use `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` for the repository's isolated test collection.

Historical image-byte tests in `tests/test_probes.py` and `tests/test_round2.py`
require Pillow 11.0.0 (the original PNG encoder). Pillow 12.2 changes encoded PNG
hashes even when decoded pixels agree; this is documented in `docs/round2_plan.md`.
The new paper analysis and its tests work with Pillow 12.2.0.

The report reads frozen results. It makes no model calls, needs no keys, and does not
modify historical logs, manifests or summaries. The baseline and fresh arms retain
their own denominators. A response count is not an independent-scene count.

Generated on 2026-12-14. All newly added contrasts and intervals are retrospective.
The existing tests specified before the follow-up remain labelled separately.
Publication and scientific framing still require the author's review.
''', encoding='utf-8', newline='\n')


def main():
    d = build_data()
    OUT.mkdir(parents=True, exist_ok=True)
    build_figures(d, OUT / 'figures')
    examples(d)
    exports(d)
    page('index.html', 'Findings', overview(d))
    page('evidence.html', 'Explore the evidence', evidence(d))
    page('methods.html', 'Methods and claims', methods(d))
    for path, expected in d['audit']['source_sha256'].items():
        require(digest(path) == expected, f'input modified during build: {path}')
    print(json.dumps({'selected_responses':d['selected_responses'], 'pages':3, 'figure_sets':9,
                      'source_files_hashed':len(d['audit']['source_sha256']), 'output':'docs/paper/index.html'}))


if __name__ == '__main__':
    main()
