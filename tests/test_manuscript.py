"""Checks for stale evidence, unsupported substitutions, references, links, and PDF pagination."""
from html.parser import HTMLParser
import json
import re
from urllib.parse import unquote, urlsplit

import pytest
from pypdf import PdfReader

from analysis import paper_manuscript as manuscript
from analysis.paper_data import ROOT, digest

OUT = ROOT / 'docs/paper/manuscript'


def test_rejects_unresolved_prose_tokens():
    with pytest.raises(ValueError, match='Unknown manuscript tokens'):
        manuscript.fill_template('Observed {{unsupported_count}}.', {})
    assert manuscript.fill_template('Observed {{count}}.', {'count':'72'}) == 'Observed 72.'


def test_stale_source_hash_blocks_manuscript(tmp_path, monkeypatch):
    path=tmp_path/'data.json'
    path.write_text(json.dumps({'audit':{'source_sha256':{'README.md':'0'*64}}}),encoding='utf-8')
    monkeypatch.setattr(manuscript,'DATA_PATH',path)
    with pytest.raises(ValueError,match='Stale evidence source'):
        manuscript.load_verified_data()


def test_claim_ledger_and_data_sources_match():
    d=manuscript.load_verified_data()
    _,claims=manuscript.values_and_claims(d)
    saved=json.loads((OUT/'claims.json').read_text(encoding='utf-8'))
    assert saved['evidence_sha256'] == digest(manuscript.DATA_PATH)
    assert saved['claims'] == claims
    for filename,sha in saved['template_sha256'].items():
        assert digest(OUT/filename) == sha
    assert claims['total_responses']['value']==20544
    assert claims['confirm_difference_pp']['value']==pytest.approx(83/216)
    assert claims['interaction_pp']['value']==pytest.approx(33/72)
    assert claims['sonnet_lure_losses']['value']==41


def test_manuscript_matches_canonical_templates():
    values,_=manuscript.values_and_claims(manuscript.load_verified_data())
    for stem,n in [('manuscript',8),('supplement',6)]:
        template=(OUT/f'{stem}.template.md').read_text(encoding='utf-8')
        md=manuscript.fill_template(template,values)
        assert (OUT/f'{stem}.md').read_text(encoding='utf-8')==md
        assert (OUT/f'{stem}.html').read_text(encoding='utf-8')==manuscript.render_html(md,stem,n)
        assert '{{' not in md


class Links(HTMLParser):
    def __init__(self,text):
        super().__init__()
        self.links=[]; self.ids=set(); self.figures=0
        self.feed(text)

    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:
            assert attrs['id'] not in self.ids
            self.ids.add(attrs['id'])
        if tag in ('a','img'):
            if tag=='img':
                assert attrs.get('alt')
                self.figures+=1
            self.links.append(attrs.get('href' if tag=='a' else 'src',''))


def test_all_local_links_references_and_images_exist():
    docs={p.name:Links(p.read_text(encoding='utf-8')) for p in OUT.glob('*.html')}
    assert docs['manuscript.html'].figures==4
    assert docs['supplement.html'].figures==3
    for filename,doc in docs.items():
        for link in doc.links:
            u=urlsplit(link)
            if u.scheme or u.netloc:
                continue
            target=(OUT/unquote(u.path)).resolve() if u.path else OUT/filename
            assert target.exists(),f'{filename}: {link}'
            if u.fragment:
                linked=Links(target.read_text(encoding='utf-8'))
                assert u.fragment in linked.ids
    for n in range(1,len(manuscript.REFERENCES)+1):
        assert f'ref-{n}' in docs['manuscript.html'].ids
    bib=(OUT/'references.bib').read_text(encoding='utf-8')
    assert len(re.findall(r'^@(?:article|misc)\{',bib,re.M))==len(manuscript.REFERENCES)==10


def test_pdfs_have_expected_pages_and_no_spill_pages():
    report=json.loads((OUT/'build-report.json').read_text())
    for stem,n in [('manuscript',8),('supplement',6)]:
        doc=PdfReader(OUT/f'{stem}.pdf')
        assert len(doc.pages)==n
        for i,page in enumerate(doc.pages,1):
            text=page.extract_text()
            assert len(text)>700
            assert f'{i}/{n}' in text[:150],f'{stem}: unexpected page break on page {i}'
        assert report['documents'][stem]['page_errors']==[]
        assert report['documents'][stem]['blank_pages']==0
        assert not report['documents'][stem]['desktop_and_mobile_overflow']
    text='\n'.join(p.extract_text() for p in PdfReader(OUT/'manuscript.pdf').pages)
    for value in ['20,544','176/216','93/216','38.4','45.8']:
        assert value in text


def test_manuscript_prose_marks_limits_and_no_personal_paths():
    text=(OUT/'manuscript.md').read_text(encoding='utf-8')
    for term in ['retrospective','Author and affiliation details pending','prose–schema tension',
                 'does not prove equivalent colour perception','Qwen4-Max','Haiku was not included',
                 'without neutral','semantic conflict']:
        if term=='without neutral':
            assert 'Without matched neutral' in text
        else:
            assert term in text
    for p in OUT.iterdir():
        if p.suffix in ('.html','.md','.json','.bib'):
            assert b'\r\n' not in p.read_bytes(),f'{p.name}: use canonical LF for portable hashes'
            value=p.read_text(encoding='utf-8')
            assert not re.search(r'(?i)(?<![a-z])[a-z]:[/\\]|/users/|api[_-]?key\s*[:=]',value),p.name


def test_gap_specific_cutoff_statement_against_saved_responses():
    path=ROOT/'results/round2_hard_confirm_v1/opus55_sweep.jsonl'
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    counts=[sum(r['task']==f'fill_hex_stroop:{level}' and r['finish_reason']=='length' for r in rows)
            for level in ('de06','de04','de03')]
    assert counts==[2,4,6]


def test_cap_diagnostics_against_saved_usage_and_text():
    from analysis.paper_data import cutoff_audit
    d=manuscript.load_verified_data()
    index=json.loads((ROOT/'analysis/run_index.json').read_text())
    expected=[('kimi','integer',150,150,150),('haiku55','integer',147,147,147),
              ('sonnet55','integer',146,145,146),('mistral','object',114,0,0),('qwen30','object',65,0,0)]
    for model,fmt,n,digits,zeros in expected:
        cell=next(c for c in index['table_cells'] if c['model_alias']==model and c['answer_format']==fmt)
        rows=[json.loads(line) for line in (ROOT/cell['selected_path']).read_text().splitlines() if line]
        audit=cutoff_audit(rows)
        assert audit==d['baseline'][model+'|'+fmt]['cutoff_audit']
        assert audit['n']==audit['reported_32_tokens']==n
        assert audit['digits_only']==digits
        assert audit['reported_zero_reasoning']==zeros
        assert audit['empty']==0


def test_sequence_sign_test_keeps_repeated_positions_together():
    from analysis.paper_data import sequence_sign_test, state
    assert sequence_sign_test([3,2,-1,0])['p']==1
    assert sequence_sign_test([1]*10+[0])['p']==pytest.approx(2/1024)
    assert sequence_sign_test([0,0])['p']==1
    records={}
    for model in ('opus55','sonnet55'):
        rows=[json.loads(line) for line in (ROOT/f'results/round2_hard_confirm_v1/{model}_sweep.jsonl').read_text().splitlines() if line]
        records[model]={(r['task'],r['seq_index']):r for r in rows if r['task'].startswith('fill_hex_stroop:')}
    differences=[]
    for seq in range(100,172):
        differences.append(sum(int(state(records['opus55'][task,seq])=='correct')-
                               int(state(records['sonnet55'][task,seq])=='correct')
                               for task in ('fill_hex_stroop:de06','fill_hex_stroop:de04','fill_hex_stroop:de03')))
    assert sum(differences)==83
    saved=manuscript.load_verified_data()['confirm']['opus_minus_sonnet']['sequence_sign_test']
    assert saved==sequence_sign_test(differences)
    assert saved['positive']+saved['negative']+saved['ties']==72


def test_override_narrative_and_assistance_disclosure():
    text=(OUT/'manuscript.md').read_text(encoding='utf-8')
    assert text.index('### 4.1 A fresh follow-up')<text.index('### 4.3 Output validity')
    abstract=text.split('## Abstract')[1].split('## 1. Introduction')[0]
    assert '41 of 70' in abstract and 'all 47' in abstract and 'one of 72' in abstract
    assert 'Sonnet falls from 70/72 to 27/72' in abstract
    assert 'not exclusive fallback after failure' in text
    assert 'Sonnet is also an evaluated model' in text
    assert '[10](#ref-10)' in text
