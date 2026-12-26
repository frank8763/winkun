"""Check the v5 reference list, in-text callouts and PDF/DOCX destinations.
Run from the repository root with python -I -B on CPU 14. The default is offline.
Only --fetch-metadata requests public Crossref records. No manuscript is transmitted.
"""
import datetime, hashlib, json, os, re, sys, time, unicodedata, urllib.request
from pathlib import Path
from docx import Document
from pypdf import PdfReader

D=Path("stage/docs/day_20261206/global_static_fixed_panel")
V=D/"submission_T1090_v5"
R=Path("stage/runs/t817_direction_control/t1091_v5_citations")
E=Path("stage/experiments/t817_direction_control")
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(cond, why):
    if not cond: raise ValueError(why)
def norm(t): return re.sub(r'[^a-z0-9]', '', unicodedata.normalize("NFKC",t).lower())
def compact(t):return ''.join(t.split()).replace('’',"'").replace('–','-')
def now():return datetime.datetime.now().astimezone().isoformat()
def read(p):return json.loads(p.read_bytes())
def fetch(doi):
    req=urllib.request.Request("https://api.crossref.org/works/"+doi,headers={"Accept":"application/json","User-Agent":"StageBibliographyCheck/1.0"})
    with urllib.request.urlopen(req,timeout=15) as r:
        raw=r.read()
    msg=json.loads(raw)["message"]
    return dict(doi=msg["DOI"],title=msg["title"][0],author_surnames=[a["family"] for a in msg["author"]],
                year=msg["published"]["date-parts"][0][0],volume=msg.get("volume"),pages=msg.get("page"),
                article=msg.get("article-number"),venue=msg["container-title"][0],source=req.full_url,
                at=now(),crossref_response_sha256=hashlib.sha256(raw).hexdigest())
def main():
    require(os.sched_getaffinity(0)=={14},'CPU 14 required')
    require(sys.argv[1:] in [[],['--fetch-metadata']],'unknown option')
    ledger=(D/'T1090_V5_SHA256.txt').read_text().splitlines()
    require(len(ledger)==7 and all(h(D/n)==s for s,n in (ln.split(None,1) for ln in ledger)),'v5 hash mismatch')
    rows=(E/'paper_t1090/refs.txt').read_text().splitlines()
    doc=Document(V/'Manuscript_Anonymous.docx')
    pdf=PdfReader(V/'Manuscript_Anonymous.pdf')
    require(len(rows)==9 and len(pdf.pages)==17,'wrong revision')
    refs=doc.paragraphs[-9:]
    require([p.text for p in refs]==rows,'DOCX list differs from sources')
    pages=[p.extract_text() for p in pdf.pages]
    body=(E/'paper_t1090_v5/manuscript_anon.md').read_text()
    bodies=[body,'\n'.join(p.text for p in doc.paragraphs[:-9]),'\n'.join(pages[:-1])]
    for source in bodies:
        require(re.findall(r'\[(\d+)\]',source)==list('123456789'),'callout order or count')
    require(re.findall(r'\[(\d+)\]',pages[-1])==list('123456789'),'PDF reference numbering')
    urls=[p.hyperlinks[0].address for p in refs]
    annots=[a.get_object() for a in pdf.pages[-1]['/Annots']]
    links=[a['/A']['/URI'] for a in sorted(annots,key=lambda x:-float(x['/Rect'][3])) if '/URI' in a.get('/A',{})]
    require(links==urls and len(set(urls))==9,'PDF link order')
    # The three records below were transcribed from PMLR and the arXiv version page.
    source={3:dict(title='PairwiseNet: Pairwise Collision Distance Learning for High-dof Robot Systems',author_surnames=['Kim','Park'],year=2023,volume='229',pages='2863-2877',source='https://proceedings.mlr.press/v229/kim23d.html'),
            5:dict(title="Don't Risk It!: Trajectory-Conditioned Distributional Risk for LiDAR-Only Crowd Navigation",author_surnames=['Pulicken','Nanwani','Sharma','Singamaneni','Singh','Krishna'],year=2026,source='https://arxiv.org/abs/2610.40050v1'),
            7:dict(title='Trust Region Policy Optimization',author_surnames=['Schulman','Levine','Abbeel','Jordan','Moritz'],year=2015,volume='37',pages='1889-1897',source='https://proceedings.mlr.press/v37/schulman15.html')}
    result=[]
    for i,(line,url,p) in enumerate(zip(rows,urls,refs),1):
        require(line.startswith(f'[{i}] ') and line.endswith(url) and len(p.hyperlinks)==1,'DOCX target '+str(i))
        require(compact(line) in compact(pages[-1]),'PDF reference '+str(i))
        locs=[j+1 for j,t in enumerate(pages[:-1]) if f'[{i}]' in t]
        require(locs==[2 if i<9 else 16],('citation page',i,locs))
        if i in source:
            meta=source[i]; require(url==meta['source'],'proceedings or preprint target')
        else:
            path=R/f'crossref_{i}.json'
            doi=url.removeprefix('https://doi.org/')
            if sys.argv[1:] and not path.exists():
                record=fetch(doi)
                with path.open('x') as out: json.dump(record,out,indent=2,ensure_ascii=False);out.write('\n')
                time.sleep(.25)
            meta=read(path)
            require(meta['doi'].lower()==doi.lower(),('doi',i))
        authors,title_and_venue=line.split('“')
        title,venue=title_and_venue.split(',”')
        require(norm(title)==norm(meta['title']),('title',i))
        ns=[n.strip().split()[-1] for n in re.split(r', | and ',authors.removeprefix(f'[{i}] ').rstrip(', '))]
        require(ns==meta['author_surnames'],('author order',i,ns,meta['author_surnames']))
        require(f"({meta['year']})" in venue,('year',i))
        if meta.get('volume'):require(' '+meta['volume']+', ' in venue,('volume',i))
        if meta.get('pages'):require(meta['pages'] in venue.replace('–','-'),('pages',i))
        if i==6: require('113, 238701 (2014)' in venue,'APS article number')
        if i==5: require('2610.40050v1, preprint (2026)' in venue,'preprint version')
        result.append(dict(reference=i,cited_on_page=locs[0],reference_page=17,destination=url,record=meta))
    print(json.dumps(dict(result='V5_REFERENCE_AND_LINK_CHECK_PASS',references=result,metadata_scope='Title, author surnames in order, year, volume and page range where applicable. APS article number checked against journal. Claim support reviewed separately.',crossref_records=6,proceedings_records=2,preprints=1,doi_landing_pages_all_readable=False),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
