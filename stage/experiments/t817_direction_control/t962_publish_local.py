"""Create a self-contained local review copy only. No network operations."""
from pathlib import Path
import re,hashlib,fcntl,zipfile,os
from t952_trial import fixed,read,write,cal,base,t,guard
HERE=Path(__file__).resolve()
R=fixed.RUNS;D=base.DOC;P=R/'t962_paper'
NAME='STAGE_MANUSCRIPT_20261215'
def main():
    cal.resource();guard()
    assert not (P/'LOCAL_READBACK.json').exists()
    a=read(R/'t962_sweep/audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['physics']==1320112 and not a['comparisons']['regular']['gate']
    assert read(P/'EVIDENCE_SHA256.json')['state']=='LOCAL_PASS'
    for n in ['t962_sweep','t962_review','t962_window_review','t962_visibility']:
        t.check_receipt(R/n/'LOCAL_READBACK.json')
    files=[D/(NAME+'.md'),D/(NAME+'.pdf'),D/'STAGE_REVIEW_20261215.md',D/'STAGE_METHOD_20261215.png',
        D/'STAGE_CLEARANCE_20261215.png',D/'T962_SWEEP_RESULTS.md',D/'T962_WINDOW_REVIEW.md',
        D/'T962_BRAKE_SOURCES.md',D/'T962_SWEEP_PROTOCOL.md',D/'T962_SWEEP_AUTHORIZATION.json',
        R/'t959_display/PAIRED.png',*[R/n/'LOCAL_READBACK.json' for n in ('t962_sweep','t962_review','t962_window_review','t962_visibility')]]
    count=0
    for f in files:
        if f.suffix!='.md':continue
        for url in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if url.startswith('https://'):continue
            assert (f.parent/url).resolve().is_relative_to(fixed.ROOT) and (f.parent/url).exists(),url
            count+=1
    print('local links',count)
    items={'manuscript.pdf':files[1].read_bytes()};draft=files[0].read_text()
    for j,source in enumerate(re.findall(r'!\[[^\]]*\]\(([^)]+)\)',draft),1):
        guard();f=(D/source).resolve()
        dest=f'figures/figure-{j}.png'
        draft=draft.replace(']('+source+')',']('+dest+')')
        items[dest]=f.read_bytes()
    assert j==3 and '../' not in draft
    items['manuscript.md']=draft.encode()
    items['README.md']=("""# 前后行人交叉时，非全向机器人何时应推进？

2026-12-15 · 中文研究初稿 · 供共同作者审阅

请先看 [PDF 正文](manuscript.pdf)。修改时使用 [Markdown 源稿](manuscript.md) 和同包的 figures 文件夹。PDF 内含书签，正文所引文献附原始链接。此副本只改了源稿中三幅图的相对地址。

本稿将主实验、训练代价追试和原系统迁移分开。请重点检查第 5 节的起点分组、第 6 节的负结果和第 8.2 节的实际可见性。图中 T950 表示跟踪基线，T952 表示含原安全代价的冻结策略。图 3 两条曲线依据原始几何绘制。作者、单位、资助与刊会模板尚未填写。

本包只包含论文、三幅图和校验清单，不含训练数据、模型或第三方代码。SHA256SUMS 用于核对本包内容，不能证明实验可独立复现。""").encode()
    items['SHA256SUMS']=''.join(hashlib.sha256(raw).hexdigest()+'  '+name+'\n' for name,raw in items.items()).encode()
    target=D/'STAGE_REVIEW_COPY_20261215.zip'
    with zipfile.ZipFile(target,'x') as z:
        for fn,raw in items.items():
            inf=zipfile.ZipInfo(fn,date_time=(2026,12,15,0,0,0))
            inf.compress_type=zipfile.ZIP_DEFLATED;z.writestr(inf,raw)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and set(z.namelist())==set(items)
        for name,b in items.items():assert b==z.read(name)
    files+=[target,*sorted(HERE.parent.glob('t962_*.py')),HERE.with_name('t962_chain.sh')]
    files+=sorted(f for f in P.rglob('*') if f.is_file())
    assert len(files)==len(set(files))
    guard()
    t.receipt(files,P/'LOCAL_READBACK.json')
    print('LOCAL PASS',len(files),read(P/'LOCAL_READBACK.json')['bytes'],target.stat().st_size)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
