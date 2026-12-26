"""Local review copy, no external publication. Run with the bundled pypdf runtime."""
import os,fcntl,json,hashlib,subprocess,re,zipfile
from pathlib import Path
from pypdf import PdfWriter,PdfReader
ROOT=Path(__file__).resolve().parents[3]
D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
E=Path(__file__).resolve().parent
R=ROOT/'stage/runs/t817_direction_control'
P=R/'t964_paper'
def sha(b):return hashlib.sha256(b).hexdigest()
def urls(p):
    return [u.get_object()['/A'].get('/URI') for u in p.get('/Annots',[]) if '/A' in u.get_object()]
def page(p,i):
    return subprocess.check_output(['pdftoppm','-png','-f',str(i),'-l',str(i),'-singlefile','-scale-to','900',str(p)])
def main():
    assert os.sched_getaffinity(0)=={14}
    main=D/'STAGE_MANUSCRIPT_20261215.pdf';supp=D/'T964_SUPPLEMENT.pdf'
    out=D/'STAGE_RISK_REVIEW_20261215.pdf'
    bundle=D/'STAGE_RISK_REVIEW_20261215.zip'
    assert not out.exists() and not bundle.exists()
    w=PdfWriter()
    w.append(str(main),outline_item='一　前后行人交叉与恢复推进')
    w.append(str(supp),outline_item='二　动作条件动态风险预测与安全强化学习')
    w.add_metadata({'/Title':'非全向车辆导航研究 | 闭环对照与动作条件风险预测','/Author':'Stage 研究稿'})
    with out.open('xb') as f:w.write(f)
    w.close();reader=PdfReader(out);assert len(reader.pages)==14
    fingerprints=[];j=0
    for name in [main,supp]:
        for i,p in enumerate(PdfReader(name).pages,1):
            v=reader.pages[j];j+=1
            assert len(p.extract_text())>300 and p.extract_text()==v.extract_text() and urls(p)==urls(v)
            ref=page(name,i);combined=page(out,j);assert ref==combined
            fingerprints.append(dict(page=j,source=name.name,source_page=i,render_sha256=sha(ref),links=urls(v),characters=len(p.extract_text())))
    with (P/'PAGE_CHECK.json').open('x') as f:json.dump(fingerprints,f,indent=2,ensure_ascii=False)
    docs=[out,main,supp,D/'T964_SUPPLEMENT.md',D/'STAGE_MANUSCRIPT_20261215.md',D/'STAGE_METHOD_20261215.png',D/'STAGE_CLEARANCE_20261215.png',D/'T963_PAIRED_EFFECT.png',D/'T964_RETURN_GEOMETRY.png']
    docs+=sorted(D.glob('T963*.md'))+sorted(p for p in D.glob('T964*.md') if p not in docs)
    docs+=[D/'T963_RISK_AUTHORIZATION.json',D/'T964_REAR_AUTHORIZATION.json']
    sources=[*sorted(E.glob('t963*.py')),*sorted(E.glob('t964*.py')),E/'t963_chain.sh',E/'t964_chain.sh',E/'t962_manuscript.py']
    ev=[P/'PAGE_CHECK.json',R/'t963_risk/audit/FAILED.json',R/'t963_risk/audit_recovered/RESULT.json',
       R/'t963_risk/score/RESULT.json',R/'t963_risk/fit/RESULT.json',R/'t963_risk/test/FIT_SEAL.json',
       R/'t963_attribution/RESULT.json',R/'t964_rear/fit/RESULT.json',R/'t964_rear/audit/RESULT.json',R/'t964_diagnosis/RESULT.json',R/'t964_surface/RESULT.json']
    for n in ['t963_risk','t963_attribution','t963_report','t964_rear','t964_diagnosis','t964_surface']:
        ev.append(R/n/'LOCAL_READBACK.json')
    files=docs+sources+ev
    assert len(files)==len(set(files))
    data={str(p.relative_to(ROOT)):p.read_bytes() for p in files}
    data['README.md']=('''# Stage 论文内审材料

请先阅读 stage/docs/day_20261206/global_static_fixed_panel/STAGE_RISK_REVIEW_20261215.pdf。前十页为此前的闭环研究，后四页为本次动作条件预测与风险学习补充。两部分保留各自页码。原始 Markdown、四幅插图、协议、关键程序、原始失败记录、独立核查结果及收据按仓库相对路径组织。

此包便于审稿核查，未包含全部仿真依赖、完整物理原件或历史稿引述的全部归档。涉及仓库其他文件的相对链接须在本地仓库内打开。请勿重新运行已完成的采集与拟合服务。可在解压目录运行 sha256sum -c SHA256SUMS 校验内容。

本次两项预测检验均未达到登记门槛。未进行策略更新，未重跑全场与外部方法，未证明导航优势。只完成本地核查，远端未核。
''').encode()
    data['SHA256SUMS']=''.join(sha(b)+'  '+k+'\n' for k,b in sorted(data.items())).encode()
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for k,b in data.items():z.writestr(k,b)
    with zipfile.ZipFile(bundle) as z:
        assert len(z.namelist())==len(data) and z.testzip() is None
        for k,b in data.items():assert sha(z.read(k))==sha(b)
    print(len(fingerprints),sum(len(v['links']) for v in fingerprints),len(data),bundle.stat().st_size,sha(bundle.read_bytes()))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
