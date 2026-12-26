"""Close the retrospective diagnostic, retaining all data and the prior index."""
from t1036_diagnostic import *
from t1036_diagnostic import _sha,_retired
import re
def main():
    meta=read(CARD);s.leases.verify_inputs(meta)
    v=read(TARGET/'START.json');assert _retired(v['pid'],v['ticks']) and _sha(CARD)==v['auth']
    assert _sha(TARGET/'RESULT.json')==read(TARGET/'END.json')['sha']=='117babb1885b8cb1fb715a15c80bb8c85a00b527a72e88481480205a73406dc1'
    z=read(TARGET/'RESULT.json');x=z['rows'];p=read(OUT/'FORECAST.json')['predictions'];r=s.end('read')
    assert len(x)==len(p)==len(r)==64
    bad=[v for v in x if v['missing']]
    assert len(bad)==16 and z['missing']==list(range(16)) and all(v['valid04'] for v in x)
    assert all(v['people'][1]['chosen']==v['people'][1]['hits']==[2,2,3,3,3] and not any(v['people'][1]['blind'][:2]) and v['people'][0]['valid'][0] for v in bad)
    assert z['loss']==z['fp']==[13,15]
    for j,rec in enumerate(x):
        a=p[j]['late'];arms=r[j]['arms']
        d=[min(a['history']+v) for v in a['free']]
        y=[min(arms[k]['gap']) for k in [3,2]]
        def diff(v):return (v[1]-v[0])*1000
        assert abs(diff(a['joint'])-diff(d)-rec['contact_delta_mm'])<1.e-9 and abs(diff(d)-diff(y)-rec['raw_error_mm'])<1.e-9
    sse=sum(v['net_error_mm']**2 for v in x)
    assert abs(sum(x[i]['net_error_mm']**2 for i in z['fp'])/sse-z['share'])<1.e-12
    assert not (TARGET/'LOCAL_READBACK.json').exists() and time.time_ns()-meta['start']<600e9
    msg=f"""# 后人稀疏回波与接触误报的影响

[事前核对范围](T1036_DIAGNOSTIC_PROTOCOL.md) · [前一轮逐例结果](T1035_THRESHOLD_RESULTS.md) · [64 例复核](../../../runs/t817_direction_control/t1036_diagnostic/RESULT.json) · [原始预测](../../../runs/t817_direction_control/t1035_evidence/FORECAST.json)

## 早期特征缺测

64 个起点里，原 0.2 秒特征可用 48 个。16 个缺测都来自常规层的两个独立布局，后人的实际命中数与无身份聚类选中数均按 2、2、3、3、3 变化，时刻分别为 0、0.2、0.4、0.6、0.8 秒。前人的圆弧提取全部可用。前两帧后人均未完全离开 270° 视场。算法要求至少一帧有 3 点，两个测量帧各不少于 2 点。仅检验可解性，改用 0 和 0.4 秒时 64/64 均能提取。该观测晚于原动作时刻，不能倒填为 0.2 秒的观测。速度在 0.5 秒才改变，因此这也没有消除变速前同历史互斥的问题。

## 晚期平方误差

以下分解使用全部 64 组已锁定输出，将未接触条件下的连续分量与置零造成的额外差值分开。单位为毫米。两例均为 U 实际未碰而报警，且正好是相较原分段新增的两例双安全漏保。

|起点|置零前差值误差|置零额外贡献|最终差值误差|
|---|---:|---:|---:|
|L13|{x[13]['raw_error_mm']:.3f}|{x[13]['contact_delta_mm']:.3f}|{x[13]['net_error_mm']:.3f}|
|L15|{x[15]['raw_error_mm']:.3f}|{x[15]['contact_delta_mm']:.3f}|{x[15]['net_error_mm']:.3f}|

接触判别一共改变 {z['changes']} 例连续输出。两例误报合计占全体最终平方误差 {z['sse'][1]:.3f} / {sse:.3f} = {z['share']*100:.2f}%。两例属于同一布局，不能解释为部署风险占比。保留所有样本。只用预测的接触分数机械地将净空置零，可能对小幅阈值误差过于敏感。下一步在独立布局比较分离预测任务，用连续估计给出幅度，对安全放行仍单列接触判断。仅改变连续读出不会挽回误拒，仍需单独检查保留率。

本块事后只读诊断，标量与矩阵独立核对，GPU 平方和复算为 {z['gpu']['enabled']}。没有新轨迹、拟合、重新预测、Actor 更新或相机。远端未核。
"""
    for link in re.findall(r'\]\(([^)]+)\)',msg):assert (D/link).is_file()
    with REPORT.open('x') as f:f.write(msg)
    assert REPORT.read_text()==msg
    files=[CARD,PRO,REPORT,HERE,Path(__file__),*sorted(TARGET.glob('*.json'))]
    assert sum(f.stat().st_size for f in files)<3*2**20
    receipt=TARGET/'LOCAL_READBACK.json';t.receipt(files,receipt)
    stamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    head=f"""{stamp} **T1036 事后独立核对完成。** [诊断与边界](day_20261206/global_static_fixed_panel/T1036_DIAGNOSTIC_RESULTS.md) · [原件](../runs/t817_direction_control/t1036_diagnostic/RESULT.json) · [收据](../runs/t817_direction_control/t1036_diagnostic/LOCAL_READBACK.json)。16 例早期缺测均为后人两帧各两束，未完全出视场。0.4 秒可解但不可倒填至 0.2 秒。L13、L15 两次 U 误报对应全部新增双安全漏保，占平方误差 {z['share']*100:.2f}%。0 仿真、0 拟合、0 Actor。核对进程已退出。SHA-256 {_sha(receipt)}。远端未核。

"""
    raw=INDEX.read_bytes();assert b'T1036_DIAGNOSTIC_RESULTS.md' not in raw
    tmp=INDEX.with_name('.T1036_status.new')
    with tmp.open('xb') as f:f.write(head.encode()+raw)
    tmp.chmod(INDEX.stat().st_mode&0o777)
    assert raw==INDEX.read_bytes();os.replace(tmp,INDEX)
    assert INDEX.read_bytes()==head.encode()+raw
    print(head)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard();main()
