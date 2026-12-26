from t1178_control import *
import json, hashlib, os
def run():
 with locked():
  out=R/'t1192_longitudinal_forecast'; assert not (out/'REPORT.md').exists() and not (out/'RECEIPT.sha256').exists()
  assert sha(S)=='fc79c7252d34c849f684c2a6b3b012580eb147b696aac0b0b309e72bea661dda'
  res=load(out/'CORRECTED_RESULT.json')['findings']; fail=[p.name for p in out.glob('FAILURE*')]
  entry='''2026-12-20 14:55 **T1192 第 5 拍纵移残差的只读续接结果未过门槛：预测数组封存成功，主算脚本签名错误后保留失败原件，随后仅用已封存数组作分段索引纠正；等权残差平均把转向配对降至 243/286、总配对 809/858，损害此前正确 18 对，持续 9 对仅修复 3 对，F0035 仍错。** [协议](day_20261206/global_static_fixed_panel/T1192_LONGITUDINAL_FORECAST_PROTOCOL.md) · [报告](../runs/t817_direction_control/t1192_longitudinal_forecast/REPORT.md) · [纠正结果](../runs/t817_direction_control/t1192_longitudinal_forecast/CORRECTED_RESULT.json) · [失败原件](../runs/t817_direction_control/t1192_longitudinal_forecast/FAILURE_1797749599389983997.json) · [收据](../runs/t817_direction_control/t1192_longitudinal_forecast/RECEIPT.sha256)

T1192 仅使用第 5 拍六帧和当拍动作已封存的三条预测轨迹，零训练、零策略更新、零未来真值输入。COLD5 与 MAIN5 数组 SHA 相同。CPU 独审先完成，主算阶段因脚本调用签名错误中止，原失败、错误中间结果与纠正结果均保留。纠正只取已封存累计偏移的首拍末端和全窗末端，不重新预测、不重读物理轨迹。转向 243/286、总 809/858、驱动 284/286、斜对 282/286。此前正确 238 对中 18 对损害，当前 48 错中修复 23 对，持续 9 对修复 3 对，F0035 未修复。五折只按历史族哈希分层，未用于拟合、调参或选择。所有更严格训练前门及 T1091-R1、T1113 仍未过，Actor NO-GO。远端未核。'''
  report='''# T1192 只读报告\n\n## 结论\n\n本块没有训练，也没有改变冻结模型或论文。唯一预注册方法是把 T1178、T1181、T1184 已封存的第 5 拍位姿预测纵向残差作等权平均，并把该固定偏移用于原有配对分数。该方法未通过预注册门槛，不能用于后续训练。\n\n## 执行与故障\n\nCOLD5、MAIN5 预测各执行一次，CPU 独审完成。主算脚本随后因 finish() 调用签名错误中止。失败文件 '''+fail[0]+'''、已写入的 INDEPENDENT.json、MAIN5 以及错误中间 MAIN.json 全部保留。之后仅从已封存 COLD5.npy 和 MAIN5.npy 计算正确的首拍末端与全窗末端索引，未重跑任何预测、仿真、策略或标签读取。\n\n## 结果\n\n|分组|正确配对|预注册门槛|结论|\n|---|---:|---:|---|\n|转向|243/286|≥272/286|失败|\n|全部|809/858|≥816/858|失败|\n|驱动|284/286|≥284/286|达到该单项|\n|斜对|282/286|≥283/286|失败|\n|此前正确配对损害|18|0|失败|\n|当前 48 错修复|23|需覆盖全部重点|失败|\n|持续 9 错修复|3|9/9|失败|\n\n五折分层配对计数为 180、174、150、168、186。F0035-V0:0:23 仍在错误集合。分段误差仅作诊断，未作为训练或模型选择依据。\n\n## 状态边界\n\nT1091-R1、T1113、风险头、Q 排序、连续动作支持、前后碰转换、双人全程 50 mm 和未见布局门槛均未被本块替代。Actor 训练保持 NO-GO。远端收据未核验。\n\n## 原件\n\n[预注册](REGISTRATION.json) · [CPU 独审](INDEPENDENT.json) · [主算失败](FAILURE_1797749599389983997.json) · [纠正结果](CORRECTED_RESULT.json) · [本地收据](RECEIPT.sha256)\n'''
  put(out/'STATUS_ENTRY.md',entry); put(out/'REPORT.md',report)
  files=[p for p in out.iterdir() if p.is_file() and p.name not in ('SHA256.txt','RECEIPT.sha256','LOCAL_READBACK.json')]
  ledger={rel(p):sha(p) for p in files}
  put(out/'SHA256.txt',''.join(h+'  '+n+'\n' for n,h in sorted(ledger.items())))
  verify(ledger)
  old=S.read_bytes(); merged=entry.encode()+old; tmp=S.with_name('.T1192.status.pending'); assert not tmp.exists()
  with tmp.open('xb') as f:f.write(merged);f.flush();os.fsync(f.fileno())
  assert tmp.read_bytes()==merged and S.read_bytes()==old
  os.replace(tmp,S); assert S.read_bytes()==merged
  put(out/'LOCAL_READBACK.json',dict(**BASE,**health(),items=len(ledger),all_sha256_equal=True,status_before='fc79c7252d34c849f684c2a6b3b012580eb147b696aac0b0b309e72bea661dda',status_after=sha(S),previous_status_exact_suffix=True,sha256_list=sha(out/'SHA256.txt'),result=sha(out/'CORRECTED_RESULT.json'),failure_preserved=True))
  receipt=''.join(sha(out/n)+'  '+rel(out/n)+'\n' for n in ['SHA256.txt','LOCAL_READBACK.json'])
  put(out/'RECEIPT.sha256',receipt);verify({s[66:]:s[:64] for s in receipt.splitlines()})
  print('SEALED_FAILURE',len(ledger),sha(out/'RECEIPT.sha256'),sha(S))
if __name__=='__main__':run()
