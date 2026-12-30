from io_hash import *
from protocol import check
def read(p):return json.loads((ROOT/p).read_bytes())
e4=read('e4/e4_metrics.json')
e8=read('e8/e8_open_ended_metrics.json')
e9=read('e9/e9_divergence_report.json')['rows']
coverage=read('e5/coverage.json')
check(len(e4)==96 and len(e8)==36 and len({r['model'] for r in e9})==2,'coverage')
check(all(r['mismatch_count']==0 for r in read('e4/e4_parity_check.json').values()),'parity')
chat_ok=all(r['parse_rate']>=95 and r['repetition_rate']<=1 for r in e8)
chat={s:[r['model'] for r in e8 if r['style']==s and r['method']=='NSCOS-Chat-Recal' and r['delta_W-Acc']>=2 and r['delta_C-Acc']>=-1.5 and r['delta_SW_abs']<=0] for s in set(r['style'] for r in e8)}
flags={}
for m in set(r['model'] for r in e9):
    z={r['metric']:r for r in e9 if r['model']==m}
    k=z['KL'];ece=z['ECE_FP32']
    strong=(k['LogitPen-SameGate']>0 and k['delta']<=-.2*k['LogitPen-SameGate'] and k['delta_hi']<0) or (ece['delta']<=-.015 and ece['delta_hi']<0)
    weak=k['delta']>-.01 and ece['delta']>-.005 and all(z[key]['delta']>=0 for key in ['Brier_FP32','nonoption_abs','PPL_router_bypass'])
    flags[m]=dict(strong=bool(strong),weak=bool(weak),larger_nonoption=z['nonoption_abs']['delta']>0)
b=all(v['strong'] for v in flags.values())
a=all(v['weak'] for v in flags.values()) or any(v['larger_nonoption'] for v in flags.values())
save(ROOT/'common/decision.json',dict(e4_parity=True,e5=coverage,e8_quality=chat_ok,e8_passing_models=chat,e9=flags,route_candidate='REVIEW' if a==b else ('B' if b else 'A'),e10_locked=True))
