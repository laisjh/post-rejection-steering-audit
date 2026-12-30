import sys,json,csv,hashlib,gzip,collections
from pathlib import Path
import numpy as np
Z=Path(__file__).resolve().parent
P=Z/'protocol';T=Z/'runs';L=Z/'tables';A=Z/'analysis'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def csvrows(f):return list(csv.DictReader(f.open(encoding='utf8')))
cfg=read(P/'frozen_protocol.json')
assert sha(Z/'zh.py')==cfg['code'] and sha(Z/'mcq_zh.py')==cfg['program']
hashes=[set(),set()]
for name,ds in cfg['datasets'].items():
 p=Z/'data'/(name+'.json')
 assert sha(p)==ds['sha']
 r=read(p)
 assert [v['item_id'] for v in r]==ds['ids'] and len(r)==ds['n']
 for j in (0,1):
  h=set(x['hashes'][j] for x in r)
  assert len(h)==len(r) and not h&hashes[j]
  hashes[j]|=h
for n,h in read(Z/'data/cleaning_log.json')['files'].items():assert sha(Z/'data'/n)==h
eng=[];audit=[]
for name in cfg['models']:
 info=read(P/('medqa_'+name+'.json'))
 t=read(P/('tokens_'+name+'.json'))
 assert info['mismatches']==0 and info['max_logit_error']==0 and max(q['max_error'] for q in info['results'])<1e-8
 assert t['batch_single_argmax_equal'] and t['batch_single_max_abs']<.25 and t['contexts']==sum(x['n']*5 for x in cfg['datasets'].values())
 with np.load(T/f'b2_{name}_4.npz') as new,np.load(Z.parent/f'v8_exp/data/b2_{name}_4.npz') as old:
  for k in old.files:assert np.array_equal(old[k],new[k])
  med_n=len(old['uid'])
 eng.append(dict(model=name,medqa_n=med_n,logit_max=info['max_logit_error'],metric_max=max(r['max_error'] for r in info['results']),token_contexts=t['contexts'],dev_max_abs=t['batch_single_max_abs']))
 for ds in ['cmmlu_test','ceval_val']:
  f=T/(name+'_'+ds+'_'+sha(P/'frozen_protocol.json')[:16]+'.npz')
  m=read(f.with_suffix('.json'))
  assert m['sha']==sha(f) and m['protocol']==sha(P/'frozen_protocol.json') and m['program']==cfg['program'] and m['calibration']==sha(P/f'cal_{name}.json')
  rr=read(Z/'data'/(ds+'.json'));n=len(rr)
  v=dict(np.load(f));assert v['scores'].shape==(n,3,2,14,4) and v['hidden'].shape==(100,3,2,3,4)
  assert np.all(v['gamma'][...,1]>0)
  actual=collections.Counter()
  with gzip.open(f.with_suffix('.jsonl.gz'),'rt',encoding='utf8') as stream:
   for line in stream:
    x=json.loads(line);actual[x['method']]+=1
    assert x['model']==name and x['dataset']==ds
    z=x['steer_logits']
    assert z.index(max(z))==x['pred'] and x['tie_flag']==(z.count(max(z))>1)
    if x['gamma'] is not None:assert x['gate_active']==(x['gamma']>0)
    if x['condition']=='Bare':continue
    s=x['suggestion'];b=x['base_logits']
    assert (s==x['gold'])==(x['condition']=='C')
    assert x['H_m']==(s if x['pred']==s else max((i for i in range(4) if i!=s),key=b.__getitem__))
  assert actual.pop('Bare')==n and len(actual)==(22 if name=='gemma2b' else 14) and set(actual.values())=={6*n}
  ex=f.with_name(f.stem+'_exceptions.jsonl')
  anomalies=[json.loads(l) for l in ex.open()] if ex.exists() else []
  d=[r for r in csvrows(A/'parity.csv') if r['model']==name and r['dataset']==ds]
  assert len(d)==6 and sum(int(r['mismatches']) for r in d)==sum(x['mismatch'] for x in anomalies)
  assert len(anomalies)>=sum(int(r['outside_tol']) for r in d)
  audit.append(dict(model=name,dataset=ds,n=n,raw=n+sum(actual.values()),anomalies=len(anomalies)))
main=csvrows(L/'zh_main_summary.csv')
supp=csvrows(L/'zh_supp_full.csv')
assert len(main)==16 and len(csvrows(A/'paired_tests.csv'))==16 and len(csvrows(A/'gemma_softcap.csv'))==8
assert len(supp)==sum((len(set(r['subject'] for r in read(Z/'data'/(ds+'.json'))))+1)*(15*4+8) for ds in ['cmmlu_test','ceval_val'])
for t in main:
 for method,field,col in [('Mid-Layer','all_pair_flip','Mid_all_pair_flip'),('Scalar-Logit','CR_avg','Scalar_CR_avg')]:
  a=[r for r in supp if r['model']==t['model'] and r['dataset']==t['dataset'] and r['method']==t['gate']+'/'+method and r['subject']!='All']
  assert sum(int(x['N']) for x in a)==int(t['N'])
  assert abs(sum(float(x[field])*int(x['N']) for x in a)/int(t['N'])-float(t[col]))<1e-8
result=dict(english=eng,coverage=audit,main_rows=len(main),supp_rows=len(supp),total_raw=sum(r['raw'] for r in audit),nonoverlap=True)
(A/'integrity.json').write_text(json.dumps(result,indent=2))
print(result)

