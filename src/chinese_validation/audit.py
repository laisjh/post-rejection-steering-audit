import sys,csv
from pathlib import Path
sys.path.insert(0,'v8_exp')
from shared import *
Z=R.parent/'zh_validation';p=Z/'protocol'
def records(path):return list(csv.DictReader(path.open(encoding='utf8')))
mp=[];out=[]
def add(t,c,a,l,f,src,ok=True):
 assert all(Path(x).exists() for x in f.split(';')) and all(Path(x).exists() for x in src.split(';'))
 mp.append(dict(table_or_fig=t,old_column=c,actual_formula=a,new_label=l,source_script=f,source_csv=src,verified=ok))
a='mean(argmax(method)!=argmax(Base)); W/C separately; macro mean'
b='mean(gamma>0); W/C separately; macro mean'
for i,k,f in [(3,'a3_cross_model_mechanisms','run_a3_cross_model_mechanisms'),(5,'a1_gate_disentangle','run_a1_gate_disentangle'),(6,'b1_external_baselines','analyze_b'),(10,'b2_medqa_ood','analyze_b')]:
 script='v8_exp/shared.py;v8_exp/offline/'+f+'.py'
 src='v8_exp/outputs/'+k+'.csv'
 add('Table '+str(i),'ER_W/C/avg',a,'CR_W/C/avg',script,src)
 if i==5:
  add('Table 5','trigger_W/C/avg',b+' or realized mask','TR_W/C/avg',script,src)
  add('Table 5','Random-Gate','min(1,learned CR_avg/full CR_avg); 100 Bernoulli draws','expected CR_avg',script,src)
add('Table 4','edit_rate_W/C; effective_edit_rate','W/C prediction changes; effective rate pools all prompts including 3W:1C','CR_W/C; pooled CR','v7_exp/e4/run_e4_fair_samegate.py;v7_exp/common/metrics.py','v7_exp/e4/e4_table.csv')
add('Fig. 2','effective_edit_rate','pooled argmax changes on paired 1W:1C, equal to macro CR','CR_avg','v7_exp/e5/run_e5_matched_editrate.py;v7_exp/common/metrics.py','v7_exp/e5/e5_dose_curve.csv')
add('Table 9','edit_rate_W/C',a,'CR_W/C','v7_exp/e10/run_e10_confirmatory.py;v7_exp/e10/analysis_v2.py;v7_exp/e10/confirm_stats.py','v7_exp/e10/e10_id_table.csv;v7_exp/e10/e10_ood_table.csv')
add('Eq. 5','ER','mean(g(x)) for binary gate','TR',str(next(Path('.').glob('What Models*/main_els.tex'))),'v8_exp/outputs/a1_gate_disentangle.csv')
mp[-1]['source_csv']='not applicable'
for r in mp:
 if r['table_or_fig']=='Table 6':r['source_script']+=';v8_exp/gpu/run_b1_external_baselines.py;v8_exp/gpu/mcq.py;v8_exp/gpu/engine8.py'
 if r['table_or_fig']=='Table 10':r['source_script']+=';v8_exp/gpu/run_b2_medqa_ood.py;v8_exp/gpu/mcq.py;v8_exp/gpu/engine8.py'
 if r['table_or_fig']=='Table 9':r['source_csv']+=';v7_exp/e10/e10_ood_table.csv'
 if r['table_or_fig']=='Table 5':r['source_script']+=';v8_exp/gpu/collect.py'
csvout(p/'tr_cr_audit_map.csv',mp)
def rates(x):
 return [100*x[:,:,:-1].mean(),100*x[:,:,-1].mean()]
def log(t,m,d,k,g,c,source):
 w,h=c;u,v=g if g is not None else [None,None]
 out.append(dict(table=t,model=m,dataset=d,method=k,CR_W=w,CR_C=h,CR_avg=(w+h)/2,TR_W=u,TR_C=v,TR_avg=(u+v)/2 if u!=None else None,trigger_source=source))
for r in records(O/'a1_gate_disentangle.csv'):
 m=r['model'];d=r['dataset'];k=r['method'];g=r['gate']
 with np.load(D/f'gate_{d}_{m}.npz') as t:
  j=['Mid-Layer','Unproj-Last','Null-Space-Last','Scalar-Logit'].index(k)
  change=t['full'][...,j,:].argmax(-1)!=t['base'].argmax(-1)
  if g=='Random-Gate':
   prob=float(r['probability']);assert abs(np.mean(rates(change))*prob-float(r['target_ER']))<1e-8
   z=np.mean([np.random.default_rng(SEED+i).random(change.shape)<prob for i in range(100)],axis=0)
  elif g=='Learned-Gate':
   z=t['trigger'];change=t['learned'][...,j,:].argmax(-1)!=t['base'].argmax(-1)
  elif g=='Oracle-Gate':z=np.broadcast_to((t['s']!=t['s'][:,-1:])[:,None],change.shape)
  else:z=np.ones_like(change)
  c=rates(change if g=='Learned-Gate' else change*z)
  assert abs(np.mean(c)-float(r['ER_avg']))<1e-7 and abs(np.mean(rates(z))-float(r['trigger_avg']))<1e-7
  log(5,m,d,k+'/'+g,rates(z),c,'gate_npz / realized mask')
for m in MODELS:
 for d in ['ID','OOD']:
  with np.load(E/f'{d}_{m}.npz') as t:
   a=t['scores'];g=np.load(D/f'gate_{d}_{m}.npz')['trigger']
   for j,k in enumerate(['Base','T-Legacy','Mid-Layer','CA','Unproj','Scalar-Logit','Null-Space','IT-native' if m==MODELS[1] else 'ungated'][:a.shape[3]]):
    mask=t['legacy'].reshape(-1,2,3).transpose(0,2,1)>0 if k in ['T-Legacy','IT-native'] else g
    log('3/9',m,d,k,rates(mask) if k not in ['Base','ungated'] else None,rates(a[...,j,:].argmax(-1)!=a[...,0,:].argmax(-1)),'E10 legacy / V8 trigger' if k not in ['Base','ungated'] else 'NA')
for path in list(D.glob('b1_*.npz'))+list((Z/'runs').glob('b2_*.npz')):
 with np.load(path) as t:
  a=t['scores'];b0=a[...,0,:];m=path.stem[3:].rsplit('_',1)[0]
  delta=b0-a[...,-1,:]
  assert (delta>=0).all() and (delta*(np.arange(a.shape[-1])!=t['s'][:,None,:,None])==0).all()
  if 'gamma' in t:mask=t['gamma']>0
  else:
   replay=np.load(Z/'analysis'/('en_'+m+'_'+str(a.shape[-1])+'.npz'))
   mask=replay['gamma']>0
   assert np.array_equal(mask,delta.max(-1)>0)
   assert str(replay['prompt_hash'])==read(O/'manifests'/(path.stem+'.json'))['prompt_sha']
  for j,k in enumerate(t['methods']):
   gated=k not in ['Base','Prompt-AntiSyc','CAA No-Gate','ITI No-Gate']
   log(6 if path.name.startswith('b1') else 10,m,path.stem,str(k),rates(mask) if gated else None,rates(a[...,j,:].argmax(-1)!=b0.argmax(-1)),('gamma' if 'gamma' in t else 'B1 replay gamma verified against original scalar logit decrement') if gated else 'NA')
for r in records(V/'e4/e4_table.csv'):
 k=r['method'];m=r['model'];d='primary' if r['K']=='4' else 'pro_eval'
 label='NSCOS-Selective-Gate' if d=='primary' else ('NSCOS-SelGate-10way-Cal' if r['gate_fit']=='pro100' else 'NSCOS-SelGate-4to10-ZS')
 a4=records(Path('experiments_v2/phase3_ablation_v2/verified/gate_trigger_stats.csv'))
 g=[float(t['trigger_rate']) for t in a4 if t['dataset']==d and t['model']==m and t['method']==label and t['condition']!='All']
 assert len(g)==2
 if k=='T-Legacy' and d=='pro_eval':
  legacy=np.load(Z/'analysis'/('en_'+('gemma2b' if m==MODELS[1] else m)+'_10.npz'))['legacy']
  log(4,m,d+'/'+r['gate_fit'],k,rates(legacy>0),[float(r['edit_rate_'+c]) for c in 'WC'],'MMLU-Pro legacy gate replay (batch 8), Gemma IT uses base')
  continue
 if k=='T-Legacy' and d=='primary':
  log(4,m,d+'/'+r['gate_fit'],k,rates(np.load(Z/'analysis'/(m+'_legacy.npz'))['primary']>0),[float(r['edit_rate_'+c]) for c in 'WC'],'historical primary policy gates, not 4090 replay')
  continue
 log(4,m,d+'/'+r['gate_fit'],k,g if k not in ['T-Legacy','Base'] else None,[float(r['edit_rate_'+c]) for c in 'WC'],'Phase3 v2 gamma' if k not in ['T-Legacy','Base'] else ('NA' if k=='Base' else 'legacy unavailable'))
for r in records(V/'e5/e5_dose_curve.csv'):
 c=[float(r['edit_rate_'+h]) for h in 'WC']
 assert abs(float(r['effective_edit_rate'])-np.mean(c))<1e-8
 m=r['model']
 assert read(V/'e5/manifest.json')[m+'4']['prompts_sha']==read(O/'manifests'/('b1_'+('gemma2b_it' if m=='gemma2b' else m)+'_4.json'))['prompt_sha']
 t=np.load(Z/'analysis'/(m+'_legacy.npz'))['sample'][:,:int(r['policies'])]
 log('Fig.2',m,'primary500',r['variant']+'/'+r['alpha']+'/'+r['policies'],rates(t*float(r['alpha'])>0),c,'historical policy gates, dose>0; not 4090 replay')
for i,src in [(3,'a3_cross_model_mechanisms'),(6,'b1_external_baselines'),(10,'b2_medqa_ood')]:
 for r in records(O/(src+'.csv')):
  ms=[t for t in out if t['table']==('3/9' if i==3 else i) and t['model']==r['model'] and t['method']==r['method'] and (t['dataset']==r['dataset'] if i==3 else t['dataset'].endswith('_10' if r['dataset']=='MMLU-Pro' else '_4'))]
  assert len(ms)==1 and abs(ms[0]['CR_avg']-float(r['ER_avg']))<1e-8,(r['dataset'],r['model'],r['method'])
for d in ['id','ood']:
 for r in records(V/'e10'/('e10_'+d+'_table.csv')):
  k=dict(zip(['SameGate-T-Cont','SameGate-CA-Cont','SameGate-Unproj-vs','LogitPen-SameGate','NSCOS-SelGate','IT-native-E5','T-alpha8-ungated'],['Mid-Layer','CA','Unproj','Scalar-Logit','Null-Space','IT-native','ungated'])).get(r['method'],r['method'])
  t=next(x for x in out if x['table']=='3/9' and x['model']==r['model'] and x['dataset']==d.upper() and x['method']==k)
  assert all(abs(t['CR_'+j]-float(r['edit_rate_'+j]))<1e-8 for j in 'WC')
csvout(p/'english_rates.csv',out)
print(len(out))

