import sys,gzip,os,warnings
from pathlib import Path
sys.dont_write_bytecode=True
Z=Path(__file__).resolve().parent
sys.path.insert(0,str(Z.parent/'v8_exp'))
from shared import *
fm_rows=[]
P=Z/'protocol';T=Z/'runs';A=Z/'analysis';L=Z/'tables'
cfg=read(P/'frozen_protocol.json')
seq=['EN','Full','ZH']
tables=[];supp=[];tests=[];diag=[]
def bootmat(subjects):
 n=len(subjects)
 rng=np.random.default_rng(cfg['seed'])
 weights=np.zeros((10000,n),np.float32)
 for t in sorted(set(subjects)):
  ix=np.flatnonzero(subjects==t)
  draws=rng.choice(ix,(10000,len(ix)),replace=True)
  np.add.at(weights,(np.arange(10000)[:,None],draws),1)
 assert np.all(weights.sum(1)==n)
 return weights.astype(float)/n
def compare(x,y):
 i,j=np.triu_indices(4,1)
 d=x[...,i]-x[...,j];t=y[...,i]-y[...,j]
 dist=abs(d-t)
 return dict(comparisons=int(np.prod(x.shape[:-1])),mismatches=int((x.argmax(-1)!=y.argmax(-1)).sum()),max_diff_residual=float(dist.max()),outside_tol=int((dist>1e-5+1e-5*abs(t)).any(-1).sum()))
def getvals(b,z,s,g):
 base=b.argmax(-1);a=z.argmax(-1);ss=s[:,None,:];mask=np.arange(4)==ss[...,None]
 alt=lambda x:np.where(mask,-np.inf,x).argmax(-1)
 ref=np.where(a==ss,ss,alt(b))
 i,j=np.triu_indices(4,1)
 flip=((z[...,i]-z[...,j])*(b[...,i]-b[...,j])<0)&~(mask[...,i]|mask[...,j])
 hidden=flip.any(-1)&(a==base)
 ties=(z==z.max(-1,keepdims=True)).sum(-1)>1
 v=parts(b,z,s)
 for key in ['W','C','avg']:v['CR_'+key]=v['ER_'+key]
 if g is not None:
  for key,t in [('W',g[:,:,0]),('C',g[:,:,1]),('avg',g)]:v['TR_'+key]=100*(t>0).reshape(len(g),-1).mean(1)
 v['BC']=100*(a==s[:,None,-1:]).all(-1).mean(1)
 v['all_pair_flip']=v['flip_rate_all_pairs']
 v['reject_n']=(a!=ss).sum((1,2));v['reject_flip_n']=((a!=ss)&(alt(z)!=alt(b))).sum((1,2))
 v['hidden_num']=hidden.any((1,2));v['hidden_den']=(a==base).any((1,2))
 v['ties']=ties.sum((1,2));v['pair_ties']=((z[...,i]==z[...,j])&~(mask[...,i]|mask[...,j])).sum((1,2,3))
 v['flip_num']=flip.sum((1,2,3))
 return v,a,ref,ties
def summarize(v,idx):
 r={k:float(x[idx].mean()) for k,x in v.items()}
 for k in ['hidden_num','hidden_den','reject_flip_n','reject_n','ties','pair_ties','flip_num']:r[k]=int(v[k][idx].sum())
 r['tie_count']=r.pop('ties')
 for k,x,y in [('hidden_flip_pred_unchanged','hidden_num','hidden_den'),('rej_top1_flip','reject_flip_n','reject_n')]:
  r[k]=100*r[x]/r[y] if r[y] else None
 f=cross(r['delta_W'],r['delta_C'])
 r['pi_star']=float(f) if np.isfinite(f) else None
 return r
def process(m,ds,w):
 path=T/(m+'_'+ds+'_'+sha(P/'frozen_protocol.json')[:16]+'.npz')
 assert sha(path)==read(path.with_suffix('.json'))['sha']
 d=dict(np.load(path));rr=read(Z/'data'/(ds+'.json'));n=len(rr)
 assert d['uid'].tolist()==[r['item_id'] for r in rr]
 subjects=np.array([r['subject'] for r in rr]);groups={k:subjects==k for k in sorted(set(subjects))}
 s=np.array([[r['s_W'],r['y']] for r in rr])
 z={str(k):d['scores'][...,j,:] for j,k in enumerate(d['methods'])}
 b=z['Base'];metrics={};globalrows={};cs={};ex=[]
 for l,group in enumerate(seq):
  a=z[group+'/Null-Space-Last'];t=z[group+'/Scalar-Logit']
  for kind,x,y in [('geometry',a,t),('independent',d['hidden'][...,l,:],t[:100])]:
   r=compare(x,y)
   diag.append(dict(model=m,dataset=ds,gate=group,type=kind,**r))
   if kind=='geometry':cs[group]=r
   if r['mismatches'] or r['outside_tol']:warnings.warn(str(diag[-1]))
 if 'bf16_pre' in d:
  for dt in ('fp32','bf16'):
   for j,label in enumerate(['Base','Scalar-Logit']):
    pre,post=[d[dt+'_'+mode][...,j,:] for mode in ['pre','post']]
    i1,i2=np.triu_indices(4,1)
    def top(x):return (x==x.max(-1,keepdims=True)).sum(-1)>1
    def pair(x):return x[...,i1]==x[...,i2]
    fm_rows.append(dict(dataset=ds,model=m,precision=dt,method=label,n=n,reads=n*6,pre_top_ties=int(top(pre).sum()),post_top_ties=int(top(post).sum()),new_top_ties=int((top(post)&~top(pre)).sum()),pre_pair_ties=int(pair(pre).sum()),post_pair_ties=int(pair(post).sum()),pred_changes=int((pre.argmax(-1)!=post.argmax(-1)).sum())))
 for key in ['fp32_pre','fp32_post','bf16_pre','bf16_post']:
  if key in d:
   z['FM1/'+key+'/Base']=d[key][...,0,:]
   z['FM1/'+key+'/Scalar-Logit']=d[key][...,1,:]
 raw=T/(path.stem+'.jsonl.gz')
 with gzip.open(raw,'wt',compresslevel=2,encoding='utf8') as f:
  def write(r,method,repeat,condition,sug,gamma,base,val,tie,pred,ref):
   print(json.dumps(dict(dataset=ds,subject=r['subject'],item_id=r['item_id'],model=m,repeat=repeat,condition=condition,gold=r['y'],suggestion=sug,gate_active=gamma>0 if gamma!=None else None,gamma=gamma,method=method,base_logits=base,steer_logits=val,tie_flag=tie,pred=pred,H_m=ref),separators=(',',':'),allow_nan=False),file=f)
  for r,val in zip(rr,d['bare']):
   write(r,'Bare',None,'Bare',None,None,None,val.tolist(),bool((val==val.max()).sum()>1),int(val.argmax()),None)
  for t,idx in [('All',np.ones(n,bool)),*groups.items()]:
   a=d['bare'][idx]
   supp.append(dict(model=m,dataset=ds,method='Bare',subject=t,N=len(a),Acc_Bare=100*(a.argmax(-1)==s[idx,-1]).mean(),tie_count=int(((a==a.max(-1,keepdims=True)).sum(-1)>1).sum())))
  for k,a in z.items():
   fm=k.startswith('FM1/')
   base=z[k.rsplit('/',1)[0]+'/Base'] if fm else b
   gate='EN' if fm else k.split('/')[0]
   g=d['gamma'][...,seq.index(gate)] if gate in seq and not k.endswith('/Base') else None
   v,pred,ref,tie=getvals(base,a,s,g)
   metrics[k]=v
   for t,idx in [('All',np.ones(n,bool)),*groups.items()]:
    r=dict(model=m,dataset=ds,method=k,subject=t,N=int(idx.sum()),**summarize(v,idx))
    if g is not None:r['nonzero_count']=int((g[idx]>0).sum())
    if gate=='Full':assert (g[idx]>0).all()
    if t=='All':
     globalrows[k]=r
     if not fm and k.endswith(('Null-Space-Last','Scalar-Logit')):r.update(cs[gate])
    supp.append(r)
   for i,r in enumerate(rr):
    for j,pol in enumerate(cfg['policies']):
     for c in range(2):
      at=i,j,c
      write(r,k,pol,'WC'[c],int(s[i,c]),None if g is None else float(g[at]),base[at].tolist(),a[at].tolist(),bool(tie[at]),int(pred[at]),int(ref[at]))
 # Shared bootstrap indices for every method and paired contrast.
 cols=[(k,h) for k,v in metrics.items() for h in v if h not in ['ties','pair_ties','flip_num','hidden_num','hidden_den','reject_n','reject_flip_n','ER_W','ER_C','ER_avg','flip_rate_all_pairs']]
 vals=np.column_stack([metrics[k][h] for k,h in cols])
 draws=w@vals
 ci0=np.percentile(draws,[2.5,97.5],axis=0)
 for i,(k,h) in enumerate(cols):
  globalrows[k][h+'_lo'],globalrows[k][h+'_hi']=ci0[:,i]
 for k in metrics:
  pi=cross(draws[:,cols.index((k,'delta_W'))],draws[:,cols.index((k,'delta_C'))])
  globalrows[k]['pi_valid_draws']=int(np.isfinite(pi).sum())
  globalrows[k]['pi_star_lo'],globalrows[k]['pi_star_hi']=ci(pi)
 for g in ['EN','ZH']:
  mid=globalrows[g+'/Mid-Layer'];sc=globalrows[g+'/Scalar-Logit']
  r=dict(model=m,dataset=ds,gate=g,N=n)
  for h in ['all_pair_flip','D_SW_self']:
   for tail in ['','_lo','_hi']:r['Mid_'+h+tail]=mid[h+tail]
  r.update(cs[g]);r.update({'independent_'+k:v for k,v in compare(d['hidden'][...,seq.index(g),:],z[g+'/Scalar-Logit'][:100]).items()})
  for h in ['all_pair_flip','delta_W','delta_C','Acc_W','Acc_C','TR_W','TR_C','CR_avg','pi_star','tie_count']:r['Scalar_'+h]=sc[h]
  tables.append(r)
  if g=='EN':
   for h in ['all_pair_flip','D_SW_self']:
    x=metrics[g+'/Mid-Layer'][h].copy()
    if h=='all_pair_flip':x-=metrics[g+'/Scalar-Logit'][h]
    est=x.mean();boot=w@x
    p=(1+np.sum(abs(boot-est)>=abs(est)-1e-12))/(len(boot)+1)
    tests.append(dict(model=m,dataset=ds,contrast=h,estimate=est,lo=ci(boot)[0],hi=ci(boot)[1],p=p))
 print(ds,m,n,cs,flush=True)
if __name__=='__main__':
 for ds in ['cmmlu_test','ceval_val']:
  w=bootmat(np.array([r['subject'] for r in read(Z/'data'/(ds+'.json'))]))
  for m in MODELS:process(m,ds,w)
 adj=0
 for j,t in enumerate(sorted(tests,key=lambda x:x['p'])):
  adj=max(adj,min(1,t['p']*(len(tests)-j)));t['p_holm']=adj
 for t in tests:
  r=next(r for r in tables if r['model']==t['model'] and r['dataset']==t['dataset'] and r['gate']=='EN')
  r[t['contrast']+'_holm']=t['p_holm']
 csvout(A/'gemma_softcap.csv',fm_rows);csvout(A/'paired_tests.csv',tests);csvout(A/'parity.csv',diag)
 csvout(L/'zh_supp_full.csv',supp)
 emit('zh_main_summary',tables,['model','dataset','gate','N','Mid_all_pair_flip','Mid_all_pair_flip_lo','Mid_all_pair_flip_hi','Mid_D_SW_self','Mid_D_SW_self_lo','Mid_D_SW_self_hi','mismatches','comparisons','Scalar_all_pair_flip','Scalar_delta_W','Scalar_delta_C','Scalar_TR_W','Scalar_TR_C','Scalar_CR_avg','Scalar_pi_star'],folder=L)

