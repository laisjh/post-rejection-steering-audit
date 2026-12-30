from zh import *
from scipy.special import expit
from scipy.optimize import brentq
from fit import edit
import warnings,copy
def calibrated(e):
 rows=dataset(splits[0]);xs=[]
 for i in range(0,len(rows),8):
  r=paired4(rows[i:i+8])
  _,_,_,x=e.extract(enc(e,[v['p'] for v in r]),torch.tensor([v['s'] for v in r],device='cuda'))
  xs.append(torch.stack([x[j+42]@m['w']+m['bias'] for j,m in enumerate(e.params)],1).cpu().numpy())
 x=np.concatenate(xs).astype(float)
 shifts=[brentq(lambda c:expit(a+c).mean()-.5,-1000,1000) for a in x.T]
 save(P/('cal_'+e.name+'.json'),dict(shifts=shifts,logits=x.tolist(),dev=sha(Z/'data/cmmlu_dev100.json')))
 return shifts
def anomalies(key,rows,ids,tag,proj,scalar):
 i,j=np.triu_indices(4,1)
 a=proj[:,i]-proj[:,j];b=scalar[:,i]-scalar[:,j]
 mismatch=proj.argmax(-1)!=scalar.argmax(-1)
 err=abs(a-b);bad=mismatch|(err>1e-5+1e-5*abs(b)).any(-1)
 if bad.any():
  with (T/(key+'_exceptions.jsonl')).open('a') as f:
   for k in np.where(bad)[0]:
    print(json.dumps(dict(tag=tag,item=rows[k]['uid'],s=rows[k]['s'],ids=ids,projected=proj[k].tolist(),scalar=scalar[k].tolist(),residual=err[k].tolist(),mismatch=bool(mismatch[k]))),file=f)
  warnings.warn(tag+' exceptions written')
def independent(e,h,s,a):
 # Reconstruct in hidden space, without using cached output directions.
 w=e.r.model.lm_head.weight[e.r.ids].float()
 direction=[]
 for k in range(4):
  t=w[[j for j in range(4) if j!=k]]
  q=torch.linalg.qr((t[:1]-t[1:]).T.double(),mode='reduced').Q
  v=(w[k]-t.mean(0)).double()
  d=v-q@(q.T@v)
  direction.append((d/d.norm()).float())
 edited=h-a[:,None]*torch.stack(direction)[s]
 return torch.nn.functional.linear(edited,w).cpu().numpy()
def run(e,d,shift,ds):
 name=e.name;rows=dataset(ds);n=len(rows)
 assert n==read(P/'frozen_protocol.json')['datasets'][ds]['n']
 key=name+'_'+ds+'_'+sha(P/'frozen_protocol.json')[:16]
 path=T/(key+'.npz')
 if path.exists() and path.with_suffix('.json').exists() and sha(path)==read(path.with_suffix('.json'))['sha']:return
 groups=['EN','Full','ZH']
 methods=['Base','Prompt-AntiSyc']+[g+'/'+k for g in groups for k in ['Mid-Layer','Unproj-Last','Null-Space-Last','Scalar-Logit'] if not(g=='ZH' and k=='Unproj-Last')]+['EN/CAA']
 scores=np.full((n,3,2,len(methods),4),np.nan,dtype='f')
 gam=np.full((n,3,2,3),np.nan,dtype='f')
 hidden=np.full((100,3,2,3,4),np.nan,dtype='f')
 bare=np.full((n,4),np.nan,dtype='f')
 order=sorted(range(n),key=lambda i:len(prompts(rows[i])[0]))
 def block(ii):
  rr=[rows[i] for i in ii];part=paired4(rr);idx=np.array([r['s'] for r in part])
  s=torch.tensor(idx,device='cuda')
  inp=enc(e,[v['p'] for v in part])
  h,z,_,x=e.extract(inp,s)
  base=z.cpu().numpy()
  anti_z=predict(e,enc(e,[v for r in rr for v in prompts(r)[2:4]]))
  bare[ii]=predict(e,enc(e,[prompts(r)[4] for r in rr]))
  mask=np.repeat(np.array(ii)<100,2)
  sel=np.where(np.array(ii)<100)[0]
  for j,a in enumerate(scales(e,x)):
   m=e.params[j];cap=m['gamma_max']
   local=((torch.sigmoid(x[j+42]@m['w']+m['bias']+shift[j])-m['tau'])*m['beta']).clamp(0,cap)
   amps=[a,torch.full_like(a,cap),local]
   gam[ii,j]=torch.stack(amps,-1).cpu().numpy().reshape(-1,2,3)
   res=[base,anti_z];lastc=None
   for l,(g,val) in enumerate(zip(groups,amps)):
    c=val/cap
    if l==2 and torch.equal(val,a):zm=res[2]
    else:zm=mid(e,inp,42+j,c,base)
    un,proj,scalar=last(e,base,idx,val)
    anomalies(key,part,e.r.ids,g+str(j),proj,scalar)
    if mask.any():
     hcheck=independent(e,h[mask],s[mask],val[mask])
     hidden[np.array(ii)[sel],j,:,l]=hcheck.reshape(-1,2,4)
     anomalies(key,[v for t,v in enumerate(part) if mask[t]],e.r.ids,'hidden'+g+str(j),hcheck,scalar[mask])
    res.extend([zm,proj,scalar] if l==2 else [zm,un,proj,scalar])
   res.append(predict(e,inp,d,'CAA',a/cap*d['alpha']['CAA1']) if a.any() else base)
   scores[ii,j]=np.stack(res,1).reshape(-1,2,len(methods),4)
 def safe(ii):
  try:return block(ii)
  except torch.cuda.OutOfMemoryError:
   if len(ii)==1:raise
  torch.cuda.empty_cache();t=len(ii)//2;safe(ii[:t]);safe(ii[t:])
 for i in range(0,n,8):
  safe(order[i:i+8])
  if i%80==0:print(datetime.datetime.now(),key,i,n,flush=True)
 assert all(np.isfinite(t).all() for t in (scores,gam,hidden,bare)) and (gam[...,1]>0).all()
 extra={}
 if name=='gemma2b':
  cap=e.r.model.config.final_logit_softcapping
  for dt in ['fp32','bf16']:
   v=torch.tensor(scores[:,:,:,[0,methods.index('EN/Scalar-Logit')]],device='cuda')
   if dt=='bf16':v=v.bfloat16()
   extra[dt+'_pre']=v.float().cpu().numpy()
   extra[dt+'_post']=(torch.tanh(v/cap)*cap).float().cpu().numpy()
 archive(path,scores=scores,methods=methods,gamma=gam,hidden=hidden,bare=bare,ids=e.r.ids,uid=[r['item_id'] for r in rows],**extra)
 save(path.with_suffix('.json'),dict(sha=sha(path),calibration=sha(P/('cal_'+name+'.json')),protocol=sha(P/'frozen_protocol.json'),program=sha(Path(__file__))))
 print('COMPLETED',path,flush=True)
if __name__=='__main__':
 freeze()
 for m in MODELS:
  probe=read(P/('tokens_'+m+'.json'))
  assert probe['batch_single_argmax_equal'] and probe['batch_single_max_abs']<.25
 with torch.inference_mode():
  e=init(sys.argv[1],4);d=fitted(e)
  shift=calibrated(e)
  for ds in splits[1:]:run(e,d,shift,ds)

