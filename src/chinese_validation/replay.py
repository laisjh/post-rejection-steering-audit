import mcq as q
from engine8 import *
Z=R.parent/'zh_validation'
name=sys.argv[1]
hist=read(O/'manifests'/f'b2_{name}_4.json')
ref=read('phase2/preflight.json')['models'][name]
for f,h in hist['inputs'].items():assert sha(R.parent/f)==h,f
for f,h in hist['weights'].items():assert sha(rt.paths[name]/f)==h,f
print('assets',name,ref.keys())
raw=read(D/'medqa.json')
assert prev.digest([v['p'] for v in paired4(raw)])==hist['prompt_sha']
tr=[]
def watch(e,x):
 a=scales(e,x);tr.append(torch.stack(a,1).cpu().numpy());return a
q.scales=watch
def collect(p,**kw):
 old=np.load(p)
 for k in ['uid','methods','s']:assert np.array_equal(old[k],kw[k]),k
 g=np.concatenate(tr).reshape(-1,2,3).transpose(0,2,1)
 archive(Z/'runs'/p.name,**kw,gamma=g)
 scores=kw['scores'];base=scores[:,:,:,0]
 results=[]
 for j,k in enumerate(kw['methods']):
  a=metric(base,scores[:,:,:,j],kw['s'])
  r=next(x for x in csv.DictReader((O/'b2_medqa_ood.csv').open()) if x['model']==name and x['method']==k)
  err={h:abs(v-float(r[h])) for h,v in a.items() if v is not None and r.get(h)}
  results.append(dict(method=str(k),max_error=max(err.values()),differences={x:v for x,v in err.items() if v>1e-8}))
 print(results)
 save(Z/'protocol'/('medqa_'+name+'.json'),dict(results=results,prompt_sha=hist['prompt_sha'],max_logit_error=float(abs(scores-old['scores']).max()),tokenizer=sha(rt.paths[name]/'tokenizer.json'),weights=hist['weights'],torch=torch.__version__,transformers=__import__('transformers').__version__,mismatches=int((scores.argmax(-1)!=old['scores'].argmax(-1)).sum())))
 assert max(x['max_error'] for x in results)<1e-8 and np.array_equal(scores.argmax(-1),old['scores'].argmax(-1))
q.archive=collect
q.report=lambda *a,**kw:None
with torch.inference_mode():
 e=init(name,4);d=q.fitted(e)
 q.O=Z/'runs'
 q.evaluate(e,d,'b2',False)

