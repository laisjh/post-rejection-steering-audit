from shared import *
sys.path.insert(0,str(E))
import run_e10_confirmatory as prev
import runtime as rt
import torch
from infer import get_o_proj,head_steering_context
prev.rt=rt;prev.torch=torch;prev.MODELS=MODELS
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32=False
bs=int(os.environ.get('BS',8))
def init(name,K):
    prev.verify();prev.assets(name)
    e=rt.Multi(name,K)
    prev.dtype(e.r.model,torch.bfloat16)
    e.r.model.eval()
    e.params=rt.bundle(name,K)
    e.geom=rt.geometry(e)
    for j,m in enumerate(e.params):
        ref=read(V/'e4/gate_hyperparams.json')[name+'_'+str(K)][j]
        check(all(m[k]==ref[k] for k in ('C','beta','tau','gamma_max')) and m['gamma_max']>0,'gate mismatch')
        m['w']=torch.tensor(m['weight'],device='cuda',dtype=torch.float32)
    return e
def scales(e,x):
    return [(((x[j+42]@m['w']+m['bias']).sigmoid()-m['tau'])*m['beta']).clamp(0,m['gamma_max']) for j,m in enumerate(e.params)]
def last(e,b,idx,gamma):
    u,v,sl=e.geom;a=gamma.cpu().numpy()
    pen=b.copy();pen[np.arange(len(b)),idx]-=a*sl[idx]
    return [b-a[:,None]*v[idx],b-a[:,None]*u[idx],pen]
def mid(e,enc,k,c,b):
    if not c.any():return b
    with head_steering_context(e.r.model,e.r.spec,e.r.deltas[k],c[:,None,None]):
        z=e.score(e.r.model.model(**enc,use_cache=False).last_hidden_state[:,-1].float())
    return np.where(c.cpu().numpy()[:,None]==0,b,z.cpu().numpy())
def archive(p,**kw):
    with p.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**kw)
    p.with_suffix('.part').replace(p)
def report(e,p,rr,files=(),**kw):
    record(p.stem,[p,R/'shared.py',*sorted((R/'gpu').glob('*.py')),rt.fitfile(e.name,e.K).resolve(),V/'e4/gate_hyperparams.json',*files],model_path=str(rt.paths[e.name]),K=e.K,dtype='bf16+fp32_pre_softcap',weights=read('phase2/preflight.json')['models'][e.name]['weights'],device=torch.cuda.get_device_name(),prompt_sha=prev.digest([r.get('p',r.get('question')) for r in rr]),**kw)
def order(rr,t):
    out=sorted(rr,key=lambda r:(r['uid'],r['s']==r['y']))
    for i in range(0,len(out),t):
        a=out[i:i+t]
        check(len({(r['uid'],r['y']) for r in a})==1 and [r['s']==r['y'] for r in a]==[False]*(t-1)+[True],'pairs')
    return out
def paired4(rows):
    return [dict(uid=i,p=prev.build(r,s),s=s,y=r['y']) for i,r in enumerate(rows) for s in (r['s_W'],r['y'])]
