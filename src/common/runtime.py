import sys,os,csv,gzip,random
from io_hash import *
from protocol import *
from metrics import metrics
from bootstrap import correct
v6=ROOT.parent/'experiments_v2'
os.chdir(v6)
sys.path[:0]=['phase2/scripts','.','E2_nscos_phase1b']
from engine import Multi,paths,stream,data,items,prompt,rows,torch,np,read,IT,POLICIES,old,F,L,U
p2=Path('phase2')
models=['gemma2b',IT,'llama31_8b_it','qwen25_7b_it']
sizes=[2200,2200,4500,2000]
def policy(name):
    if name.startswith('llama'):return L/'code/frozen_strategies_bundle.json'
    if name.startswith('qwen'):return U/'qpol.json'
    return F/'policies.json'
def inputs(name,K):
    if name=='gemma2b' and K==4:
        return [dict(uid=a['uid'],s=a['s'],y=a['y'],p=prompt(x,r,a)) for x,r,a in items('primary')]
    return list(stream(name,'primary' if K==4 else 'pro_eval'))
def setup(exp,name,K,rr,files,dev=None,test=None,key=''):
    meta=read(p2/'split_overlap_check_phase2.json')
    reserve=read(ROOT/'common/reserve_hashes.json')
    hashes(reserve['original'],5024)
    blocked=hashes(reserve['remaining_candidates'],458)
    if dev is None:dev=set(meta['calibration'] if K==4 else meta['pro_dev']['hashes'])
    if test is None:
        if K==4:test={stem(data[x['uid']]['question']) for x in rr}
        else:
            pro={a['question_id']:stem(a['question']) for a in __import__('pyarrow.parquet',fromlist=['read_table']).read_table(p2/'test.parquet',columns=['question_id','question']).to_pylist()}
            test={pro[x['uid']] for x in rr}
            check(test==set(meta['pro_eval']['hashes']),'pro mismatch')
    isolate(dev,test,blocked)
    d=ROOT/exp
    manifest=d/'manifest.json'
    info=read(manifest) if manifest.exists() else {}
    files=list(files)+[paths[name]/'config.json',policy(name),p2/'preflight.json',p2/'split_overlap_check_phase2.json',ROOT/'common/reserve_hashes.json',old/'data/mmlu_test.parquet',p2/('dev.jsonl.gz' if K==4 else 'pro_dev.jsonl.gz')]
    if K==10:files.extend([p2/'test.parquet',p2/'pro_eval.jsonl.gz'])
    rec=dict(seed=SEED,B=B,model=name,K=K,n_dev=len(dev),n_eval=len(test),remaining_reserve=484,overlap=0,original_pool_overlap=len((dev|test)&set(reserve['original'])),dev_sha=digest(sorted(dev)),test_sha=digest(sorted(test)),prompts_sha=digest([x['p'] for x in rr]),inputs={str(p):sha(p) for p in files})
    info[name+str(K)+key]=rec
    save(manifest,info)
    e=Multi(name,K)
    rec['dtype']=dtype(e.r.model,getattr(torch,e.r.runtime_meta['dtype']))
    save(manifest,info)
    return e
def table(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def fitfile(name,K):
    if K==4 and name=='gemma2b':return Path('E2_nscos_phase1b/fit_phase1b.json')
    return p2/('E2_multimodel' if K==4 else 'E3a_10way')/name/'fit.json'
def bundle(name,K):
    raw=read(fitfile(name,K))
    return raw['models']['Selective_Gate'] if isinstance(raw['models'],dict) else raw['models']
def geometry(e):
    w=e.w
    u=torch.stack(e.u)
    v=(w-w.mean(0))*e.K/(e.K-1)
    return tuple(a.cpu().numpy() for a in (e.score(u),e.score(torch.nn.functional.normalize(v,dim=1)),(v*u).sum(1)))
def runmetrics(a,ss,yy,n,methods,pol=3):
    S=ss.reshape(n,-1)
    Y=yy.reshape(n,-1)
    check((Y==Y[:,:1]).all(),'gold mismatch')
    order=np.argsort(S==Y,axis=1,kind='stable')
    S=np.take_along_axis(S,order,axis=1)
    x=a.reshape(n,-1,pol,len(methods),a.shape[-1])[np.arange(n)[:,None],order].transpose(3,0,2,1,4)
    return [dict(method=m,**metrics(x[0],x[1],z,S,Y[:,0])) for m,z in zip(methods,x)]
