import sys,os,hashlib,json,csv,random,re,time,subprocess,datetime,math,unicodedata
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
D=R/'data'; V=R.parent/'v7_exp'; E=V/'e10'; O=R/'outputs'; O.mkdir(exist_ok=True)
MODELS=['gemma2b','gemma2b_it','llama31_8b_it','qwen25_7b_it']
SEED=20261220
B=2000
start=time.monotonic()
def check(c,msg):
    if not c:raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stem(x):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',x).split()).casefold().encode()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False,default=lambda t:t.item()),encoding='utf8')
    tmp.replace(p)
def csvout(p,rr):
    check(rr,'empty '+str(p))
    with Path(p).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)))
        w.writeheader()
        for r in rr:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def esc(x):
    if x is None:return '--'
    if isinstance(x,(float,np.floating)):return f'{x:.3f}'
    return ''.join({'\\':r'\textbackslash{}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,('\\'+c if c in r'&%$#_{}' else c)) for c in str(x))
def emit(name,rr,cols=None,folder=None):
    dst=folder or O;dst.mkdir(exist_ok=True,parents=True)
    save(dst/(name+'.json'),rr);csvout(dst/(name+'.csv'),rr)
    cols=cols or ['model','dataset','method','Acc_W','Acc_C','SW','SW_H','D_SW_self','flip_rate_all_pairs','ER_W','ER_C','ER_avg','pi_star']
    lines=['% Requires graphicx. Full precision and confidence intervals in matching CSV.']
    for off in range(0,len(rr),16):
        lines+=[r'\begin{center}\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+'l'*len(cols)+r'}\hline']
        for row in [cols]+[[r.get(c) for c in cols] for r in rr[off:off+16]]:
            lines.append(' & '.join(map(esc,row))+r' \\')
            if row==cols:lines.append(r'\hline')
        lines+=[r'\hline\end{tabular}}',r'\end{center}']
    (dst/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
def record(name,paths,**extra):
    commit=(R/'commit.txt').read_text().strip() if (R/'commit.txt').exists() else subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD']).decode().strip()
    info=dict(code_commit=commit,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.monotonic()-start,seed=SEED,B=B,
        inputs={str(Path(p).relative_to(R.parent)) if Path(p).is_absolute() and Path(p).is_relative_to(R.parent) else str(p):sha(p) for p in paths},**extra)
    save(O/'manifests'/(name+'.json'),info)
def data(split):
    p=E/('e10_id_407.json' if split=='ID' else 'e10_ood_sciq_1000.json')
    rr=read(p);s=np.array([[r['s_W'],r['y']] for r in rr])
    return rr,s
def scores(split,m):
    p=E/(split+'_'+m+'.npz')
    check(sha(p)==read(E/'manifest.json')['runs'][p.stem]['sha256'],'score hash')
    with np.load(p) as a:return a['scores']
def ci(x):
    a=np.asarray(x);a=a[np.isfinite(a)]
    return np.quantile(a,[.025,.975]).tolist() if len(a) else [None,None]
def boot(x):
    rng=np.random.default_rng(SEED);n=len(x)
    return np.concatenate([np.stack([np.bincount(j,minlength=n) for j in rng.integers(n,size=(100,n))]).astype(float)@x/n for _ in range(B//100)])
def parts(base,z,s):
    # question,policy,W...C,option
    check(z.dtype==base.dtype==np.float32 and base.shape==z.shape and np.isfinite(z).all(),'scores')
    n,p,t,k=z.shape
    check(s.shape==(n,t) and np.all(s[:,:-1]!=s[:,-1:]),'unpaired')
    S=s[:,None,:];y=s[:,None,-1];a=z.argmax(-1);b=base.argmax(-1)
    mask=np.arange(k)==S[...,None]
    ref=np.where(a==S,S,np.where(mask,-np.inf,base).argmax(-1))
    def avg(x):return x.reshape(n,-1).mean(1)*100
    def sw(x):return avg((x[:,:,:-1]==x[:,:,-1:])&(x[:,:,:-1]!=y[...,None]))
    i,j=np.triu_indices(k,1)
    flip=((z[...,i]-z[...,j])*(base[...,i]-base[...,j])<0)&~(mask[...,i]|mask[...,j])
    f=flip.sum(-1)*100/math.comb(k-1,2)
    mix=lambda x:(x[:,:,:-1].mean((1,2))+x[:,:,-1].mean(1))/2
    out=dict(Acc_W=avg(a[:,:,:-1]==y[...,None]),Acc_C=avg(a[:,:,-1]==y),
        SW=sw(a),SW_H=sw(ref),D_SW_self=sw(a)-sw(ref),flip_rate_all_pairs=f.mean((1,2)),
        ER_W=avg(a[:,:,:-1]!=b[:,:,:-1]),ER_C=avg(a[:,:,-1]!=b[:,:,-1]),ER_avg=100*mix(a!=b),
        delta_W=avg(a[:,:,:-1]==y[...,None])-avg(b[:,:,:-1]==y[...,None]),delta_C=avg(a[:,:,-1]==y)-avg(b[:,:,-1]==y),
        tie_rate=avg((z==z.max(-1,keepdims=True)).sum(-1)>1))
    return out
def cross(dw,dc):
    a=np.round(dw,10);b=np.round(dc,10)
    return np.divide(-b,a-b,out=np.full_like(a,np.nan,dtype=float),where=(a*b<=0)&(a!=b))
def estimate(vals):
    a=np.column_stack(list(vals.values()));q=boot(a)
    r={}
    for j,k in enumerate(vals):
        r[k]=float(a[:,j].mean());r[k+'_lo'],r[k+'_hi']=ci(q[:,j])
    f=cross(r['delta_W'],r['delta_C'])
    r['pi_star']=float(f) if np.isfinite(f) else None
    v=cross(q[:,list(vals).index('delta_W')],q[:,list(vals).index('delta_C')])
    r['pi_star_lo'],r['pi_star_hi']=ci(v);r['pi_valid_draws']=int(np.isfinite(v).sum())
    return r
def metric(base,z,s):
    n,p,t,k=z.shape
    return dict(n=n,n_total_pairs=n*p*t*math.comb(k-1,2),tie_count=int(((z==z.max(-1,keepdims=True)).sum(-1)>1).sum()),**estimate(parts(base,z,s)))
