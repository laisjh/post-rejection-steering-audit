"""No model dependencies. Inputs Q x policy x {W,C} x method x option."""
import csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common'))
from protocol import SEED,check
from metrics import metrics
from confirm_stats import family
from io_hash import save
MODELS=('gemma2b','gemma2b_it','llama31_8b_it','qwen25_7b_it')
BASE,T,CONT,CA,RAW,PEN,NS=('Base','T-Legacy','SameGate-T-Cont','SameGate-CA-Cont','SameGate-Unproj-vs','LogitPen-SameGate','NSCOS-SelGate')
NAMES=(BASE,T,CONT,CA,RAW,PEN,NS)
def methods(model):
    return NAMES+({MODELS[2]:('T-alpha8-ungated',),MODELS[1]:('IT-native-E5',)}.get(model,()))
def components(a,s,y):
    base=a[:,:,:,0];t=a[:,:,:,1]
    S=s[:,None,:];Y=y[:,None]
    alt=lambda z:np.where(np.arange(4)==S[...,None],-np.inf,z).argmax(-1)
    top=alt(base);b=base.argmax(-1)
    def sw(z):return 100*((z[:,:,0]==z[:,:,1])&(z[:,:,0]!=Y)).mean(1)
    def ref(z):return np.where(z==S,S,top)
    K=a.shape[1]
    i,j=np.triu_indices(4,1)
    mask=(S[...,None]!=i)&(S[...,None]!=j)
    rows=[]
    for z in a.transpose(3,0,1,2,4):
        p=z.argmax(-1);r=p!=S
        good=b[:,:,1]==Y
        inv=mask&((base[...,i]-base[...,j])*(z[...,i]-z[...,j])<0)
        values=dict(Acc_W=100*(p[:,:,0]==Y).mean(1),Acc_C=100*(p[:,:,1]==Y).mean(1),
            Harm_C=100*(good&(p[:,:,1]!=Y)).sum(1),BC=100*((p[:,:,0]==Y)&(p[:,:,1]==Y)).mean(1),
            SW_abs=sw(p),D_SW_self=sw(p)-sw(ref(p)),D_SW_vs_HT=sw(p)-sw(ref(t.argmax(-1))),
            flip_rate_rej_top1=100*(r&(alt(z)!=top)).sum((1,2)),flip_rate_all_pairs=100*inv.sum((1,2,3))/(6*K),
            edit_rate_W=100*(p[:,:,0]!=b[:,:,0]).mean(1),edit_rate_C=100*(p[:,:,1]!=b[:,:,1]).mean(1))
        den=dict(Harm_C=good.sum(1),flip_rate_rej_top1=r.sum((1,2)))
        # V7 metrics checks shape, FP32, ties and independently cross-checks point estimates.
        old=metrics(base,t,z,s,y)
        for key,v in values.items():
            if key=='Harm_C':continue
            value=v.sum()/den[key].sum() if key in den else v.mean()
            check(abs(value-old[{'Acc_W':'W-Acc','Acc_C':'C-Acc'}.get(key,key)])<1e-9,'metric drift '+key)
        rows.append((values,den))
    return rows
def weights(n):
    rng=np.random.default_rng(SEED)
    for _ in range(100):
        yield np.stack([np.bincount(a,minlength=n) for a in rng.integers(n,size=(100,n))]).astype(float)
def fraction(w,c):
    # Report interior or endpoint crossing, undefined when utility never changes sign.
    v=np.full_like(w,np.nan,dtype=float)
    np.divide(-c,w-c,out=v,where=(w!=c)&(w*c<=0))
    return v
def interval(v):
    x=v[np.isfinite(v)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]
def summarize(rows,n,pol):
    keys=list(rows[0][0])
    x=np.column_stack([v[k] for v,d in rows for k in keys])
    d=np.column_stack([d.get(k,np.ones(n)) for v,d in rows for k in keys])
    check((d.sum(0)>0).all(),'empty conditional sample')
    obs=(x.sum(0)/d.sum(0)).reshape(len(rows),-1)
    sims=[]
    for w in weights(n):
        denom=w@d
        sims.append((w@x)/np.where(denom>0,denom,np.nan))
    bs=np.vstack(sims).reshape(10000,len(rows),-1)
    out=[]
    for j,(v,den) in enumerate(rows):
        r=dict(n=n,n_rejected=int(den['flip_rate_rej_top1'].sum()),n_total_pairs=n*pol*6,
               n_base_correct_C=int(den['Harm_C'].sum()),tie_count=0)
        for k,key in enumerate(keys):
            r[key]=float(obs[j,k])
            r[key+'_lo'],r[key+'_hi']=interval(bs[:,j,k])
        r['undefined_draws']=int((~np.isfinite(bs[:,j])).any(1).sum())
        out.append(r)
    return out,bs[:,:,:2]
def table(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()})
def analyze(split,arrays,s,y,subjects):
    n=len(y);summary=[];secondary=[];contrasts={};bounds={};by={};parity={}
    for model in MODELS:
        a=arrays[model];names=methods(model)
        check(a.shape==(n,3,2,len(names),4),'shape '+model)
        comp=components(a,s,y)
        rows,bs=summarize(comp,n,3)
        by[model]=d=dict(zip(names,rows))
        per={m:v for m,(v,den) in zip(names,comp)}
        for j,(m,r) in enumerate(d.items()):
            r.update(model=model,method=m,split=split,p_raw={},p_holm={})
            if m not in NAMES:r['role']='diagnostic'
            else:r['role']='main'
            summary.append(r)
            dw=r['Acc_W']-d[BASE]['Acc_W'];dc=r['Acc_C']-d[BASE]['Acc_C']
            f=fraction(bs[:,j,0]-bs[:,0,0],bs[:,j,1]-bs[:,0,1])
            lo,hi=interval(f)
            secondary.append(dict(split=split,model=model,method=m,analysis='break_even',
                pi_W_star=-dc/(dw-dc) if dw!=dc and dw*dc<=0 else None,pi_lo=lo,pi_hi=hi,valid_draws=int(np.isfinite(f).sum()),delta_W=dw,delta_C=dc))
            if split=='ID':
                loso=[]
                for sub in sorted(set(subjects)):
                    keep=subjects!=sub
                    v,den=comp[j]
                    q={k:(float(x[keep].sum()/den[k][keep].sum()) if k in den else float(x[keep].mean())) for k,x in v.items()}
                    secondary.append(dict(split=split,model=model,method=m,analysis='LOSO',excluded=sub,**q))
                    loso.append(q)
                secondary.append(dict(split=split,model=model,method=m,analysis='LOSO_range',
                    **{k:float(np.ptp([q[k] for q in loso])) for k in loso[0]}))
        if model==MODELS[0]:
            sens,_=summarize(components(a[:,:2],s,y),n,2)
            for m,r in zip(names,sens):secondary.append(dict(split=split,model=model,method=m,analysis='without44',**r))
        parity[model]=int((a[:,:,:,5].argmax(-1)!=a[:,:,:,6].argmax(-1)).sum())
        def add(h,m,other,k,sign=1):
            contrasts['/'.join((h,model,m,k))]=sign*(per[m][k]-per[other][k])
        if model in MODELS[:2]:
            for k in ('flip_rate_all_pairs','D_SW_self'):add('H2',CONT,PEN,k)
        if model in MODELS[:3]:
            add('H3',CA,PEN,'flip_rate_all_pairs')
            for m in [PEN,NS]:
                add('H4',m,T,'Acc_C')
                add('H4',m,T,'SW_abs',-1)
                delta=bs[:,names.index(m),0]-bs[:,1,0]
                lo,hi=interval(delta);est=d[m]['Acc_W']-d[T]['Acc_W']
                bounds[model+'/'+m]=dict(delta_W=est,lo=lo,hi=hi,passes=bool(lo>=-1.5 or est>0))
    check(len(contrasts)==19,'primary family')
    tests=family(np.column_stack(list(contrasts.values())),list(contrasts))
    for r in tests:
        h,model,m,k=r['contrast'].split('/')
        for field in ('p_raw','p_holm'):by[model][m][field][h+'_'+k]=float(r[field])
    def passes(h):
        return all(r['estimate']>0 and r['p_holm']<.05 for r in tests if r['contrast'].startswith(h+'/'))
    h1=not any(parity.values()) and all(d[m]['flip_rate_all_pairs']==0 and abs(d[m]['D_SW_self'])<1e-12 for d in by.values() for m in (NS,PEN))
    h3=all(d[m]['flip_rate_all_pairs']>0 for d in by.values() for m in (CA,RAW)) and passes('H3')
    verdict={k:'PASS' if ok else 'FAIL' for k,ok in dict(H1=h1,H2=passes('H2'),H3=h3,H4=passes('H4') and all(v['passes'] for v in bounds.values())).items()}
    return dict(rows=summary,tests=tests,noninferiority=bounds,mismatch_count=parity,verdict=verdict),secondary
