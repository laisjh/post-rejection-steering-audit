import numpy as np
from protocol import B,SEED,check
def holm(p):
    p=np.asarray(p,float)
    check(np.all((0<=p)&(p<=1)),'bad p values')
    o=p.argsort()
    r=np.empty_like(p)
    r[o]=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))
    return r
def summarize(data,den=None):
    # Columns are per-question sums, including all policies and suggestions.
    keys=list(data)
    x=np.column_stack(list(data.values())).astype(float)
    d=np.ones_like(x)
    for k,v in (den or {}).items():d[:,keys.index(k)]=v
    check(np.isfinite(x).all() and np.all(d>=0) and (d.sum(0)>0).all(),'invalid denominator or score')
    rng=np.random.default_rng(SEED)
    n=len(x)
    est=x.sum(0)/d.sum(0)
    reps=[]
    for start in range(0,B,100):
        counts=np.stack([np.bincount(a,minlength=n) for a in rng.integers(n,size=(min(B-start,100),n))]).astype(float)
        denb=counts@d
        reps.append((counts@x)/np.where(denb>0,denb,np.nan))
    bs=np.vstack(reps)
    lo,hi=np.nanquantile(bs,[.025,.975],axis=0)
    row={'undefined_draws':int(np.isnan(bs).any(axis=1).sum())}
    for i,k in enumerate(keys):
        row.update({k:est[i],k+'_lo':lo[i],k+'_hi':hi[i]})
    if 'D_SW_self' in keys:
        j=keys.index('D_SW_self')
        row['p_val']=(1+np.sum(abs(bs[:,j]-est[j])>=abs(est[j])))/(B+1)
    return row
def correct(rows):
    for r,p in zip(rows,holm([r['p_val'] for r in rows]),strict=True):r['p_holm']=float(p)
    return rows
