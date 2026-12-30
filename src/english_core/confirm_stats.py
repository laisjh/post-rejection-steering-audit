"""H2-H4 paired one-sided contrasts. Input signs oriented towards the alternative."""
import numpy as np
from bootstrap import holm
from protocol import SEED,check
def family(questions,labels):
    a=np.asarray(questions,float)
    check(a.ndim==2 and len(labels)==a.shape[1] and len(a)>1 and np.isfinite(a).all(),'joint contrasts')
    rng=np.random.default_rng(SEED);est=a.mean(0)
    dist=np.vstack([a[rng.integers(len(a),size=(100,len(a)))].mean(1) for _ in range(100)])
    lo,hi=np.quantile(dist,[.025,.975],axis=0)
    p=(1+((dist-est)>=est).sum(0))/10001
    return [dict(contrast=k,estimate=m,lo=l,hi=h,p_raw=v,p_holm=c) for k,m,l,h,v,c in zip(labels,est,lo,hi,p,holm(p))]
