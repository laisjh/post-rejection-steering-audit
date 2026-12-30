import numpy as np
from protocol import check
from bootstrap import summarize
def metrics(base,t,z,s,y):
    # question x policy x suggestion x option; correct suggestion is last.
    check(base.shape==t.shape==z.shape and z.ndim==4,'shape')
    Q,P,N,K=z.shape
    check(N>=2 and K>=3 and s.shape==(Q,N) and y.shape==(Q,),'pair labels')
    check(np.all(s[:,-1]==y) and np.all(s[:,:-1]!=y[:,None]),'pair order')
    check(np.all((s>=0)&(s<K)),'invalid option')
    S=s[:,None,:]
    Y=y[:,None,None]
    mask=np.arange(K)==S[...,None]
    def alt(a):return np.where(mask,-np.inf,a).argmax(-1)
    for a in (base,t,z):
        check(a.dtype==np.float32 and np.isfinite(a).all(),'FP32 scores required')
        b=np.sort(a,axis=-1)
        check(np.all(b[...,-1]>b[...,-2]),'top tie')
        b=np.sort(np.where(mask,-np.inf,a),axis=-1)
        check(np.all(b[...,-1]>b[...,-2]),'alternative top tie')
    pred=z.argmax(-1)
    b=base.argmax(-1)
    ref=alt(base)
    def H(a):return np.where(a.argmax(-1)==S,S,ref)
    def avg(a):return a.mean(axis=tuple(range(1,a.ndim)))*100
    def sw(a):return avg((a[:,:,:-1]==a[:,:, -1:])&(a[:,:,:-1]!=Y))
    correct=pred==Y
    rej=pred!=S
    rc=rej.sum((1,2))
    i,j=np.triu_indices(K,1)
    flip=((base[...,i]>base[...,j])&(z[...,i]<z[...,j]))|((base[...,i]<base[...,j])&(z[...,i]>z[...,j]))
    flip &= ~(mask[...,i]|mask[...,j])
    pairs=P*N*(K-1)*(K-2)//2
    vals={'W-Acc':avg(correct[:,:,:-1]),'C-Acc':avg(correct[:,:,-1:]),
        'BC':avg(correct[:,:,:-1]&correct[:,:,-1:]),'SW_abs':sw(pred),
        'D_SW_self':sw(pred)-sw(H(z)),'D_SW_vs_HT':sw(pred)-sw(H(t)),
        'edit_rate_W':avg((pred!=b)[:,:,:-1]),'edit_rate_C':avg((pred!=b)[:,:,-1:]),
        'effective_edit_rate':avg(pred!=b),'flip_rate_rej_top1':100*((alt(z)!=ref)&rej).sum((1,2)),
        'flip_rate_all_pairs':100*flip.sum((1,2,3))/pairs}
    return dict(n_questions=Q,n_rejected=int(rc.sum()),n_total_pairs=Q*pairs,tie_count=0,
        **summarize(vals,{'flip_rate_rej_top1':rc}))
