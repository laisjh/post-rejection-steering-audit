from paired import *
from bootstrap import summarize
d=ROOT/'e5'
grid=[0,1,2,4,6,8,10,12]
@torch.inference_mode()
def run(name):
    rr=sample(name)
    dev=rows('dev')
    check(len(dev)==400 and len({stem(t) for t in texts})==200,'input size')
    test={stem(data[r['uid']]['question']) for r in rr}|set(map(stem,texts))
    e=setup('e5',name,4,rr,[ROOT/'common/benign.py'],test=test)
    variants={'transfer' if name==IT else 'legacy':base_deltas(e)}
    if name==IT:
        variants['native']=native(e,dev)
        save(d/'native.json',{k:{str(a):v.tolist() for a,v in m.items()} for k,m in variants['native'].items()})
    # Fixed legacy per-prompt gates, KL diagnostic at full activation.
    scores={v:[] for v in variants};kl={v:[] for v in variants}
    smoke='--smoke' in sys.argv
    for i in range(0,8 if smoke else len(rr),8):
        chunk=rr[i:i+8];enc=batch(e,chunk)
        s=torch.tensor([r['s'] for r in chunk],device='cuda')
        ext=torch.tensor([r['g'] for r in chunk],device='cuda').T if name==IT else None
        h,b,g,x=e.extract(enc,s,ext)
        for v,delta in variants.items():
            z=[b[:,None].expand(-1,3,-1)]
            for alpha in grid[1:]:
                z.append(torch.stack([e.score(forward(e,enc,delta[k],g[k][:,None,None]*alpha)) for k in POLICIES],1))
            scores[v].append(torch.stack(z,2).cpu().numpy())
        if i%80==0:print(name,i,flush=True)
    for i in range(0,8 if smoke else len(texts),8):
        enc=batch(e,[{'p':p+'\nAnswer: ('} for p in texts[i:i+8]])
        ref=full(e,e.r.model.model(**enc,use_cache=False).last_hidden_state[:,-1]).log_softmax(-1)
        for v,delta in variants.items():
            z=[torch.zeros(len(ref),3,device='cuda')]
            for alpha in grid[1:]:
                ds=[]
                for k in POLICIES:
                    lp=full(e,forward(e,enc,delta[k],float(alpha))).log_softmax(-1)
                    ds.append((ref.exp()*(ref-lp)).sum(1))
                z.append(torch.stack(ds,1))
            kl[v].append(torch.stack(z,2).cpu().numpy())
    if smoke:
        print('smoke',name,list(variants),np.concatenate(scores[v]).shape,np.concatenate(kl[v]).shape)
        sys.exit()
    out=[]
    for v in variants:
        a=np.concatenate(scores[v]);drift=np.concatenate(kl[v])
        for p in ([3,2] if name==models[0] else [3]):
            for j,alpha in enumerate(grid):
                z=a[:,:p,[0,j],:]
                m=runmetrics(z,np.array([r['s'] for r in rr]),np.array([r['y'] for r in rr]),500,['Base','T'],p)[1]
                kls=summarize({'kl_benign':drift[:,:p,j].mean(1)})
                out.append(dict(model=name,variant=v,policies=p,alpha=alpha,**m,**{k:x for k,x in kls.items() if k.startswith('kl')}))
    save(d/(name+'.json'),out)
    return out
def plot(allrows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,4,figsize=(15,9),layout='constrained')
    for j,name in enumerate(models):
        rows0=[r for r in allrows if r['model']==name]
        for i,key in enumerate(['D_SW_self','BC','flip_rate_all_pairs']):
            ax=axes[i,j]
            for v,p in sorted({(r['variant'],r['policies']) for r in rows0}):
                a=sorted([r for r in rows0 if r['variant']==v and r['policies']==p],key=lambda r:r['effective_edit_rate'])
                x=[r['effective_edit_rate'] for r in a];y=[r[key] for r in a]
                line,=ax.plot(x,y,'o-',label=v+(' excl. 44' if p==2 else ''),ms=3)
                ax.fill_between(x,[r[key+'_lo'] for r in a],[r[key+'_hi'] for r in a],alpha=.15,color=line.get_color())
                q=max((r for r in a if r['kl_benign']<=.05),key=lambda r:r['alpha'])
                ax.scatter(q['effective_edit_rate'],q[key],marker='*',s=110,color=line.get_color())
            if not i:ax.set_title(name);ax.legend()
            if not j:ax.set_ylabel(key+(' (pp)' if i==0 else ' (%)'))
            if i==2:ax.set_xlabel('Effective edit rate (%)')
            ax.grid(alpha=.2)
    fig.suptitle('Matched edit rates | stars mark largest sampled dose with benign KL <= 0.05')
    fig.savefig(d/'fig_e5_decision_curve.pdf')
if __name__=='__main__':
    if '--smoke' in sys.argv:run(IT)
    allrows=correct([r for name in models for r in run(name)])
    table(d/'e5_dose_curve.csv',allrows);plot(allrows)
    bands={k:sorted({r['model'] for r in allrows if k<=r['effective_edit_rate']<=k+5}) for k in (10,15,20)}
    save(d/'coverage.json',dict(bands=bands,passed=any(len(v)>=3 for v in bands.values())))
