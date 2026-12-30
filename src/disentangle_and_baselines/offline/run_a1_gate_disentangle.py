from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared import *
names=['Mid-Layer','Unproj-Last','Null-Space-Last','Scalar-Logit']
def summarize(b,s,learned,full,trigger):
    rows=[]
    for z in (learned,full):
        if z is None:continue
        check(np.array_equal(z[:,:,:,2].argmax(-1),z[:,:,:,3].argmax(-1)),'prediction mismatch')
        for j in (2,3):check(not parts(b,z[:,:,:,j],s)['flip_rate_all_pairs'].any(),'rank change')
    def stats(v,mask):
        t=mask*100.
        v['trigger_W']=t[:,:,:-1].mean((1,2));v['trigger_C']=t[:,:,-1].mean(1)
        v['trigger_avg']=(v['trigger_W']+v['trigger_C'])/2
        return v
    for j,k in enumerate(names):
        z=learned[:,:,:,j]
        v=parts(b,z,s)
        if trigger is not None:stats(v,trigger)
        target=v['ER_avg'].mean()
        rows.append(dict(method=k,gate='Learned-Gate',**estimate(v)))
        if full is None:continue
        f=full[:,:,:,j];ones=np.ones(f.shape[:-1],bool)
        for label,mask in [('No-Gate',ones),('Oracle-Gate',ones&(s[:,None,:]!=s[:,None,-1:]))]:
            val=stats(parts(b,np.where(mask[...,None],f,b),s),mask)
            rows.append(dict(method=k,gate=label,**estimate(val)))
        # Match actual changed answers in expectation; an independent Bernoulli draw cannot fix their count.
        rate=parts(b,f,s)['ER_avg'].mean()
        prob=min(1.,target/rate) if rate else (1. if target else 0.)
        rngstats=[]
        for i in range(100):
            mask=np.random.default_rng(SEED+i).random(ones.shape)<prob
            v=stats(parts(b,np.where(mask[...,None],f,b),s),mask)
            rngstats.append(v)
        means={key:np.mean([v[key] for v in rngstats],axis=0) for key in v}
        sd={key+'_seed_sd':np.std([v[key].mean() for v in rngstats],ddof=1) for key in v}
        rows.append(dict(method=k,gate='Random-Gate',seeds=100,probability=prob,target_ER=target,feasible=bool(target<=rate+1e-10),observed_minus_target=means['ER_avg'].mean()-target,**estimate(means),**sd))
    for gate in set(r['gate'] for r in rows):
        x=[r for r in rows if r['gate']==gate and r['method'] in names[2:]]
        check(len(x)==2 and all(r['flip_rate_all_pairs']==0 and abs(r['D_SW_self'])<1e-12 for r in x),'parity')
        for r in x:r['prediction_mismatch_pct']=0.
    for row in rows:
        row['tie_count_mean']=row['tie_rate']*np.prod(b.shape[:-1])/100
    return rows
def run():
    out=[];inputs=[];pending=[]
    for split in ('ID','OOD','primary'):
        for m in MODELS:
            cache=D/f'gate_{split}_{m}.npz'
            full=trigger=None
            if cache.exists():
                with np.load(cache,allow_pickle=False) as t:
                    b,s,learned,full,trigger=[t[k] for k in ('base','s','learned','full','trigger')]
                inputs.append(cache)
            else:
                pending.append(cache.name)
                if split=='primary':continue
            if split!='primary':
                inputs.append(E/(split+'_'+m+'.npz'))
                a=scores(split,m);sg=data(split)[1]
                if full is not None:check(np.array_equal(s,sg) and np.array_equal(b,a[:,:,:,0]),'alignment')
                s=sg;b=a[:,:,:,0];learned=a[:,:,:,[2,4,6,5]]
            out.extend([dict(model=m,dataset=split,n=len(s),n_total_pairs=int(np.prod(b.shape[:-1])*3),**r) for r in summarize(b,s,learned,full,trigger)])
    emit('a1_gate_disentangle' if not pending else 'a1_learned_only',out,['dataset','model','method','gate','Acc_W','Acc_C','D_SW_self','flip_rate_all_pairs','ER_W','ER_C','ER_avg','trigger_avg','pi_star'])
    record('A1',inputs,pending=pending,rows=len(out),model_paths='V7 and V8 caches',random_rule='independent Bernoulli matching expected answer ER; shared draws for equivalent methods')
if __name__=='__main__':run()
