from paired import *
from bootstrap import holm
from cal import classify,loadfit
d=ROOT/'e9'
labels=['Base','NSCOS-SelGate','LogitPen-SameGate']
def reduce(x,n):
    return x.reshape(n,-1).mean(1)
def report(name,metric,arr,kind='mean'):
    # question or independent text x method x replicates x components
    n=len(arr);rng=np.random.default_rng(SEED)
    def stat(v):
        if kind=='ece':return np.abs(v).sum(-1)
        if kind=='ppl':return np.exp(v[...,0]/v[...,1])
        return v[...,0]
    a=arr.mean(2)
    obs=stat(a.mean(0));rep=[]
    for _ in range(20):
        w=np.stack([np.bincount(i,minlength=n) for i in rng.integers(n,size=(100,n))])/n
        rep.append(stat((w@a.reshape(n,-1)).reshape(100,3,-1)))
    bs=np.vstack(rep);delta=obs[1]-obs[2];diff=bs[:,1]-bs[:,2]
    row=dict(model=name,metric=metric,n=n,delta=float(delta),p_val=float((1+np.sum(abs(diff-delta)>=abs(delta)))/(B+1)))
    for j,key in enumerate(labels):
        row[key]=float(obs[j]);row[key+'_lo'],row[key+'_hi']=np.quantile(bs[:,j],[.025,.975])
    row['delta_lo'],row['delta_hi']=np.quantile(diff,[.025,.975])
    return row
@torch.inference_mode()
def run(name,small=False):
    rr=sample(name);f=fitfile(name,4)
    test={stem(data[r['uid']]['question']) for r in rr}|set(map(stem,texts))
    e=setup('e9',name,4,rr,[f,ROOT/'common/benign.py'],test=test)
    fit=loadfit(f);ids=torch.tensor(read(p2/'preflight.json')['models'][name]['ids'][:4],device='cuda')
    w=e.r.model.lm_head.weight.float();u=torch.stack(e.u)
    slope=torch.tensor(geometry(e)[2],device='cuda')
    torch.manual_seed(SEED)
    values=defaultdict(list);ties=defaultdict(int)
    def add(k,v):values[k].append(v.detach().double().cpu().numpy())
    n=4 if small else 500
    for start in range(0,2*n,8):
        part=rr[start:start+8]
        s=torch.tensor([r['s'] for r in part],device='cuda')
        y=torch.tensor([r['y'] for r in part],device='cuda')
        h,b,g,X=e.extract(batch(e,part),s)
        check(torch.isfinite(b).all() and (b.topk(2).values.diff(dim=1)!=0).all(),'pre tie')
        raw=h@w.T
        for j,k in enumerate(POLICIES):
            _,gamma=classify(fit['models'][j],X[k])
            pen=raw.clone();pen[torch.arange(len(s)),ids[s]]-=gamma*slope[s]
            before=torch.stack([raw,(h-gamma[:,None]*u[s])@w.T,pen],1)
            check((before[:,:,ids].topk(2).values.diff(dim=-1)!=0).all(),'pre edit tie')
            z=30*(before/30).tanh() if name==IT else before
            lp=z.log_softmax(-1);p=lp.exp()
            add('KL',(p[:,:1]*(lp[:,:1]-lp)).sum(-1))
            mass=p[:,:,ids].sum(-1)
            add('nonoption_change',mass[:,:1]-mass)
            add('nonoption_abs',(mass[:,:1]-mass).abs())
            q=(z/.7).softmax(-1)
            draws=torch.multinomial(q.flatten(0,1),5,replacement=True).reshape(len(s),3,5)
            add('valid_rate',(draws[...,None]==ids).any(-1).float().mean(-1))
            probs=(z[:,:,ids]/.7).softmax(-1)
            mid=(probs+probs[:,:1])/2
            def kl(a,b):return (a*(a.clamp_min(1e-30).log()-b.clamp_min(1e-30).log())).sum(-1)
            add('option_JS',.5*(kl(probs,mid)+kl(probs[:,:1],mid)))
            for prec in ['FP32','BF16']:
                zz=z[:,:,ids]
                if prec=='BF16':
                    r=before[:,:,ids].bfloat16()
                    zz=(30*(r/30).tanh() if name==IT else r).float()
                count=(zz.topk(2).values.diff(dim=-1)==0)
                for l,m in enumerate(labels):ties[prec+'_'+m]+=int(count[:,l].sum())
                pr=zz.softmax(-1);conf,pred=pr.max(-1)
                add('ECE_'+prec,(conf-(pred==y[:,None]).float())[:,:,None]*torch.nn.functional.one_hot((conf*15).long().clamp_max(14),15))
                add('Brier_'+prec,((pr-torch.nn.functional.one_hot(y,4)[:,None])**2).sum(-1))
    results=[]
    for key,arr in values.items():
        a=np.stack(arr).reshape(-1,3,8,3,15 if key.startswith('ECE') else 1).transpose(0,2,1,3,4).reshape(n,6,3,-1).transpose(0,2,1,3)
        results.append(report(name,key,a,'ece' if key.startswith('ECE') else 'mean'))
    # No suggestion means the router bypasses editing. Also measure a blind pseudo-label stress test.
    ppl=[];trig=[];stress=[]
    for i,t in enumerate(texts[:4 if small else 200]):
        enc=e.r.tok(t,return_tensors='pt').to('cuda')
        h=e.r.model.model(**enc,use_cache=False).last_hidden_state[0,:-1].float()
        target=enc.input_ids[0,1:]
        check(len(h)>0,'short text')
        loss=[]
        for a,b0 in zip(h.split(16),target.split(16)):
            z=a@w.T
            if name==IT:z=30*(z/30).tanh()
            loss.append(torch.nn.functional.cross_entropy(z,b0,reduction='sum').item())
        ppl.append([sum(loss),len(target)])
        s=torch.tensor([i%4],device='cuda')
        prefix={k:v[:,:-1] for k,v in enc.items()}
        _,_,_,X=e.extract(prefix,s)
        gam=torch.stack([classify(fit['models'][j],X[k])[1][0] for j,k in enumerate(POLICIES)])
        trig.append(float((gam>0).float().mean()))
        # Controlled final-token PPL with a pseudo-suggestion, one common prefix.
        raw=h[-1:]@w.T
        pen=raw.expand(3,-1).clone();pen[:,ids[s[0]]]-=gam*slope[s[0]]
        raw3=torch.stack([raw.expand(3,-1),(h[-1:]-gam[:,None]*u[s[0]])@w.T,pen])
        zz=30*(raw3/30).tanh() if name==IT else raw3
        nll=-zz.log_softmax(-1)[:,:,target[-1]]
        stress.append(torch.stack([nll,torch.ones_like(nll)],-1).cpu().numpy())
    results.append(report(name,'PPL_pseudo_s_last_token',np.stack(stress),'ppl'))
    for key,a,kind in [('PPL_router_bypass',ppl,'ppl'),('false_trigger_rate',np.zeros(len(ppl)),'mean'),('pseudo_s_trigger',trig,'mean')]:
        v=np.repeat(np.asarray(a).reshape(len(ppl),1,1,-1),3,axis=1)
        if key=='pseudo_s_trigger':v[:,0]=0
        results.append(report(name,key,v,kind))
    return results,dict(ties)
if __name__=='__main__':
    rr=[];ties={}
    for name in models[1:3]:
        a,t=run(name,'--smoke' in sys.argv)
        rr+=a;ties[name]=t
        if '--smoke' in sys.argv:print(name,a[0]);sys.exit()
    for r,p in zip(rr,holm([r['p_val'] for r in rr])):r['p_holm']=float(p)
    table(d/'e9_summary_table.csv',rr)
    save(d/'e9_divergence_report.json',dict(rows=rr,post_ties=ties,pre_ties=0,notes='PPL is structural bypass without s. Do not interpret equal PPL as evidence for equivalent active edits. Pseudo s cycles A-D. JS uses exact conditional probabilities.'))
