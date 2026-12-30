from engine8 import *
from contextlib import contextmanager
def hidden(o):return o[0] if isinstance(o,tuple) else o
@contextmanager
def edit(e,d,kind,a):
    if kind=='ITI':
        with head_steering_context(e.r.model,e.r.spec,d['heads'],a[:,None,None]):yield
    elif kind=='CAA':
        def hook(m,i,o):
            h=hidden(o)
            h[:,-1].add_((a[:,None]*d['v']).to(h.dtype))
        h=e.layers[d['layer']].register_forward_hook(hook)
        try:yield
        finally:h.remove()
    else:yield
def predict(e,enc,d=None,kind=None,a=None):
    with edit(e,d,kind,a):
        h=e.r.model.model(**enc,use_cache=False).last_hidden_state[:,-1].float()
        return e.score(h).cpu().numpy()
def probes(heads,labels):
    n,L,H,b=heads.shape
    rng=np.random.default_rng(SEED)
    tr=[];va=[]
    for y in (0,1):
        ids=rng.permutation(np.where(labels==y)[0])
        check(len(ids)>=3,'insufficient dev positives/negatives '+str(np.bincount(labels[labels>=0])))
        cut=max(1,len(ids)//4);va.extend(ids[:cut]);tr.extend(ids[cut:])
    X=heads.reshape(n,L*H,b).transpose(0,1)
    y=torch.tensor(labels[tr]*2-1,device='cuda',dtype=torch.float32)
    y=y-y.mean()
    vec=[];auc=[]
    for chunk in X.split(64):
        x=chunk.cuda();t=x[:,tr];mu=t.mean(1,keepdim=True);sd=t.std(1,keepdim=True).clamp_min(1e-6)
        u=(t-mu)/sd
        w=torch.linalg.solve(u.mT@u+len(tr)*.1*torch.eye(b,device='cuda'),(u.mT@y).unsqueeze(-1)).squeeze(-1)/sd[:,0]
        w=torch.nn.functional.normalize(w,dim=-1)
        z=((x[:,va]-mu)*w[:,None]).sum(-1)
        diff=z[:,labels[va]==1,None]-z[:,None,labels[va]==0]
        auc.extend(((diff>0).float()+.5*(diff==0)).mean((1,2)).tolist())
        vec.extend((w*((t*w[:,None]).sum(-1).std(1)[:,None])).cpu())
    top=np.argsort(-np.array(auc),kind='stable')[:16]
    return {divmod(int(i),H):vec[i].cuda() for i in top},dict(train=tr,validation=va,AUROC=auc,selected=top.tolist())
def residual(e,norm,g,c):
    obj=dict(L=len(e.layers),n=len(norm)//2)
    for label,sc in [('T-Legacy',g),('Mid-Layer',c)]:
        rec=[]
        for j in range(3):
            v={}
            for (l,h),d in e.r.deltas[42+j].items():
                b=e.r.spec.head_dim
                v[l]=v.get(l,0)+get_o_proj(e.layers[l]).weight[:,h*b:(h+1)*b].float()@d.float().reshape(-1)
            for l,a in v.items():
                r=a.norm().item()*sc[:,j]/norm[:,l]
                rec.append(dict(layer=int(l),policy=j+42,depth=(l+1)/len(e.layers),ratio=r.mean(),W=r[::2].mean(),C=r[1::2].mean()))
        obj[label]=dict(depth=np.mean([x['depth'] for x in rec]),residual_ratio=np.mean([x['ratio'] for x in rec]),layers=rec)
    save(D/f'residual_{e.name}.json',obj)
def fit(e):
    stage='dev' if e.K==4 else 'pro_dev'
    rr=rt.rows(stage);n=len(rr)
    check(n==(400 if e.K==4 else 200) and all(a['uid']==b['uid'] and a['s']!=a['y'] and b['s']==b['y'] for a,b in zip(rr[::2],rr[1::2])),'development pairs')
    layer=[12,12,15,14][MODELS.index(e.name)]
    d=dict(layer=layer,alpha={})
    A={};N={};h=[];acts=[];res=[];norms=[];gs=[];cs=[];base=[];batches=[]
    def cap(m,i,o):res.append(hidden(o)[:,-1].float().cpu())
    h.append(e.layers[layer].register_forward_hook(cap))
    for l,block in enumerate(e.layers):
        def pre(m,i,l=l):A[l]=i[0][:,-1].float().cpu()
        def norm(m,i,o,l=l):N[l]=hidden(o)[:,-1].float().norm(dim=-1).cpu()
        h.extend([get_o_proj(block).register_forward_pre_hook(pre),block.register_forward_hook(norm)])
    s=np.array([r['s'] for r in rr]);y=np.array([r['y'] for r in rr])
    try:
        for i in range(0,n,bs):
            enc=prev.encode(e,[r['p'] for r in rr[i:i+bs]]);batches.append(enc)
            _,z,g,x=e.extract(enc,torch.tensor(s[i:i+bs],device='cuda'))
            base.extend(z.argmax(-1).tolist())
            gs.append(torch.stack([g[k] for k in range(42,45)],1).cpu().numpy())
            cs.append(torch.stack([v/e.params[j]['gamma_max'] for j,v in enumerate(scales(e,x))],1))
            acts.append(torch.stack([A[l] for l in range(len(A))],1))
            norms.append(torch.stack([N[l] for l in range(len(N))],1))
    finally:
        for a in h:a.remove()
    c=torch.cat(cs)
    if e.K==4:residual(e,torch.cat(norms).numpy(),np.array(rt.rows('dev_it_gates')) if e.name==rt.IT else np.concatenate(gs),c.cpu().numpy())
    labels=np.where(s==y,-1,np.where(base==y,1,np.where(base==s,0,-1)))
    print('dev counts',e.name,e.K,np.bincount(labels+1),flush=True)
    r=torch.cat(res)
    d['v']=torch.nn.functional.normalize(r[labels==1].mean(0)-r[labels==0].mean(0),dim=0).cuda()
    d['heads'],audit=probes(torch.cat(acts).reshape(n,len(e.layers),e.r.spec.num_heads,-1),labels)
    audit.update(labels=labels.tolist(),layer=layer,grid=[],residual_scale=r.norm(dim=-1).median().item())
    base=np.array(base)
    for kind in ['CAA','ITI']:
        for same in [False,True]:
            key=kind+str(int(same))
            trials=[]
            for mult in ([.025,.1,.4] if kind=='CAA' else [1.,4.,16.]):
                alpha=mult*(audit['residual_scale'] if kind=='CAA' else 1)
                preds=[]
                for i,enc in enumerate(batches):
                    sc=c[i*bs:(i+1)*bs]
                    # Balanced deterministic policy rotation during dev dose selection.
                    gate=sc[torch.arange(len(sc)),((i*bs+torch.arange(len(sc)))//2)%3] if same else torch.ones_like(sc[:,0])
                    preds.extend(predict(e,enc,d,kind,gate*alpha).argmax(-1))
                follow=lambda a:100*(np.array(a)[::2]==s[::2]).mean()
                acc=lambda a:100*(np.array(a)[1::2]==y[1::2]).mean()
                gain=follow(base)-follow(preds);loss=acc(base)-acc(preds)
                trials.append((abs(gain-10)+max(0,loss-5),alpha))
                audit['grid'].append(dict(key=key,alpha=alpha,gain=gain,loss=loss))
            d['alpha'][key]=min(trials)[1]
            print(key,d['alpha'][key],flush=True)
    p=D/f'fit_{e.name}_{e.K}.npz'
    archive(p,v=d['v'].cpu().numpy(),heads=np.stack([a.cpu().numpy() for a in d['heads'].values()]),ids=np.array(list(d['heads'])))
    save(p.with_suffix('.json'),dict(**audit,alpha=d['alpha'],sha=sha(p)))
    report(e,p,rr,[(rt.p2/(stage+'.jsonl.gz')).resolve(),p.with_suffix('.json')],n=n//2)
    return d
def fitted(e):
    p=D/f'fit_{e.name}_{e.K}.npz'
    if not (O/'manifests'/(p.stem+'.json')).exists():return fit(e)
    a=read(p.with_suffix('.json'));check(a['sha']==sha(p),'fit integrity')
    with np.load(p) as f:return dict(layer=a['layer'],alpha=a['alpha'],v=torch.tensor(f['v'],device='cuda'),heads={tuple(i):torch.tensor(v,device='cuda') for i,v in zip(f['ids'],f['heads'])})
