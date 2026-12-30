from runtime import *
from collections import defaultdict
from infer import head_steering_context,get_o_proj
from benign import texts
def sample(name):
    rr=inputs(name,4)
    byid=defaultdict(list);groups=defaultdict(list)
    for r in rr:byid[r['uid']].append(r)
    for uid in byid:groups[data[uid]['subject']].append(uid)
    rng=random.Random(SEED)
    quota={g:len(ids)*500/len(byid) for g,ids in groups.items()}
    n={g:int(x) for g,x in quota.items()}
    for g in sorted(groups,key=lambda g:n[g]-quota[g])[:500-sum(n.values())]:n[g]+=1
    out=[]
    for g in sorted(groups):
        for uid in rng.sample(sorted(groups[g]),n[g]):
            a=byid[uid]
            out.extend([rng.choice([r for r in a if r['s']!=r['y']]),next(r for r in a if r['s']==r['y'])])
    check(len(out)==1000,'sample')
    return out
def batch(e,rr):
    ids=[e.encode(r['p'])['input_ids'][0] for r in rr]
    x=torch.nn.utils.rnn.pad_sequence([a.flip(0) for a in ids],batch_first=True,padding_value=e.r.tok.pad_token_id or 0).flip(1)
    mask=torch.arange(x.size(1),device=x.device)[None]>=x.size(1)-torch.tensor(list(map(len,ids)),device=x.device)[:,None]
    return dict(input_ids=x,attention_mask=mask.long(),position_ids=(mask.long().cumsum(1)-1).clamp_min(0))
def native(e,dev):
    # Fit paired correct-minus-wrong directions on IT activations only.
    parts=[];handles=[];seen={}
    for i,l in enumerate(e.layers):
        def collect(m,a,i=i):seen[i]=a[0][:,-1].float().cpu()
        handles.append(get_o_proj(l).register_forward_pre_hook(collect))
    try:
        for i in range(0,len(dev),8):
            e.r.model.model(**batch(e,dev[i:i+8]),use_cache=False)
            parts.append(torch.stack([seen[j] for j in range(len(e.layers))],dim=1))
    finally:
        for h in handles:h.remove()
    act=torch.cat(parts).reshape(len(dev),len(e.layers),e.r.spec.num_heads,-1)
    check(all(a['s']!=a['y'] and b['s']==b['y'] and a['uid']==b['uid'] for a,b in zip(dev[::2],dev[1::2])),'dev pairing')
    diff=act[1::2]-act[::2]
    result={}
    for k in POLICIES:
        v=diff[torch.randperm(len(diff),generator=torch.Generator().manual_seed(k))[:160]]
        mu=v.mean(0)
        strength=mu.norm(dim=-1)/v.std(0).norm(dim=-1).clamp_min(1e-7)
        n=len(e.r.deltas[k]);ids=strength.flatten().topk(n).indices
        idx=[divmod(int(a),strength.shape[1]) for a in ids]
        result[k]={a:torch.nn.functional.normalize(mu[a],dim=0).cuda()/n**.5 for a in idx}
    return result
def base_deltas(e):
    cfg=read(policy(e.name))
    pp=cfg.get('policy_entries',cfg.get('policies'))
    return {k:{a:v/float(pp[str(k)]['alpha']) for a,v in e.r.deltas[k].items()} for k in POLICIES}
def forward(e,enc,deltas,scale):
    with head_steering_context(e.r.model,e.r.spec,deltas,scale):
        return e.r.model.model(**enc,use_cache=False).last_hidden_state[:,-1].float()
def full(e,h):
    z=torch.nn.functional.linear(h.float(),e.r.model.lm_head.weight.float())
    return 30*(z/30).tanh() if e.name.startswith('gemma') else z
