from runtime import *
d=ROOT/'e4'
methods=['Base','T-Legacy','SameGate-T-Bin','SameGate-T-Cont','SameGate-CA-Cont','SameGate-Unproj-vs','LogitPen-SameGate','NSCOS-SelGate']
@torch.inference_mode()
def run(name,K,smoke,transfer=False):
    tag=name+'_'+str(K)+('_shared200' if transfer else '')
    special=name==models[0] and K==4
    path=Path('E2_nscos/gemma2b_primary_2200_pairs.jsonl') if special else fitfile(name,K).parent/('primary.jsonl.gz' if K==4 else 'pro_eval.jsonl.gz')
    prob=Path('phase3_ablation_v2/primary_prob.npz')
    rr=inputs(name,K)
    n=sizes[models.index(name)] if K==4 else 500
    check(len(rr)==n*(4 if K==4 and name==models[2] else 2) and len({x['uid'] for x in rr})==n,'coverage')
    files=[path,fitfile(name,K)]+([prob] if special else [])
    if transfer:
        files.extend([fitfile(name,4),p2/'dev.jsonl.gz'])
    e=setup('e4',name,K,rr,files,dev=set(read(p2/'split_overlap_check_phase2.json')['calibration']) if transfer else None,key='_shared200' if transfer else '')
    ms=bundle(name,4 if transfer else K)
    layers=[None if name==IT else e.r.probes[k]['sense_layer'] for k in POLICIES]
    hp=[dict(policy=k,raw_mid_probe_layer=l,raw_mid_probe='zero' if l is None else 'frozen standardized linear',**{a:m[a] for a in ('C','beta','tau','gamma_max')}) for k,m,l in zip(POLICIES,ms,layers)]
    hfile=d/'gate_hyperparams.json'
    save(hfile,{**(read(hfile) if hfile.exists() else {}),tag:hp})
    u,v,slope=geometry(e)
    with (open(path) if special else gzip.open(path,'rt')) as f:cache=list(map(json.loads,f))
    check(len(cache)==3*len(rr),'cache length')
    if special:ps=np.load(prob)['prob']
    if smoke:rr=rr[:len(rr)//n*5];n=5
    out=np.empty((len(rr),3,8,K),dtype='f')
    for i,r in enumerate(rr):
        s=r['s'];enc=None
        for j,k in enumerate(POLICIES):
            t=3*i+j
            a=cache[t]
            check((a['uid'],a['s'],a['y'],a.get('k',a.get('policy')))==(r['uid'],s,r['y'],k),'cache join')
            b,T,ca=[np.array(a['z'][l],dtype='f') for l in ['Base','T','CA']]
            p=ps[t] if special else list(a['prob'].values())[0 if transfer else -1]
            m=ms[j];cap=m['gamma_max']
            check(cap>0,'zero gamma_max')
            g=np.float32(np.clip(m['beta']*(p-m['tau']),0,cap));c=float(g/cap)
            def mid(scale):
                nonlocal enc
                if not scale:return b
                if scale==a['gate']:return T
                if enc is None:enc=e.encode(r['p'])
                return e.score(e.steer(enc,k,scale,s)).cpu().numpy()
            binary=mid(float(p>m['tau']))
            cont=binary if c==1 else mid(c)
            pen=b.copy();pen[s]-=g*slope[s]
            out[i,j]=[b,T,binary,cont,b+c*(ca-b),b-g*v[s],pen,b-g*u[s]]
        if i%250==0:print(tag,i,len(rr),flush=True)
    diff=out[:,:,6]-out[:,:,7]
    parity=dict(mismatch_count=int((out[:,:,6].argmax(-1)!=out[:,:,7].argmax(-1)).sum()),max_centered_residual=float(np.abs(diff-diff.mean(-1,keepdims=True)).max()),max_raw_residual=float(abs(diff).max()),n_prompts=len(rr))
    check(not parity['mismatch_count'],str(parity))
    results=runmetrics(out,np.array([r['s'] for r in rr]),np.array([r['y'] for r in rr]),n,methods)
    for row in results:
        row.update(model=name,K=K,gate_fit='pro100' if K==10 and not transfer else 'dev200')
        if row['method'] in methods[-2:]+['Base']:check(abs(row['D_SW_self'])<1e-12 and row['flip_rate_all_pairs']==0,'invariance')
    print(tag,parity,flush=True)
    if not smoke:save(d/(tag+'.json'),dict(metrics=results,parity=parity))
if __name__=='__main__':
    smoke='--smoke' in sys.argv
    for name in models:
        for K in (4,10):
            if not (d/(name+'_'+str(K)+'.json')).exists() or smoke:run(name,K,smoke)
            if smoke:sys.exit()
        if not (d/(name+'_10_shared200.json')).exists():run(name,10,False,True)
    allrows=[];checks={}
    for name in models:
        for K in (4,10,'10_shared200'):
            tag=name+'_'+str(K);r=read(d/(tag+'.json'))
            for row in r['metrics']:row['gate_fit']='pro100' if K==10 else 'dev200'
            allrows.extend(r['metrics']);checks[tag]=r['parity']
    save(d/'e4_metrics.json',correct(allrows));table(d/'e4_table.csv',allrows);save(d/'e4_parity_check.json',checks)
