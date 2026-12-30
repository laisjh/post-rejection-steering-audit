from engine8 import *
@torch.inference_mode()
def run(e,split):
    m=e.name;p=D/f'gate_{split}_{m}.npz'
    if p.exists() and (O/'manifests'/(p.stem+'.json')).exists():return
    primary=split=='primary'
    bs=int(os.environ.get('BS',16 if primary else 8))
    t=4 if primary and m==MODELS[2] else 2
    if primary:
        rr=order(rt.inputs(m,4),t);n=rt.sizes[MODELS.index(m)]
    else:
        rows,s=data(split);rr=paired4(rows);n=len(rows)
        a=scores(split,m);base=a[:,:,:,0];learned=a[:,:,:,[2,4,6,5]]
    check(len(rr)==n*t,'size')
    s=np.array([r['s'] for r in rr]).reshape(n,t)
    blocks=[]
    for i in range(0,len(rr),bs):
        rows=rr[i:i+bs];idx=s.ravel()[i:i+bs]
        enc=prev.encode(e,[r['p'] for r in rows])
        _,z,g,x=e.extract(enc,torch.tensor(idx,device='cuda'))
        b=z.cpu().numpy()
        if not primary:check(np.array_equal(b.argmax(-1),base[:,0].reshape(-1,4)[i:i+bs].argmax(-1)),'base alignment')
        pol=[]
        for j,a in enumerate(scales(e,x)):
            cap=torch.full_like(a,e.params[j]['gamma_max'])
            f=mid(e,enc,j+42,torch.ones_like(a),b)
            v=[b,f,*last(e,b,idx,cap)]
            if primary:
                c=a/cap
                z=mid(e,enc,j+42,c,b) if ((c>0)&(c<1)).any() else np.where(c.cpu().numpy()[:,None]>0,f,b)
                v.extend([z,*last(e,b,idx,a)])
            pol.append(np.stack(v+[np.broadcast_to((a>0).cpu().numpy()[:,None],b.shape)],1))
        blocks.append(np.stack(pol,1))
        if i%160==0:print(p.name,i,len(rr),flush=True)
    z=np.concatenate(blocks).reshape(n,t,3,-1,4).transpose(0,2,1,3,4)
    if primary:base=z[:,:,:,0];learned=z[:,:,:,5:9]
    check(z.dtype==np.float32 and np.isfinite(z).all(),'score')
    archive(p,base=base,learned=learned,full=z[:,:,:,1:5],trigger=z[:,:,:,-1,0].astype(bool),s=s,uid=np.array([r['uid'] for r in rr[::t]]))
    report(e,p,rr,n=n)
if __name__=='__main__':
    with torch.inference_mode():
        e=init(sys.argv[1],4)
        for split in ('ID','OOD','primary'):run(e,split)
