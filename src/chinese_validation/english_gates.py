import engine8 as e
from engine8 import *
import splits,paired
Z=R.parent/'zh_validation'
FZ=Z/'english'
def prepare():
 splits.root=FZ
 splits.make()
 assert read(FZ/'split_overlap_check_phase2.json')==read(rt.p2/'split_overlap_check_phase2.json')
def samples(name,k):
 if k==10:return order([json.loads(x) for x in __import__('gzip').open(FZ/'pro_eval.jsonl.gz')],2)
 if name.startswith(('qwen','llama')):
  import engine
  old=engine.root
  engine.root=FZ
  try:rr=paired.sample(name)
  finally:engine.root=old
  return rr
 return paired.sample(name)
@torch.inference_mode()
def run(name,k):
 rr=samples(name,k)
 assert len(rr)==1000
 h=prev.digest([v['p'] for v in rr])
 if name!=MODELS[0]:
  b1=f'b1_{name}_{k}'
  t=read(O/'manifests'/(b1+'.json'))
  assert t['prompt_sha']==h
  raw=np.load(D/(b1+'.npz'))
  assert np.array_equal(raw['uid'],[x['uid'] for x in rr[::2]]) and np.array_equal(raw['s'].ravel(),[x['s'] for x in rr])
 net=init(name,k)
 gg=[];gm=[];bb=[]
 for i in range(0,len(rr),8):
  part=rr[i:i+8]
  s=torch.tensor([v['s'] for v in part],device='cuda')
  _,b,g,x=net.extract(prev.encode(net,[v['p'] for v in part]),s)
  bb.append(b.cpu().numpy())
  gg.append(torch.stack([g[j] for j in rt.POLICIES],1).cpu().numpy())
  gm.append(torch.stack(scales(net,x),1).cpu().numpy())
 base=np.vstack(bb)
 gamma=np.vstack(gm).reshape(-1,2,3).transpose(0,2,1)
 legacy=np.vstack(gg).reshape(-1,2,3).transpose(0,2,1)
 if name!=MODELS[0]:
  z=raw['scores']
  assert np.array_equal(base,z[:,0,:,0].reshape(-1,k)),float(abs(base-z[:,0,:,0].reshape(-1,k)).max())
  assert np.array_equal(gamma>0,(z[...,0,:]-z[...,-1,:]).max(-1)>0)
 archive(Z/'analysis'/('en_'+name+'_'+str(k)+'.npz'),gamma=gamma,legacy=legacy,prompt_hash=h)
 print('done',name,k,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(sys.argv[1],int(sys.argv[2]))

