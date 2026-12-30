from metrics import *
from protocol import ProtocolFailureError,isolate
from bootstrap import holm
def fails(fn):
    try:fn()
    except ProtocolFailureError:return
    raise RuntimeError('failed open')
for K,N in [(4,2),(4,4),(10,2)]:
    s=np.tile(list(range(1,N))+[0],(20,1))
    y=np.zeros(20,int)
    a=np.broadcast_to(np.arange(K,dtype='f'),(20,3,N,K)).copy()
    z=a.copy()
    np.put_along_axis(z,np.broadcast_to(s[:,None,:,None],(20,3,N,1)),-1,axis=-1)
    r=metrics(a,a,z,s,y)
    check(r['flip_rate_all_pairs']==r['D_SW_self']==r['flip_rate_rej_top1']==0,'parity')
    r=metrics(a,a,-a,s,y)
    check(r['flip_rate_all_pairs']==100 and r['n_total_pairs']==20*3*N*(K-1)*(K-2)//2,'inverse')
    fails(lambda:metrics(a,a,a*0,s,y))
fails(lambda:isolate({'a'*64},{'b'*64},{'a'*64}))
check(np.allclose(holm([.04,.01,.03]),[.06,.03,.06]),'Holm')
print('PASS 4/10-way, 1W/3W, policies, inversions, ties, overlap, Holm')
