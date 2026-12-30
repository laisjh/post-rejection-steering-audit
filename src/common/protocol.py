import re
SEED=20261220
B=2000
class ProtocolFailureError(RuntimeError): pass
def check(cond,msg,exc_cls=ProtocolFailureError):
    if not cond: raise exc_cls(msg)
def hashes(values,n=None):
    a=set(values)
    check(a and all(re.fullmatch('[0-9a-f]{64}',h) for h in a),'invalid hashes')
    check(n is None or n==len(a),f'expected {n}, got {len(a)}')
    return a
def isolate(dev,test,reserve):
    for group in (dev,test,reserve): hashes(group)
    check(not dev&test,'dev/test overlap')
    check(not (dev|test)&reserve,'reserve overlap')
def dtype(model,target):
    counts={}
    for name,p in model.named_parameters():
        check(p.dtype==target,f'{name}: {p.dtype} expected {target}')
        counts[str(p.dtype)]=counts.get(str(p.dtype),0)+p.numel()
    check(counts,'empty model')
    return counts
