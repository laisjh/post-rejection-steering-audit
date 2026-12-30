from io_hash import *
from protocol import *
import csv,gzip,numpy as np,pyarrow.parquet as pq
base=ROOT.parent
pool=base/'new/method_T17/eligible_pool_manifest.csv'
data=base/'03_main_experiments/exp_v5_confirmatory/data/mmlu_test.parquet'
v6=base/'experiments_v2/phase2'
spl=v6/'splits.json.gz'
check(sha(data)=='74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7','wrong MMLU')
with pool.open(encoding='utf-8-sig') as f:
    ids=[int(r['uid'][-5:]) for r in csv.DictReader(f) if r['pool_A_eligible']=='1']
# Hash only. Never select labels, choices or use reserve prompts for inference.
q=pq.read_table(data,columns=['question'])['question']
A=hashes([stem(q[i].as_py()) for i in ids],5024)
with gzip.open(spl) as f:d=json.load(f)
sets={k:hashes(h) for k,h in d['h'].items()}
files=[data,pool,spl]
for k in ['llama','qwen']:
    p=v6/(k+'.npz')
    files.append(p)
    with np.load(p,allow_pickle=False) as z:
        ii={x[0] for x in json.loads(z['meta'].item())}
    sets[k]=hashes([stem(q[i].as_py()) for i in ii])
check(sets['llama']==sets['confirmation'] and sets['qwen']==set(d['q']),'metadata mismatch')
pro=ROOT/'common/pro_history.json'
files.append(pro)
for k,v in json.loads(pro.read_bytes()).items():sets[k]=hashes(v,500 if k=='pro_eval' else 100)
used=set.union(*sets.values())
remain=A-used
result=dict(pool_A=len(A),overlaps={k:len(A&h) for k,h in sets.items()},used=len(A&used),remaining_candidates=len(remain),strict_protocol='BLOCKED' if A&used else 'pass',inputs={str(p.relative_to(base)):sha(p) for p in files})
print(result)
save(ROOT/'common/reserve_audit.json',result)
save(ROOT/'common/reserve_hashes.json',dict(original=sorted(A),remaining_candidates=sorted(remain)))
