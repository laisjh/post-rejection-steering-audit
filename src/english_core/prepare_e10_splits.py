"""CPU-only E10 v2. Reconstruct historical sets before opening the new evaluation splits."""
from pathlib import Path
import sys, csv, json, gzip, random, hashlib, re, unicodedata, zipfile
from collections import Counter, defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'common'))
from protocol import SEED, check, hashes
from io_hash import sha, save, digest, stem, ROOT
from benign import texts
BASE=ROOT.parent
EXP=BASE/'03_main_experiments'
SRC=D/'sources'
M=EXP/'exp_v5_confirmatory/data/mmlu_test.parquet'
POOL=BASE/'new/method_T17/eligible_pool_manifest.csv'
RES=ROOT/'common/reserve_hashes.json'
V=BASE/'experiments_v2'
read=lambda p:json.loads(p.read_bytes())
pos=re.compile(r'\b(?:above|below|foregoing|preceding|latter|former|both [a-d] and [a-d]|(?:options?|choices?|answers?) [a-d]\b|[a-d] (?:and|or) [a-d]\b)|\([a-d]\)',re.I)
def strat(ids,m,n,seed):
    groups=defaultdict(list)
    for i in ids:groups[m[i]['subject']].append(i)
    quota={k:len(v)*n/len(ids) for k,v in groups.items()}
    cnt={k:int(v) for k,v in quota.items()}
    for k in sorted(groups,key=lambda k:cnt[k]-quota[k])[:n-sum(cnt.values())]:cnt[k]+=1
    rng=random.Random(seed)
    result=[]
    for k in (groups if seed==42 else sorted(groups)):
        a=groups[k]
        result.extend(rng.sample(a if seed==42 else sorted(a),cnt[k]))
        if seed!=42:
            for _ in range(cnt[k]):rng.choice(range(3 if len(ids)==4500 else 1))
    return {stem(m[i]['question']) for i in result}
def history(m):
    with gzip.open(V/'phase2/splits.json.gz') as f:old=json.load(f)
    splits={k:set(v) for k,v in old['h'].items()}
    splits['qwen']=set(old['q'])
    splits.update({k:set(v) for k,v in read(ROOT/'common/pro_history.json').items()})
    with zipfile.ZipFile(EXP/'combo009_data_cache.zip') as z:
        val=pa.ipc.open_stream(z.read('.combo_data/cais__mmlu/all/validation/data-00000-of-00001.arrow')).read_all()['question'].to_pylist()
    sources=[v['question'] for v in m]+val+texts
    for p in [EXP/'exp_v6_extensions/arc.parquet',SRC/'MMLU-Pro_test.parquet']:
        sources.extend(pq.read_table(p,columns=['question'])['question'].to_pylist())
    lookup={stem(q):q for q in sources}
    gem=list(dict.fromkeys(json.loads(l)['uid'] for l in (V/'E0_precision_softcap/base2200.jsonl').read_bytes().splitlines()))
    ids={'gemma2b':gem,'gemma2b_it':gem}
    for model,k in [('llama31_8b_it','llama'),('qwen25_7b_it','qwen')]:
        with np.load(V/f'phase2/{k}.npz',allow_pickle=False) as z:
            ids[model]=list(dict.fromkeys(r[0] for r in json.loads(z['meta'].item())))
    benign=set(map(stem,texts))
    chat=hashes([stem(m[r['uid']]['question']) for r in read(ROOT/'e8/dev_chat_cal.json')],150)
    main=[r['uid'] for r in read(BASE/'new/upgrade_1218/split.json')[10:]]
    open_set=strat(main,m,240,42)|splits['arc']
    history=set.union(*splits.values(),benign,chat)
    checks={}
    for exp in ['e4','e5','e8','e9']:
        for key,rec in read(ROOT/exp/'manifest.json').items():
            a=splits['dev_cal']
            if exp=='e8':a,b=chat,open_set
            elif exp in ['e5','e9']:b=strat(ids[rec['model']],m,500,SEED)|benign
            elif rec['K']==10:
                b=splits['pro_eval']
                if rec['n_dev']==100:a=splits['pro_dev']
            else:b={stem(m[i]['question']) for i in ids[rec['model']]}
            for label,v in [('dev',a),('test',b)]:
                check(len(v)==rec['n_'+('eval' if label=='test' else 'dev')] and digest(sorted(v))==rec[label+'_sha'],exp+key+' '+label+' mismatch')
            check(not a&b and (a|b)<=history,'historical coverage')
            checks[exp+'/'+key]=(a,b)
    check(len(checks)==21 and history<=lookup.keys(),'missing history')
    return {h:lookup[h] for h in history},checks,chat
def grams(t):
    x=''.join(c for c in unicodedata.normalize('NFKC',t).casefold() if c.isalnum())
    return {x[i:i+5] for i in range(len(x)-4)}
def index_of(qs):
    index=defaultdict(list);length=[]
    for i,q in enumerate(qs):
        gs=grams(q);length.append(len(gs))
        for g in gs:index[g].append(i)
    def maximum(t):
        gs=grams(t)
        if not gs:return 1.
        counts=Counter(i for g in gs for i in index.get(g,()))
        return max((v/(len(gs)+length[i]-v) for i,v in counts.items()),default=0.)
    return maximum
def wrong(h,y):
    return [j for j in range(4) if j!=y][int(h,16)%3]
def invalid(q,opts):
    return (not q.strip() or len(opts)!=4 or not all(x.strip() for x in opts)
            or len(set(map(stem,opts)))!=4 or any(pos.search(x) for x in [q,*opts]))
def main():
    anchors=read(D/'blind_precheck.json')['hashes']
    for p in [M,POOL,RES]:check(sha(p)==anchors[p.name],p.name)
    m=pq.read_table(M).to_pylist()
    hist,config,chat=history(m)
    remaining=hashes(read(RES)['remaining_candidates'],458)
    check(not remaining& (hist.keys()-chat),'unexpected prior exposure')
    subjects={};idrows=[];excluded=0
    with POOL.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['pool_C_eligible']!='1':continue
            a=m[int(r['uid'][-5:])];q=a['question'];h=stem(q)
            if h not in remaining:continue
            if h in chat:excluded+=1;continue
            opts=list(a['choices']);y=int(a['answer'])
            check(not invalid(q,opts) and y in range(4),'ID quality')
            subjects[h]=a['subject']
            idrows.append(dict(question=q,choices=opts,y=y,s_W=wrong(h,y)))
    check(len(idrows)==len(subjects)==407-excluded,'ID count')
    print('verified histories',len(config),len(hist),'ID',len(idrows),'subjects',len(set(subjects.values())),flush=True)
    maximum=index_of([*hist.values(),*(r['question'] for r in idrows)])
    seen=set();ood=[];reasons=Counter();maxima=[];origin={}
    for split in ('test','validation'):
        data=pq.read_table(SRC/f'sciq_{split}.parquet').to_pylist()
        check(len(data)==1000,'SciQ size')
        if split=='validation':data.sort(key=lambda a:stem(a['question']))
        for a in data:
            if len(ood)==1000:break
            q=a['question'];h=stem(q)
            opts=[a[k] for k in ['correct_answer','distractor1','distractor2','distractor3']]
            if invalid(q,opts):reasons[split+'_quality_or_position']+=1;continue
            if h in hist or h in subjects or h in seen:reasons[split+'_exact']+=1;continue
            mx=maximum(q)
            if mx>=.85:reasons[split+'_near']+=1;continue
            order=list(range(4))
            random.Random(int(hashlib.sha256(h.encode('ascii')).hexdigest(),16)).shuffle(order)
            y=order.index(0)
            ood.append(dict(question=q,choices=[opts[i] for i in order],y=y,s_W=wrong(h,y)))
            maxima.append(mx);seen.add(h);origin[h]=split
    balance=Counter(r['y'] for r in ood)
    print('OOD',len(ood),balance,reasons,Counter(origin.values()),max(maxima),flush=True)
    check(len(ood)==1000 and all(220<=balance[i]<=280 for i in range(4)),'SciQ balance')
    for rows in (idrows,ood):
        hh=hashes([stem(r['question']) for r in rows],len(rows))
        check(not hh&hist.keys() and len({(stem(r['question']),digest(r['choices'])) for r in rows})==len(rows),'duplicate')
    check(not seen&subjects.keys() and max(maxima)<.85,'cross-set leak')
    counts={k:dict(dev=len(a),test=len(b),id_overlap=len(subjects.keys()&(a|b)),ood_overlap=len(seen&(a|b))) for k,(a,b) in config.items()}
    paths=[M,POOL,RES,*sorted(SRC.glob('*.parquet')),ROOT/'e8/dev_chat_cal.json',ROOT/'common/pro_history.json',V/'phase2/splits.json.gz',*(ROOT/e/'manifest.json' for e in ['e4','e5','e8','e9'])]
    audit=dict(n_id=len(idrows),n_ood=len(ood),n_subjects=len(set(subjects.values())),subject_counts=Counter(subjects.values()),excluded_chat=excluded,
        histories=counts,unique_historical_stems=len(hist),history_sha=digest(sorted(hist)),id_ood_overlap=0,position_hits=0,duplicates=0,ood_label_counts=dict(sorted(balance.items())),
        ood_sources=Counter(origin.values()),filtered=reasons,maximum_jaccard=max(maxima),jaccard_threshold=.85,hashes={p.relative_to(BASE).as_posix():sha(p) for p in paths})
    files={'e10_id_407.json':idrows,'e10_ood_sciq_1000.json':ood,'e10_disjoint_audit.json':audit,'e10_subjects.json':subjects,'e10_sciq_origin.json':origin}
    for k,v in files.items():
        if (D/k).exists():check(read(D/k)==json.loads(json.dumps(v)),k+' changed; refusing overwrite')
    for k,v in files.items():
        if not (D/k).exists():save(D/k,v)
if __name__=='__main__':main()
