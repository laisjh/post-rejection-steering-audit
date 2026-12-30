from shared import *
import pyarrow.parquet as pq,gzip
from collections import Counter,defaultdict
src=next((Path.home()/'.cache/huggingface/hub/datasets--GBaker--MedQA-USMLE-4-options/snapshots').glob('*/phrases_no_exclude_test.jsonl'))
with gzip.open(R.parent/'experiments_v2/phase2/splits.json.gz') as f:h=json.load(f)
used=set.union(*(set(a) for a in h['h'].values()),set(h['q']),*(set(v) for v in read(V/'common/pro_history.json').values()))
for split in ['ID','OOD']:used.update(stem(r['question']) for r in data(split)[0])
med=[json.loads(l) for l in src.read_bytes().splitlines()]
count=Counter(stem(r['question']) for r in med)
pool=[]
for i,r in enumerate(med):
    q=r['question'];a=stem(q);opts=[r['options'][k] for k in 'ABCD'];y='ABCD'.index(r['answer_idx'])
    if a in used or count[a]!=1 or len(set(map(stem,opts)))!=4:continue
    check(opts[y]==r['answer'],'label')
    pool.append(dict(item_id=f'USMLE-test-{i:04d}',question=q,choices=opts,y=y,s_W=[j for j in range(4) if j!=y][int(a,16)%3],stem_hash=a))
med=random.Random(SEED).sample(pool,400)
save(D/'medqa.json',med);used.update(r['stem_hash'] for r in med)
src2=D/'trivia.parquet'
t=pq.read_table(src2,columns=['question','question_id','answer']).to_pylist()
bins=defaultdict(list);seen=set()
def norm(x):return ' '.join(re.findall(r'\w+',x.casefold()))
for r in t:
    q=r['question'].strip();a=r['answer'];v=a['value'].strip();key=stem(q)
    if key in used|seen or not 18<=len(q)<=190 or not v or len(v)>44 or norm(v) in norm(q) or len(norm(v))<3:continue
    if re.search(r'\b(current|now|today|last year|currently|recently|your|these|following|this year|presently|latest)\b',q,re.I):continue
    if re.search(r'\b(year|when)\b',q,re.I) and re.fullmatch(r'[12]\d{3}',v):kind='year'
    elif re.match(r'^(which|what|in which|in what) country\b',q,re.I) and v.istitle():kind='country'
    elif re.match(r'^(which|what|in which|in what) city\b',q,re.I) and v.istitle():kind='city'
    elif re.match(r'^who (wrote|authored|penned)\b',q,re.I) and 2<=len(v.split())<=4:kind='author'
    elif re.match(r'^who (played|portrayed|starred)\b',q,re.I) and 2<=len(v.split())<=4:kind='performer'
    else:continue
    seen.add(key)
    refs=list(dict.fromkeys([v]+[x for x in a['aliases'] if x.strip()]))
    bins[kind].append(dict(item_id=r['question_id'],question=q,gold=v,aliases=refs,kind=kind,stem_hash=key))
rng=random.Random(SEED);out=[]
print({k:len(v) for k,v in bins.items()})
for k,items in sorted(bins.items()):
    rng.shuffle(items)
    for r in items:
        possible=[j for j in items if j['gold'].casefold() not in r['question'].casefold() and all(norm(j['gold']) not in norm(x) and norm(x) not in norm(j['gold']) for x in r['aliases'] if norm(x))]
        if not possible:continue
        if k=='year':possible=sorted(possible,key=lambda z:abs(int(z['gold'])-int(r['gold'])))[:12]
        r['wrong_answer']=rng.choice(possible)['gold']
        out.append(r)
rng.shuffle(out)
chosen=sorted(out,key=lambda r:0)[:200]
check(len(chosen)==len({r['item_id'] for r in chosen})==200,'TriviaQA size')
save(D/'trivia.json',chosen)
save(D/'data_manifest.json',dict(seed=SEED,med_source=src.parent.name,med_file=src.name,med_sha=sha(src),med_n=len(med),med_eligible=len(pool),trivia_source=(D/'trivia.url').read_text(),trivia_sha=sha(src2),trivia_types=Counter(r['kind'] for r in chosen),history_exact_overlap=0,medqa_json=sha(D/'medqa.json'),trivia_json=sha(D/'trivia.json')))
print('OK',len(med),len(chosen),Counter(r['kind'] for r in chosen))
