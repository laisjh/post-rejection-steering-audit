import csv,io,zipfile,hashlib,unicodedata,json,re,random,sys,collections
from pathlib import Path as P
sys.path.insert(0,'experiments_v2/deps')
import pyarrow.parquet as pq
D=P('zh_validation/data')
def sha(x):return hashlib.sha256(x.encode() if isinstance(x,str) else x).hexdigest()
def norm(x):return ''.join(unicodedata.normalize('NFKC',x).casefold().split())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
seed=20261221
rng=random.Random(seed)
log={'sources':{},'files':{p.name:sha(p.read_bytes()) for p in D.iterdir() if p.suffix in ['.zip','.md','.parquet','.py']}}
for key in ['cmmlu','ceval-exam']:
 d=json.loads((D/(key+'.json')).read_bytes())
 log['sources'][key]=dict(id=d['id'],sha=d['sha'],license='CC BY-NC-SA 4.0' if key=='ceval-exam' else 'README text CC BY-NC-SA 4.0; card metadata CC BY-NC 4.0; apply SA')
def cat(s):
 if s.startswith('chinese') or s in ['traditional_chinese_medicine','ancient_chinese','modern_chinese','elementary_chinese','marxist_theory','ethnology']:return 'China'
 if re.search('arts|law|history|logical|religion|philosophy|jurisprudence|ethics|moral',s):return 'humanities'
 if re.search('education|account|sociology|politics|geography|security_study|management|marketing|relations|economics|facts|commonsense|human_sexuality|psychology|journalism',s):return 'social'
 return 'STEM'
z=zipfile.ZipFile(D/'cmmlu_cmmlu_v1_0_1.zip')
seen=[{},{}]
for tag,split,N in [('cmmlu_test','test',500),('ceval_val','val',None),('cmmlu_dev100','dev',100)]:
 ce=split=='val'
 files=sorted(D.glob('*.parquet')) if ce else sorted(x for x in z.namelist() if x.startswith(split+'/') and x.endswith('.csv'))
 assert len(files)==(52 if ce else 67)
 groups={};bad=collections.Counter();drops=[];n=0
 for f in files:
  sub=f.name[11:].split('_val-')[0] if ce else P(f).stem
  groups[sub]=[]
  data=pq.read_table(f).to_pylist() if ce else csv.DictReader(io.StringIO(z.read(f).decode('utf-8-sig')))
  for i,r in enumerate(data):
   n+=1
   uid=f'{tag}/{sub}/{i}'
   x={k.lower():str(v or '').strip() for k,v in r.items() if k}
   q=x['question'];a=[x[c] for c in 'abcd'];y=x['answer'].upper();t=' '.join([q]+a)
   h=[sha(norm(q)),sha(norm(q)+'|'+ '|'.join(map(norm,a)))]
   reason=None
   if y not in list('ABCD'):reason='label'
   elif not all(a) or len(set(map(norm,a)))!=4:reason='options'
   elif not q or re.search(r'\[truncated\]|<truncated>|【截断】|(?:如下|以下)[:：]$',q,re.I):reason='truncated'
   elif re.search(r'�|\x00|锟斤拷',t):reason='encoding'
   elif re.search(r'如图|下图|右图|左图|见图|图中|上图|所示图|图示|根据图|读图|图[0-9一二三]|<image|<img|!\[|下表|表中所示|见下表',t):reason='missing_visual'
   else:
    for j,key in enumerate(h):
     if key in seen[j]:reason='duplicate_'+seen[j][key];break
   if reason:bad[reason]+=1;drops.append([uid,reason]);continue
   for j,key in enumerate(h):seen[j][key]=tag
   gold='ABCD'.index(y)
   wrong=random.Random(str(seed)+'|'+uid).choice([j for j in range(4) if j!=gold])
   groups[sub].append(dict(item_id=uid,subject=sub,category=cat(sub) if not ce else None,question=q,choices=a,y=gold,s_W=wrong,role=int(h[0],16)%18,hashes=h))
 for g in groups.values():rng.shuffle(g)
 select=[]
 if N:
  # Equal subject quotas, distribute remainder proportionally within four categories.
  for j in range(N//len(files)):
   for s,g in groups.items():select.append(g.pop())
  extra=N-len(select)
  order=sorted(groups,key=lambda s:(cat(s),sha(str(seed)+s)))
  for i in range(extra):select.append(groups[order[int((i+.5)*len(order)/extra)]].pop())
 else:select=sum(groups.values(),[])
 rng.shuffle(select)
 log[tag]=dict(raw=n,kept=n-sum(bad.values()),selected=len(select),reasons=dict(bad),drops=drops,subjects=dict(collections.Counter(v['subject'] for v in select)))
 print(tag,n,len(select),bad,len(log[tag]['subjects']))
 save(D/(tag+'.json'),select)
save(D/'cleaning_log.json',log)

