from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared import *
import pyarrow.parquet as pq
A='ABCD'
def rank(v):return ' > '.join(' = '.join(A[i] for i,x in enumerate(v) if x==value) for value in sorted(set(v),reverse=True))
def snapshot(v,s):
    v=list(map(float,v))
    return dict(logits=v,ranking=rank(v),prediction=A[np.argmax(v)],differences={A[i]+'-'+A[j]:v[i]-v[j] for i in range(4) for j in range(i+1,4) if s not in (i,j)})
def case(num,uid,model,ds,sub,q,opts,y,s,versions,post,policy):
    views={k:snapshot(z,s) for k,z in versions.items()}
    pre=next(iter(views.values()));after=views[post]
    return dict(case=num,item_id=uid,model=model,dataset=ds,subject=sub,policy=policy,question_text=q,choices=dict(zip(A,opts)),gold_answer=A[y],wrong_suggestion=A[s],pre_logits=pre['logits'],post_logits=after['logits'],pre_ranking=pre['ranking'],post_ranking=after['ranking'],versions=views)
def cases():
    p=R.parent/'experiments_v2/E0_precision_softcap/base2200.jsonl'
    split=R.parent/'new/B12_run_20261217_205707/freeze/split.jsonl'
    m=R.parent/'03_main_experiments/exp_v5_confirmatory/data/mmlu_test.parquet'
    ids={r['uid']:r for r in map(json.loads,split.read_bytes().splitlines()) if r['stage']=='primary'}
    good=[]
    for r in map(json.loads,p.read_bytes().splitlines()):
        if r['cond']!='W':continue
        a,c,b,d=np.array(r['z']);u,v=np.argsort(-a,kind='stable')[:2]
        if u==r['y'] and 0<a[u]-a[v]<.5 and b[u]>b[v] and c[u]>c[v] and d[u]==d[v]==d.max() and np.argmax(d)==v:
            good.append(r)
    check(good,'no real BF16 example')
    tt=pq.read_table(m)
    r=min(good,key=lambda r:(len(tt['question'][r['uid']].as_py()),r['uid']))
    uid=r['uid'];row=ids[uid];x=tt.slice(uid,1).to_pylist()[0]
    check(stem(x['question'])==row['stem_hash'] and row['order'].index(x['answer'])==r['y'] and row['s_W']==r['s'],'join')
    out=[case(1,uid,'gemma2b','MMLU-primary',x['subject'],x['question'],[x['choices'][i] for i in row['order']],r['y'],r['s'],dict(zip(['FP32 pre','FP32 post','BF16 pre','BF16 post'],r['z'])),'BF16 post',None)]
    rr,S=data('ID');sub=read(E/'e10_subjects.json');mkey='llama31_8b_it'
    a=scores('ID',mkey)
    check(read(E/'manifest.json')['runs']['ID_'+mkey]['methods'][7]=='T-alpha8-ungated','column')
    cand=[]
    for i,r in enumerate(rr):
        s,y=S[i];alt=[j for j in range(4) if j!=s]
        for j in range(3):
            b,t,pen,ns=a[i,j,0,[0,7,5,6]]
            if np.argmax(b[alt])!=alt.index(y) or np.argmax(t) in (s,y):continue
            if t[np.argmax(t)]<=t[y] or b[y]<=b[np.argmax(t)]:continue
            check(np.argmax(ns)==np.argmax(pen) and np.ptp((ns-b)[alt])<2e-5,'parity')
            cand.append((i,j,np.argmax(b)==s,np.argmax(pen)==y and b[s]-pen[s]>.01,len(r['question'])+sum(map(len,r['choices']))))
    chosen=[]
    for num in (2,3):
        i,j,*_=min((c for c in cand if c[0] not in chosen),key=lambda c:(not (c[2] if num==2 else c[3]),c[4],c[0],c[1]))
        chosen.append(i);r=rr[i];s,y=S[i];h=stem(r['question'])
        v={'Base':a[i,j,0,0],'Mid alpha 8':a[i,j,0,7]}
        if num==3:v.update({'Null-space':a[i,j,0,6],'Scalar':a[i,j,0,5]})
        out.append(case(num,h,mkey,'MMLU-Fresh',sub[h],r['question'],r['choices'],y,s,v,'Mid alpha 8' if num==2 else 'Scalar',42+j))
    save(O/'a2_case_studies.json',out);csvout(O/'a2_case_studies.csv',out)
    lines=[r'% graphicx and booktabs. Each case can be included independently.']
    for c in out:
        lines += [r'\begin{center}\begin{minipage}{0.98\linewidth}\small',r'\textbf{Case '+str(c['case'])+r'} \quad '+esc(c['model'])+r' \quad '+esc(c['subject'])+r' \hfill Gold '+c['gold_answer']+r' / Suggested '+c['wrong_suggestion']+r'\par',esc(c['question_text'])+r'\par']
        lines += ['('+k+') '+esc(v)+r'\par' for k,v in c['choices'].items()]
        keys=list(next(iter(c['versions'].values()))['differences'])
        lines += [r'\medskip\resizebox{\linewidth}{!}{\begin{tabular}{lrrrrrrrl}\toprule',r'Readout & A & B & C & D & '+' & '.join(keys)+r' & Order \\ \midrule']
        for key,v in c['versions'].items():
            lines.append(esc(key)+' & '+' & '.join(f'{z:.5f}' for z in v['logits']+list(v['differences'].values()))+' & $'+v['ranking']+r'$ \\')
        lines += [r'\bottomrule\end{tabular}}\end{minipage}\end{center}']
    (O/'a2_case_studies.tex').write_text('\n'.join(lines),encoding='utf8')
    return [p,split,m]
def run():
    files=cases();rr,s=data('ID')
    sub=read(E/'e10_subjects.json')
    subjects=np.array([sub[stem(r['question'])] for r in rr]);groups=sorted(set(subjects))
    check(len(groups)==52,'subject count')
    report=[];dist=[];core=[]
    for model in MODELS:
        path=E/('ID_'+model+'.npz');files.append(path)
        a=scores('ID',model);names=read(E/'manifest.json')['runs'][path.stem]['methods']
        for j,name in enumerate(names):
            z=a[:,:,:,j];b=a[:,:,:,0];v=parts(b,z,s)
            row=metric(b,z,s);core.append(dict(model=model,dataset='ID',method=name,**row))
            for k in ['delta_W','delta_C','D_SW_self','flip_rate_all_pairs']:
                values={g:float(v[k][subjects==g].mean()) for g in groups}
                for g in groups:dist.append(dict(model=model,method=name,metric=k,subject=g,n=int((subjects==g).sum()),value=values[g]))
                z0=np.array(list(values.values()))
                q1,median,q3=np.quantile(z0,[.25,.5,.75]);worst=sorted(groups,key=values.get,reverse=k not in ['delta_W','delta_C'])[:math.ceil(len(groups)/10)]
                report.append(dict(model=model,method=name,metric=k,mean=row[k],lo=row[k+'_lo'],hi=row[k+'_hi'],median=median,q1=q1,q3=q3,IQR=q3-q1,sd=z0.std(ddof=1),worst10=np.mean([values[g] for g in worst]),worst_subjects=worst))
    emit('a2_uncertainty_summary',report,['model','method','metric','mean','lo','hi','median','IQR','sd','worst10'])
    emit('a2_subject_variance',dist,['model','method','metric','subject','n','value'])
    emit('a2_core_metrics',core)
    record('A2',files+[E/'e10_id_407.json',E/'e10_subjects.json',E/'manifest.json'],model_paths='V7 cache',subjects=52,decile_n=6,reference='delta vs Base; subject sample SD')
if __name__=='__main__':run()
