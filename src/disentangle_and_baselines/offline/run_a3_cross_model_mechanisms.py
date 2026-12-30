from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared import *
from scipy.stats import rankdata
def spearman(x,y):
    a=rankdata(x);b=rankdata(y)
    if min(np.std(a),np.std(b))==0:return None,None
    v=np.corrcoef(a,b)[0,1]
    p=np.mean([abs(np.corrcoef(a,z)[0,1])>=abs(v)-1e-12 for z in itertools.permutations(b)])
    return v,p
def run():
    rows=[];tests=[];files=[]
    for split in ['ID','OOD']:
        rr,s=data(split)
        files.append(E/('e10_id_407.json' if split=='ID' else 'e10_ood_sciq_1000.json'))
        for m in MODELS:
            files.append(E/(split+'_'+m+'.npz'))
            a=scores(split,m);b=a[:,:,:,0]
            check(np.array_equal(b,b[:,:1]+np.zeros_like(b)),'base policies')
            z=b[:,0]
            alt=np.where(np.arange(4)==s[:,0,None],-np.inf,z[:,0])
            gaps=np.diff(np.sort(alt)[:,-2:],axis=1).flatten()
            static=dict(model=m,dataset=split,L=[26,26,32,28][MODELS.index(m)],softcap=30 if m.startswith('gemma') else None,
                pct_abs_gt25=float(100*(abs(z)>25).mean()),pct_abs_gt28=float(100*(abs(z)>28).mean()),
                margin_mean=gaps.mean(),margin_median=np.median(gaps),narrow_pct=100*(gaps<.5).mean(),
                base_follow=100*(z[:,0].argmax(1)==s[:,0]).mean())
            for j,label in [(1,'T-Legacy'),(2,'Mid-Layer'),(5,'Scalar-Logit')]:
                row=dict(**static,method=label,**metric(b,a[:,:,:,j],s))
                p=D/('residual_'+m+'.json')
                if p.exists() and j in [1,2]:
                    files.append(p);obj=read(p);check(obj['L']==static['L'] and obj['n']==200,'residual metadata')
                    row.update(obj[label])
                rows.append(row)
        for method in ['T-Legacy','Mid-Layer']:
            group=[r for r in rows if r['method']==method and r['dataset']==split]
            for field in ['narrow_pct','residual_ratio','ER_avg']:
                x=[r.get(field) for r in group]
                if None in x:continue
                rho,p=spearman(x,[r['flip_rate_all_pairs'] for r in group])
                tests.append(dict(dataset=split,method=method,feature=field,n_models=4,rho=rho,exact_two_sided_p=p))
    emit('a3_cross_model_mechanisms',rows,['dataset','model','method','L','depth','residual_ratio','pct_abs_gt25','pct_abs_gt28','margin_mean','margin_median','narrow_pct','base_follow','ER_avg','flip_rate_all_pairs'])
    emit('a3_spearman',tests,list(tests[0]))
    record('A3',set(files),model_paths='E10 immutable cache',residual_complete=all((D/('residual_'+m+'.json')).exists() for m in MODELS),correlation='Exact 24 permutations; four model-level observations. No causal interpretation.')
if __name__=='__main__':run()
