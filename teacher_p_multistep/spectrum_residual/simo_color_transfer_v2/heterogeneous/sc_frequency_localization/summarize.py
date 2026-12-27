"""Fixed-band summaries with cluster bootstrap and leave-one-cluster checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
D=Path('results');SEED=298021;N=4000;CL=list(range(80700,80712))
def read(n):return pd.read_csv(D/(n+'.csv.gz' if (D/(n+'.csv.gz')).exists() else n+'.csv'),low_memory=False)
def save(n,x):x.to_csv(D/(n+'.csv'),index=False,float_format='%.15g')
def weights():return np.vstack([np.ones(12),np.random.default_rng(SEED).multinomial(12,[1/12]*12,N)])
def main():
    x=read('roots');x=x[x.group.isin(['ST_exclusive','ST_common','Ws_repeat'])]
    for key in ['band','truth_bin','raw_bin','drift_bin']:
        rows=[]
        for (group,model,spec,b),g in x.groupby(['group','model','spectrum',key]):
            c=g.groupby('cluster').size().reindex(CL,fill_value=0);w=weights();d=c.sum();y=100*(w@c.to_numpy())/max(1,d)
            rows.append(dict(group=group,model=model,spectrum=spec,bin=b,n=len(g),parents=g.uid.nunique(),
                clusters=g.cluster.nunique(),share=y[0],lo=np.quantile(y[1:],[.025])[0],hi=np.quantile(y[1:],[.975])[0],
                bandwidth=128 if key=='band' else np.nan,valid=int(d>0)))
        save(key+'_stats',pd.DataFrame(rows))
    rows=[]
    for spec in ['Mx','X','R']:
      for m in ['ST0','ST1']:
       st=x[(x.spectrum==spec)&(x.model==m)&(x.group=='ST_exclusive')]
       ws=x[(x.spectrum==spec)&(x.model=='Ws')&(x.group=='Ws_repeat')]
       for b in sorted(set(st.band)|set(ws.band)):
        ds=st.groupby('cluster').size().reindex(CL,fill_value=0);dw=ws.groupby('cluster').size().reindex(CL,fill_value=0)
        a=st[st.band==b].groupby('cluster').size().reindex(CL,fill_value=0);q=ws[ws.band==b].groupby('cluster').size().reindex(CL,fill_value=0)
        w=weights();z=np.divide(w@a.to_numpy(),w@ds.to_numpy(),out=np.full(N+1,np.nan),where=w@ds.to_numpy()>0)-np.divide(w@q.to_numpy(),w@dw.to_numpy(),out=np.full(N+1,np.nan),where=w@dw.to_numpy()>0)
        rows.append(dict(spectrum=spec,model=m,band=b,st=int(len(st[st.band==b])),ws=int(len(ws[ws.band==b])),
            delta=z[0],lo=np.nanquantile(z[1:],[.025])[0],hi=np.nanquantile(z[1:],[.975])[0],
            valid=int(np.isfinite(z[1:]).sum()),clustersST=st[st.band==b].cluster.nunique(),clustersWs=ws[ws.band==b].cluster.nunique()))
    contrast=pd.DataFrame(rows);save('contrast',contrast)
    loo=[]
    for spec in ['Mx','X','R']:
      for m in ['ST0','ST1']:
       for b in sorted(set(x.band)):
        st=x[(x.spectrum==spec)&(x.model==m)&(x.group=='ST_exclusive')&(x.band==b)]
        ws=x[(x.spectrum==spec)&(x.model=='Ws')&(x.group=='Ws_repeat')&(x.band==b)]
        for omit in CL:
         a=st[st.cluster!=omit].uid.nunique()/max(1,st[st.cluster!=omit].cluster.nunique())
         q=ws[ws.cluster!=omit].uid.nunique()/max(1,ws[ws.cluster!=omit].cluster.nunique())
         loo.append(dict(spectrum=spec,model=m,band=b,omit=omit,st=a,ws=q,delta=a-q))
    save('loo',pd.DataFrame(loo))
    n=x[x.group=='ST_exclusive']
    save('near_ws',n.groupby(['spectrum','model','ws_near_bin']).agg(roots=('uid','size'),parents=('uid','nunique'),clusters=('cluster','nunique'),mean_distance=('ws_all_dist','mean')).reset_index())
    good=contrast[(contrast.lo>0)&(contrast.clustersST>=10)&(contrast.clustersWs>=10)]
    g=good.groupby('band').spectrum.nunique()
    decision={'branch':'A','bands':g[g>=2].index.tolist()} if any(g>=2) else {'branch':'unresolved'}
    (D/'decision.json').write_text(json.dumps(decision,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
