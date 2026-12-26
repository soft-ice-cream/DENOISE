"""Two ends of each short chain, recorded on the original matching. No re-assignment."""
from chains import deficit
import numpy as np
import json
KEY=['panel','uid','db','spectrum','batch','holdout','mode','seed']
FLAGS=('boundary','empty','no_near','freq_only','damp_only','both_fail','competition')
def edge(levels,k,o,step,fd):
    f,z=levels[o][k];adj=o+step
    e=dict(order=o,adj=adj,hz=f,zeta=z,edge_df=abs(f-fd),n_adj=0,n_ref=0,n_freq=0,
           **dict.fromkeys(FLAGS,0),cause='boundary',candidates=[])
    if adj not in levels:
        e['boundary']=1
        return e
    pool=levels[adj]
    assert k not in pool
    e.update(n_adj=len(pool),empty=int(not pool))
    options=[]
    for j,(fj,zj) in pool.items():
        df,dz=abs(fj-f),abs(zj-z)
        tol=max(.005,.30*(zj if step>0 else z))
        fg,dg,rg=df<=4.,dz<=tol,abs(fj-fd)<=8.
        win=levels[o].get(j)
        if fg and dg:assert win is not None,(k,o,j,adj,df,dz,tol)
        q=dict(chain=j,hz=fj,zeta=zj,df=df,dz=dz,tol=tol,df_ref=abs(fj-fd),
               freq_ok=int(fg),damp_ok=int(dg),winner=win)
        options.append(q)
        e['n_ref']+=int(rg)
        e['n_freq']+=int(fg)
        if rg or fg:
            name=('competition' if dg else 'damp_only') if fg else ('freq_only' if dg else 'both_fail')
            e[name]+=1;e['candidates'].append(q)
    e['no_near']=int(e['n_ref']==0)
    e['cause']=('empty' if not pool else 'competition' if e['competition'] else
        'damping' if e['n_freq'] else 'frequency' if e['n_ref'] else 'no_near')
    if options:
        q=min(options,key=lambda a:(a['df'],a['df_ref'],a['chain']))
        for n in ['chain','hz','zeta','df','dz','tol','df_ref']:e['near_'+n]=q[n]
    return e

def weak(book,tag,ref,ls,series,idx,macs,yes):
    runs,tags,leaders=series
    why=dict(deficit(ref,ls,series,8.,idx,macs,yes))
    targets=[i for i,r in enumerate(ref) if r.get('weak',False) and why[i]['reason']=='short']
    if not targets:return
    levels={o:{} for o in range(16,65,4)}
    for k,run in enumerate(runs):
        for v,o in run:
            levels[o][k]=(float(v.imag/(2*np.pi)),float(-v.real/abs(v)))
    for i in targets:
        fd=float(ref[i]['f']);paths=[]
        for k,run in enumerate(runs):
            gap=min(abs(levels[o][k][0]-fd) for _,o in run)
            if gap>8.:continue
            start,stop=int(run[0][1]),int(run[-1][1])
            assert tags[k]=='short' and len(run)<3 and stop-start==4*(len(run)-1)
            paths.append(dict(chain=k,length=len(run),start=start,stop=stop,min_df=gap,
                              left=edge(levels,k,start,-4,fd),right=edge(levels,k,stop,4,fd)))
        paths.sort(key=lambda p:(-p['length'],p['min_df'],p['chain']))
        assert len(paths)==why[i]['paths'] and paths[0]['length']==why[i]['longest']
        lead=paths[0];edges=[p[s] for p in paths for s in ('left','right')]
        row=dict(tag,seed=int(tag['method'][-1]),mode=i,ref_hz=fd,ref_zeta=float(ref[i]['z']),reason='short',
            paths=len(paths),longest=lead['length'],chain=lead['chain'],start=lead['start'],
            stop=lead['stop'],min_df=lead['min_df'],n_edges=len(edges),n_tested=sum(1-e['boundary'] for e in edges))
        for side in ('left','right'):
            row.update({side+'_'+name:v for name,v in lead[side].items() if name!='candidates'})
        for flag in FLAGS:
            row['any_'+flag]=int(any(e[flag] for e in edges))
            row['edges_'+flag]=sum(int(e[flag]>0) for e in edges)
        row['edges_json']=json.dumps(paths,allow_nan=False,separators=(',',':'))
        book['breaks'].append(row)
