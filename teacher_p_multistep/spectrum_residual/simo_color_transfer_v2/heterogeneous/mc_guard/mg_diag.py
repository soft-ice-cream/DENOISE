"""Observable dynamic range and paired frequency localization, before defining a new rule."""
from qe_core import *
from qe_data import preparation,shots
from mg_io import OUT,OLD,checkprev,seal,write
from mg_phys import dynamic,measure
from collections import defaultdict
from mfdata import train_case
def diagnostic(part):
    folder=OUT/part
    m=checkprev();verify()
    net,heads=models();modelcheck(net,heads)
    ref=[]
    for i in range(32):
        j=i*8+i//2%8
        x,F,truth,jobs,meta=train_case(j)
        z,d,_=mm.project(jobs)
        ref.append(dict(index=j,uid=meta['uid'],db=meta['db'],**dynamic(z)))
    r=write(folder,'train',ref,False)
    print('Train coordinate levels',r.groupby('db')[['rms','peak','peak95']].median().to_dict(),flush=True)
    book=defaultdict(list)
    nfe=0
    for pn,uid,site,x,force,modal,ck in [old.case((80500,0),'Q0'),old.case((80501,1),'Q0'),
                                                    preparation('T0')[0],preparation('F0')[0]]:
        raw=(x[:,:2] if pn=='Q' else x).reshape(-1,x.shape[-2],2048)
        bins=ps.grid(pn);n=2 if pn=='F' else 8
        for w in ['Mx','X','R']:
            J,log=shots(pn,uid,site,x,'O',5,w)
            est=[estimate(draw_quiet(k,quiet_key(pn,uid,row['drive'],row['hit'],'O'),16),(1,4,16)) for (_,k),row in zip(J,log,strict=True)]
            for db,kind in [(5,'Added'),(10,'Added'),(20,'Added'),(30,'Added'),(20,'Probe'),(30,'Probe')]:
                scale=10**((5-db)/20)
                delta=scale*(np.stack([y for y,k in J])-raw)
                y=raw+delta if kind=='Added' else raw
                cal='L4' if db==5 else 'L16'
                pairs=[(u,e[cal]*scale**2) for u,e in zip(y,est,strict=True)]
                tag=dict(panel=pn,uid=uid,site=site,kind=kind,db=db,cal=cal,spectrum=w,batch='O')
                z,d,v=mm.project(pairs)
                book['dynamic'].append(dict(tag,input=ps.digest(y),K=ps.digest(np.stack([k for _,k in pairs])),**dynamic(z)))
                parts=[]
                for i in range(0,len(pairs),n):
                    p,cn=infer(net,heads,pairs[i:i+n]);nfe+=cn;parts.append(p)
                sig={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
                measure(tag,book,sig,raw,delta,bins)
        print('initial',pn,uid,nfe,flush=True)
    modelcheck(net,heads)
    for k,v in book.items():write(folder,k,v)
    s=pd.DataFrame(book['energy'])
    q=s.groupby(['panel','kind','db','region'],as_index=False)[['x','matched','noise','MC','A','white','head','xw','xh','wh','halfhead','half']].sum()
    q['ratio']=q.A/q.matched
    q['fraction']=q.A/q.groupby(['panel','kind','db']).A.transform('sum')*3
    write(folder,'location',q,False)
    dy=pd.DataFrame(book['dynamic']).groupby(['panel','kind','db'],as_index=False)[['rms','peak','peak95']].mean()
    view=q[q.region=='all'].merge(dy).merge(q[q.region=='top10'][['panel','kind','db','fraction']].rename(columns={'fraction':'top_frac'}))
    print(view[['panel','kind','db','ratio','top_frac','rms','peak','peak95']].to_string(index=False))
    write(folder,'preview',view,False)
    seal(folder,['mg_phys.py','mg_diag.py'],updates=0,previous_files=len(m['sha256']),teacher=ps.teacher,nfe=nfe,parents=4)
if __name__=='__main__':diagnostic(sys.argv[1])
