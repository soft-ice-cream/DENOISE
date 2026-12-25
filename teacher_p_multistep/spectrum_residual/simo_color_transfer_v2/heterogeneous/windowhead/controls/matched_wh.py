"""Test the specific 1152 prior band-suppression null comparisons with no new network calls."""
from tie_wh import both,root
from bench_wh import p,fr,controlled,tx,digest,norm,np,verify,D,sha,finish
from statistics_wh import load,csvout,pd
from cross_validation import grade
from pathlib import Path

out=root/'matched'
bins=np.arange(8,321)
frequencies=bins*.25

def match(x,z,tag,notes):
    assert norm(z-x)/norm(x)<1e-11
    l,lm=both(x.transpose(2,1,0),frequencies);r,rm=both(z.transpose(2,1,0),frequencies)
    same=[a[0] for a in lm]==[a[0] for a in rm]
    notes.append(dict(tag,rel=norm(z-x)/norm(x),n0=len(lm),n1=len(rm),same_chain_ids=same,
          diff_old=sum(v[1][1]!=w[1][1] for v,w in zip(lm,rm)) if same else None,
          diff_center=sum(v[2][1]!=w[2][1] for v,w in zip(lm,rm)) if same else None,
          nativeP0=len(l['original']),nativeP1=len(r['original']),centerP0=len(l['center']),centerP1=len(r['center'])))
    return l,r

def run():
    assert verify(root/'ties')['program']==sha(root/'tie_wh.py')
    assert verify(root/'out')['program']==sha(root/'roundoff_wh.py')
    verify(D/'whfixed')
    items=[];notes=[]
    ids=['batch','db','spectrum','holdout']
    def fft(x):return tx(x,bins)
    for gid,state,pos,src,fh,y,fd in fr.read_source():
        part=D/f'R{gid%4:02d}';verify(part)
        def panel(k):
            z=load(part,k)
            return z[z.uid==gid]
        truth=panel('roundoff').set_index(ids)
        check=panel('inputs').set_index(['batch','db','spectrum','hit'])
        assert len(truth)==len(check)==72
        X=fft(y[None]);F=fft(fd[None]);u=controlled(y[None],bins);Z=fft(u)
        refs=[]
        for h in range(3):
            t=dict(uid=gid,state=state,cell=pos,holdout=h,batch='none',spectrum='none',db=-1)
            refs.append(match(p.weighted(X,F,[h]),p.weighted(Z,F,[h]),t,notes))
        for j,b in enumerate('JLN'):
            idx=37100+100*j+gid;seed=281431+200*j
            for db in (0,5):
                for sp in p.ip.specs:
                    orig=[];changed=[]
                    for h,record in enumerate(y):
                        (a,k),_=fr.expose(record,bins,idx,h,db,sp,seed)
                        z=u[0,h]+(a-record)
                        c=check.loc[b,db,sp,h]
                        assert (digest(a),digest(z),digest(k))==(c.base,c.Y,c.K)
                        orig.append(fft(a));changed.append(fft(z))
                    x0=np.stack(orig)[None];x1=np.stack(changed)[None]
                    for a,c,h in p.folds:
                        t=dict(uid=gid,state=state,cell=pos,holdout=h,batch=b,spectrum=sp,db=db)
                        ts=match(p.weighted(x0,F,[a,c]),p.weighted(x1,F,[a,c]),t,notes)
                        rr=refs[h]
                        old=truth.loc[b,db,sp,h]
                        for name in ('original','center'):
                            def calc(i,j):return grade(rr[i][name],ts[j][name],.5)[0]
                            q=calc(0,0)
                            for i,j in [(0,1),(1,0),(1,1)]:
                                s=calc(i,j);z=s['f1']-q['f1']
                                items.append(dict(t,reference=i,measurement=j,rule=name,anchor=q['f1'],f1=s['f1'],
                                   diff=z,meanabs=abs(z),P=s['P']-q['P'],R=s['R']-q['R'],J=s['J']-q['J'],
                                   differs=abs(z)>1e-9,old0=old.f100,old1=old['f1'+str(i)+str(j)],
                                   archived=abs(old['f1'+str(i)+str(j)]-old.f100)>1e-9,
                                   old_mismatch=(abs(old.f100-q['f1'])>1e-9 or abs(s['f1']-old['f1'+str(i)+str(j)])>1e-9)))
        print('tested',gid,len(items),flush=True)
    a=pd.DataFrame(items);n=pd.DataFrame(notes)
    assert len(n)==1200 and len(a)==6912
    a['gone']=a.archived & (~a.differs);a['new']=a.differs & (~a.archived)
    a['changeP']=a.P!=0;a['changeR']=a.R!=0
    w=pd.concat([a,a.assign(spectrum='all')]).groupby(['rule','reference','measurement','spectrum']).agg(
        n=('diff','size'),old=('archived','sum'),differs=('differs','sum'),delta=('diff','mean'),absmean=('meanabs','mean'),
        largest=('meanabs','max'),changeP=('changeP','sum'),changeR=('changeR','sum'),gone=('gone','sum'),new=('new','sum'),
        mismatch=('old_mismatch','sum')).reset_index()
    y=n.assign(reference=n.db==-1).groupby('reference').agg(n=('rel','size'),maxrel=('rel','max'),
        same=('same_chain_ids','sum'),old=('diff_old','sum'),new=('diff_center','sum')).reset_index()
    for key,tbl in [('all_pairs',a),('all_paths',n)]:
        tbl.to_csv(out/(key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0},float_format='%.13g')
    csvout(out,'summary',w);csvout(out,'changes',y)
    print(w.query('spectrum=="all"').to_string(index=False));print(y.to_string(index=False))
    finish(out,nfe=0,registry=sha(root/'ties/OK.json'),program=sha(Path(__file__)),plan=sha(root/'MATCHED.md'),
        cases=1152,counts=len(a),paths=len(n),initial=sha(D/'whfixed/OK.json'))
    verify(out)
if __name__=='__main__':run()
