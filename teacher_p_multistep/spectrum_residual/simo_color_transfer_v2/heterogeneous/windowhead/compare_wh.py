"""Original simulation replay, new parent check, and both specimens. Keys match PROTOCOL."""
from bench_wh import *

def replay(part):
    i=int(part[1:])
    study=Study(part,True)
    case,force,fd,native=ippt(i)
    for j,b in enumerate('JLN'):
        tag=dict(dataset='truss',uid=i,batch=b,case=case,cell=-1,domain='native',tail=-1)
        study.calc(tag,native,fd,19100+100*j+i,281331+200*j,head=True)
        study.progress(b)
    for j,b in enumerate('TKQV'):
        past=p.verify(p.site/f'{b}{i:02d}') if j<3 else None
        if past:
            records=p.rows(p.site/f'{b}{i:02d}'/'physics.csv')
        for cell in range(8):
            G=p.structure(100*j+i if j<3 else 500+i,cell)
            x,f,Z,checks=p.response(force,G)
            assert np.array_equal(fd,f)
            if past:assert all(checks[q]==records[cell][q] for q in ['force','clean','eigen','shape'])
            rid=8*i+cell
            tag=dict(dataset='replay' if j<3 else 'new',uid=48*j+rid,batch=b,case=case,cell=cell,domain='native',tail=-1)
            idx=17200+1000*j+rid if j<3 else 30200+rid
            seed=277121+200*j if j<3 else 285121
            study.history.append(dict(tag,**checks))
            study.calc(tag,x,fd,idx,seed,*actual(G))
            study.progress((b,cell))
    assert len(study.inputs)==2336
    study.close(case=case,force=digest(fd),native=digest(native))

def frame(part):
    i=int(part[1:])
    study=Study(part,True)
    n=0
    for gid,state,pos,path,fh,signal,force in fr.read_source():
        if gid%4!=i:continue
        n+=1
        x=signal[None];F=force[None]
        k=np.arange(8,321)
        S=abs(tx(force,k))
        assert (S>=.1*S.max(1,keepdims=True)).all()
        variant=controlled(x,k)
        desc=dict(dataset='frame',uid=gid,case=state+f'_p{pos}',state=state,cell=pos,tail=-1)
        study.history.append(dict(desc,source=path,file_sha=fh,F=digest(force),native=digest(signal),band80=digest(variant),
            band_gap=norm(tx(variant-x,k))/norm(tx(x,k))))
        for j,b in enumerate('JLN'):
            for name,u in [('native',x),('band80',variant)]:
                study.calc(dict(desc,batch=b,domain=name),u,F,37100+100*j+gid,281431+200*j,bins=k,
                         control=x if name=='band80' else None)
            study.progress((gid,b))
    assert n==4 and len(study.inputs)==576
    study.close(cases=n)
if __name__=='__main__':
    part=sys.argv[1]
    if part[0]=='A':replay(part)
    elif part[0]=='B':frame(part)
    elif part[0]=='S':
        from terminal_wh import run
        run(part)
    else:raise ValueError(part)
