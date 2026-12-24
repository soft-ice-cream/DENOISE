"""Locked coordinate-averaged multi-output confirmation. No training or fit."""
from orientation import *
from views import check_ids

def run(tag):
    dest=data/tag;q=int(tag[1:]);net,bs=models()
    split=274103;seed=274113
    before=data/'orientstats';verify(before)
    assert read(before/'decision.json')['picked']=='GB'
    x,ps,ix=new_panel(q*12,q*12+12,split)
    for ref in ['devsummary','simstats']:
        verify(data/ref)
        check_ids(ps,read(data/ref/'parents.json'))
    save(dest/'parents.json',ps)
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    arms=NAMES+['CE4']
    first=[ids[j] for j in (0,12,24,36)]
    take=np.concatenate(first)
    album={'clean':x[take],'bounds':np.cumsum([0]+[len(j) for j in first]),'force':mech.acquisition()[9]}
    cases=[];ex=[];logs=[];digests=[];bill=0
    for db in (0,5):
        for name,d in zip('WDL',train.shapes()):
            y,s,l=sim.views(ps,ix,x,seed,db,d)
            ex.extend(dict(r,spectrum=name) for r in l)
            z,n=infer(net,bs,y,s,d,ids,keep=arms+['negU','negB']);bill+=n
            if name=='W':
                for a,b in [('U','BS'),('OU','OB'),('GU','GB')]:assert np.array_equal(z[a],z[b])
            if not q:album.update({name+str(db)+'_'+k:z[k][take] for k in arms})
            logs+=score_symmetry(z,x,ids,s,d,ps,db,name)
            for k,v in z.items():digests.append(dict(spectrum=name,db=db,method=k,hash=sha_bytes(v)))
            for p,j in zip(ps,ids):
                cases.append((p,dict(clean=x[j],rep=db,sd=s[j[0]],active=noise_domain(s)[j[0]],
                     waves={(name,k):z[k][j] for k in arms})))
            print(tag,db,name,bill,flush=True)
    if not q:np.savez_compressed(dest/'examples.npz',**album)
    rec=assess_all(dest,cases);verify_net(net)
    assert len(rec)==len(ps)*6*len(arms) and bill==(8*6+3*4)*len(x)
    tab(dest/'exposure.csv',ex);tab(dest/'digests.csv',digests);tab(dest/'symmetry.csv',logs)
    save(dest/'rotations.json',{str(c):np.stack(bases(c)) for c in sorted(set(map(len,ids)))})
    write_ok(dest,teacher=TEACHER,bs=bsh,nfe=bill,updates=0,parents=len(ps),split=split,seed=seed,
        prior=sha(before/'OK.json'),code=code('GB_CONFIRM.md','gb_confirm.py','ORIENTATION.md','sim.py','orientation.py'))

if __name__=='__main__':run(sys.argv[1])