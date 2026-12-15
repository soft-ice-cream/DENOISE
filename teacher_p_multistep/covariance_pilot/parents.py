from core import *
ph,rd,ac,data=physics()
def specs(st):
    for i in range(16):
        if st==1:n=1+i//8;space='natural';branch=['global','local'][i%2]
        elif st<=3:
            n=3+i//4;space='separated' if st==2 else 'near'
            branch=['global','local'][i%2] if n<=4 else ('local' if (n==5)==(st==2) else 'global')
        elif st==4:n=7+i//4;space=['near','separated'][i%2];branch='highcount'
        else:n=3+i//2;space='natural';branch='highcount' if n>=7 else ['global','local'][i%2]
        yield dict(draw=i,tier='paired',order=n,branch=branch,spacing=space,kind='removed' if st==5 else 'positive')
def prepare():
    assert read(out/'REPLAY_PASS.json')['cut']==rd.HISTORICAL_CUT and read(out/'PASS.json')['checks']
    hist,clean,files=ph.legacy_geometry_history()
    for d in [base/'batch1/run01',base/'batch2/run03']:
        for p in d.glob('*/STRUCTURES.json'):
            assert sha(p)==read(p.parent/'SEAL.json')['files'][p.name]
            files[str(p)]=sha(p)
            for q in read(p):
                hist.add(ph.native.original.key(np.array(q['f_hz'])*np.sqrt(1-np.square(q['zeta']))))
                clean.update(x['clean_sha256'] for x in q['conditions'].values())
    print('history',len(hist),len(clean))
    parents={};xs={};law=ph.SOURCE.Law()
    data.seed_key=lambda module,split,purpose,index,replica=0:[20261215,1,dict(structure=1,orientation=2,impact=3,removed_mode=4,response_noise=5)[purpose],st,index,replica,0]
    for st in range(1,6):
        data.rng=lambda module,split,purpose,index,replica=0:rng(1,dict(structure=1,orientation=2,impact=3,removed_mode=4)[purpose],st,index,replica)
        for spec in specs(st):
            i=spec['draw'];pid=f'dev-{st}-{i:02d}'
            print(pid,spec['order'],spec['branch'],spec['spacing'],end=' ')
            p,mat,_=data.make_parent('A3','dev',spec,(hist,clean,files),law)
            print(p['proposals'])
            p.update(id=pid,st=st,stream_keys={k:[20261215,1,k,st,i,0,0] for k in range(1,5)})
            parents[pid]=p;xs[pid]=mat['nominal'][0]
    save(out/'parents.json',parents)
    np.savez(out/'clean.npz',**xs)
    files.update({str(p):sha(p) for p in [Path(m.__file__) for m in [ph,rd,ac,data,ph.SOURCE,ph.native.original.build_data,rd.old]]+[repo/'teacher_p/manifest.json',repo/'teacher_p_multistep/sampler.py',old/'SEAL.json',old/'predictions/SEAL.json',out/'parents.json',out/'clean.npz',out/'SPECTRAL_TEMPLATES.npz',*here.glob('*.py')]})
    save(out/'SOURCE_MANIFEST.json',dict(files=files,weights=read(repo/'teacher_p/manifest.json')['files']))
    save(out/'protocol.json',dict(protocol_sha=sha(repo/'teacher_p_multistep/COLORED_NOISE_PAIRED_PROTOCOL.md'),split=1,seed=20261215,fixed_sigma=np.median([rms(x.astype(float)) for k,x in xs.items() if parents[k]['st']!=5])/np.sqrt(10),python=sys.version,numpy=np.__version__,confirmation=False))
if __name__=='__main__':prepare()
