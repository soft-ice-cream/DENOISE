"""Sensitivity to equal supported-band rather than equal full-band noise exposures."""
from confirm import locked
from panel import *
def power(v,mask):return 2*np.sum(abs(np.fft.rfft(v,norm='ortho')[:,mask])**2)
@torch.inference_mode()
def main(tag):
    q=int(tag[1:]);d=out/tag
    pick,old,fit=locked()
    assert pick['candidate']=='J' and not pick['eligible']
    net=init();bs,bsh=bs_load();heads={'J':load_head('J')[0]}
    ids=verify(out/'confirmation')['inputs']
    x,ps,ix=new_panel(q*16,(q+1)*16,273103)
    assert len(ps)==64 and len(x)==176
    hist=[];dig=[];src={};count=0
    for k in (2*q,2*q+1):
        t=f'C{k:02d}';a=out/t
        assert ids[t]==sha(a/'OK.json')
        verify(a)
        hist.extend(read(a/'parents.json'));dig.append(read(a/'digests.json'))
        src[t]=ids[t]
    # Two shards were stratified separately. Recover the archived row order by ID.
    m={p['id']:i for i,p in enumerate(ps)}
    assert len(hist)==len(m)
    def idx(p):return slice(ix[m[p['id']]],ix[m[p['id']]+1])
    for p in hist:
        assert all(p[key]==ps[m[p['id']]][key] for key in ('id','geometry','clean'))
    def getmask(p):
        h=rd.setup(*(v*p['impulse'] for v in mech.acquisition()[7:9]))['mask']
        assert not h[0] and not h[-1]
        return h
    masks=[getmask(p) for p in ps]
    records=[];conditions=[];hashes={}
    for db in (0,5):
        base=amplitudes(x,ix,db)
        z=innovation(ps,db,273113)
        answers={}
        for n,shape in zip('WDL',train.shapes()):
            noise=z if n=='W' else filt(z,np.sqrt(shape))
            ref=x+base[:,None]*noise
            for a in [0,1]:
                prior=np.vstack([ref[idx(p)] for p in hist[32*a:32*a+32]])
                assert sha_bytes(prior)==dig[a][str(db)][n+'_raw']
            sd=base.copy()
            for p,mask in zip(ps,masks):
                u=idx(p)
                frac=power(x[u],mask)/np.sum(x[u]**2)
                ratio=2*np.sum(shape[mask])/N
                sd[u]*=np.sqrt(frac/ratio)
                pref=power(x[u],mask)
                td=10*np.log10(pref/(sd[u][0]**2*ratio*x[u].size))
                assert abs(td-db)<1.e-10
                oldlevel=10*np.log10(pref/power(base[u,None]*noise[u],mask))
                newlevel=10*np.log10(pref/power(sd[u,None]*noise[u],mask))
                conditions.append(dict(id=p['id'],st=p['stratum'],db=db,n=n,F=frac,Q=ratio,
                  old_band=oldlevel,new_band=newlevel,new_full=db-10*np.log10(frac/ratio),
                  old_sd=base[u][0],new_sd=sd[u][0]))
            y=x+sd[:,None]*noise
            vals,e=predict_many(net,y,sd,np.broadcast_to(shape,(len(x),1025)),ix,heads,bs,doce=n!='W')
            count+=e
            if n=='W':
                assert np.array_equal(vals['U'],vals['J']) and np.array_equal(vals['U'],vals['BS'])
                vals={k:vals[k] for k in ['raw','U','Wiener']}
            else:vals.pop('P1')
            answers.update({(n,arm):v for arm,v in vals.items()})
            for p,l,h in zip(ps,ix,ix[1:]):
                records+=scorepack([p],x[l:h],sd[l:h],np.array([0,h-l]),{(n,k):v[l:h] for k,v in vals.items()},db)
        hashes[str(db)]={n+'_'+a:sha_bytes(t) for (n,a),t in answers.items()}
    tab(d/'exposure.csv',conditions);save(d/'digests.json',hashes)
    # Keep each structure as a task to avoid passing whole arrays through IPC.
    rec=log_rec(d,records)
    assert len(rec)==64*2*15 and count==len(x)*18 and train.weight_hash(net)==TEACHER
    write_ok(d,source=save_source('panel.py','calibrator.py','assemble.py','confirm.py','matched.py','matched.md','matched_stats.py'),
       seed=273113,split=273103,nfe=count,updates=0,teacher=TEACHER,bs=bsh,fit=fit,white_invariant=True,
       archived=src,records=len(rec))
if __name__=='__main__':main(sys.argv[1])
