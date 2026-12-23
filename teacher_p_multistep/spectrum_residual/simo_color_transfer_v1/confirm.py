"""Frozen evaluation using the same sensor innovations at each spectrum."""
from panel import *
import witness
def locked():
    fit=fingerprints()['fit']
    v=verify(out/'selection')
    assert v['fit']==fit and v['code']=={n:sha(root/n) for n in ('compare.py','choose.py')}
    pick=read(out/'selection'/'chosen.json')
    assert pick['frozen']==fit[pick['candidate']] and pick['selection_protocol']==sha(root/'phaseB.md')
    past=read(out/'training'/'parents.json')
    for i in range(8):
        a=out/f'V{i:02d}'
        assert v['inputs'][a.name]==sha(a/'OK.json')
        past.extend(read(a/'parents.json'))
    return pick,past,fit

def confirm_source():
    return save_source('panel.py','calibrator.py','assemble.py','witness.py','witness.md','confirm.py','confirmation.md')

@torch.inference_mode()
def main(tag):
    d=out/tag;net=init();q=int(tag[1:])
    pick,stale,fit=locked()
    winner=pick['candidate']
    heads={k:load_head(k)[0] for k in sorted(set([winner,'S','J','J0']))}
    bs,bsh=bs_load()
    coef=witness.load()
    def diag(D,z,p,a,d,w,ix):
        def Dfix(v,t):return witness.apply(v,D(v,t),coef)
        return {'CE4cal':ce(z,a,d,Dfix,(4,),witness.apply(z,p,coef))[0]['CE4']}
    x,ps,ix=new_panel(q*8,(q+1)*8,273103)
    assert len(ps)==32 and len(x)==88
    check_ids(ps,stale)
    data=[];bill=0;hashes={};checks=[]
    examples=np.concatenate([np.arange(ix[j],ix[j+1]) for j in (0,8,16,24)])
    bundle={'clean':x[examples].astype('f4'),'offsets':np.cumsum([0]+[len(ps[j]['nodes']) for j in (0,8,16,24)])}
    for db in (0,5):
        s=amplitudes(x,ix,db)
        z=innovation(ps,db,273113)
        u={}
        for n,shape in zip('WDL',train.shapes()):
            y=x+s[:,None]*(z if n=='W' else filt(z,np.sqrt(shape)))
            v,nfe=predict_many(net,y,s,np.broadcast_to(shape,(len(y),1025)),ix,heads,bs,
                    doce=n!='W',extra=None if n=='W' else diag)
            bill+=nfe
            if n=='W':
                assert nfe==len(y)
                for k in ('BS',winner,'S','J'):assert np.array_equal(v[k],v['U'])
                p=v['U']
                obs,sd,scale,valid=units(y,s)
                h=witness.apply(obs,p/scale[:,None],coef)*scale[:,None]
                for a,i,j in zip(ps,ix,ix[1:]):
                    r=np.mean(((x[i:j]-p[i:j])/s[i])**2)
                    c=np.mean(((x[i:j]-h[i:j])/s[i])**2)
                    checks.append(dict(id=a['id'],st=a['stratum'],db=db,active=int(valid[i]),sd=s[i],
                         risk=r,corrected=c,lower_bound=r-c,change=np.mean(((h[i:j]-p[i:j])/s[i])**2)))
                v={k:v[k] for k in ('raw','P1','U','Wiener')}
                v['Ucal']=h
            else:
                assert nfe==len(y)*7
            for k,a in v.items():
                u[n,k]=a
                if not q:bundle[f'{n}_{db}_{k}']=a[examples].astype('f4')
        data+=scorepack(ps,x,s,ix,u,db)
        hashes[str(db)]={n+'_'+k:sha_bytes(y) for (n,k),y in u.items()}
        print(tag,db,bill,flush=True)
    save(d/'parents.json',ps);save(d/'digests.json',hashes)
    tab(d/'risk.csv',checks)
    if not q:np.savez_compressed(d/'examples.npz',**bundle)
    rec=log_rec(d,data)
    assert len(rec)==len(ps)*2*(5+2*(7+len(heads)))
    assert train.weight_hash(net)==TEACHER and bill==len(x)*30
    write_ok(d,source=confirm_source(),seed=273113,split=273103,teacher=TEACHER,nfe=bill,
      bs=bsh,updates=0,records=len(rec),fit=fit,chosen=winner,white_invariant=True,
      selection=sha(out/'selection'/'OK.json'),witness=sha(out/'white_check'/'OK.json'))
if __name__=='__main__':main(sys.argv[1])
