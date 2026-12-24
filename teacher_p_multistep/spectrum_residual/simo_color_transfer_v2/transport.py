"""Development comparison under equal expected input SNR in each supported band."""
from adapter import *
from crio import assess_all,noise_domain,sys
from views import new_panel
import sim,reader as rd

GUIDES='ZWUB'
OPTIONS=[k+'_'+h for h in GUIDES for k in 'JT']
ARMS=['raw','U','BS','Wiener','Wjoint','CE4']+OPTIONS

@torch.inference_mode()
def run_model(net,bs,y,s,d,ids,band,force=None,probes=False):
    """The coupled reference and clean response are intentionally not arguments."""
    shift=1 if force is None else align(force)[0]
    za=y if force is None else inv(fft(y)*shift)
    def undo(v):return v if force is None else inv(fft(v)*shift.conj())
    ans,nfe=predict(net,bs,za,s,d,ids,scale=None if force is None else .03,keep=ARMS[:6])
    ans={k:undo(v) for k,v in ans.items()};ans['raw']=y
    r=np.empty(len(y))
    for ii,bins in zip(ids,band,strict=True):
        assert min(bins)>0 and max(bins)<1024
        r[ii]=np.sqrt(np.mean(d[bins]))
    H=r[:,None]/np.sqrt(d)
    assert np.allclose(avg(d),1) and np.isfinite(H).all()
    zz={}
    for h,b in zip(GUIDES,(np.zeros_like(y),ans['Wiener'],ans['U'],ans['BS'])):
        z=b+filt(y-b,H)
        if probes:zz[h]=z
        if np.array_equal(d,np.ones_like(d)):
            assert np.allclose(z,y,atol=2.e-10,rtol=1.e-10)
            j=t=ans['U']
        else:
            if force is None:inp,a,u,_=units(z,s*r)
            else:a=np.full(len(y),.03);u=s*r/a;inp=inv(fft(z)*shift)/u[:,None]
            j=undo(net.predict(inp,a).astype(float)*u[:,None])
            nfe+=len(y)
            t=b+filt(j-b,1/H)
        assert np.isfinite(j).all() and np.isfinite(t).all()
        ans['T_'+h]=t;ans['J_'+h]=j
    return ans,nfe,r,H,zz

def audit(x,y,s,pack,white,swhite,ids,labels,bins):
    a,n,r,H,zz=pack
    assert np.allclose(s*r,swhite,rtol=1e-12,atol=0)
    results=[]
    for h,b in zip(GUIDES,(np.zeros_like(y),a['Wiener'],a['U'],a['BS'])):
        z=zz[h];j=a['J_'+h];t=a['T_'+h];w=white['raw']
        identity=z-w-filt(b-x,1-H)
        inv_part=filt(j-x,1/H);other=filt(b-x,1-1/H)
        assert np.max(abs(identity))<1e-9*max(1,abs(w).max())
        assert np.max(abs(t-x-inv_part-other))<1e-9*max(1,abs(y).max())
        for ii,label,bi in zip(ids,labels,bins,strict=True):
            def energy(z):return float(np.sum(z**2))
            denom=energy(x[ii]);bden=energy(abs(fft(x[ii])[:,bi]))
            def E(z):return energy(z[ii])/denom
            def R(z):return energy(abs(fft(z[ii])[:,bi]))/bden
            results.append(dict(id=label,guide=h,r=r[ii[0]],Hmin=H[ii].min(),Hmax=H[ii].max(),
               max_identity=abs(identity[ii]).max(),offset=E(z-w),band_offset=R(z-w),
               raw_offset=E(y-w),raw_band_offset=R(y-w),
               white_err=E(white['U']-x),base=E(b-x),direct=E(j-x),restored=E(t-x),
               white_output_gap=E(j-white['U']),term1=E(inv_part),term2=E(other),
               cross=2*float(np.sum(inv_part[ii]*other[ii]))/denom))
    return results

def simulate(tag):
    dest=data/tag;q=int(tag[1:]);net,bs=models()
    split=274101;seed=274111
    x,ps,ix=new_panel(q*6,q*6+6,split)
    previous=data/f'V{q:02d}'
    verify(previous)
    save(dest/'parents.json',ps)
    assert sha(dest/'parents.json')==sha(previous/'parents.json')
    ids=[np.arange(i,j) for i,j in zip(ix,ix[1:])]
    bands=[np.flatnonzero(rd.setup(*mech.acquisition()[7:9])['mask'])]*len(ids)
    inputs={(r['id'],int(r['rep']),r['spectrum']):r for r in rows(previous/'exposure.csv')}
    cases=[];ex=[];logs=[];digests=[];bill=0
    for db in (0,5):
        for name,d in zip('WDL',train.shapes()):
            y,s,l=sim.views(ps,ix,x,seed,db,d)
            for row in l:
                old=inputs[row['id'],db,name]
                assert row['observation']==old['observation'] and row['innovation']==old['innovation']
            ex.extend(dict(r,spectrum=name) for r in l)
            pack=run_model(net,bs,y,s,d,ids,bands,probes=True)
            z,n=pack[:2];bill+=n
            if name=='W':
                white=z;ss=s
                assert all(np.array_equal(z[k],z['U']) for k in ['BS','CE4']+OPTIONS)
            logs.extend(dict(entry,spectrum=name,db=db) for entry in audit(x,y,s,pack,white,ss,ids,[p['id'] for p in ps],bands))
            for k,v in z.items():digests.append(dict(spectrum=name,db=db,method=k,hash=sha_bytes(v)))
            for p,ii in zip(ps,ids):
                cases.append((p,dict(clean=x[ii],rep=db,sd=s[ii[0]],active=noise_domain(s)[ii[0]],
                     waves={(name,k):v[ii] for k,v in z.items()})))
            print(tag,name,db,bill,flush=True)
    rec=assess_all(dest,cases)
    verify_net(net)
    assert len(rec)==len(ps)*6*len(ARMS)
    tab(dest/'exposure.csv',ex);tab(dest/'decomposition.csv',logs);tab(dest/'digests.csv',digests)
    write_ok(dest,nfe=bill,updates=0,parents=len(ps),teacher=TEACHER,bs=bsh,split=split,seed=seed,
         prior=sha(previous/'OK.json'),code=code('BRIDGE.md','sim.py','transport.py'))

def labrun(tag):
    import measured as m
    X,force,g=m.get_data('MANDI')
    bins=[q[4] for q in m.lab.prepare('MANDI',X,g)]
    def custom(net,bs,y,s,d,ids,f,k):return run_model(net,bs,y,s,d,ids,bins,f)[:2]
    m.run(tag,seed=274121,reps=(0,1),designs=('band',),keep=ARMS,custom=custom,source=['BRIDGE.md','transport.py','sim.py'])
if __name__=='__main__':
    if sys.argv[1]=='transportlab':labrun(sys.argv[1])
    else:simulate(sys.argv[1])
