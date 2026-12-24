"""Read-only measured-record inventory; no inference. No redistribution of BRB data."""
from crio import *
import injection as lab
import train
from methods import bs_load
from scipy.io import loadmat
import io,urllib.request,zipfile,re

def brb():
    src='https://raw.githubusercontent.com/mattiacenedese/BRBtesting/2d42d3a618206da58642674d3287ae34dfc7d5e5/'
    def load(name,blob):
        v=urllib.request.urlopen(src+name,timeout=50).read()
        assert hashlib.sha1(f'blob {len(v)}\0'.encode()+v).hexdigest()==blob
        return v
    v=load('HammerImpact.mat','aba81f3d9b2a62a9a43782da51585e0780ad959d')
    def view(q):
        if isinstance(q,dict):return {k:view(v) for k,v in q.items() if not k.startswith('__')}
        if isinstance(q,list):return dict(length=len(q),first=view(q[0]))
        if isinstance(q,np.ndarray) and q.dtype.kind not in 'fiuc':return dict(dtype=str(q.dtype),shape=q.shape,first=view(q.flat[0]) if q.size else '')
        if isinstance(q,np.ndarray):return dict(shape=q.shape,lo=float(np.real(q).min()),hi=float(np.real(q).max()))
        return str(q)[:100]
    shapes=view(loadmat(io.BytesIO(v),simplify_cells=True))
    print('BRB',str(shapes)[:1100])
    return dict(shapes=shapes,sha=hashlib.sha256(v).hexdigest(),source=src+'HammerImpact.mat')
def run(tag):
    dest=Path('artifacts')/tag
    hist=read(root.parent/'p1_white_simo_v1/artifacts/field/OK.json')
    assert hist['field_reader']==sha(archive/'field.py') and hist['source']==sha(root.parent/'p1_white_simo_v1/injection.py')
    net=init();_,bsh=bs_load()
    assert bsh=='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
    q=[]
    for name in ('MANDI','IPPT'):
        x,g=lab.panels(name)
        force=(lab.old.get('ippt/predict','lab.npz','manifest.json','hash') if name=='IPPT' else lab.old.get('mandi/pilot'))[0]['force'].reshape(-1,2048)
        if name=='MANDI':force=np.repeat(force,12,axis=0)
        assert force.shape==x.shape
        p=lab.prepare(name,x,g)
        for group,f,F,id,bins,refs in p:
            y=x[id]
            assert np.allclose(force[id],force[id[:1]],atol=1e-9)
            assert np.allclose(np.fft.rfft(force[id[0]])[bins],F)
            assert np.all((bins>0)&(bins<1024))
            P=2*np.sum(abs(np.fft.rfft(y,norm='ortho')[:,bins])**2)
            q.append(dict(site=name,group=group,channels=len(id),min_hz=min(f),max_hz=max(f),
                point=int(abs(force[id[0]]).argmax()),DC_ratio=np.mean(np.abs(y.mean(1))/y.std(1)),
                band=P/np.sum((y-y.mean(1,keepdims=True))**2),
                bins=len(f),same=len(refs[0][2]),other=len(refs[1][2]),wave=sha_bytes(y),force=sha_bytes(F),
                **{a:2*d[bins].sum()/2048 for a,d in zip('WDL',train.shapes())}))
    assert all(hist['archives'][k]==v for k,v in lab.old.files.items())
    tab(dest/'inventory.csv',q)
    try: ref=brb()
    except Exception as e:ref=dict(unavailable=type(e).__name__,text=str(e)[:220])
    save(dest/'brb.json',ref)
    z=mech.acquisition()[7]
    write_ok(dest,prior=hist['archives'],code=sha(Path(__file__)),synthetic_force_peak=int(abs(z).argmax()),
        spectrum=sha(root.parent/'templates.json'),teacher=train.weight_hash(net),bs=bsh,nfe=0,updates=0)
if __name__=='__main__':run(sys.argv[1])
