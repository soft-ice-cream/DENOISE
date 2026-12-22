"""Secondary diagnostic, frozen waves only. Paired DSM-risk differences, not absolute score errors."""
import base64,json
import numpy as np
import stats as st

def op(x,d):
    return np.fft.irfft(np.fft.rfft(x)*d,n=x.shape[-1])
def ms(x):return np.mean(np.square(x),-1)
def run():
    st.out=st.here/'run01'/'risk'
    st.out.mkdir(exist_ok=True)
    assert not (st.out/'risk.csv').exists()
    src=st.here/'run01'/'infer'
    m=json.loads((src/'manifest.json').read_text())
    sigma=m['sigma']
    tr=json.loads((st.here/'run01'/'training_manifest.json').read_text())
    assert st.sha(st.here/'templates.json')==tr['templates']
    raw=json.loads((st.here/'templates.json').read_text())['arr']
    S=np.stack([np.ones(1025)]+[np.frombuffer(base64.b64decode(raw[k]),dtype='<f8') for k in ('D-PSD','L-PSD')])
    rows=[];diag=[];pairs=[]
    for k,w in m['weights'].items():
        d=np.array(w)@S
        for r in [0,1]:
            f=src/f'waves_{k}_{r}.npz'
            assert st.sha(f)==m['hashes'][f.name]
            with np.load(f) as wf:
                x,y=wf['clean'].astype(float),wf['raw'].astype(float)
                label=op((x-y)/sigma,1/d)
                heads=['raw','P1','P4','P4C','Fraction','Spectrum','Swap','WhiteScore']
                for h in heads:
                    v=wf['P1' if h=='WhiteScore' else h].astype(float)
                    q=(v-y)/sigma if h=='WhiteScore' else op((v-y)/sigma,1/d)
                    rec=y+sigma*op(q,d)
                    if h!='WhiteScore':
                        assert np.max(abs(rec-v))<1e-10
                    # u=x+sigma*S^(.5)*eps, q=sigma*s. whitened loss uses S^(.5) q.
                    e=q-label
                    l=ms(e);a=ms(op(e,np.sqrt(d)));z=ms(rec-x)
                    if h!='WhiteScore':
                        assert np.max(abs(l-ms(op((v-x)/sigma,1/d))))<1e-9
                    for i,v_id in enumerate(wf['ids']):
                        rows.append(dict(id=v_id,noise=k,rep=r,method=h,q_dsm=l[i],white_dsm=a[i],mse=z[i]))
            diag.append(dict(noise=k,rep=r,min_eig=min(d),max_eig=max(d),condition=max(d)/min(d)))
    rng=np.random.default_rng([m['seed'],91])
    boot=np.concatenate([s*16+rng.integers(0,16,(10000,16)) for s in range(4)],1)
    for k in ['DL','D','L','M','W']:
        for field in ['q_dsm','white_dsm','mse']:
            def select(method):
                vv=sorted([(v['id'],v['noise'],v['rep'],v[field]) for v in rows if v['noise'] in k and v['method']==method])
                return np.asarray([v[-1] for v in vv]).reshape(64,-1).mean(1)
            a=select('Spectrum')
            for h in heads:
                b=select(h)
                l,u=st.ci((a-b)[boot].mean(1))
                pairs.append(dict(noise=k,metric=field,base=h,spectrum=a.mean(),reference=b.mean(),diff=(a-b).mean(),lo=l,hi=u))
    st.table('risk',pairs);st.table('individual',rows);st.table('spectra',diag)
    st.dump('audit',dict(label='q=-S^(-1)(y-x)/sigma',primary=False,seed=[m['seed'],91],
            script=st.sha(st.here/'risk.py'),manifest=st.sha(src/'manifest.json')))
if __name__=='__main__':run()
