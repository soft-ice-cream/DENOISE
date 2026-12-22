"""ETH post-hoc attribution. Existing six-output complex FRFs only; no model execution."""
from pathlib import Path
import json, hashlib, csv
import numpy as np
from ippt_plscf import residues, mac
p=Path('outputs/eth_frame/whole')
src=p/'simo'
dest=p/'attribution'
dest.mkdir(exist_ok=True)
def read(name):return list(csv.DictReader((src/(name+'.csv')).open()))
def save(name,rows):
    with (dest/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def energy(x):return float(np.vdot(x,x).real)
def amplitude(x):return np.sqrt(energy(x))
inputs=[p/'measurements.npz',src/'frf.npz',src/'poles.csv',src/'matches.csv',src/'frf.csv',Path('scripts/ippt_plscf.py')]
hashes={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in inputs}
assert hashes[str(inputs[0])]==json.loads((p/'source.json').read_text())['sha']
(dest/'inputs.json').write_text(json.dumps(hashes,indent=2))
data=np.load(inputs[0])
spec=np.load(inputs[1])
poles=read('poles')
matches=read('matches')
errs=read('frf')
def table(rows,t,m):
    return [d for d in rows if int(d['test'])==t and d['window']=='whole' and d['upper_hz']=='40' and d['arm']==m and d.get('side','lower')=='lower' and float(d.get('tol',0.5))==.5]
arms=['raw','Full4','OLA4','Full1','OLA1','C']
fixed=[];bands=[];noise=[];matched=[];peaks=[]
for t,h in [(26,4),(9,3),(15,5)]:
    k=f'{t}_{h}'
    prefix=f'T{t}_whole_40_'
    f=spec[prefix+'frequency']
    assert f.size==3801 and np.allclose(np.diff(f),.01)
    hs={m:spec[prefix+m] for m in arms+['H1']}
    raw,ref=hs['raw'],hs['H1']
    assert raw.shape==(3801,6)
    for ch,x in enumerate(data['bg'+k]):
        x=x-x.mean()
        S=abs(np.fft.rfft(x))**2
        S[1:-1]*=2
        freq=np.fft.rfftfreq(len(x),.01)
        noise.append(dict(test=t,ch='ABCDEF'[ch],lag1=np.corrcoef(x[1:],x[:-1])[0,1],
            below2=S[freq<2].sum()/S.sum(),frac2_20=S[(freq>=2)&(freq<20)].sum()/S.sum(),
            frac20_40=S[(freq>=20)&(freq<=40)].sum()/S.sum(),peak=freq[S.argmax()]))
    def pt(basis):
        z=[q for q in poles if q['uid'].startswith(prefix+'lower_'+basis+'_')]
        vals=np.array([float(q['f']) for q in z])
        damp=np.array([float(q['z']) for q in z])
        assert np.all(np.diff(vals)>0)
        return 2*np.pi*vals*(1j-damp/np.sqrt(1-damp**2))
    for basis in ['H1','raw']:
        pp=pt(basis)
        mode={m:residues(v[:,:,None],f,pp) for m,v in hs.items()}
        for j,hz in enumerate(pp.imag/(2*np.pi)):
            r=mode['H1'][j];v0=mode['raw'][j]
            for m in arms:
                v=mode[m][j]
                fixed.append(dict(test=t,basis=basis,j=j,hz=hz,arm=m,MAC=mac(r['shape'],v['shape']),
                    raw_MAC=mac(r['shape'],v0['shape']),to_raw=mac(v0['shape'],v['shape']),ref_strength=r['strength']))
    for m in arms:
        val=hs[m]
        assert abs(amplitude(val-ref)/amplitude(ref)-float(table(errs,t,m)[0]['frf']))<1e-10
        for band,mask in [('all',f>=2),('2_20',f<=20),('20_40',f>20)]:
            v,y,q=val[mask],raw[mask],ref[mask]
            d=v-y
            w=energy(q)
            # At each frequency, split the complex difference into the H1 direction and its orthogonal complement.
            def components(x):
                b=np.sum(abs(q)**2,1)
                c=np.sum(q.conj()*x,1)/b
                parallel=energy((c[:,None]-1)*q)
                orth=energy(x-c[:,None]*q)
                assert np.isclose(parallel+orth,energy(x-q),rtol=1.e-10,atol=1.e-15)
                return parallel/w,orth/w
            a,b=components(v);ar,br=components(y)
            # Exact squared-error budget and best line projection in the direction actually removed.
            z=y-v
            good=2*np.vdot(z,y-q).real/w
            cost=energy(z)/w
            assert abs((a+b-ar-br)-(cost-good))<1e-10
            bands.append(dict(test=t,arm=m,band=band,ref_share=w/energy(ref),rel_frf=np.sqrt(a+b),
                raw_rel_frf=np.sqrt(ar+br),parallel_delta=a-ar,orth_delta=b-br,change_cost=cost,
                alignment_credit=good,energy_ratio=energy(v)/energy(y),delta=a+b-ar-br))
        m0=table(matches,t,'raw');mm=table(matches,t,m)
        assert len(mm)==len(m0)==len(pt('H1'))
        for i,(u,v) in enumerate(zip(m0,mm)):
            hz=float(v['fref'])
            assert u['fref']==v['fref'] and int(u['reference'])==int(v['reference'])==i
            fr=next(d for d in fixed if d['test']==t and d['basis']=='H1' and d['arm']==m and d['j']==i)
            def ix(a):return float(a['MAC'] or -1)>=.80
            matched.append(dict(test=t,j=i,hz=hz,arm=m,free_raw=u['MAC'],free_method=v['MAC'],
                raw_f=u['f'],method_f=v['f'],fixed_raw=fr['raw_MAC'],fixed_method=fr['MAC'],
                status='lost' if ix(u) and not ix(v) else 'gained' if ix(v) and not ix(u) else ('both' if ix(u) else 'neither')))
            # Observation-only comparison near the same reference frequency without fitting residues.
            for width in [.05,.15]:
                mask=np.abs(f-hz)<=width
                q=ref[mask];y=raw[mask];d=val[mask]
                # energy-weighted sum of squared deviations perpendicular to local raw channel vectors
                ratio=np.sum(y.conj()*d,axis=1)/np.sum(abs(y)**2,axis=1)
                orth=d-ratio[:,None]*y
                peaks.append(dict(test=t,j=i,hz=hz,arm=m,half_hz=width,
                    ref_share=energy(q)/energy(ref),rel_raw=amplitude(y-q)/amplitude(q),
                    rel_method=amplitude(d-q)/amplitude(q),amplitude_ratio=amplitude(d)/amplitude(y),
                    channel_rotation=amplitude(orth)/amplitude(d)))
for name,rows in [('bands',bands),('fixed',fixed),('background',noise),('transitions',matched),('local',peaks)]:save(name,rows)
for arm in arms:
    z=[d for d in matched if d['arm']==arm]
    assert len(z)==29
    print(arm,'free and conditional',sum(d['status'] in ['both','gained'] for d in z),sum(d['fixed_method']>=.8 for d in z))
print('all complex FRF budgets checked')
