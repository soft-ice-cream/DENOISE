"""After-the-fact accounting only. No new measurements, generated innovations or network predictions."""
from crio import *
from compare import paired,defaultdict
from choose import pool
import injection as lab
from methods import filt
import train

def measured(d):
    ok=verify(out/'lab')
    x,groups=lab.panels('MANDI')
    panel=lab.prepare('MANDI',x,groups)
    assert lab.old.files==ok['inputs']
    sr=lab.compare('MANDI',panel,x,0,'none','source')
    assert all(r['joint']==r['reported']==r['n'] for r in sr if r['ref']=='same')
    tab(d/'original.csv',sr)
    hs={(int(v['rep']),int(v['db']),v['spectrum']):v['input_hash'] for v in rows(out/'lab'/'hashes.csv') if v['method']=='raw'}
    samples=[];av=[]
    s=x.std(1)
    for n,spec in zip('WDL',train.shapes()):
        for db in (0,5):
            unit=s*10**(-db/20)
            ls=[]
            for rep in range(4):
                # Reproduce the very same perturbations, bit-compare to archived noisy inputs.
                z=np.random.default_rng([273120,rep]).standard_normal(x.shape)
                y=x+unit[:,None]*(z if n=='W' else filt(z,np.sqrt(spec)))
                assert sha_bytes(y)==hs[rep,db,n]
                for name,ff,force,which,idx,refs in panel:
                    assert np.all(idx>0) and np.all(idx<1024)
                    signal=np.fft.rfft(x[which],norm='ortho')[:,idx]
                    noise=np.fft.rfft((y-x)[which],norm='ortho')[:,idx]
                    g=20*np.log10(np.linalg.norm(signal)/np.linalg.norm(noise))
                    h=20*np.log10(np.linalg.norm(signal/force)/np.linalg.norm(noise/force))
                    a=2*spec[idx].sum()/2048
                    b=2*np.sum(abs(signal)**2)/np.sum((x[which]-x[which].mean(1,keepdims=True))**2)
                    ls.append(dict(rep=rep,db=db,n=n,group=name,power_fraction=a,signal_fraction=b,
                                   band_db=g,frf_db=h,expected_ratio_db=db+10*np.log10(b/a)))
            samples+=ls
            av.append(dict(db=db,n=n,**{key:np.mean([r[key] for r in ls]) for key in
                ('power_fraction','signal_fraction','band_db','frf_db','expected_ratio_db')}))
    tab(d/'inband.csv',samples);tab(d/'average.csv',av)
    r=[t for t in sr if t['ref']=='other']
    same={k:sum(a[k] for a in r) for k in ('n','reported','hits','joint','extras')}
    same.update(joint_f1=2*same['joint']/(same['n']+same['reported']),mean_frf=np.mean([t['frf'] for t in r]))
    save(d/'baseline.json',same)

def contrasts(d):
    verify(out/'confirmation')
    log=[]
    for i in range(16):
        path=out/f'C{i:02d}';verify(path);log+=rows(path/'records.csv')
    white={(v['id'],v['rep']):v for v in log if v['spectrum']=='W' and v['method']=='U'}
    methods=['BS','U','P1','raw','Wiener','J','CE4','CE4cal']
    col=pool([r for r in log if r['spectrum']!='W' and r['method'] in methods],methods)
    for row in col:row['WU']=white[row['id'],str(row['db'])]
    methods.append('WU')
    gross=[];cs=[]
    strata={'all':col,'active':[t for t in col if t['active']]}
    for i in range(1,5):strata['tier'+str(i)]=[t for t in col if int(t['st'])==i]
    for db in [0,5]:strata[str(db)+'dB']=[t for t in col if t['db']==db]
    for label,part in strata.items():
        for k in methods:
            rec=[r[k] for r in part]
            a={m:sum(int(r[m]) for r in rec) for m in
                ['n_eligible','reported','hits','mac80','extras','weak_eligible','weak_hit','strong_eligible','strong_hit']}
            den=a['n_eligible']+a['reported']
            a.update(micro=2*a['mac80']/den,macro_event=np.mean([float(r['shape_f1']) for r in rec]))
            gross.append(dict(group=label,method=k,n=len(rec),**a))
        h,_=paired(label,part,methods,{},273117,10000,alt={'BS_minus_'+k:{'BS':1,k:-1} for k in methods[1:]})
        cs.extend(r for r in h if r['method'].startswith('BS_minus_') and r['metric'] in
                  ('shape_f1','f1','extras','weak','strong','pairs','frf','nmse','snr'))
    tab(d/'totals.csv',gross);tab(d/'secondary.csv',cs)
if __name__=='__main__':
    d=out/'checks'
    measured(d);contrasts(d)
    write_ok(d,nfe=0,updates=0,observations_added=0,source=sha(root/'checks.py'),
        references={p:sha(out/p/'OK.json') for p in ['lab','figures','confirmation','robustness']})
