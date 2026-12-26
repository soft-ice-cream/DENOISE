"""All synthetic controls operate on two modeling hits. No validation-based path choice."""
from paths import *
from scipy.signal import find_peaks
from mg_local import combination
from mg_gate import local,trust,blend
import mg_extension as ext

def extended(net,z,d,views,active,raw,beta,s):
    for i in '01':
        s['Pre'+i]=combination(raw,s['Tune'+i],s['MC'],active)
    return ext.soften(net,z,d,views,active,raw,beta,s)

def constant(raw,v,b):
    diff=v-raw
    num=norm(blend(raw,v,b)-raw,axis=(1,2))
    den=norm(diff,axis=(1,2))
    coef=np.divide(num,den,out=np.zeros_like(den),where=den>0)
    assert np.max(coef)<1+1e-10
    z=raw+coef[:,None,None]*diff
    np.testing.assert_allclose(norm(z-raw,axis=(1,2)),num,atol=1e-10,rtol=1e-8)
    return z

def gates(q,F,H,sig,bins,shape,jobs):
    raw=sig['raw']
    r=np.stack([local(y,k) for y,k in jobs])
    b=trust(r)
    snr=10*np.log10(np.maximum(r,1e-15))
    energies={}
    for i in '01':
        for a,c in [('Dead','Guard'),('Pre','Tune')]:
            u=sig[a+i]
            np.testing.assert_allclose(blend(raw,u,b),sig[c+i],atol=1e-11,rtol=1e-10)
            sig['Flat'+c+i]=constant(raw,u,b)
            d=np.sum(abs(np.fft.rfft(u-raw,norm='ortho'))**2,axis=1)
            energies[c+i]=d.reshape(*shape[:2],-1)[...,bins]
    return [x.reshape(*shape[:2],-1)[...,bins] for x in (snr,b,abs(np.gradient(b,axis=1)))],energies

def expose(t,ids,gate,energies):
    s,b,g=[v[:,ids] for v in gate]
    for i in '01':
        for left,right in [('Dead'+i,'Guard'+i),('Pre'+i,'Tune'+i)]:
            e=energies[right][:,ids]
            u=t.models[left][0];v=t.models[right][0]
            ix=alg.pair(u,v,t.tol)
            flat=t.models['Flat'+right][0]
            ixflat=alg.pair(u,flat,t.tol)
            idx=alg.pair(t.ref,u,t.tol);idy=alg.pair(t.ref,v,t.tol)
            ja=grade(t.ref,u,t.tol)[3];jb=grade(t.ref,v,t.tol)[3]
            def add(hz,kind,event,flatloss=None):
                loc=abs(t.f-hz)<=t.tol
                mask=(s[...,loc]>12)&(s[...,loc]<20)
                val=e[...,loc]
                t.book['gate'].append(dict(t.tag,method=right,hz=hz,kind=kind,event=event,
                    flatloss=flatloss,n=mask.size,exposure=mask.mean(),transition=mask.sum(),
                    below=(s[...,loc]<=12).sum(),above=(s[...,loc]>=20).sum(),grad=g[...,loc].mean(),
                    energy=val.sum(),removed=(val*(1-b[...,loc])**2).sum()))
            for j,m in enumerate(u):add(m['f'],'candidate','stable' if j in ix else 'lost',int(j not in ixflat))
            for j,m in enumerate(v):
                if j not in ix.values():add(m['f'],'candidate','added')
            for j,m in enumerate(t.ref):
                add(m['f'],'reference','lost' if j in ja-jb else 'added' if j in jb-ja else 'stable')

def grid(t):
    H=t.H
    raw=H['raw']
    arms=['MC','Wjoint','Tune0','Tune1','A0','A1']
    diffs={m:H[m]-raw for m in arms}
    sizes={m:norm(z) for m,z in diffs.items()}
    scale=min((s for s in sizes.values() if s>0),default=0.)
    for m in arms:
        prev=t.models['raw'][1]
        z=diffs[m]
        alphas=[.001,.003,.01,.03,.1,.3,1.] if m in ('MC','Tune0','Tune1') else [.01,.1,1.]
        for a in alphas:
            prev,row=t.evaluate(m,H[m] if a==1 else raw+a*z,'dose',a,previous=prev)
        if m.startswith('Tune'):
            u=H[m]
            tiny=np.nextafter(u.real,np.inf)+1j*np.nextafter(u.imag,np.inf)
            t.evaluate(m,tiny,'ulp',previous=prev)
        for a in [.01,1.]:
            mult=scale/sizes[m] if sizes[m] else 0.
            _,r=t.evaluate(m,raw+a*mult*z,'equal',a)
            r['scale']=mult
    for rep in range(8):
        key=[298011,int(t.tag['uid']),['Mx','X','R'].index(t.tag['spectrum']),'OV'.index(t.tag['batch']),rep]
        g=np.random.Generator(np.random.PCG64(key))
        p=np.exp(1j*g.uniform(0,2*np.pi,len(t.f)))
        for m in arms[:4]:
            z=diffs[m]
            for label,phase in [('common',p[0]),('iid',p)]:
                w=z*phase
                np.testing.assert_allclose(abs(w),abs(z),rtol=1e-12,atol=1e-14)
                # Gram matrices preserve the within-bin spatial relationships.
                np.testing.assert_allclose(np.einsum('acf,adf->cdf',w,w.conj()),np.einsum('acf,adf->cdf',z,z.conj()),rtol=1e-10,atol=1e-12*max(1,norm(z)**2))
                for a in [.01,1.]:
                    t.evaluate(m,raw+a*w,label,a,rep,detail=False)

def field(t,native,three,power):
    H=t.H
    for left,right in [('Wjoint','MC')]+[(a,b) for i in '01' for a,b in
          [('Wjoint','Tune'+i),('MC','A'+i),('A'+i,'Tune'+i)]]:
        prev=t.models[left][1]
        for a in [.25,.5,.75,1.]:
            h=H[left]+a*(H[right]-H[left]) if a<1 else H[right]
            prev,_=t.evaluate(right,h,'bridge' if a<1 else 'finish',a,origin=left,previous=prev)
    if t.tag['panel']!='T':return
    waves=dict(raw=H['raw'],MC=H['MC'],Wjoint=H['Wjoint'],A0=H['A0'],A1=H['A1'],
               Tune0=H['Tune0'],Tune1=H['Tune1'],two=native,three=three)
    curves={k:np.linalg.svd(h.transpose(2,1,0),compute_uv=False)[:,0] for k,h in waves.items()}
    for k,v in curves.items():t.store[f"{t.tag['case']}_{t.tag['holdout']}_sv_{k}"]=v
    peaks=find_peaks(20*np.log10(np.maximum(curves['raw'],1e-30)),prominence=3,wlen=17)[0]
    for name in ['Tune0','Tune1']:
        L=t.models[name][0]
        z,idx,mm,yes=grade(t.ref,L,t.tol)
        for j,m in enumerate(L):
            if j in idx.values():continue
            f=m['f'];sel=abs(t.f-f)<=t.tol
            peak=min(abs(t.f[peaks]-f),default=np.inf)
            t.book['locations'].append(dict(t.tag,method=name,j=j,hz=f,energy=power[sel].sum(),
                band=min(2,int(3*(f-t.f[0])/(t.f[-1]-t.f[0]))),peak=peak,
                near=int(peak<=t.tol),edge=int(min(f-t.f[0],t.f[-1]-f)<=t.tol),
                **{k:float(a[sel].max()) for k,a in curves.items()}))
