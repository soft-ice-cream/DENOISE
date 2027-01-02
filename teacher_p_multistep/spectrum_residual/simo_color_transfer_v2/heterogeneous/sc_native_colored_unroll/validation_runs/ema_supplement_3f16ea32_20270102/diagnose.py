"""Forensic replay of failed synthetic rows only. Does not release the gate."""
from pathlib import Path
import json
import numpy as np
import baselines as b
R=Path(__file__).resolve().parent
def pair(z):return [float(z.real),float(z.imag)]
def calculate():
    rng=np.random.default_rng(298021)
    t=np.arange(b.N)
    y=np.array([np.zeros(b.N),t==0,t==2047,np.cos(.431*t)*np.exp(-t/511),
                (np.cos(.3*t)+np.cos(.307*t))*np.exp(-t/700),rng.normal(size=b.N)])
    s=np.exp(rng.normal(size=(len(y),1025))*.5-2)
    k=-3.7
    def trace(x,v):
        d,g,e=b.noise(np.ascontiguousarray(v,dtype='<f8').tobytes(),512,100)
        yspec=b.analysis(x,512)
        keep=(abs(yspec)**2>d)|(d<=e)
        x1=b.first(x,d,e,512)
        z=b.analysis(x1,512)
        chain=[]
        out=b.second(z,g,e,chain)
        return dict(d=d,g=g,keep=keep,x1=x1,z=z,chain=np.array(chain),out=out,final=b.synth(out,512))
    rows=[]
    for i,(x,v) in enumerate(zip(y,s)):
        a=trace(x,v)
        p=trace(x*k,v*k*k)
        def rel(z):return float(abs(p[z]/k-a[z]).max()/max(1.e-300,abs(x).max()))
        rows.append(dict(index=i,first_error=rel('x1'),final_error=rel('final')))
        if i==3:
            diff=abs(p['out']/k-a['out'])
            j,h=np.unravel_index(diff.argmax(),diff.shape)
            def item(r,scale):
                z=r['z'][j,h]/scale
                return dict(z=pair(z),z_abs=float(abs(z)),phase_deg=float(np.angle(z,deg=True)),
                            d2=float(r['g'][j,h]/scale**2),prior=float(r['chain'][j,2,h]),
                            output=pair(r['out'][j,h]/scale),output_abs=float(abs(r['out'][j,h]/scale)))
            kept=[np.flatnonzero(row).tolist() for row in a['keep'][j-1:j+2]]
            # Periodic sine analysis/synthesis. w^2 has support 0, +/-1.
            # Each half-overlap is a half-period of +/- sin(2 pi n/L)/2.
            # For odd harmonic offsets except +/-1, both even geometric sums vanish.
            gaps=[int((h-u)%512) for v0 in kept[0] for u in (v0,-v0)]
            zero=(kept[2]==[] and all(o%2==1 and o not in (1,511) for o in gaps)
                  and all((h-u)%512 not in (0,1,511) for v0 in kept[1] for u in (v0,-v0)))
            detail=dict(frame=int(j),bin=int(h),hz=float(h*100/512),sample=int(abs(a['final']-p['final']/k).argmax()),
                   peak_second_spectral_change=float(diff.max()),active_bins_previous_current_next=kept,
                   support_identical=bool(np.array_equal(a['keep'],p['keep'])),previous_offsets_mod512=gaps,
                   exact_zero_by_window_support=zero,unscaled=item(a,1),scaled_divided_back=item(p,k),
                   per_frame_max=diff.max(1).tolist(),D1_max_change=float(abs(a['d']-p['d']/k**2).max()),
                   D2_max_change=float(abs(a['g']-p['g']/k**2).max()))
    return dict(kind='failure localization only',seed=298021,alpha=k,rows=rows,worst=detail,
                model_calls=0,training=0,pLSCF=0,LSFD=0,real_data_access=False)
if __name__=='__main__':
    print(json.dumps(calculate(),indent=2,allow_nan=False))
