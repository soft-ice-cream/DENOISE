"""Compare drift and readout, using the same Gaussian innovations, fixed P1 initialization."""
from common import *
part=sys.argv[1]
dest=out/part
n=part[0];piece=int(part[1]);ix=np.arange(16*piece,16*piece+16)
mod,k,meta=init(n)
cost=Counter()
qc=testmath()
ps,B,err=template_bank()
x=generate(B)
v=out/n
q=np.load(chk(v/'mix.npz'))
assert np.allclose(x,q['x'],rtol=1e-9,atol=1e-11)
assert m.read(v/'OK.json')['sd']==meta['sd']
x=x[ix];t=k.min();sd=np.sqrt(t);H=1-t/k
eps=np.random.default_rng(271509).standard_normal((64,N))[ix]
y=x+filt(eps,np.sqrt(k))
def teacher(z,s,label):
    cost[label]+=len(z)
    return mod.predict(z,s).astype(float)
white=Oracle(B,np.full(1025,t))
color=Oracle(B,k)
exact,post,_=color(y,True)
init0=teacher(y,meta['sigma'],'center')
rr=[271510,1 if n=='D' else 2]
rng=np.random.default_rng(rr)
def innovation():return filt(rng.standard_normal((4,64,N))[:,ix],np.sqrt(H))
initial=y+filt(init0-y,H)+sd*innovation()
z0=initial.copy();z1=initial.copy()
r=np.exp(-.5)
sums={a:np.zeros_like(z0) for a in ['OO','OP','PO','PP']}
hist=[]
for i in range(48):
    a=white(z0.reshape(-1,N)).reshape(z0.shape)
    b=teacher(z1.reshape(-1,N),sd,'drift').reshape(z1.shape)
    if i>=24:
        sums['OO']+=a/24
        sums['PP']+=b/24
        sums['OP']+=teacher(z0.reshape(-1,N),sd,'readout').reshape(z0.shape)/24
        sums['PO']+=white(z1.reshape(-1,N)).reshape(z0.shape)/24
    hist.append(dict(step=i+1,OO=float(np.mean((a.mean(0)-exact)**2)),PP=float(np.mean((b.mean(0)-exact)**2)),
                     difference=float(np.mean((z0-z1)**2))))
    if i<47:
        inc=np.sqrt(t*(1-r*r))*innovation()
        z0=r*z0+(1-r)*(y+filt(a-y,H))+inc
        z1=r*z1+(1-r)*(y+filt(b-y,H))+inc
# Exact conditional iid reference, from X|Y then Z|Y,X. Does not use the actual X.
u=np.random.default_rng([271512,rr[1],piece])
many=np.tile(y,(96,1))
latent=color.draw(many,u)
zg=many+filt(latent-many,H)+sd*filt(u.normal(size=many.shape),np.sqrt(H))
iid=white(zg).reshape(96,len(x),N)
# conditional marginal white function error on independent exact auxiliary states
one=teacher(zg[:4*len(x)],sd,'exact_z_probe').reshape(4,len(x),N)
vals={k0:v0.mean(0) for k0,v0 in sums.items()}
vals.update(iid96=iid.mean(0),P1=init0,oracle=exact,raw=y)
rows=[]
for name,val in vals.items():
    d=val-exact
    score=filt(d,1/k)
    star=filt(exact-y,1/k)
    mm=dict(distance=band(d,d),mse=band(val-x,val-x),score=band(score,score),true_score=band(star,star))
    for j,row in enumerate(ix):
        for l,bandname in enumerate(bands):
            rows.append(dict(idx=int(row),template=int(row//4),st=ps[row//4]['stratum'],method=name,band=bandname,
                             **{key:v0[j,l] for key,v0 in mm.items()}))
# Alternative orders and interaction. Cross terms retained.
s=vals['OO']-exact
p=vals['PO']-vals['OO'];q=vals['PP']-vals['PO']
a=vals['OP']-vals['OO'];b=vals['PP']-vals['OP']
terms=dict(sampler=band(s,s),drift=band(p,p),readout=band(q,q),cross_sd=2*band(s,p),cross_sr=2*band(s,q),
           cross_dr=2*band(p,q),total=band(s+p+q,s+p+q),read_first=band(a,a),
           drift_after=band(b,b),interaction=band(q-a,q-a),probe=np.mean(band(one-iid[:4],one-iid[:4]),axis=0))
gap=abs(sum(terms[key] for key in list(terms)[:6])-band(vals['PP']-exact,vals['PP']-exact)).max()
assert gap<1e-10 and np.allclose(a+b,p+q)
dec=[]
for j,row in enumerate(ix):
    for l,bandname in enumerate(bands):
        dec.append(dict(idx=int(row),template=int(row//4),st=ps[row//4]['stratum'],band=bandname,maxprob=post[j].max(),
                    entropy=-post[j]@np.log(np.maximum(post[j],1e-300)),**{key:w[j,l] for key,w in terms.items()}))
np.savez_compressed(dest/'paths.npz',idx=ix,x=x,y=y,post=post,k=k,zinit=initial,**vals,
                    **{'chains_'+name:arr for name,arr in sums.items()})
m.table(dest/'scores.csv',rows);m.table(dest/'decomposition.csv',dec);m.table(dest/'trace.csv',hist)
finish(dest,mod,meta,cost,observations=271509,innovations=rr,iid=[271512,rr[1],piece],gap=gap,
    tests=qc,superposition=err,bank_hash=m.sha(v/'mix.npz'))
print('Finished',part,cost,gap)
