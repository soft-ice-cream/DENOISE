"""Seal the six completed physical blocks, without waiting for numerical replay of Q. No labels tuned."""
import qe_tables as tables
tables.OUT=tables.ART/'qefield'
from qe_tables import *
import qe_triage
hashes={}
for name in PARTS[:6]:
    f=ART/name;z=read(f/'OK.json')
    assert z['part']==name and z['head']=='18365be051ed6d80d64186ca181138617fda6bb5' and z['updates']==0
    assert z['controls']==sha(ART/'qecontrol/OK.json')
    for k,h in z['files'].items():assert sha(f/k)==h
    for k,h in z['code'].items():assert sha(BASE/k)==h
    hashes[name]=sha(f/'OK.json')
s=load('scores','TF')
assert s.groupby('panel').uid.nunique().to_dict()==dict(F=16,T=6)
assert np.max(abs(s.f1-2*s.J/(s.P+s.R)))<1.e-10
c=['f1','P','R','J','paired','rejected','forecast','modal_frf','wave_nmse','err_energy','noise_energy']
u=expand(s,COMMON+UNITS,c)
v=u[(u.spectrum.isin(['Color','None','Real']))&u.method.isin(FINAL)&u.batch.isin(['OV','Z'])]
t=v.groupby(COMMON,as_index=False)[c].mean()
t['energy_ratio']=t.err_energy/t.noise_energy.replace(0,np.nan)
write('field_snapshot',t)
write('truss_sites',v[(v.panel=='T')&(v.db==5)&(v.cal.isin(['K','L4']))])
sh=qe_triage.split_truss()
qe_triage.audit_roots(sh)
save('OK.json',dict(head=os.environ['GITHUB_SHA'],part='qefield',updates=0,inputs=hashes,
     files={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['console.log','OK.json']},
     code={k:sha(BASE/k) for k in ['qe_field.py','qe_tables.py','qe_triage.py']}))
