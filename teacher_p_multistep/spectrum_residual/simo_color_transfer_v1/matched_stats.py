"""Summarize archived and noise-level matched records under the same reader."""
from crio import *
from compare import paired
from choose import pool
def main():
    d=out/'matched'
    z={};nfe=0;settings=[];log=[];old=[]
    origins=verify(out/'confirmation')['inputs']
    for i in range(8):
        tag=f'M{i:02d}';p=out/tag
        v=verify(p)
        assert v['teacher']==TEACHER and v['white_invariant'] and v['updates']==0
        assert v['source']==source('phaseB.md','physical.py','views.py','panel.py','calibrator.py','assemble.py','confirm.py','matched.py','matched.md','matched_stats.py')
        assert v['archived']=={f'C{k:02d}':origins[f'C{k:02d}'] for k in [2*i,2*i+1]}
        nfe+=v['nfe'];z[tag]=sha(p/'OK.json')
        settings+=rows(p/'exposure.csv')
        log+=rows(p/'records.csv')
    for tag in origins:
        assert origins[tag]==sha(out/tag/'OK.json')
        verify(out/tag);old+=rows(out/tag/'records.csv')
    assert len(log)==512*2*15 and len(settings)==3072
    def idx(v):return v['id'],v['rep'],v['spectrum'],v['method']
    orig={idx(r):r for r in old}
    new={idx(r):r for r in log}
    assert len(new)==len(log) and new.keys()<=orig.keys()
    scenes=[v for v in log if v['spectrum']!='W']
    names=['raw','U','Wiener','BS','CE4','J']
    col=pool(scenes,names)
    for t in col:
        p,db,s=t['id'],str(t['db']),t['noise']
        t.update({'full'+k:orig[p,db,s,k] for k in names})
        t.update({'W'+k:new[p,db,'W',k] for k in ['raw','U','Wiener']})
        t['fullWU']=orig[p,db,'W','U']
        t['inside']=min(int(t[k]['active']) for k in ['U','WU','fullU','fullWU'])
    methods=names+['Wraw','WU','WWiener','fullWU']+['full'+k for k in names]
    # All four coloured cells and both white cells must be in the nominal range.
    outside={a['id'] for a in col if not a['inside']}
    strata={'all':col,'active':[r for r in col if r['id'] not in outside]}
    for n in ['D','L']:strata[n]=[r for r in col if r['noise']==n]
    for db in [0,5]:strata[f'{db}dB']=[r for r in col if r['db']==db]
    for i in range(1,5):strata[f'tier{i}']=[r for r in col if int(r['st'])==i]
    table=[];lev=[];seed=273130
    dif={k+'_vs_'+ref:{k:1,ref:-1} for k in names for ref in ('WU','full'+k) if k!=ref}
    dif.update({'BS_vs_CE4':{'BS':1,'CE4':-1},'BS_vs_raw':{'BS':1,'raw':-1}})
    dif.update({k+'_net_vs_white':{k:1,'raw':-1,'WU':-1,'Wraw':1} for k in ['BS','U','CE4','J']})
    dif['BS_change_in_advantage']={'BS':1,'U':-1,'fullBS':-1,'fullU':1}
    for label,work in strata.items():
        rr,ps=paired(label,work,methods,{a:'U' for a in methods},seed,10000,alt=dif)
        table.extend(rr)
        if ps:tab(d/'parents.csv',ps)
    for n in 'WDL':
        for db in (0,5):
            g=[r for r in settings if r['n']==n and int(r['db'])==db]
            assert len(g)==512
            lev.append(dict(spectrum=n,db=db,**{s:np.mean([float(r[s]) for r in g]) for s in ('F','Q','old_band','new_band','new_full')}))
    tab(d/'statistics.csv',table);tab(d/'levels.csv',lev)
    tab(d/'focus.csv',[r for r in table if r['metric'] in ('shape_f1','f1','weak','strong','pairs','frf','extras','nmse','snr')])
    ref=[r for r in rows(out/'confirmation'/'focus.csv') if r['group']=='all' and r['method'] in names]
    diff=[abs(float(a['value'])-b['value']) for a in ref for b in table if b['group']=='all' and b['method']=='full'+a['method'] and b['metric']==a['metric']]
    assert len(diff)==len(ref) and max(diff)<1.e-10
    write_ok(d,updates=0,inputs=z,nfe=nfe,previous=sha(out/'confirmation'/'OK.json'),paired=512,
             always_active=512-len(outside),digest_checks=16*6,mean_reference_error=max(diff),seed=seed,source=sha(root/'matched_stats.py'))
if __name__=='__main__':main()
