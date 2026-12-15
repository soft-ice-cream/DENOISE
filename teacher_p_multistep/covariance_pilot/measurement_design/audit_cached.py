"""Descriptive single-channel repeatability and sensor geometry audit. No new responses."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, io, csv, zipfile
import numpy as np

here = Path(__file__).resolve().parent
tables = here.parent/'modal_readout_pair/run01/TABLES.zip'
parents = here.parent/'run01/parents.json'
dest = here/'run01'
arms = ('clean','raw','P1','P4','C','perm','est')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name, rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    file=dest/name
    if file.exists():
        if file.read_text('utf8')!=buf.getvalue():raise ValueError('Frozen output differs: '+name)
    else:
        with file.open('x',encoding='utf8',newline='') as f:f.write(buf.getvalue())
def geometry():
    if not parents.exists():
        # Public checkout contains the derived, non-waveform geometry table.
        s=(dest/'GEOMETRY.csv').read_text('utf8')
        assert hashlib.sha256(s.encode('utf8')).hexdigest()=='3757c6fff98d3ab96391985faaf111b19020a819a48418356b6397800c611b0b'
        return list(csv.DictReader(io.StringIO(s)))
    assert digest(parents)=='16642508a23d82b6f0b032c6e075de189531d7a5dc4e837fb1ec1f3eff25788f'
    rows=[]
    for pid,p in sorted(json.loads(parents.read_text('utf8')).items()):
        if p['st']==5:continue
        m=p['conditions']['nominal']
        mass=np.array(m['mass'])
        n=len(mass)
        assert m['drive_dof']==n-1 and m['sensor_dof']==0 and m['hidden_index'] is None
        fd=np.asarray(m['fd_hz'])
        fn=np.asarray(p['f_hz'])
        z=np.asarray(p['zeta'])
        order=np.argsort(fn*np.sqrt(1-z*z))
        np.testing.assert_allclose(fd,(fn*np.sqrt(1-z*z))[order],rtol=1e-9)
        a=abs(np.asarray(m['shape_real'])+1j*np.asarray(m['shape_imag'])) / np.sqrt(mass)[:,None]
        np.testing.assert_allclose(a,abs(np.asarray(p['Q'])[:,order])/np.sqrt(mass)[:,None],atol=1e-9)
        peaks=np.asarray(m['isolated_h_peak'])
        for j in range(n):
            rows.append(dict(pid=pid,stratum=p['st'],mode=j,n=n,fd=fd[j],weak=int(peaks[j]<=.2*peaks.max()),
                             observed_abs=a[0,j],exciter_abs=a[-1,j],
                             second_over_original=a[1,j]/a[0,j] if n>=3 else '',
                             nearest_Hz=min(abs(np.delete(fd,j)-fd[j])) if n>1 else ''))
    save('GEOMETRY.csv',rows)
    return rows
def main():
    assert digest(tables)=='d7d25509e18b252e4207a80db3c68cd8acaf3f0f383492b8bbd78caf4115a819'
    dest.mkdir(exist_ok=True)
    g=geometry()
    assert len(g)==304
    calls={};summary=[];pairs=[];allsets=defaultdict(list)
    with zipfile.ZipFile(tables) as z, z.open('MATCHES.csv') as b:
        for r in csv.DictReader(io.TextIOWrapper(b,'utf8')):
            if r['group']!='main' or r['arm'] not in arms:continue
            key=r['arm'],r['reader'],r['pid'],r['spec'],int(r['rep'])
            assert key not in calls
            ids=set(int(k) for k in r['true_ids'].split('|') if k)
            assert len(ids)==int(r['hits']) and int(r['n_eligible'])==int(r['n_physical'])
            calls[key]=ids
            allsets[key[:3]].append(int(r['complete']))
    for a in arms:
        for reader in ('R00','R11'):
            c=Counter()
            for r in g:
                pid=r['pid'];j=int(r['mode']); st=int(r['stratum'])
                row=dict(arm=a,reader=reader,pid=pid,mode=j,st=st,weak=r['weak'])
                for spec in ('D-PSD','L-PSD'):
                    row[spec]=sum(j in calls[a,reader,pid,spec,b] for b in [0,1])
                hits=row['D-PSD']+row['L-PSD']
                c['hits']+=hits
                c[f'seen_{hits}']+=1
                for spec in ('D-PSD','L-PSD'):
                    c['both' if row[spec]==2 else 'once' if row[spec]==1 else 'neither']+=1
                pairs.append(row)
            full=[v for (b,rr,pid),v in allsets.items() if b==a and reader==rr]
            assert len(full)==64 and all(len(x)==4 for x in full)
            assert 2*c['both']+c['once']==c['hits']
            summary.append(dict(arm=a,reader=reader,**{k:c[k] for k in ['hits','both','once','neither','seen_0','seen_1','seen_2','seen_3','seen_4']},
                                full_records=sum(map(sum,full)),full_parents=sum(all(v) for v in full)))
    save('REPEATABILITY.csv',summary);save('BY_MODE.csv',pairs)
    summary11={r['arm']:r for r in summary if r['reader']=='R11'}
    assert summary11['C']['hits']==877 and summary11['P4']['hits']==859
    def counts(a):
        return {(r['pid'],r['mode']):r['D-PSD']+r['L-PSD'] for r in pairs if r['reader']=='R11' and r['arm']==a}
    b,c,clean=counts('P4'),counts('C'),counts('clean')
    info={(r['pid'],int(r['mode'])):r for r in g}
    assert len(b)==len(c)==len(info)==304
    missing=[]
    for k,r in info.items():
        if not c[k]:
            missing.append(dict(pid=k[0],mode=k[1],fd=r['fd'],weak=r['weak'],n=r['n'],second_over_original=r['second_over_original'],
                                clean=clean[k],P4=b[k],C=c[k]))
    save('MISSED_FOUR.csv',missing)
    print('Modes reported on every record by both P4 and C:',sum(c[k]==b[k]==4 for k in b))
    print('C misses, weak, with >=2x on DOF 1:',len(missing),sum(int(r['weak']) for r in missing),
          sum(float(r['second_over_original'] or 0)>=2 for r in missing))
    print('Frequencies and shapes checked against original modal basis' if parents.exists() else 'Using frozen geometry, no private inputs')
if __name__=='__main__':main()
