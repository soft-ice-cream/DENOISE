"""One read of the public IPPT archive. Only matched force groups from M1..M6.
Transient checkouts only. Publish digests and derived metrics, not a replica of the dataset.
"""
from pathlib import Path
import os,hashlib,csv,json
import numpy as np
from scipy.signal import resample
import subprocess
import ippt_audit
import sys

def execute(stage):
    p=Path(os.environ['RUNNER_TEMP'])
    dest=Path(stage);dest.mkdir(exist_ok=False)
    loc=p/'original.7z'
    url='https://info.ippt.gov.pl/~ljank/benchmark/unmodified.7z'
    subprocess.run(['curl','--fail','--location','--retry','2','--max-time','260','-sS',url,'-o',str(loc)],check=True)
    digest=ippt_audit.sha(loc.read_bytes())
    assert digest=='6153ab27b2805c8852848bf2f52af37e6c6e5c9b094d0ebd13aadb8759aadd0f'
    subprocess.run(['7z','x','-y',str(loc),'-o'+str(p/'unpacked')],check=True,capture_output=True)
    files={a.name:a for a in (p/'unpacked').rglob('*.txt')}
    table=Path('outputs/ippt/audit/paths.csv')
    with table.open() as f:meta={r['file']:r for r in csv.DictReader(f)}
    assert set(meta)==set(files) and len(meta)==1386
    used=set(); log=[]
    for q in range(1,7):
        names=[];acc=[];force=[];tags=[]
        for direction in 'XYZ':
            point=f'M{q}{direction}'
            for group,nodes in enumerate([['M'+str(i)+j for i in (1,2,3) for j in 'XYZ'],
                                     ['M'+str(i)+j for i in (4,5,6) for j in 'XYZ']+['S1Z','S2Z','S3Z']]):
                for rep in (1,2,3):
                    forces=[]
                    for node in nodes:
                        nm=f'{point}_{node}_Test_{rep}.txt';r=meta[nm]
                        assert nm not in used and ippt_audit.sha(files[nm].read_bytes())==r['sha']
                        used.add(nm)
                        F,Y=ippt_audit.load(files[nm])
                        assert ippt_audit.sha(F.tobytes())==r['force'] and ippt_audit.sha(Y.tobytes())==r['acc']
                        f=resample(F-F[:192].mean(),2048);y=resample(Y-Y[:192].mean(),2048)
                        hi=slice(40,301)
                        h=np.fft.rfft(Y)[hi]/np.fft.rfft(F)[hi]
                        r2=np.fft.rfft(y)[hi]/np.fft.rfft(f)[hi]
                        assert np.linalg.norm(h-r2)<=1.e-9*np.linalg.norm(h)
                        names.append(nm);acc.append(y);force.append(f);forces.append(r['force'])
                        tags.append(point+'g'+str(group+1)+'h'+str(rep))
                    assert len(set(forces))==1
                    log.append(dict(point=point,group=group+1,hit=rep,outputs=len(nodes),force=forces[0]))
        save=dest/f'position{q}.npz'
        np.savez_compressed(save,names=names,y=acc,f=force,tags=tags)
        print(q,len(acc),ippt_audit.sha(save.read_bytes()))
    assert len(used)==1134 and len(log)==len(set(r['force'] for r in log))==108
    md=dict(archive=digest,script=ippt_audit.sha(Path(__file__).read_bytes()),meta=ippt_audit.sha(table.read_bytes()),
          selected=len(used),records=log,output={p.name:ippt_audit.sha(p.read_bytes()) for p in dest.glob('*.npz')})
    (dest/'measured.json').write_text(json.dumps(md,indent=1))
if __name__=='__main__':execute(sys.argv[1])
