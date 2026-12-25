"""Check artifact identity and all recorded files before importing a completed matrix."""
from features_xh import *
import shutil
def checked(d):
    v=get(d/'OK.json')
    assert not v['updates']
    for f,h in v['files'].items():assert sha(d/f)==h,(d,f)
    for f,h in v['code'].items():assert sha(where/f)==h,(d,f)
    return v
def merge(prefix,job,run_id,commit):
    folder=Path(os.environ['RUNNER_TEMP'])/'prepared'
    assert len(list(folder.iterdir()))==6
    for i in range(6):
        name=prefix+f'{i:02d}';src=folder/f'simoc2-{job}-{name}'
        m=checked(src)
        assert set(m['files'])=={x.name for x in src.iterdir() if x.name not in ['OK.json','console.log']}
        assert m['teacher']=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
        assert m['heads']=='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
        assert (src/'source.txt').read_text().split()==[commit,run_id,commit]
        assert m['case']==['M1','M3','M4','M2-M5','M3-M4','M3-M5'][i]
        if prefix=='H':assert m['white_checked']==198 and max(m['errors'].values())<2e-6
        if prefix=='J':assert m['rows']==2400 and m['inputs']==1312
        assert not (D/name).exists()
        shutil.copytree(src,D/name)
        print(name,m['case'],sha(D/name/'OK.json'),round(m['seconds'],1))
if __name__=='__main__':merge(*sys.argv[1:])
