from core import *
from score import info_for
parents=read(out/'parents.json')
dest=out/'FRF'
dest.mkdir(exist_ok=True)
for file in sorted((out/'waves').glob('*.npz')):
    data=dict(np.load(file))
    info=[info_for(parents[json.loads(s)['pid']]['impulse']) for s in data['meta']]
    force=np.stack([v['spectrum'] for v in info])
    mask=np.stack([v['mask'] for v in info])
    z={arm:np.divide(np.fft.rfft(data[arm].astype(float)),force,where=mask,out=np.zeros_like(force)) for arm in data['arms']}
    np.savez(dest/file.name,force=force,valid=mask,**z)
print(len(list(dest.glob('*.npz'))))
