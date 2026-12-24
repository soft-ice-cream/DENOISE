"""Recover archived per-shard precision without changing matched.py or its inference."""
import matched as task
from crio import *

def recover(begin,end,split):
    assert split==273103 and end==begin+16 and begin%16==0
    d=out/'replay';info=verify(d)
    assert info['source']==sha(root/'replay_check.py') and info['confirmation']==sha(out/'confirmation'/'OK.json')
    guide=verify(out/'confirmation')['inputs']
    data=[]
    for i in range(begin//8,end//8):
        tag=f'C{i:02d}'
        # Accept only replay states with the original geometry, first-channel, clean and all six noisy hashes.
        routes=[]
        for cpu in ['native','generic']:
            meta=read(d/(cpu+'.json'))
            record,=[a for a in meta['shards'] if a['tag']==tag]
            if not record['geometry_misses'] and not record['clean_misses'] and record['raw_matches']==6:
                routes.append(cpu)
        assert len(routes)==1
        cpu=routes[0]
        original=out/tag
        assert sha(original/'OK.json')==guide[tag]
        verify(original)
        ps=read(original/'parents.json')
        records=[z for z in rows(d/(cpu+'.csv')) if z['shard']==tag]
        assert len(records)==len(ps)==32
        with np.load(d/(cpu+'.npz')) as f:x=f[tag]
        ix=np.cumsum([0]+[len(p['nodes']) for p in ps])
        for p,j,k,t in zip(ps,ix,ix[1:],records):
            assert p['id']==t['id']
            assert all(int(t[key])==1 for key in ('geometry','clean','first_hash','attempts','impulse','nodes','order','draw'))
            assert all(float(v)==0 for key,v in t.items() if key.startswith('error_'))
            assert sha_bytes(x[j:k])==p['clean'] and sha_bytes(x[j])==p['first_hash']
            data.append((p,x[j:k]))
        print('Restored',tag,cpu,guide[tag],flush=True)
    data.sort(key=lambda q:(q[0]['stratum'],q[0]['draw']))
    seq=[p for p,x in data]
    values=np.vstack([x for p,x in data]).astype(float)
    return values,seq,np.cumsum([0]+[len(p['nodes']) for p in seq])
if __name__=='__main__':
    tag=sys.argv[1]
    task.new_panel=recover
    save(out/tag/'recovery.json',dict(replay=sha(out/'replay'/'OK.json'),recovery=sha(root/'matched_recovery.py')))
    task.main(tag)
