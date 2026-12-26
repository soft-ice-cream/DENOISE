"""Signed, same-job paired baseline, effect checks and gate decision before any tuning."""
from mg_tables import *
from mg_risks import summary
from mg_split import physical
def main(task,parts=None,name='Guard'):
    dest=OUT/task
    if parts is None:parts=PARTS
    hashes,led=ledger(parts,dest)
    print('validated',len(hashes),'blocks',led.scores.sum(),flush=True)
    u,s,b=collapse(dest,parts,led)
    orig=compare_old(s,dest)
    print('replayed',orig,flush=True)
    out=summary(u,b,dest,name)
    effects=physical(parts,dest)
    print(effects,flush=True)
    seal(dest,['PROTOCOL.md','GATES.md','mg_stats.py','mg_split.py','mg_tables.py','mg_risks.py'],
      inputs=hashes,updates=0,model=name,parents=len(led),scores=int(led.scores.sum()),reproduction=orig,
      effects=effects,checks=out['checks'],needs_head_trial=out['needs_head_trial'])
if __name__=='__main__':main(sys.argv[1])
