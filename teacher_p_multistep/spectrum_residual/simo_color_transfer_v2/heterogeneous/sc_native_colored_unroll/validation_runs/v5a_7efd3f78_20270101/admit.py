"""Freeze the parent namespaces and history before any synthesis."""
from phasekit import *

SEED=2026123150
CAT=CACHE.parent/'v5a_prior_a5043724.json'
Q=H/'mc_pole_support/sources.json'
ID_FIELDS=('uid','group','force','eigen','shape','clean')
PINNED='a5043724f8796adb0becc81f9b74041f84c63c60'


def inventory():
    blob=CAT.read_bytes()
    need(git('rev-parse',V3+':'+rel(H/'mc_fidelity/artifacts/mftrain/cache.json'))==PINNED==
         hashlib.sha1(('blob '+str(len(blob))+'\0').encode()+blob).hexdigest(),'training roster')
    q=read(Q)['parents']
    t=read(CAT)
    need(len(q)==96 and len(t)==256 and {r['group'] for r in q}==set(range(80700,80712))
         and {r['group'] for r in t}==set(range(80400,80432)),'historical ID sets')
    return dict(Q=q,mf_train=t)


def main():
    need(not (A/'provenance.json').exists(),'single initialization')
    start=time.monotonic()
    proof=pin()
    old=inventory()
    save(A/'provenance.json',dict(**proof,prior_hash={'training_git_blob':PINNED,
         'training_sha256':sha(CAT),'Q_sha256':sha(Q)},prior_rows={n:len(v) for n,v in old.items()},
         parent_count=128,clusters=16,cells_per_cluster=8,root_seed=SEED,
         id_namespace='development only, force and structure seeds > 100000000, no acceptance by model score',
         B2_training='Independent dimensionless single-row generator. No 4x3 synchronized force or 12-DOF system ID.',
         history_seconds=time.monotonic()-start))
    print('Frozen anchors and registration PASS',proof['proof']['unique_inputs'],time.monotonic()-start)


if __name__=='__main__':
    gate('V5a.history',main)
