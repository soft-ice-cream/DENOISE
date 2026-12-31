"""Provenance and inputs, without any denoiser calls or system identification."""
from boundary import (ROOT, RUN, V1, BASE, PLAN, ETH, DESIGN, CACHE, DATA, OLD, LIMITS,
                      APPROVAL, PIN, PREV, SCOPE, V1_SHA, save, table, packed, require,
                      rows, read, sha, match, verify_files, snapshot, gate)
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import os
import platform
import subprocess

DESIGN_HASHES = {
    'ROADMAP.md':'37dde3d24fb631040519072fdfb018f5b36b4d12523c61c1012acc5acb6d2841',
    'V3B.md':'ea4eb4a73486a83f39fd06455b6e719ce9bd441e14082b5fa97d2328ec4d17b2',
    'budget.csv':'4ae9e3e27ed062f4996b956fc571318bb4e123cc7c628f4619e429d4de36a22c'}
V1_EXPECTED = {'references':64,'fits':192,'free':192,'fixed':192}


def git(*args):
    return subprocess.check_output(['git', *args],cwd=ROOT,text=True,encoding='utf-8').strip()


def provenance():
    verify_files(DESIGN,DESIGN_HASHES)
    match(V1/'SEAL.json',V1_SHA)
    seal=read(V1/'SEAL.json')
    for path,pin in [(V1,PREV),(PLAN,PIN),(DESIGN,APPROVAL)]:
        rel=path.relative_to(ROOT).as_posix()
        require(git('rev-parse',pin+':'+rel)==git('rev-parse','HEAD:'+rel),('frozen tree',rel))
    verify_files(V1,seal['sha256'])
    verify_files(ROOT,seal['workflow_sha256'])
    require(seal['plan']==PIN and seal['training']==0 and not seal['third_specimen_accessed']
            and seal['third_specimen_sealed'] and seal['strict_single_channel']
            and seal['V1']['pLSCF']==31360 and not seal['V3_started'],'V1 scope')
    from integrity import verify_sources
    proof,eth,manifest=verify_sources()
    require(proof['matched_weights']==seal['weights'] and proof['seals_sha256']==seal['input_seals'],
            'inherited weight and input seals')
    V=read(V1/'run_manifest.json')
    for path,key in ((PLAN/'protocol.json','protocol_sha256'),(PLAN/'design/eth_splits.csv','split_sha256'),
                     (ETH/'results/hit_segmentation.csv','ledger_sha256')):
        match(path,V[key])
    env=dict(python=platform.python_version(),device='cpu',
             **{k:version(k) for k in ('numpy','pandas','scipy','torch')})
    require(env==seal['environment']['software']==eth['software'], ('frozen environment',env))
    cfg=read(PLAN/'protocol.json')['planned']['v3_counterfactuals']
    require(cfg['reference']=='R4_short' and cfg['K']==1 and cfg['B']['diagnostic_only'] and
            cfg['A']['disallow_long_reference'],'design constraints')
    budget=[r for r in rows(DESIGN/'budget.csv') if r['stage']=='V3b']
    require([sum(int(r[k]) for r in budget) for k in
             ('new_pLSCF','regular_LSFD','extra_fixed_LSFD_cap')]==list(LIMITS.values()),'budget')
    for k,v in manifest['downloads'].items():
        require(Path(k).name==k and (DATA/k).stat().st_size==v['bytes'],'download size')
        match(DATA/k,v['sha256'])
    require(len(manifest['impacts'])==32,'ETH panel')
    for i,g in enumerate(manifest['impacts'],1):
        names={f'LabStructure_DynamicTestData/Phase1of2_Impacts/Test-{i}'+s
               for s in ('.mat','_Impacts.txt')}
        require(i==g['test'] and set(g['files'])==names, ('Phase 1 allowlist',i))
        verify_files(DATA/'extracted',g['files'])
    print('Provenance: pinned plan, V1 and weights, 32 Phase 1 groups verified',flush=True)
    return dict(design=DESIGN_HASHES, v1_seal=V1_SHA, v1_commit=PREV, v1_members=len(seal['sha256']),
                protocol=V['protocol_sha256'],splits=V['split_sha256'],events=V['ledger_sha256'],
                verification=proof,external_files=64,source_archives=len(manifest['downloads']),
                software=env, threads={k:os.environ[k] for k in V['threads']}, cpu=platform.processor(),
                platform=platform.platform(),budget=LIMITS)


def old_cache():
    """Check every sealed shard, including checksum-only files excluded from scoring."""
    seal=read(V1/'SEAL.json')
    results={}
    short_index={}
    fits=read(V1/'results/fits.json')
    for kind,n in V1_EXPECTED.items():
        folder=OLD/kind
        if kind=='fits':
            check=seal['sha256']['results/fits.json']
            shards=[]
            for key,h in fits['manifest'].items():
                file=folder/(key+'.index.json')
                match(file,h)
                record=read(file)
                require(record['key']==key and record['version']==fits['version'],key)
                shards.append(record)
        else:
            check=seal['V1_external_manifests'][kind]
            match(folder/'manifest.json',check)
            shards=read(folder/'manifest.json')
        require(len(shards)==len(set(z['key'] for z in shards))==n, ('index membership',kind))
        seen=set()
        count=0
        for item in shards:
            key=item['key']
            require(read(folder/(key+'.index.json'))==item,('index mismatch',kind,key))
            require(item['files'] and not set(item['files']).intersection(seen),('duplicate file',key))
            verify_files(folder,item['files'])
            seen.update(item['files'])
            if key.endswith('_native') or key.endswith('_R4_short'):
                i=int(key[1:3])
                keep={k:v for k,v in item['files'].items() if
                      (kind=='fits' or 'R4_short' in k)}
                short_index.setdefault(i,{})[kind]=keep
                count+=len(keep)
        results[kind]=dict(index_sha256=check,shards=n,files=len(seen),eligible_files=count)
        print('V1 verified',kind,n,'shards',len(seen),'payloads',flush=True)
    require(set(short_index)==set(range(1,33)),'native shard availability')
    for i,items in short_index.items():
        require({k:len(v) for k,v in items.items()}==
                {'references':1,'fits':3,'fixed':1,'free':2},('native short inputs',i))
        require(all('long' not in k for z in items.values() for k in z),'long window in allowlist')
    return results, short_index


def inputs():
    import numpy as np
    from scipy.io import loadmat
    import d431 as d
    import eth_ref_check as ref
    from flight import roles
    roles_checked=roles()
    require(ref.FS==100 and ref.N==2048 and d.ALPHA==ref.WINDOWS['exp20'] and
            ref.ORDERS==list(range(8,41,2)),'ETH lock')
    distinct={(int(a),int(t),int(h)) for a,t,h in zip(d.IA,d.IS,d.IH)}
    require(len(distinct)==840 and len(d.D431)==280 and
            all(sum(t==j for _,t,_ in distinct)==105 for j in range(8)), 'role counts')
    target=np.flatnonzero((np.fft.rfftfreq(2048,1/100)>=.8)&(np.fft.rfftfreq(2048,1/100)<=10))
    src=np.flatnonzero((np.fft.rfftfreq(2048,1/100)>=20)&(np.fft.rfftfreq(2048,1/100)<=45))
    require(np.array_equal(src,np.arange(410,922)) and np.array_equal(target,np.arange(17,205)),'bins')
    folder=CACHE/'inputs'
    folder.mkdir(parents=True,exist_ok=True)
    replay={int(t['test']):t for t in read(V1/'results/noise_replay.json')['checks']}
    ledger=rows(ETH/'results/hit_segmentation.csv')
    events=[]
    tags=Counter()
    overlaps=[]
    versions={}
    hashes={}
    for i in d.TESTS:
        key=f'T{i:02}'
        info=d.LAYOUTS[i]
        reg=[r for r in ledger if int(r['test'])==i][:8]
        # Identical V1 centering, start and force. No long response or ninth hit retained.
        file=DATA/'extracted'/f'LabStructure_DynamicTestData/Phase1of2_Impacts/Test-{i}.mat'
        mat=loadmat(file)
        require(mat['Sample_rate'].item()==100 and len(reg)==8,('sample rate / registry',i))
        continuous=np.stack([mat['Data1_'+k][:,0] for k in [*'ABCDEF','HAMMER']])
        quiet=int(reg[0]['quiet_samples'])
        q=continuous[:,:quiet].copy()
        centered=continuous.copy()
        centered-=q.mean(1,keepdims=True)
        starts=[max(0,int(r['t0'])-4) for r in reg]
        x=np.stack([centered[:,s:s+2048] for s in starts])
        S=ref.ambient(q[:6])
        require(x.shape==(8,7,2048) and S.shape==(6,1025) and
                d.fingerprint(x,S)==replay[i]['native_hash'] and
                d.fingerprint(x[:,6])==replay[i]['hammer_hash'],('frozen waveform/PSD',i))
        full=np.broadcast_to(S,(8,6,1025)).copy()
        B=full.copy()
        B[:,:,target]=np.median(S[:,src],axis=-1)[None,:,None]
        other=np.ones(1025,bool)
        other[target]=False
        require(np.array_equal(B[...,other],full[...,other]) and
                np.all(B[...,17:205]==np.median(S[:,410:922],axis=-1)[None,:,None]),('flat bins',i))
        A=[]
        for j,r in enumerate(reg):
            left=right=overlap=0
            value=None
            stratum='first'
            if j:
                left,right=int(r['t0'])-532,int(r['t0'])-20
                require(0<=starts[j-1]+2048<=left<right<starts[j] and right-left==512,
                        ('causal short separation',i,j))
                overlap=max(0,min(right,starts[j-1]+8192)-left)
                overlaps.append(overlap)
                # The label is not used to construct any input.
                A.append(ref.ambient(continuous[:6,left:right]))
                value=float(reg[j-1]['tail_db'])
                require(np.isfinite(value),('tail label',i,j))
                stratum='low' if value< -3 else 'high' if value>3 else 'mid'
                tags[stratum]+=1
            events.append(dict(test=i,layout=info['layout'],axis=info['axis'],event=j+1,
                               tail_db=value,stratum=stratum,tail_source_event=j or None,t0=r['t0'],
                               left=left or None,right=right or None,long_overlap_points=overlap))
        A=np.stack(A)
        require(A.shape==(7,6,1025) and all(np.isfinite(a).all() and a.min()>0 for a in (A,S,B)),
                ('Welch values',i))
        from collections import OrderedDict
        vals=OrderedDict(S=full, half=.5*full, double=2*full, A=A, B=B)
        versions[key]={k:d.fingerprint(a) for k,a in vals.items()}
        path=folder/(key+'.npz')
        packed(path,raw=x,**vals)
        hashes[path.name]=sha(path)
    require(tags=={'low':79,'mid':57,'high':88} and sum(v>0 for v in overlaps)==35
            and max(overlaps)==190 and len(events)==256, ('strata',tags,overlaps))
    table(folder/'events.csv',events)
    hashes['events.csv']=sha(folder/'events.csv')
    return dict(roles=roles_checked,short_roles_per_hit=105,overlap_A_short=0,
                excluded_long_overlap=35,excluded_long_max_samples=190,tail_counts=tags,
                events=256, A=224,B=256, scope='R4_short only',spectra=versions,files=hashes)


def main():
    require(not (RUN/'run_manifest.json').exists() and not (CACHE/'inputs').exists(),'new V3b run required')
    source=provenance()
    cache,approved=old_cache()
    evidence=inputs()
    save(RUN/'run_manifest.json',dict(**SCOPE,approval=APPROVAL,plan=PIN,
         passed=True,model_calls=0,pLSCF=0,LSFD=0,identity=source,legacy=cache,old_inputs=approved,
         inputs=evidence,sources=snapshot(['boundary.py','prepare.py'])))
    print('V3b inputs locked, 224 causal, 256 flat. All models and fits untouched.',flush=True)


if __name__=='__main__':
    gate('V3b.identity_and_inputs',main)
