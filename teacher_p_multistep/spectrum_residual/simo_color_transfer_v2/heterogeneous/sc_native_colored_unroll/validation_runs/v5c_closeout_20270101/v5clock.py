"""Fresh serial CPU processes for same-machine latency and peak working set."""
import time
ENTER=time.perf_counter_ns()
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/'v5a_7efd3f78_20270101'))
from phasekit import *

import numpy as np
import eth_ref_check as ref
import platform
from collections import Counter

METHODS=['Raw','Wsingle','W-EBP','Init-EBP','SC-Tune.s0','B11.s0']
JOBS=[(name,n) for n in (1,6) for name in METHODS]+[('downstream',6),('Welch',6)]
WARM=5
REPEATS=50
ALPHA=float(np.log(10.)/20.48)
LIMITS=dict(pLSCF=55,LSFD=55,warmup_identifications=5,timed_identifications=50,
            timed_single=300,timed_six=300,timed_Welch=50)
HOST='closed-evidence-20270101.yml'


def memory():
    if os.name=='nt':
        import ctypes as C
        from ctypes import wintypes as w
        class Counters(C.Structure):
            _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(k,C.c_size_t) for k in
                ('peak','rss','pp','p','np','n','file','pf')]
        api=C.WinDLL('psapi')
        call=api.GetProcessMemoryInfo
        call.argtypes=[w.HANDLE,C.POINTER(Counters),w.DWORD]
        call.restype=w.BOOL
        t=Counters()
        t.cb=C.sizeof(t)
        need(call(w.HANDLE(-1),C.byref(t),t.cb) and t.peak>=t.rss>0,'working set')
        return float(t.rss/1e6),float(t.peak/1e6)
    import resource
    resident=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    return resident/1e6,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e6


def systems():
    from importlib.metadata import version
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    else:
        cpu=platform.processor()
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                text=True,timeout=15).strip()
    except (OSError,subprocess.SubprocessError):
        gpu='unavailable'
    return dict(cpu=cpu,logical_processors=os.cpu_count(),gpu=gpu,platform=platform.platform(),
          device='CPU',python=platform.python_version(),torch=version('torch'),numpy=version('numpy'),
          scipy=version('scipy'),threads=1,row_width=1,precision='frozen FP32 networks, input/PSD FP64')


def data():
    raw,q,_,_=ref.group(1)
    return raw[:1,:,:2048],ref.ambient(q),q


def model_for(name):
    if name in ('downstream','Welch','Raw'):
        return None
    import channel as ch
    thread_setup()
    if name=='SC-Tune.s0':
        sys.path.insert(1,str(P))
        from v3_channel import Restricted
        return Restricted()
    if name=='B11.s0':
        return ch.old.frozen.load(0)
    return None


def interface(name):
    if name in ('downstream','Welch','Raw'):
        return None
    import channel as ch
    return ch


def compute(name,y,s,q,raw,model,ch):
    t=time.perf_counter_ns
    eb=network=protection=other=0
    active=0
    start=t()
    if name=='Welch':
        ans=ref.ambient(q)
    elif name=='downstream':
        freq,z=ref.fft(raw,ALPHA)
        h=ref.h1(z[:,:6],z[:,6])
        other=t()-start
        _,ans=ref.identify(h,freq,ALPHA,(3,))[3]
    elif name=='Raw':
        ans=y.copy()
    else:
        ans=y.copy()
        for j in range(len(y)):
            a,b=y[j:j+1],s[j:j+1]
            if name=='Wsingle':
                ans[j]=ch._wiener(a,b)[0]
                continue
            if name=='SC-Tune.s0':
                ans[j]=model.tune0(a,b)[0]
                continue
            tick=t()
            gamma=ch.old.eb_core.gamma_calib(a,b)[0]
            se=gamma*b
            eb+=t()-tick
            if not gamma:
                continue
            active+=1
            tick=t()
            if name=='B11.s0':
                x=ch.old.eb_core.forward(model,a,se)
            elif name=='W-EBP':
                x=ch._wiener(a,se)
            else:
                x=ch._initial(a,se)
            network+=t()-tick
            tick=t()
            ans[j]=ch.old.single.protect(a,se,x)[0]
            protection+=t()-tick
    elapsed=t()-start
    return ans,dict(elapsed_ms=elapsed/1e6,EB_ms=eb/1e6,estimator_ms=network/1e6,protect_ms=protection/1e6,
         decomposition_overhead_ms=(elapsed-eb-network-protection)/1e6 if eb else 0.,
         FFT_H1_ms=other/1e6,pLSCF_LSFD_ms=(elapsed-other)/1e6 if name=='downstream' else 0.,
         EB_active=active)


def run_id(idx):
    z=lock()
    name,width=JOBS[idx]
    raw,spec,q=data()
    need(sha_array(raw)==z['raw'] and sha_array(spec)==z['psd'] and sha_array(q)==z['quiet'],
         'benchmark input identity',name,width)
    u=raw[0,:width].copy()
    v=spec[:width].copy()
    net=model_for(name)
    ch=interface(name)
    from threadpoolctl import threadpool_info
    threads=[t['num_threads'] for t in threadpool_info()]
    need(all(t==1 for t in threads),'library threads',threads)
    import contextlib
    if ch:
        ctx=ch.torch.inference_mode()
    else:
        ctx=contextlib.nullcontext()
    ref.CALLS.clear()
    baseline,_=memory()
    cold=(time.perf_counter_ns()-ENTER)/1e6
    rows0=[]
    first=None
    with ctx:
        for j in range(-WARM,REPEATS):
            a,stat=compute(name,u,v,q,raw,net,ch)
            need(np.isfinite(a).all() and stat['elapsed_ms']>0,'timing output')
            if first is None:
                first=sha_array(a)
                first_row=sha_array(a[0])
                first_ms=stat['elapsed_ms']
            need(sha_array(a)==first,'byte replay',name,j)
            if j>=0:
                rss,peak=memory()
                rows0.append(dict(method=name,width=width,rep=j,**stat,rss_MB=rss,peak_MB=peak))
    if name=='Welch':
        need(first==z['psd'],'Welch benchmark identity')
    calls=int(name=='downstream')*(WARM+REPEATS)
    need(ref.CALLS['pLSCF']==ref.CALLS['LSFD']==calls,'timing ledger')
    process_peak=memory()[1]
    process_seconds=(time.perf_counter_ns()-ENTER)/1e9
    response=None
    if name in METHODS and width==6:
        from d431 import fingerprint
        response=fingerprint(a)
        need(response==z['v1_response'][name],'timed six-channel identity with V1',name)
    p=CACHE/'timing'/(str(idx)+'.csv')
    table(p,rows0)
    commit_shard('timing',idx,[p],seconds=process_seconds,v1_response=response,
       method=name,width=width,first_warmup_ms=first_ms,setup_ms=cold,threads=threads,
       output=first,first_row=first_row,baseline_MB=baseline,peak_MB=process_peak,pLSCF=calls,LSFD=calls)


def job(idx):
    if lookup('timing',idx) is None:
        time_check()
        subprocess.run([sys.executable,'-B','-u',str(A/'v5clock.py'),'single',str(idx)],check=True,
                       timeout=min(300,remaining()-170))
    result=lookup('timing',idx)
    need(result and result['id']==idx,'timing restart')
    print(result['method'],result['width'],round(result['seconds'],3),'s',flush=True)
    return result


def admit():
    z=pin()
    need(not (A/'snapshot.json').exists(),'registration')
    save(A/'provenance.json',z)
    manifest=read(ETH/'results/data_manifest.json')['impacts'][0]
    need(manifest['test']==1,'timing input manifest')
    check(Path(os.environ['ETH_DATA_DIR']).resolve()/'extracted',manifest['files'])
    raw,s,q=data()
    original=read(V1C/'fits/T01_native.index.json')
    need(sha(V1C/'fits/T01_native.index.json')==read(V/'results/fits.json')['manifest']['T01_native'],
         'timing input')
    from d431 import fingerprint,ARMS
    check(V1C/'fits',original['files'])
    with np.load(V1C/'fits/T01_native.rows.npz',allow_pickle=False) as v1:
        h=v1['response_hash']
        need(h.shape==(14,8) and fingerprint(ARMS,h)==original['details']['audit']['outputs_hash'],
             'native observation receipts')
        expected={k:str(h[ARMS.index(k),0]) for k in METHODS}
    need(original['details']['audit']['native_data_hash']==fingerprint(ref.group(1)[0][:8,:,:2048]),
         'frozen waveform')
    jobs=np.random.default_rng(298021).permutation(len(JOBS)).tolist()
    save(A/'snapshot.json',dict(**SCOPE,stage='V5c',setup=systems(),count=LIMITS,
         cases=JOBS,order=jobs,warmups=WARM,timed=REPEATS,timing='per-process, serial jobs, monotonic_ns',
         input='ETH Phase 1 Test 01 impact 1, A or ABCDEF, causal pre-first Welch',
         raw=sha_array(raw),psd=sha_array(s),quiet=sha_array(q),v1_response=expected,
         v1_native_index=sha(V1C/'fits/T01_native.index.json'),code={n:sha(A/n) for n in ['v5clock.py','figpack.py','paper.py','master_audit.py','v5close.py','provenance.json']},
         dependencies={rel(k):sha(k) for k in [HOME/'phasekit.py',V/'d431.py',V/'channel.py',P/'v3_channel.py',
             ETH/'eth_ref_check.py',B/'eb_calib/eb_core.py',H/'sc_joint_ema/single.py',
             ROOT/'.github/workflows'/HOST]}))
    p=job(jobs[0])
    save(A/'flightcheck.json',dict(**SCOPE,passed=True,serial_only=True,one_case_counted=True,
         pilot=p,input_verified=True,scope=LIMITS,network_proof=sha(HOME/'flightcheck.json'),
         single_channel_recheck=sha(DIR/PHASES[2]/'flightcheck.json')))


def run():
    z=lock()
    pf=read(A/'flightcheck.json')
    need(pf['passed'] and pf['pilot']==lookup('timing',z['order'][0]),'timed pilot')
    results=[job(i) for i in z['order']]
    for m in METHODS:
        same=[q['first_row'] for q in results if q['method']==m]
        need(len(same)==2 and len(set(same))==1,'channel A changed with number of rows',m)
    merged=[]
    summary=[]
    for r in sorted(results,key=lambda j:j['id']):
        records=rows(CACHE/next(iter(r['files'])))
        need(len(records)==REPEATS and [int(v['rep']) for v in records]==list(range(REPEATS)),'clock rows')
        merged.extend(records)
        def q(k,p):
            return float(np.percentile([float(x[k]) for x in records],p))
        label=r['method']
        eb=label in ('W-EBP','B11.s0','Init-EBP')
        downstream=label=='downstream'
        summary.append(dict(method=label,width=r['width'],samples=REPEATS,setup_ms=r['setup_ms'],
          first_ms=r['first_warmup_ms'],p50_ms=q('elapsed_ms',50),p95_ms=q('elapsed_ms',95),
          max_ms=q('elapsed_ms',100),peak_RSS_MB=r['peak_MB'],before_MB=r['baseline_MB'],
          rows_s=1000*r['width']/q('elapsed_ms',50),EB_p50_ms=q('EB_ms',50) if eb else None,
          EB_p95_ms=q('EB_ms',95) if eb else None,estimator_p50_ms=q('estimator_ms',50) if eb else None,
          estimator_p95_ms=q('estimator_ms',95) if eb else None,
          protect_p50_ms=q('protect_ms',50) if eb else None,protect_p95_ms=q('protect_ms',95) if eb else None,
          active=int(records[0]['EB_active']) if eb else None,
          H1_p50_ms=q('FFT_H1_ms',50) if downstream else None,modal_p50_ms=q('pLSCF_LSFD_ms',50) if downstream else None))
    need(sum(r['pLSCF'] for r in results)==sum(r['LSFD'] for r in results)==55,'downstream')
    h,w=[next(r['p50_ms'] for r in summary if r['method']==m) for m in ('downstream','Welch')]
    for r in summary:
        whole=r['method'] in METHODS and r['width']==6
        val=r['p50_ms']
        r.update(p50_compute_sum_ms=(val+h) if whole else None,
                 pct_of_sum=100*val/(val+h) if whole else None,
                 pct_with_Welch=100*val/(val+h+(0 if r['method']=='Raw' else w)) if whole else None)
    table(A/'timings.csv',merged)
    table(A/'latency.csv',summary)
    observed=dict(pLSCF=sum(v['pLSCF'] for v in results),LSFD=sum(v['LSFD'] for v in results),
         warmup_identifications=WARM,timed_identifications=sum(r['method']=='downstream' for r in merged),
         timed_single=sum(int(r['width'])==1 for r in merged),
         timed_six=sum(int(r['width'])==6 and r['method'] in METHODS for r in merged),
         timed_Welch=sum(r['method']=='Welch' for r in merged))
    need(observed==LIMITS,'full timing budget',observed)
    response_rows={m:sum((WARM+REPEATS)*r['width'] for r in results if r['method']==m) for m in METHODS}
    active={m:sum((WARM+REPEATS)*r['active'] for r in summary if r['method']==m)
            for m in ('W-EBP','Init-EBP','B11.s0')}
    save(A/'timing.json',dict(**SCOPE,passed=True,shards=results,samples=len(merged),counts=observed,
         rows_per_method=response_rows,active_EB=active,first_row_byte_match=True,exact_v1_rows=36))
    print('verified',len(merged),'timed repetitions',LIMITS)


if __name__=='__main__':
    cmd=sys.argv[1]
    gate('V5c.'+cmd,{'admit':admit,'single':lambda:run_id(int(sys.argv[2])),'run':run}[cmd])
