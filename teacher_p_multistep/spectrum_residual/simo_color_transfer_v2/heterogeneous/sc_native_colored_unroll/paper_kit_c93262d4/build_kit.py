"""Assemble only the allow-listed c93262d4 Git objects. No model or untracked input reads."""
import argparse
import csv
import hashlib
import json
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
import zipfile
from verify import BASE, PIN, RUN, MASTER, check, require

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[5]
WORKFLOW = '.github/workflows/closed-evidence-20270101.yml'
PROOF_ROOT = '03_Evidence/'
Z = 'validation_runs/v5c_closeout_20270101/'
V1 = 'validation_runs/v01_d38d028d_20261231/'
D = '01_Figures/'
METHODS = """
model.py synth_data.py train_full25k.py train_ablation.py
ablation3k/model.py ablation3k/synth_data.py ablation3k/losses.py
ABLATION3K_REPORT.md ABLATION3K_SEAL.json results/ablation3k_summary.csv
FULL25K_PLAN.md FULL25K_REPORT.md FULL25K_SEAL.json
results/full25k/training.json results/full25k_summary.csv results/full25k_intervals.csv
results/full25k_guard.csv results/full25k_appendix_R.csv
DIAG25K_REPORT.md DIAG25K_SEAL.json results/diag25k/protect_5db.csv results/diag25k/protect_guard.csv
eb_calib/eb_core.py eb_calib/EB_CALIB_REPORT.md eb_calib/EB_CALIB_SEAL.json
eb_calib/results/eb_5db.csv eb_calib/results/eb_guard.csv eb_calib/results/gamma_stats.json
eth_multi_sensor/ETH_INTAKE_AUDIT.md eth_multi_sensor/ETH_MULTI_SENSOR_REPORT.md
eth_multi_sensor/ETH_MULTI_SENSOR_SEAL.json eth_multi_sensor/results/eth_9hit_sensitivity.json
eth_multi_sensor/results/eth_native.csv eth_multi_sensor/results/eth_native_gamma.json
eth_multi_sensor/results/eth_keff_summary.csv eth_multi_sensor/results/eth_khit_curve.csv
eth_multi_sensor/results/data_manifest.json eth_multi_sensor/results/invariants_eth.json
eth_multi_sensor/results/ref_modal_audit.json eth_multi_sensor/results/schema_audit.json
""".split()
MAP = {
 'fig1_primary':'三工况、四个对照的主结果与逐项区间',
 'fig1_simultaneous':'W5 和 H10 的四项同时区间，主判据读取 sim_lo、sim_hi',
 'fig1_layouts':'16 个布置的配对点值，按 x 减 y 计算',
 'fig1_reference':'短长参考、主门与诊断门敏感性',
 'fig1_s1':'独立种子复验，仅作重复',
 'fig1_sensitivity':'噪声实现、逐一删布置、子集与锤序的敏感性',
 'fig2_PSD':'原生背景谱和倍率干预，区分 224 与 256 锤',
 'fig2_effective':'1.70 和 2.58 Hz 的实际有效谱、入口与保护',
 'fig2_simultaneous':'锤前谱 A、低频平铺 B 相对 S 的四列同时区间',
 'fig2_tracks':'去偏剔除与保留轨迹数',
 'fig2_transitions':'四主阶的命中转移与失配来源',
 'fig2_EB_Protect':'ETH 同批宽 EB 与 Protect 四分支增量',
 'fig3_target':'有目标检出、移除误报和净值',
 'fig3_noise':'纯噪声平均稳定根数、至少一根的比例',
 'fig3_intervals':'16 激励簇成对重抽，逐项区间',
 'fig4_fixed':'V1 固定参考极点的幅相误差',
 'fig4_secondary':'固定候选极点的事后读出诊断',
 'fig4_guard':'Q 主方法逐种子和评分均值共 120 项门禁',
 'fig4_four_branch':'Q 四分支、两种子的同批宽门禁',
 'fig4_Q_errors':'Q 直接、拟合、留出误差及峰顶与背景拆分',
 'fig4_x30':'Q 30 dB X 谱预测上界与删簇影响',
 'fig4_x30_partition':'Q 预测点差的分组贡献，不能加至区间上界',
 'fig4_T':'桁架未配频根的逐点机制分解',
 'fig4_F':'框架参考模态的未配频与低 MAC 拒判',
 'fig4_F_ledger':'框架 F1 的分子与分母贡献',
 'fig4_sites':'跨测点差异和删一敏感性',
 'fig4_six':'原六条判据，正余量表示有利，保留各自行的严格不等号'
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=REPO)


def load(rel):
    return git('cat-file','blob',PIN+':'+rel)


def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path,items):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)


def inventory():
    require(git('rev-parse',PIN).decode().strip()==PIN,'Unknown commit')
    require(sha(load(RUN+'/MASTER_SEAL.json'))==MASTER,'Unrecognized master')
    wf=load(WORKFLOW).decode()
    allowed=[line.strip()[1:] for line in wf.splitlines() if line.strip().startswith('/')]
    require(len(allowed)==13 and all(t.startswith((BASE+'/','.github/workflows/')) for t in allowed),'Allow list')
    roots=[BASE+'/'+p for p in METHODS]
    roots.append(posixpath.dirname(BASE)+'/sc_joint_ema/single.py')
    def index(paths):
        result={}
        for line in git('ls-tree','-r','-z',PIN,'--',*paths).split(b'\x00'):
            if not line:
                continue
            spec,path=line.decode().split('\t',1)
            mode,kind,oid=spec.split()
            require(mode in ('100644','100755') and kind=='blob' and
                    Path(path).suffix in {'.md','.csv','.json','.txt','.yml','.py'},path)
            require(any(path==a or (a.endswith('/') and path.startswith(a)) for a in paths),path)
            result[path]=oid
        return result
    proof=index(allowed)
    extra=index(roots)
    require(len(proof)==301 and set(extra)==set(roots) and not set(extra)&set(proof),'Incomplete kit')
    return proof,extra


def save_git_objects(root,catalog):
    proof,extra=inventory()
    proc=subprocess.Popen(['git','cat-file','--batch'],cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for path,oid in sorted({**proof,**extra}.items()):
            proc.stdin.write((oid+'\n').encode())
            proc.stdin.flush()
            got,kind,length=proc.stdout.readline().split()
            require(got.decode()==oid and kind==b'blob','Git object mismatch')
            b=proc.stdout.read(int(length))
            require(len(b)==int(length) and proc.stdout.read(1)==b'\n','Truncated blob')
            require(hashlib.sha1(b'blob '+length+b'\0'+b).hexdigest()==oid,path)
            src=path.removeprefix(BASE+'/')
            if path in proof:
                dest=PROOF_ROOT+src.replace('.github/workflows/','workflows/')
            else:
                dest='04_Methods/'+(src if path.startswith(BASE+'/') else 'sc_joint_ema/single.py')
            dst=root/dest
            require(not dst.exists(),dest)
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(b)
            catalog[dest]=dict(git_path=path,blob=oid)
            if path in proof:
                catalog[dest]['replay_as']=path
    finally:
        proc.stdin.close()
        require(proc.wait()==0,'Git batch read')
    archive=root/PROOF_ROOT
    for node in json.loads((archive/Z/'MASTER_SEAL.json').read_bytes())['nodes'].values():
        p=archive/'validation_runs'/node['run']
        require(sha((p/'SEAL.json').read_bytes())==node['seal_sha256'],'Seal')
        require(sha((p/node['decision_file']).read_bytes())==node['decision_sha256'],'Decision')
        for name,h in json.loads((p/'SEAL.json').read_bytes())['sha256'].items():
            require(sha((p/name).read_bytes())==h,name)


def prepare(root,catalog):
    out=root/D
    out.mkdir()
    z=root/PROOF_ROOT/Z
    fig=json.loads((z/'figure_sources.json').read_bytes())
    require(set(fig)=={x+'.csv' for x in MAP},'Figure index')
    catalog_rows=[]
    for key,name in MAP.items():
        f=key+'.csv'
        meta=fig[f]
        require(meta['sha256']==sha((z/f).read_bytes()),key)
        shutil.copyfile(z/f,out/f)
        catalog[D+f]=dict(copy_of=PROOF_ROOT+Z+f)
        r=rows(z/f)
        require(len(r)==meta['rows'],key)
        catalog_rows.append(dict(figure=key[3],filename=f,description=name,rows=len(r),columns=len(r[0]),
                   source=' | '.join(v['run']+'/'+v['file'] for v in meta['inputs'])))
    save_csv(out/'figure_index.csv',catalog_rows)
    for f in ['failure_atlas.csv','latency.csv','timings.csv','cost_ledger.csv','figure_sources.json']:
        shutil.copyfile(z/f,out/f)
        catalog[D+f]=dict(copy_of=PROOF_ROOT+Z+f)
    t=rows(root/PROOF_ROOT/V1/'results/intervals.csv')
    same=[a for a in t if a['gate']=='3' and a['reference']=='R4_short' and a['arm']=='B11.s0'
          and a['base']=='Raw' and a['input'] in ('native','fresh4_mean') and a['metric'] in ('f1','loh')]
    require(len(same)==4,'Same-hit panel')
    save_csv(out/'same_hit.csv',same)
    catalog[D+'same_hit.csv']=dict(filtered_from=PROOF_ROOT+V1+'results/intervals.csv')
    main=rows(out/'fig1_primary.csv')
    family=rows(out/'fig1_simultaneous.csv')
    table=[]
    for c in ('H5','W5','H10'):
        for base in ('Raw2','W-EBP','Wsingle','SC-Tune.s0'):
            r,=[x for x in main if x['condition']==c and x['baseline']==base]
            isjoint=base=='Raw2' and c!='H5'
            a=dict(condition=c,candidate=r['candidate'],baseline=base,gate=r['gate'],reference=r['reference'],
                   interval_type='simultaneous_4' if isjoint else 'pointwise')
            for metric in ('f1','loh'):
                pref=metric+'_'
                for col in ['candidate','baseline','delta']:
                    a[pref+col]=r[pref+col]
                if isjoint:
                    q,=[x for x in family if x['condition']==c and x['metric']==metric]
                    require(abs(float(q['delta'])-float(a[pref+'delta']))<1e-10,'Estimand')
                    a[pref+'lo'],a[pref+'hi']=q['sim_lo'],q['sim_hi']
                else:
                    a[pref+'lo'],a[pref+'hi']=r[pref+'lo'],r[pref+'hi']
            a.update(loh_relative_pct=r['loh_relative'],delta_J=r['J_delta'],delta_U=r['U_delta'],
                     engineering_pass=str(float(a['f1_lo'])>0 and float(a['loh_hi'])<0) if base=='Raw2' else '')
            table.append(a)
    require([r['engineering_pass'] for r in table if r['baseline']=='Raw2']==['True','True','False'],'Decision')
    save_csv(out/'paper_table.csv',table)
    catalog[D+'paper_table.csv']=dict(joined_from=['fig1_primary.csv','fig1_simultaneous.csv'])
    def relocate(m):
        rel=m.group(1)
        p=posixpath.normpath(PROOF_ROOT+Z+rel)
        require((root/p).is_file(),rel)
        return ']('+p+')'
    guide=(z/'PAPER_EVIDENCE_SUMMARY.md').read_text(encoding='utf-8')
    (root/'PAPER_EVIDENCE_SUMMARY.md').write_text(re.sub(r'\]\(([^)]+)\)',relocate,guide),encoding='utf-8',newline='\n')
    catalog['PAPER_EVIDENCE_SUMMARY.md']=dict(links_adjusted_from=PROOF_ROOT+Z+'PAPER_EVIDENCE_SUMMARY.md')
    shutil.copyfile(z/'MASTER_SEAL.json',root/'MASTER_SEAL.json')
    catalog['MASTER_SEAL.json']=dict(copy_of=PROOF_ROOT+Z+'MASTER_SEAL.json')
    for name in ['verify.py','draw.py','PAPER_OUTLINE.md','README.md']:
        shutil.copyfile(SRC/name,root/name)
    for p in [root/'PAPER_OUTLINE.md',root/'README.md']:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if not link.startswith(('https://','#')):
                require((root/link).exists() or link.startswith('02_Plots/'),link)


def export(root,path,catalog):
    payload={}
    for f in sorted(root.rglob('*')):
        if not f.is_file():
            continue
        name=f.relative_to(root).as_posix()
        require(f.suffix.lower() in {'.md','.csv','.txt','.py','.json','.yml','.xlsx','.pdf','.svg','.png'},name)
        require(not f.is_symlink() and f.stat().st_size>0,name)
        if f.suffix=='.pdf':
            require(name.startswith('02_Plots/'),'Only original plotted panels are permitted')
        b=f.read_bytes()
        payload[name]=dict(bytes=len(b),sha256=sha(b),**catalog.get(name,{}))
    manifest=dict(source_commit=PIN,source_master_sha256=MASTER,scope='Read-only summary tables and figure projections',
                  raw_measurements=False,weights=False,training_steps=0,model_calls=0,
                  third_specimen_sealed=True,third_specimen_accessed=False,files=payload)
    (root/'MANIFEST.json').write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode())
    check(root)
    with zipfile.ZipFile(path,mode='x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as archive:
        for name in [*payload,'MANIFEST.json']:
            rec=zipfile.ZipInfo('DENOISE/'+name,(2027,1,1,0,0,0))
            archive.writestr(rec,(root/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None and len(archive.namelist())==len(payload)+1,'Archive verification')
        for name,spec in payload.items():
            require(sha(archive.read('DENOISE/'+name))==spec['sha256'],name)
    h=sha(path.read_bytes())
    path.with_suffix('.zip.sha256').write_text(h+'  '+path.name+'\n',encoding='ascii',newline='\n')
    print('ZIP',len(payload)+1,'entries',path.stat().st_size,'bytes',h)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,help='Destination outside the repository')
    parser.add_argument('--xlsx',type=Path,help='Optional pre-verified human-readable companion')
    opt=parser.parse_args()
    folder=opt.directory.resolve()
    require(not folder.is_relative_to(REPO),'Keep output outside the repository')
    folder.mkdir(parents=True,exist_ok=True)
    root=folder/'DENOISE'
    output=folder/'DENOISE_paper_c93262d4.zip'
    require(not root.exists() and not output.exists(),'Use an unused destination')
    book={}
    root.mkdir()
    save_git_objects(root,book)
    prepare(root,book)
    if opt.xlsx:
        require(opt.xlsx.is_file() and opt.xlsx.suffix=='.xlsx','Spreadsheet path')
        with zipfile.ZipFile(opt.xlsx) as z:
            require(z.testzip() is None and 'xl/workbook.xml' in z.namelist(),'Workbook')
        shutil.copyfile(opt.xlsx,root/'论文数据速查.xlsx')
    subprocess.run([sys.executable,'-B',str(root/'draw.py'),str(root)],check=True)
    export(root,output,book)


if __name__=='__main__':
    main()
