"""Post-seal verification, edge ledger and descriptive case selection. No root or model refits."""
from statistics_pair import *
import platform, scipy
examples=[('recover','dev-1-14','D-PSD',1),('unresolved','dev-1-06','L-PSD',1),
          ('close','dev-3-00','D-PSD',1),('negative','dev-5-00','D-PSD',0)]
def index(m):return m['pid'],m['spec'],int(m['rep'])
def summary():
    data=rows('MATCHES.csv')
    keys=['group','arm','pid','spec','rep']
    for ix,batch in group(data,keys).items():
        assert len(batch)==4
        sets=[]
        for x in batch:
            tp,fp,fn,total,n=map(int,(x[k] for k in ('hits','extras','fn','n_eligible','reported')))
            assert tp+fp==n and tp+fn==total
            s=set(x['true_ids'].split('|'))-{''}
            assert len(s)==tp
            for oldset in sets:
                assert len(s&oldset)+len(s-oldset)==tp and tp-len(oldset)==len(s-oldset)-len(oldset-s)
            sets.append(s)
    target={index(x):x for x in data if x['arm']=='C' and x['group']=='main' and x['reader']=='R00'}
    tr=[r for r in rows('REPORT_TRANSITIONS.csv') if r['arm']=='C' and r['reader']=='R11' and r['mode'] and r['mode'] not in target[index(r)]['true_ids'].split('|')]
    gains=Counter(total=len(tr))
    for r in tr:gains.update([r['kind']]);gains.update({k:int(float(r[k])>0) for k in ['B_local','B_full','B_local_rawfit','B_full_rawfit']});gains['repeat']+=bool(r['opposite_index'])
    save_table('GAIN_CHECK.csv',tr)
    detail=[]
    for (g,a,b),v in group(rows('DELETED.csv'),['group','arm','reader']).items():
        detail.append(dict(group=g,arm=a,reader=b,removed=len(v),matched=sum(bool(z['matched_before']) for z in v),reassigned=sum(int(z['reassigned']) for z in v),lost=sum(int(z['lost']) for z in v)))
    save_table('MERGE_CHECK.csv',detail)
    par=read(out/'parents.json')
    cat=read(work/'catalog.json')
    owners={m['uid']:m for m in cat if m['owner']}
    arms_by=defaultdict(set)
    for m in cat:
        if m['primary']:arms_by[m['uid']].add(m['arm'])
    info={k:sorted(par[m['pid']]['conditions']['nominal']['fd_hz']) for k,m in owners.items()}
    tally=defaultdict(Counter);near=[];focus=[];splits=[];reject=Counter()
    bl=read(run/'BLIND_SEAL.json')
    for t in bl['stats']:reject.update(t['rejected'])
    with (run/'EDGE_AUDIT.csv').open('w',newline='',encoding='utf8') as st:
        writer=None
        for f in selected():
            with gzip.open(work/('edges_'+f.stem+'.csv.gz'),'rt',encoding='utf8') as src:
                for row in csv.DictReader(src):
                    k=row['uid'];m=owners[k];c=float(row['center']);q=info[k]
                    dh=float(row['dh']);dr=float(row['dr'])
                    nbr=bool(row['neighbors_a'] or row['neighbors_b'])
                    split=nbr and dh>.15 and bool(row['cluster']) and float(row['cluster'])<=.15
                    close=any(b-a<=4 and max(abs(a-c),abs(b-c))<=3 for a,b in zip(q,q[1:]))
                    def status(dist,linked):return 'link' if int(linked) else ('distance' if dist>.15 else 'assignment')
                    row.update(original=status(dr,row['old']),revised=status(dh,row['new']),split=int(split),two_truth_in_window=int(close))
                    if writer is None:
                        writer=csv.DictWriter(st,fieldnames=list(row),lineterminator='\n');writer.writeheader()
                    writer.writerow(row)
                    for role in ['all_unique',*sorted(arms_by[k])]:
                        t=tally[role];t['eligible']+=1;t['fallback']+=int(row['fallback']);t['links_'+row['old']+row['new']]+=1
                        t['neighbor']+=nbr;t['split']+=split;t['co_long']+=int(row['both_long']);t['split_near']+=int(split and close)
                    if split:splits.append(row)
                    if 'C' in arms_by[k] and index(m)==examples[1][1:] and abs(c-99.0922)<1:focus.append(row)
    assert tally['all_unique']['eligible']==sum(x['edges'] for x in bl['stats'])
    save_table('SPLIT_EDGES.csv',splits or [dict(uid=None,split=None)])
    save_table('FOCUS_99.csv',focus)
    byuid=group(splits,['uid'])
    rec=[]
    for (pid,spec,rep),r in target.items():
        v=par[pid]['conditions']['nominal']
        j=next(t for t in data if t['group']=='main' and t['arm']=='C' and t['reader']=='R11' and index(t)==(pid,spec,rep))
        b0=next(t for t in data if t['group']=='main' and t['arm']=='P4' and t['reader']=='R00' and index(t)==(pid,spec,rep))
        b1=next(t for t in data if t['group']=='main' and t['arm']=='P4' and t['reader']=='R11' and index(t)==(pid,spec,rep))
        for i,hz in enumerate(v['fd_hz']):
            def yes(item):return int(str(i) in item['true_ids'].split('|'))
            ee=[x for x in byuid.get((j['uid'],),[]) if abs(float(x['center'])-hz)<=1]
            rec.append(dict(pid=pid,spec=spec,rep=rep,mode=i,hz=hz,P4_old=yes(b0),C_old=yes(r),P4_new=yes(b1),C_new=yes(j),
                split_edges=len(ee),distinct_transitions=len({x['a'].split(':')[0] for x in ee}),split_near=sum(x['two_truth_in_window'] for x in ee)))
    save_table('SPLIT_BY_MODE.csv',rec)
    b=read(run/'REPLAY.json')['shards']
    neg=[r for r in data if r['group']=='neg' and r['reader']=='R11']
    qa=dict(selected_shards=len(b),unique=len(owners),refit=sum(x['sk2'] for x in b),reused=sum(x['reuse'] for x in b),records=len(data),replay_abs_max=max(x['error'] for x in b),
        prefilter_rejects=reject,edge_counts=tally,added_true_C=gains,
        allband_negative_parents={a:len({r['pid'] for r in neg if r['arm']==a and int(r['extras'])}) for a in ['C','P4']},
        checks=['identity closure for every record and every reader pair','baseline lists and links','unchanged mse and frf','blind seal'],
        scripts={f.name:sha(f) for f in here.glob('*.py')},system=platform.system(),scipy=scipy.__version__)
    save(run/'VERIFICATION.json',qa)
    print(qa['edge_counts']['all_unique'],qa['edge_counts']['C'],gains,qa['allband_negative_parents'])
def figures():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    figdir=run/'FIGURES';figdir.mkdir(exist_ok=True)
    par=read(out/'parents.json');sealed=seal()
    sel={(*index(m),m['arm']):m for batch in sealed.values() for m in batch if index(m) in [r[1:] for r in examples] and m['db']=='10'}
    cat=read(work/'catalog.json');paths={m['uid']:out/'waves'/m['file'] for m in cat if m['owner']}
    titles={'clean':'干净响应','raw':'含噪响应','P4':'四步 P','C':'四步 P-C'}
    colors=['#243d59','#70828e','#00796c','#bf4e20']
    def finish(name):
        plt.tight_layout();plt.savefig(figdir/(name+'.png'),dpi=145,bbox_inches='tight');plt.close()
    case=[]
    for tag,pid,spec,rep in examples:
        m=sel[pid,spec,rep,'C'];meta=par[pid];info=info_for(meta['impulse']);mask=info['mask'];x=freq[mask]
        t=meta['conditions']['nominal'];true=t['fd_hz']
        with np.load(out/'waves'/m['file']) as inp:
            h={a:20*np.log10(np.maximum(abs(rd.conform(inp[a][m['i']],info)[mask]),1e-12)) for a in titles}
        lo=min(min(y) for y in h.values());hi=max(max(y) for y in h.values())
        label=f'{pid}    {spec}   10 dB    复本 {rep}'
        for (a,v),color in zip(h.items(),colors):
            fig,ax=plt.subplots(figsize=(9.2,3.3))
            ax.plot(x,v,c=color,lw=1);ax.set(xlim=(10,220),ylim=(lo-3,hi+3),ylabel='20 log10 |H|  (dB)',xlabel='频率 (Hz)')
            ax.set_title(titles[a]+'     '+label,loc='left');ax.grid(alpha=.16);finish(tag+'_'+a)
        fig,axs=plt.subplots(2,1,figsize=(9.4,5.8),sharex=True)
        for ax,a in zip(axs,['P4','C']):
            entry=sel[pid,spec,rep,a];u=entry['uid'];p=entry['blind']
            rr=read(roots_file(paths[u]))['data'][u]['roots']
            pts={ident(r):(proto(r)[0],r['order']) for r in rr}
            if pts:ax.scatter(*zip(*pts.values()),c='#cad3dc',s=7)
            for j,hz in enumerate(true):
                ax.axvline(hz,c='#986a39' if j==t.get('hidden_index') else '#405575',lw=.9,ls='--')
            for name,cc,s in [('R00','#2778b2',-0.32),('R11','#bc4423',.32)]:
                reports=[p[name[1]][j] for j in p[name]['use']]
                case.append(dict(example=tag,pid=pid,spec=spec,rep=rep,arm=a,reader=name,truth='|'.join(map(str,true)),hidden=t.get('hidden_index'),reports='|'.join(str(c['fd']) for c in reports)))
                for c in reports:
                    z=sorted((pts[k] for k in c['members'].split(',')),key=lambda v:v[1])
                    ax.plot([v[0] for v in z],[v[1]+s for v in z],'.-',c=cc,ms=4,lw=1)
                ax.plot([],[],'.-',c=cc,label=name)
            ax.set_ylabel(titles[a]+' / 拟合阶次');ax.legend(loc='upper right',ncol=2,fontsize=8)
            ax.set(xlim=(10,220),ylim=(0,41))
        axs[0].set_title(label+'    虚线为仿真频率，棕色为移除模态',loc='left');axs[1].set_xlabel('阻尼频率 (Hz)    两种读出的阶次略作上下错开')
        finish(tag+'_poles')
    save_table('CASES.csv',case)
    stats=read(run/'PAIRED.json')['main']
    names=['C/R11 - C/R00','P4/R11 - P4/R00','raw/R11 - raw/R00','C/R11 - P4/R11','C/R11 - perm/R11','C/R11 - P1/R11']
    labels=['P4-C 换读出','P4 换读出','原始信号换读出','P4-C 对 P4','P4-C 对错谱','P4-C 对 P1']
    fig,ax=plt.subplots(figsize=(8.5,3.9))
    for i,key0 in enumerate(names):
        z=stats[key0]['metrics']['f1'];a,b,c=[100*v for v in (z['delta'],*z['ci'])]
        ax.errorbar(a,5-i,xerr=[[a-b],[c-a]],fmt='o',color='#08786e' if i<3 else '#bd4b19',capsize=4)
        ax.text(3.05,5-i,f'{a:+.2f}  [{b:+.2f}, {c:+.2f}]',va='center',fontsize=9)
    ax.axvline(0,c='0.35',lw=.8);ax.axhline(2.5,color='0.85');ax.set_yticks(range(6),labels[::-1])
    ax.set(xlim=(-2.4,6.3),ylim=(-.65,5.65),xlabel='父均 F1 差值（百分点）');ax.set_xticks(range(-2,4))
    ax.set_title('更换读出与更换去噪方法的效果    64 个开发父，配对 95% 区间',loc='left')
    finish('effects')
if __name__=='__main__':
    summary();figures()
