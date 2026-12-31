"""Hierarchical V2b decisions with an independently bounded four-endpoint family."""
from v2score import *
from collections import defaultdict
from functools import lru_cache
from edge_stats import number
from reduce_groups import ci,ratio_ci

FIELDS=(*BASIC,*SHAPE)


def panels():
    data=read(A/'edges.json')
    need(data['passed'] and len(data['shards'])==384,'resolved shards')
    t=time.monotonic()
    values=defaultdict(list)
    chronology=defaultdict(list)
    for s in data['shards']:
        idx=s['id']
        need(s==lookup('edges',idx),'scored input')
        payload=read(CACHE/next(iter(s['files'])))
        for r in payload['records']:
            k=tuple(r[q] for q in ('condition','gate','reference','candidate','baseline'))
            values[k].append(r)
        for r in payload['temporal']:
            chronology[r['condition'],r['candidate'],r['block']].append(r)
        if idx==0:
            print('one reduction input',time.monotonic()-t)
    need(len(values)==168 and len(chronology)==48,'contrast sets')
    return values,chronology


def order(conditions):
    z=sorted(conditions,key=lambda r:(r['test'],r['realization']))
    need([(r['test'],r['realization']) for r in z]==[(i,n) for i in d.TESTS for n in range(1,5)],
         'test x innovation')
    return z


def extract(r):
    return {(k,s):np.array([q[s][k][0] for q in r],float).reshape(32,4)
            for k in FIELDS for s in ('x','y')}


def contrast(key,records):
    code,g,window,a,b=key
    tag=dict(condition=code,gate=g,reference=window,candidate=a,baseline=b)
    r=order(records)
    dat=extract(r)
    basic=dict(**tag,tier='diagnostic' if a in HYB else 1 if b=='Raw2' else 2,draws=4000,n_layouts=16,rotations=280,
               edges_per_test=1680,test_exposures=128,
               Cpair=sum(t['Cpair'] for t in r),Chit=sum(t['Chit'] for t in r),
               common_ratios=sum(t['ratios'] for t in r))
    means=[]
    support=[]
    for j in range(16):
        means.append(dict(**tag,layout=f'L{j+1:02}'))
    for k in FIELDS:
        x,y=(dat[k,q].mean(axis=1) for q in ('x','y'))
        stats=ci(x,y)
        if k in BASIC:
            need(stats['draws']==4000 and stats['n_units']==16,'paired interval')
        for col in ('candidate','baseline','delta','lo','hi'):
            basic[k+'_'+col]=stats[col]
        if k=='loh':
            basic.update({'loh_'+t:v for t,v in ratio_ci(x,y).items()})
        for m,ax,ay in zip(means,x.reshape(16,2).mean(1),y.reshape(16,2).mean(1),strict=True):
            m[k+'_x']=number(ax)
            m[k+'_y']=number(ay)
        if k in SHAPE:
            support.append(dict(**tag,metric=k,valid_layouts=stats['n_units'],valid_tests=stats['n_tests'],
                   valid_draws=stats['draws'],edges=sum(q['x'][k][1] for q in r),
                   rotations=sum(q['x'][k][2] for q in r)))
    basic['pointwise_dual']=bool(basic['f1_lo']>0 and basic['loh_hi']<0)
    return basic,means,support


def family(vectors):
    matrix=[]
    for cond in CODES[1:]:
        for k in ('f1','loh'):
            dat=vectors[cond]
            x,y=(dat[k,q].reshape(16,8).mean(1) for q in ('x','y'))
            matrix.append(x-y)
    v=np.stack(matrix,axis=1)
    need(v.shape==(16,4) and np.isfinite(v).all(),'joint family')
    d0=v.mean(0)
    sims=v[BOOT].mean(1)
    sd=sims.std(axis=0,ddof=1)
    m=np.abs(sims-d0)
    crit=float(np.quantile(np.max(m/sd,axis=1),.95)) if np.all(sd>0) else None
    rows0=[]
    for j,cond in enumerate(CODES[1:]):
        for k,name in enumerate(('f1','loh')):
            a=2*j+k
            lo,hi=np.quantile(sims[:,a],[.025,.975])
            upper=d0[a]+crit*sd[a] if crit is not None else None
            lower=d0[a]-crit*sd[a] if crit is not None else None
            rows0.append(dict(condition=cond,metric=name,candidate='B11.s0',baseline='Raw2',gate=3,
                reference='R4_short',n=16,draws=4000,seed=298021,delta=d0[a],lo=lo,hi=hi,
                bootstrap_sd=sd[a],critical=crit,sim_lo=lower,sim_hi=upper,
                passed=bool(crit is not None and (lower>0 if k==0 else upper<0))))
    return rows0


def sensitivity(key,records,chronology):
    code,_,__,a,b=key
    dat=extract(order(records))
    output=[]
    for k in ('f1','loh'):
        x,y=dat[k,'x'],dat[k,'y']
        p=x.mean(1)
        q=y.mean(1)
        def append(case,label,z,ref,layout=True,count=None,nrot=None):
            t=ci(z,ref,layout=layout)
            need(t['draws']==4000,'sensitivity support')
            output.append(dict(condition=code,candidate=a,baseline=b,metric=k,selection=case,label=label,
                  unit='layout' if layout else 'test',edges_per_test=count,rotations_per_test=nrot,
                  positive_direction=bool(t['delta']>0 if k=='f1' else t['delta']<0),
                  **{('mean_'+i if i in ('candidate','baseline') else i):v for i,v in t.items()}))
        append('all16','all',p,q)
        append('all32','test',p,q,False)
        per=(x-y).mean(axis=0)
        worst=int(np.argmin(per) if k=='f1' else np.argmax(per))
        for r in range(4):
            append('realization',f'r{r+1}',x[:,r],y[:,r])
        append('worst_realization',f'r{worst+1}',x[:,worst],y[:,worst])
        for f,v,n,size in [('exact8','1','exact28',28),('prior_test','0','omit_prior29',29),
                           ('prior_layout','0','omit_layout13',26)]:
            idx=[i-1 for i in d.TESTS if d.LAYOUTS[i][f]==v]
            need(len(idx)==size,'sensitivity size')
            append(n,'subset',p[idx],q[idx],size==26)
        for i in range(16):
            sel=np.arange(32)//2!=i
            append('delete1',f'L{i+1:02}',p[sel],q[sel])
        for i in range(2):
            idx=np.arange(32)//16==i
            append('test_sequence','01-16' if i==0 else '17-32',p[idx],q[idx])
        if b=='Raw2':
            for name in TIME:
                rows0=order(chronology[code,a,name])
                avg=np.array([r[k] for r in rows0]).reshape(32,4).mean(1)
                append('hit_sequence',name,avg,np.zeros_like(avg),count=rows0[0]['edges'],nrot=rows0[0]['rotations'])
                output[-1]['mean_candidate']=None
                output[-1]['mean_baseline']=None
    return output


def verify_anchor(primary):
    old=rows(V/'primary.csv')
    errors={}
    for q in old:
        r,=[e for e in primary if e['condition']=='H5' and e['candidate']=='B11.s0' and
            e['baseline']==q['baseline'] and e['gate']==3 and e['reference']=='R4_short']
        for k in FIELDS:
            for t in ['candidate','baseline','delta','lo','hi']:
                key0=k+'_'+t
                if key0 not in q or not q[key0]:
                    continue
                v=abs(r[key0]-float(q[key0]))
                errors[key0]=max(v,errors.get(key0,0.))
        for key0 in ('loh_relative','loh_rel_lo','loh_rel_hi'):
            errors[key0]=max(errors.get(key0,0.),abs(r[key0]-float(q[key0])))
    need(len(old)==4 and len(errors)==58 and max(errors.values())<1e-8,'archived anchor',errors)
    return errors


def calculate():
    block,chrono=panels()
    primary,diag,lay,support,sen,tests=[],[],[],[],[],[]
    vectors={}
    for key0 in sorted(block):
        code,g,window,a,b=key0
        all_rows=block[key0]
        x,mu,den=contrast(key0,all_rows)
        support+=den
        lay+=mu
        if a in HYB:
            x['role']='secondary_post_V1_not_a_decision'
            diag.append(x)
        else:
            primary.append(x)
        if g==3 and window==WIN[0]:
            if a=='B11.s0' and b=='Raw2':
                vectors[code]=extract(order(all_rows))
            if a=='B11.s0' or (a=='B11.s1' and b=='Raw2'):
                sen+=sensitivity(key0,all_rows,chrono)
            for r in order(all_rows):
                tests.append(dict(**{k:r[k] for k in ('condition','test','layout','realization','candidate','baseline')},
                     **{k+'_'+j:r[j][k][0] for k in FIELDS for j in ('x','y')}))
    need(len(primary)==96 and len(diag)==72 and len(lay)==2688 and len(tests)==5376,'stats sizes')
    temporal=[r for k in sorted(chrono) for r in order(chrono[k])]
    need(len(temporal)==6144,'temporal pair counts')
    table(A/'time_pairs.csv',temporal)
    aligned=verify_anchor(primary)
    joint=family(vectors)
    for f,t in [('v2b_primary',primary),('decoupled_readout_diag',diag),('layout_pairs',lay),
                ('common_support',support),('v2c_sensitivity',sen),('test_pairs',tests),('v2b_simultaneous',joint)]:
        table(A/(f+'.csv'),t)
    return primary,diag,joint,sen,aligned


def pick(rows0,**kwargs):
    return [v for v in rows0 if all(v[k]==a for k,a in kwargs.items())]


def num(x,dp=3):
    return '缺失' if x is None else f'{x:+.{dp}f}'


def interval(r,k):
    prec=5 if k=='loh' else 3
    return ' '.join((num(r[k+'_delta'],prec),'['+num(r[k+'_lo'],prec)+', '+num(r[k+'_hi'],prec)+']'))


def verdict(primary,diag,family0,sen,aligned):
    result={k:all(r['passed'] for r in family0 if r['condition']==k) for k in CODES[1:]}
    expo=rows(A/'input_checks.csv')
    calibration={}
    for code in CODES[1:]:
        new=pick(expo,condition=code)
        total=len(new)*8*6
        n1=sum(int(t['gamma_one']) for t in new)
        n0=sum(int(t['gamma_zero']) for t in new)
        calibration[code]=dict(rows=total,unit=n1,bypass=n0,reduced=total-n1-n0,
             max_abs_snr_db_error=max(float(t['error']) for t in new))
    status={}
    shape={}
    summaries=[]
    for c in CODES:
        main=pick(primary,condition=c,gate=3,reference=WIN[0],candidate='B11.s0')
        target,=pick(main,baseline='Raw2')
        analytic,=pick(main,baseline='W-EBP')
        eng=target['pointwise_dual'] if c=='H5' else result[c]
        status[c]=dict(engineering=eng,relative_to_W_EBP_f1_supported=bool(analytic['f1_lo']>0),
                       independent_gain=bool(eng and analytic['f1_lo']>0),
                       vs_SC_Tune_interval=interval(pick(main,baseline='SC-Tune.s0')[0],'f1'))
        shape[c]=[dict(input=r['candidate'],**{k:r[k] for k in (
           'f1_delta','J_delta','loh_delta','mac_Cpair_delta','phase_common_delta','amp_common_delta')})
           for r in pick(diag,condition=c,gate=3,reference=WIN[0],baseline='B11.s0')]
        for metric in ('f1','loh'):
            p=pick(sen,condition=c,metric=metric,candidate='B11.s0',baseline='Raw2')
            worst=pick(p,selection='worst_realization')[0]
            leave=pick(p,selection='delete1')
            summaries.append(dict(condition=c,metric=metric,worst_rep=worst['label'],worst_delta=worst['delta'],
                leave1_low=min(r['delta'] for r in leave),leave1_high=max(r['delta'] for r in leave),
                non_beneficial=[r['selection']+'/'+r['label'] for r in p if not r['positive_direction']]))
    return dict(**SCOPE,stage='V2b/V2c',status='completed',count=COUNT,engineering=result,
             primary='B11.s0',baseline='Raw2',reference='R4_short',gate=3,seeds=FRESH,calibration=calibration,
             both_new_conditions_pass=all(result.values()),full_twelve_cell_claim=False,
             secondary_enters_decision=False,comparison_family=family0,levels=status,sensitivity=summaries,
             diagnostic_vs_b11=shape,archive_max_abs=max(aligned.values()),archive_differences=aligned,
             same_free_LOH=True,zero_new_reference_fits=True,seed1_reselection=False)


def report(primary,diag,family0,sen,d0):
    pos=[c for c,v in d0['engineering'].items() if v]
    t=['# V2b、V2c ｜单锤相对双锤的可复现边界',
       'W5 为 5 dB 白噪声，H10 为 10 dB 异构有色噪声，H5 为 V1 已封存的 5 dB 异构有色锚点。主方法固定 B11.s0，训练 0 步，未改权重。']
    if pos:
        t.append('在两项新增工况的四列同时区间中，**'+'、'.join(pos)+'** 同时满足 F1 下界为正、独立留锤 LOH 上界为负。结论仅覆盖列明条件。')
    else:
        t.append('两项新增工况均未同时满足 F1 与独立留锤 LOH 的同时区间要求。保留单项结果。')
    t.append('## 1　两个新增工况，共四列同时推断')
    tab=['| 工况 | 量 | 差 | 逐项 95% | 同时 95% | 通过 |','|---|---|---:|---:|---:|---|']
    for r in family0:
        tab.append(f"| {r['condition']} | {r['metric']} | {num(r['delta'],5)} | [{num(r['lo'],5)}, {num(r['hi'],5)}] | [{num(r['sim_lo'],5)}, {num(r['sim_hi'],5)}] | {'是' if r['passed'] else '否'} |")
    t.append('\n'.join(tab))
    t.append('F1 及其差值为百分数与百分点。LOH 为相对预测误差的算术差，负值有利。主张限定在这一件 ETH 框架、16 个布置和冻结评分链。没有检验全部 12 格或现场替代。')
    t.append('## 2　短参考 gate=3 的两层对照')
    tab=['| 工况 | 候选 | 对照 | ΔF1 pp [95%] | ΔLOH [95%] | LOH 相对变化 % | ΔJ | ΔU | Δ拒判 |',
         '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in pick(primary,gate=3,reference=WIN[0]):
        if r['candidate']!='B11.s0' and r['baseline']!='Raw2':
            continue
        tab.append(f"| {r['condition']} | {r['candidate']} | {r['baseline']} | {interval(r,'f1')} | {interval(r,'loh')} | {num(r['loh_relative'],2)} | {num(r['J_delta'])} | {num(r['U_delta'])} | {num(r['rejected_delta'])} |")
    t.append('\n'.join(tab))
    t.append('原 H5 的四行数值对照 V1 最大绝对偏差 %.3g。新增工况能否表述为方法增量，要同时满足第一层双端点判据及相对同保护 W-EBP 的 F1 逐项下界大于零。满足该条件的工况为 %s。仍须单独看相对 SC-Tune.s0 的区间。'%(d0['archive_max_abs'],'、'.join(c for c,v in d0['levels'].items() if v['independent_gain']) or '无'))
    t.append('### 双参考与门限')
    tab=['| 工况 | 参考 | gate | ΔF1 pp | ΔLOH | 共同命中阻尼差 pp | 共同相位差 ° | 共同幅比差 dB |','|---|---|---:|---:|---:|---:|---:|']
    for r in pick(primary,candidate='B11.s0',baseline='Raw2'):
        tab.append('| {condition} | {reference} | {gate} | '.format(**r)+' | '.join(interval(r,k) for k in ('f1','loh','dz_pp_Chit','phase_common','amp_common'))+' |')
    t.append('\n'.join(tab))
    t.append('长参考与 gate=4 只作敏感性。相同自由极点和独立留锤下，换参考的全部 LOH 逐字节相同。MAC 按共同配频参考计，幅相比限两侧共同有效的 C/A、D/B、E/A、F/B 复比。阻尼误差按共同命中阶的折内中位数。缺少有效比值时保留分母，见 [common_support.csv](common_support.csv)。')
    t.append('## 3　复本、布置与锤序')
    tab=['| 工况 | 量 | 最差实现 | 该实现差 | 删一最小 | 删一最大 | 方向不利或持平 |','|---|---|---:|---:|---:|---:|---|']
    for r in d0['sensitivity']:
        tab.append('| {condition} | {metric} | {worst_rep} | {worst_delta:+.5f} | {leave1_low:+.5f} | {leave1_high:+.5f} | '.format(**r)+('、'.join(r['non_beneficial']) or '无')+' |')
    t.append('\n'.join(tab))
    t.append('保留每个实现、16 次删布置、按 Test 核验的 28 个恰好八锤与去除历史 9、15、26 后的 29 组，以及剔除其整个布置 L05、L08、L13 后的 13 簇。锤序分两半统计拟合双锤同属早期或晚期、早打晚验与晚打早验，以及留出锤前后块。另外核对 Test 01–16 与 17–32。所有方向反转保留在[敏感性表](v2c_sensitivity.csv)。')
    t.append('## 4　V1 后机制诊断副表，独立于主裁决')
    tab=['| 工况 | 读出 | 对照 | ΔF1 pp | ΔJ | ΔLOH | 共同 MAC 差 | 共同相位差 ° | 共同幅比差 dB |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in pick(diag,reference=WIN[0],gate=3):
        tab.append('| {condition} | {candidate} | {baseline} | '.format(**r)+' | '.join(interval(r,k) for k in ('f1','J','loh','mac_Cpair','phase_common','amp_common'))+' |')
    t.append('\n'.join(tab))
    t.append('读出固定同锤 B11.s0 的极点和轨迹长度，在短窗 LSFD 中恢复原指数窗实部，分别使用 Raw1 或 Wsingle 的 H1 求留数。没有重启 pLSCF。改变留数能改变复比、MAC 和联合命中，不改变自由极点提名。该分析固定候选极点，与 V1 固定参考极点的估计对象不同。')
    t.append('## 5　设计和调用')
    t.append('复用 V1 全部 2,240 份 exp20 短参考和 2,240 份无窗长参考，以及 H5 的四个新实现缓存。W5 和 H10 采用登记的四个新键 2027010101–104，共用标准正态创新。每个事件的观测和四个独立安静窗按冻结生成器着色，L4 使用 single.scalar。力不变。单行推理在加窗前完成。')
    tab=['| 工况 | 原始锤 × 通道 × 实现 | γ = 0 | 0 < γ < 1 | γ = 1 | SNR 最大绝对偏差 dB |','|---|---:|---:|---:|---:|---:|']
    for c,r in d0['calibration'].items():
        tab.append(f"| {c} | {r['rows']} | {r['bypass']} | {r['reduced']} | {r['unit']} | {r['max_abs_snr_db_error']:.3g} |")
    t.append('\n'.join(tab))
    t.append('γ 统计只数独立输入行，不因多个方法、两种子或重复配对而加权。γ = 1 表示使用原估谱，γ = 0 表示波形直通。[输入明细](input_checks.csv)')
    t.append('每 Test 全部 280 轮换，每轮 6 条嵌套配对，先在轮换内、再按轮换、实现、方向与布置等权汇总。重抽单元为 16 个布置簇，同一组 4,000 个抽样索引，seed=298021。同时区间使用各列 Bootstrap 样本标准差与最大绝对标准化偏离的 95% 分位。s1 仅为重复。')
    t.append('K=1 六法新增 12,288 次 pLSCF，K=2 仅 Raw 新增 7,168 次，共 19,456 次。双门常规 LSFD 38,912 次，附加解耦 LSFD 12,288 次。无新增参考拟合，未访问封存试件。')
    t.append('[预登记](snapshot.json) · [主表](v2b_primary.csv) · [同时区间](v2b_simultaneous.csv) · [机制](decoupled_readout_diag.csv) · [裁决](decision.json) · [封存](SEAL.json)')
    return '\n\n'.join(t)+'\n'


def main():
    lock()
    role_check()
    pri,hyb,fam,sv,err=calculate()
    result=verdict(pri,hyb,fam,sv,err)
    save(A/'decision.json',result)
    write(A/'REPORT.md',report(pri,hyb,fam,sv,result).encode())
    from v2audit import verify
    verify(A)
    f=read(A/'fits.json')
    r=read(A/'readout.json')
    count=dict(K1=f['K1'],K2_Raw=f['K2_Raw'],pLSCF=f['pLSCF']+r['pLSCF'],regular_LSFD=f['LSFD'],
        diagnostic_LSFD=r['LSFD'],LSFD=f['LSFD']+r['LSFD'])
    finish('V2b/V2c',COUNT,count,dict(network=f['cost'],V1_same_inputs=sha(A/'inputs.json'),
           paired_bootstrap=sha_array(BOOT),same_LOH=True,anchored_error=max(err.values())))
    print(result['engineering'],fam)


if __name__=='__main__':
    gate('V2.reduce',main)
