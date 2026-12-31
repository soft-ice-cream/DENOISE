"""Render the registered decision and the readable tables from signed reductions."""
from collections import defaultdict
from statistics import mean
from boundary import (RUN, APPROVAL, PIN, PREV, SCOPE, gate, require, rows, read, write,
                      save, checkpoint, verify_files)

TARGET = 'B11.s0'
METHODS = ('Raw','Wsingle','W-EBP','B01.s0','B11.s0','SC-Tune.s0')
STRATA = {'all':'合计','low':'< −3','mid':'[−3, +3]','high':'> +3'}
AXES = {'all':'合并','+x':'+x','+y':'+y'}
BANDS = ('1.70','2.58','4.17','6.30')
POP = 'H2-8'
D = {}


def take(tab, **where):
    return [r for r in D[tab] if all(r[k] == str(v) for k,v in where.items())]


def pick(tab, **where):
    a = take(tab, **where)
    require(len(a)==1, ('report key',tab,where,len(a)))
    return a[0]


def point(v, m=TARGET, g=3, pop=POP, t='all', a='all'):
    return pick({'A':'psd_tail','B':'psd_flat'}.get(v,'psd_stress'),variant=v,method=m,
                gate=g,population=pop,stratum=t,axis=a)


def interval(v,k,b='S',m=TARGET,pop=POP):
    return pick('intervals',variant=v,method=m,gate=3,population=pop,stratum='all',
                axis='all',base=b,metric=k)


def root(v,b):
    return pick('fixed_poles',variant=v,method=TARGET,population=POP,
                stratum='all',axis='all',base=b)


def center(v,c,b='S'):
    return pick('mode_transitions',variant=v,gate=3,method=TARGET,population=POP,
                stratum='all',axis='all',base=b,center=c)


def number(x, places=3, sign=False):
    if x is None or x=='':
        return '—'
    return format(float(x), ('+' if sign else '')+'.'+str(places)+'f').replace('-','−')


def values(r, spec):
    return [number(r[k.strip('+')], p, k.startswith('+')) for k,p in spec]


def ci(r, p, prefix=''):
    return '['+number(r[prefix+'lo'],p)+', '+number(r[prefix+'hi'],p)+']'


def md(head, entries):
    lines = ['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']
    for entry in entries:
        require(len(entry)==len(head), ('report columns',head,entry))
        lines.append('| '+' | '.join(map(str,entry))+' |')
    return '\n'.join(lines)


def contrasts():
    out = []
    for v in ('A','B'):
        for metric in ('f1','loh'):
            r = interval(v,metric)
            require(r['sim_status']=='ok', 'simultaneous interval unavailable')
            out.append(dict(variant=v,metric=metric,unit='pp' if metric=='f1' else 'relative_FRF',
                worst_layout=r['worst_layout'], **{k:float(r[k]) for k in
                ('candidate','baseline','delta','lo','hi','sim_lo','sim_hi','bootstrap_sd',
                 'worst_delta','loo_min','loo_max')}))
    return out


def crosswalk():
    out = []
    for v in ('A','B'):
        for c in BANDS:
            r = center(v,c)
            events = take('mode_events',variant=v,center=c)
            lost = [x for x in events if int(x['lost_from_s'])]
            joint = [x for x in lost if int(x['debiased_rejected']) and not int(x['in_band_g3'])]
            require(len(events)==224 and sum(int(x['lost_from_s']) for x in lost)==int(r['lost_from_s']),
                    ('mode count',v,c))
            out.append(dict(variant=v,center=c,loss_events=len(lost),coincident_events=len(joint),
                      lost_to_mac=sum(int(x['t12']) for x in lost),
                      **{k:int(r[k]) for k in ('raw_to_s_misses','rescued','lost_from_s')}))
    return out


def paired_support():
    samples = defaultdict(list)
    for r in take('test_pairs',variant='A',method=TARGET,gate=3):
        samples[int(r['test']),r['stratum']].append(
            [float(r[k])-float(r['s_'+k]) for k in ('f1','loh')])
    out = []
    for l,h in (('low','high'),('low','mid'),('mid','high')):
        for a in AXES:
            ids = [i for i in range(1,33) if (i,l) in samples and (i,h) in samples
                   and (a=='all' or a==('+x' if i%2 else '+y'))]
            worse = []
            for i in ids:
                dif = [mean(x[j] for x in samples[i,h])-mean(x[j] for x in samples[i,l])
                       for j in range(2)]
                if dif[0]<0 and dif[1]>0:
                    worse.append(i)
            out.append(dict(axis=a,lower=l,upper=h,tests=ids,worse_both=worse))
    return out


def adjudicate(red):
    family = contrasts()
    both = {v:all(x['sim_lo']>0 if x['metric']=='f1' else x['sim_hi']<0
                  for x in family if x['variant']==v) for v in ('A','B')}
    require(all(both.values())==red['simultaneous']['joint_improvement'],'joint rule')
    def snapshot(r, names):
        return {k:float(r[k]) for k in names.split()}
    def native(v,p):
        z = point(v,pop=p)
        return dict(variant=v,population=p,hits=int(z['n_events']),
                    **snapshot(z,'f1 loh s_f1 s_loh raw_f1 raw_loh d_s_f1 d_s_loh d_raw_f1 d_raw_loh J U mac gamma'),
                    residual={k:snapshot(interval(v,k,'Raw',pop=p),'delta lo hi') for k in ('f1','loh','U')})
    return dict(**SCOPE,approval=APPROVAL,plan=PIN,V1=PREV,approved_fixed=True,
                run=RUN.name,technical_gate='PASS',counts=red['counts'],V1_rerun=False,
                decision='B_ONLY_DIAGNOSTIC_KEEP_RAW',joint_improvement=all(both.values()),
                branch_improvement=both,method=TARGET,gate=3,diagnostic_gate=4,
                anchors='same-event same-method S and same-event Raw',
                family=dict(hits=224,roles_per_arm=23520,layouts=16,draws=red['draws'],
                            seed=red['seed'],confidence=.95,cutoff=red['simultaneous']['cutoff'],
                            order=red['simultaneous']['order'],columns=family),
                native=[native('A',POP),native('B',POP),native('B','H1-8')],
                tail=[dict(stratum=t,axis=a,n_events=int(r['n_events']),n_tests=int(r['n_tests']),
                           n_layouts=int(r['n_layouts']),**snapshot(r,'d_s_f1 d_s_loh mac gamma'))
                      for t in STRATA for a in AXES for r in [point('A',t=t,a=a)]],
                fixed=[dict(variant=v,base=b,**snapshot(root(v,b),'phase_delta phase_lo phase_hi amp_delta loh_delta loh_lo loh_hi'))
                       for v in ('A','B') for b in ('S','Raw')],
                stress=[dict(variant=v,method=m,**snapshot(point(v,m,pop='H1-8'),'d_s_f1 d_s_loh gamma'))
                        for v in ('half','double') for m in (TARGET,'B11.s1')],
                modes=crosswalk(),within_test_support=paired_support(),
                direct_low_high_contrast_estimable=False,causal_dose_established=False,
                native_noninferiority_established=False,deploy_change=False,
                interpretation='支持局部谱形敏感。A 加重损伤，B 仅诊断。保留 Raw，不能声称原生无损或残振因果已证实。',
                stop='WAIT_FOR_USER_REVIEW',next_stage_authorized=False)


def render(d):
    parts = []
    add = parts.append
    add("""# V3b ｜原生单锤的低阶损伤与背景谱

**裁决：仅 B 改善，四项联合改善未通过。原生场景保留 Raw。** 更换为逐锤因果谱 A 后，低阶漏检与独立留锤误差都增加。将模态频带人为平铺的 B 恢复了绝大多数原谱丢失的低阶命中，但相对同锤 Raw 仍有差距。B 仅为诊断反事实，禁止部署。技术检查通过，实验在此停止。

本轮只有 ETH 四层健康框架，原生 K=1。主结果为 B2-TimeOnly 第 25,000 步 EMA、s0、outZ、EB 与 Protect（B11.s0），gate=3。对照 S 取同通道首锤前 Welch 谱。A、B 与 S 对齐 Test、锤号、短参考及留出。F1 差用百分点，越高越好。LOH 是独立留锤相对 FRF 误差，差值为算术差，越低越好。区间只代表这一个结构的 16 个布置。

[签批方案](../../post_v1_roadmap_20261231/V3B.md) · [机器裁决](decision.json) · [区间](intervals.csv) · [固定根](fixed_poles.csv) · [证据索引](ARCHIVE.md) · [封存清单](SEAL.json)

## 1　同一批 224 锤，改谱有用吗

第 2–8 锤，224 个事件，每个方法每个 gate 共 23,520 个角色。A、B 各自减去同一方法原谱 S。表中最差布置按端点单独选取。删一范围依次去掉一个完整布置，检查结果是否由单个布置主导。""")
    f = d['family']['columns']
    tab = []
    for r in f:
        p=3 if r['metric']=='f1' else 6
        tab.append([r['variant'], 'ΔF1 (pp)' if p==3 else 'ΔLOH', number(r['delta'],p,True),
                    ci(r,p),ci(r,p,'sim_'),r['worst_layout']+' '+number(r['worst_delta'],p,True),
                    number(r['loo_min'],p)+' 至 '+number(r['loo_max'],p)])
    add(md(['分支','端点','差','逐项 95%','四列同时 95%','最差布置','删一范围'],tab))
    add("""A 的两项同时区间都落在恶化方向，B 的两项都落在改善方向。任删一个布置，四列点估计的符号均不变。事先约定 A、B 的 ΔF1 同时下界均须大于 0，ΔLOH 同时上界均须小于 0。四列共用 4,000 次布置簇配对抽样，seed=298021，固定标准差的最大绝对标准化统计量 95% 分位数为 2.310585。

### 与同锤 Raw 还差多少

表中 S 为原谱 B11.s0。最后三行含首锤，只比较 B、S 与 Raw。""")
    tab=[]
    for pop in (POP,'H1-8'):
        r = point('B',pop=pop)
        for label,prefix in [('Raw','raw_'),('S','s_')]+([('A','')] if pop==POP else [])+[('B','')]:
            z = point('A') if label=='A' else r
            tab.append([z['n_events'],label]+values(z,[(prefix+k,p) for k,p in
                        [('f1',3),('loh',6),('J',3),('U',3),('rejected',3),('mac',4)]])+
                       [number(float(z[prefix+k])-float(z['raw_'+k]),p,True) for k,p in [('f1',3),('loh',6)]])
    add(md(['锤','输入','F1 (%)','LOH','J','U','MAC 拒判','MAC','ΔF1 对 Raw','ΔLOH 对 Raw'],tab))
    add("""224 锤上 B 相对 Raw 的 F1 仍低 0.452 pp，逐项 95% 区间 [−0.861, −0.067]。多余未配对极点 U 增加 0.0666 [0.0181, 0.1170]。自由极点 LOH 差 +0.000129 [−0.000601, +0.000845]，跨零不能推出等效。B 的固定根相位误差也仍偏大。**没有形成原生无损结论。**

## 2　残振更重时，A 的损伤是否更大

按同一 Test 上一锤的 `tail_db` 分层，低于 −3 dB 记低层，−3 到 +3 dB 包括端点，高于 +3 dB 记高层。标签只参与统计。支持列为锤数 / Test 数 / 布置数，双向列为两方向都有该层数据的布置数。A 与 B 均减同锤 S。""")
    tab=[]
    for t in STRATA:
        for a in AXES:
            z=point('A',t=t,a=a)
            q=point('B',t=t,a=a)
            tab.append([STRATA[t],AXES[a],'/'.join(z[k] for k in ('n_events','n_tests','n_layouts')),
                        z['n_both'] if a=='all' else '—']+
                       values(z,[('f1',3),('loh',5),('mac',4),('gamma',4),('+d_s_f1',3),('+d_s_loh',5)])+
                       values(q,[('+d_s_f1',3),('+d_s_loh',5)]))
    add(md(['尾段 dB','方向','支持','双向','A F1 (%)','A LOH','A MAC','A γ','A ΔF1','A ΔLOH','B ΔF1','B ΔLOH'],tab))
    add("""**更静层没有改善。** A 在低、中、高层和各自的两个方向均为 F1 降、LOH 升。高层损伤最重，尤其 +y。低层到中层的 ΔF1 没有单调变差。高层 88 锤中 72 锤来自 +y，低层 79 锤中 54 锤来自 +x。每个布置内先平均可用方向，再平均布置。因此合并行可能落在两个方向的点估计范围外。

**无法识别同一 Test 内的低层对高层效应。** 没有一个 Test 同时包含低、高两层，[配对表](dose_pairs.csv)对此保留空值。下面仅作相邻层的描述性核对。计数为同一 Test 中从较低层到较高层，A 相对 S 的 ΔF1 变小且 ΔLOH 变大的 Test 数 / 两层皆有数据的 Test 数。分层不补齐布置，不追加检验。""")
    rows_out=[]
    for l,h in (('low','mid'),('mid','high'),('low','high')):
        q=[z for z in d['within_test_support'] if z['lower']==l and z['upper']==h]
        rows_out.append([STRATA[l]+' → '+STRATA[h]]+
                        [str(len(z['worse_both']))+'/'+str(len(z['tests'])) if z['tests'] else '不可估' for z in q])
    add(md(['较低层 → 较高层','合并','+x','+y'],rows_out))
    add("""在 +y 同时包含中、高层的四个 Test 中，四个都观察到损伤加重。这一组内现象值得记录，但短窗估谱方差、击次和布置仍可能共同影响结果。A 改变了估谱时段和可用长度，B 人为重写了谱形。两者都没有提供无残振真值。

## 3　前两阶发生了什么

### 命中转移

命中率按事件、Test、方向和布置分层等权。后四列是参考根与留出角色的重复计数。恢复指 Raw 命中而 S 丢失、改谱后重新命中。新增损失指 S 命中而改谱后未命中。缺阶参考不补根。""")
    tab=[]
    for c in (*BANDS,'all'):
        a,b=([center(v,c) for v in ('A','B')])
        tab.append([c,a['ref_instances'],number(center('A',c,'Raw')['base_hit_pct']),
                    number(a['base_hit_pct']),number(a['hit_pct']),number(b['hit_pct']),
                    a['raw_to_s_misses'],a['rescued']+' / '+b['rescued'],
                    a['lost_from_s']+' / '+b['lost_from_s'],
                    a['mac_rejected']+' / '+b['mac_rejected']])
    add(md(['Hz','有效机会','Raw %','S %','A %','B %','Raw→S 丢失','恢复 A / B','新增损失 A / B','全部拒判 A / B'],tab))
    add("""前两阶合计，B 恢复 8,619 / 8,724 个原谱丢失机会（98.80%），同时新增丢失 210 个。A 只恢复 3,063 个，新增丢失 14,046 个。1.70 Hz 的 23,520 个角色中 78 个没有对应参考根，按缺阶保留。同一参考对三个短留出复用，这些机会数不能当作独立样本。

### 新拟合的逐阶极点轨迹

每个频带各 224 × 17 个阶次。轨迹按曾进入中心 ±2 个频点的轨迹编号计数。去偏剔除表示加回指数窗衰减率后实部非负。末两列为触带轨迹最终保留数与最终仍在带内的极点数。""")
    tab=[]
    for c in BANDS:
        for v in ('A','B'):
            r=pick('pole_tracks',variant=v,method=TARGET,population=POP,stratum='all',axis='all',band=c)
            tab.append([c,v]+[r[k] for k in ('orders_empty','candidates','tracks','short_tracks',
                                              'debiased_rejected','dedup_merged','retained_g3','in_band_g3')])
    add(md(['Hz','谱','空阶','候选','轨迹','不足 3 阶','去偏剔除','合并','保留','带内'],tab))
    add("""1.70 Hz 候选总数接近，A 有 147 条轨迹被去偏剔除，B 有 9 条。逐锤联结[轨迹与配对](mode_events.csv)发现，A 相对 S 新增首阶损失的 97 锤、二阶损失的 37 锤，均有去偏剔除且没有对应带内最终根。两阶新增损失均为未配频，配频后因 MAC 拒判的新增损失为 0。两组锤可能重合。

这种共现把排查重点放在自由极点的稳定性和去偏筛选。它不能逐根证明某条被剔除轨迹就是真实模态。S 缺少同口径的历史中间轨迹，仅用 V1 保存的最终根与命中，不回填其淘汰原因。

## 4　有效谱、直通与固定根对照

有效谱比为每行带内平均功率除以同通道未校准 S，再分层平均。入口增益和保护权重 β 只统计实际进入相应模块的行。H₁ 列为对同锤 Raw 的绝对相位变化，不是真值误差。""")
    tab=[]
    for c in (*BANDS,'background'):
        for v in ('S','A','B'):
            r=pick('telemetry',variant=v,method=TARGET,population=POP,stratum='all',axis='all',band=c)
            tab.append([c,v]+values(r,[('input_over_S',5),('effective_over_S',5),('gain0',4),('beta',4),
                                        ('band_change_energy',6),('H1_abs_phase_deg',3),('H1_abs_amp_db',3)]))
    add(md(['Hz','谱','输入/S','有效/S','gain0','β','带内改动能量比','H₁ 相位 °','H₁ 幅值 dB'],tab))
    add("""每个分支有 1,344 条响应。S、A、B 的 γ 平均为 0.7933、0.9182、0.8866。γ=0 的直通行数分别为 28、0、8，γ=1 分别为 677、1,079、1,101。没有整锤六路全部直通。B 的恢复不能归因于更多 γ=0 旁路，低频 β 很小、gain0 接近 1，输出在模态带更接近 Raw。

A 的低阶有效谱相对原谱明显上升，但 1.70 Hz 平均入口增益也从 0.833 升至 0.916。数据不支持把整个损伤链简化成“有效谱升高必然压低平均入口增益”。均值也不能刻画每条响应在极窄峰附近的局部变化。

### 共同模态与固定根 LSFD

Cpair 保留两侧均配频的参考模态，包括 MAC 拒判。Chit 只计两侧均命中。差为改谱减对照，幅相列为复比绝对误差的差。""")
    tab=[]
    for v in ('A','B'):
        r=point(v)
        for b,p in [('S','s_'),('Raw','raw_')]:
            tab.append([v,b,r[p+'Cpair'],r[p+'Chit']]+
                       [number(r[p+k],4,True) for k in ('mac_Cpair_delta','mac_Chit_delta',
                        'phase_common_delta','phase_Chit_delta','amp_common_delta','amp_Chit_delta')])
    add(md(['谱','对照','Cpair','Chit','ΔMAC 配频','ΔMAC 命中','Δ相位配频 °','Δ相位命中 °','Δ幅值配频 dB','Δ幅值命中 dB'],tab))
    tab=[]
    for v in ('A','B'):
        for b in ('S','Raw'):
            r=root(v,b)
            tab.append([v,b,number(r['phase_delta'],3,True),ci(r,3,'phase_')]+
                       values(r,[('+amp_delta',3),('+fit_err_delta',6),('+native_err_delta',6),('+loh_delta',6)])+
                       [ci(r,6,'loh_'),number(interval(v,'loh',b)['delta'],6,True)])
    add(md(['谱','对照','固定 Δ相位 °','逐项 95%','Δ幅值 dB','Δ拟合','Δ原生重建','固定 ΔLOH','逐项 95%','自由 ΔLOH'],tab))
    add("""固定同一套短参考极点后，A 的相位误差反而比 S 减小 2.146°，固定根 ΔLOH 的逐项区间跨零。自由根 ΔLOH 却升至 +0.04556。这与低阶失配集中在自由极点辨识环节一致。固定根使用参考信息，只能诊断，不计新命中。B 相对 Raw 仍多出 0.818° 固定相位误差，固定 LOH 也略高。

## 5　其他方法、倍率与 gate=4

五个改谱方法在 224 锤上均呈 A 变差、B 改善的方向。证据指向共享输入谱形敏感，无法把效应单独归给 B2、EB 或 Protect。B01 只带 Protect，W-EBP 是 Wsingle+EB+Protect。""")
    tab=[]
    for m in METHODS:
        a,b=point('A',m),point('B',m)
        tab.append([m]+values(a,[('s_f1',3),('s_loh',5),('+d_s_f1',3),('+d_s_loh',5)])+
                   values(b,[('+d_s_f1',3),('+d_s_loh',5),('+d_raw_f1',3),('+d_raw_loh',5)]))
    add(md(['方法','S F1 %','S LOH','A ΔF1','A ΔLOH','B ΔF1','B ΔLOH','B−Raw F1','B−Raw LOH'],tab))
    tab=[]
    for m in (TARGET,'B11.s1'):
        for v,label in [('zero','0×'),('half','0.5×'),('S','1×'),('double','2×')]:
            r=point(v,m,pop='H1-8')
            tab.append([m,label]+values(r,[('f1',3),('loh',6),('gamma',4),('+d_s_f1',3),('+d_s_loh',6)])+
                       [ci(interval(v,k,'S',m,'H1-8'),p) for k,p in [('f1',3),('loh',6)]])
    add(md(['256 锤','倍率','F1 %','LOH','γ','ΔF1','ΔLOH','ΔF1 逐项 95%','ΔLOH 逐项 95%'],tab))
    add("""0× 逐行验证直通后复用 Raw，1× 复用 S。0.5× 在两种子上小幅改善，2× 没有稳定改善。倍率结果不用于在 ETH 选参。A、B 仅运行 s0，s1 只用于倍率对照。

**gate=4 单列诊断。** 同一 224 锤，A−S 为 −2.793 pp / +0.04663，B−S 为 +3.129 pp / −0.06039。方向与 gate=3 相同，未参与裁决。

## 6　执行与停止

- 全部 32 个 Test，每布置两个方向。每锤 6 路响应逐行 FP32，先处理无窗 2,048 点时序，后对力和响应同步 exp20，再按 100 Hz、0.8–20 Hz、8–40 偶数阶执行原 H₁、pLSCF 和 LSFD。仅用原生 R4_short 和短留出。每组 280 折未删折，单锤 35 套互斥参考 × 3 个留出，只记 105 项角色。
- A 为 `[t0−532, t0−20)` 的 512 点同通道 Welch，Hann 256、重叠 128。与上一锤短段重叠为 0。35 个窗会碰到上一锤长段，最长 190 点，均保留且不读取长段作参考或留出。B 将同通道 20–45 Hz（k=410…921）线性功率中位数写入 0.8–10 Hz（k=17…204），其余点不变。
- [输入核验](run_manifest.json)覆盖 V1 封存 89 项与库外 640 个分片的 2,176 个文件。历史长参考只核验哈希。两种子[不变量](flightcheck.json)均通过，缩放误差最大 5.34×10⁻⁷。3,072 条零谱控制原样直通，网络及 Protect 调用为零。
- 倍率、A、B 分别 1,024、1,120、1,280 次 pLSCF，常规 LSFD 各为两倍。固定根为 35,840、7,840、8,960 次。合计 **3,424 / 6,848 / 52,640**，只对改谱 B11 增算固定根。Raw、S 与固定对照复用 V1，未重跑 V1。
- `training=0`，未改权重、协议或既有封存。第三件未见实物保持封存且未访问。未启动 V5a、V3a、V3c、V4、V2b、V5c 或 Q/T/F。Ubuntu 仅独立复核轻量摘要、哈希与调用账。停止待审。

## 附表　A 六法完整分层

gate=3，按低、中、高层及两方向列出原值和相对各自 S 的差。合计行含全部 224 锤。— 表示该方法无 γ。组别支持数见第 2 节。gate=4 及相对 Raw 的每一格另见 [psd_tail.csv](psd_tail.csv)。B 同条件与全体见 [psd_flat.csv](psd_flat.csv)。""")
    for t in STRATA:
        add('### '+STRATA[t]+(' dB' if t!='all' else ''))
        tab=[]
        for a in AXES:
            for m in METHODS:
                z=point('A',m,t=t,a=a)
                tab.append([AXES[a],z['n_events'],m]+values(z,[('f1',3),('loh',5),('mac',4),('gamma',4),
                                                         ('+d_s_f1',3),('+d_s_loh',5),('+d_raw_f1',3),('+d_raw_loh',5)]))
        add(md(['方向','锤','方法','F1 %','LOH','MAC','γ','ΔF1 对 S','ΔLOH 对 S','ΔF1 对 Raw','ΔLOH 对 Raw'],tab))
    return '\n\n'.join(parts)+'\n'


def make():
    for k in ('psd_tail','psd_flat','psd_stress','intervals','fixed_poles','mode_transitions',
              'mode_events','test_pairs','pole_tracks','telemetry'):
        D[k]=rows(RUN/(k+'.csv'))
    decision=adjudicate(read(RUN/'reduction.json'))
    return decision,render(decision)


def main():
    for name in ('reduction','signals','audit'):
        z=checkpoint(name+'.json')
        verify_files(RUN,z['sha256' if name=='reduction' else 'files'])
    require(not (RUN/'decision.json').exists() and not (RUN/'REPORT.md').exists(),'already reported')
    decision, body = make()
    save(RUN/'decision.json',decision)
    write(RUN/'REPORT.md',body.encode('utf-8'))
    print(decision['decision'],decision['within_test_support'],len(body))


if __name__=='__main__':
    gate('V3b.report',main)
