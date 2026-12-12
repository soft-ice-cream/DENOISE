from collections import Counter

from attribution_io import *


def seal(d):
    # This is the actual build_data dependency chain. Do not call its generation CLI.
    sys.path.append(str(PILOT))
    import build_data
    source=build_data.SOURCE
    generator=Path(source.__file__).resolve()
    laws_code=PROJECT/'experiments/rb_dsm_target_trial_v1/trial_common.py'
    cfg_path=Path(source.CFG)
    pars=Path(read(cfg_path)['data']['parameters_path'])
    if not pars.is_absolute():
        pars=PROJECT/pars
    files=[PILOT/'build_data.py',generator,laws_code,cfg_path,pars,
           EX/'continuous_modal_local_v1/data_continuous.py',EX/'continuous_modal_broad_v1_controlled/data_law.py']
    spec=dict(state='PROTOCOL_AND_CANDIDATE_CLEAN_SEALED_NO_SCORE',target='PG_MECH_SINGLE_IMPULSE_ID_V1',
              target_measure='50/50 local/global exact source waveform law using new independent physical tuples',
              estimand='global scaled marginal score over PG_TEST finite uniform clean library; never conditioned on hidden K',
              parents=32,local=16,global_count=16,members_per_parent=4,parent_seed=2026113961,impulse_seed=2026113962,
              gain_seed=2026113963, future_noise_seed=2026113964,
              future_sigma=d['q']['sigma'].tolist(),future_parent_bootstrap_seed=2026113965,
              sampling='stratified independent parents, four independent conditional amplitudes each',nmembership=128,
              parent_weight=1/32,atom_weight=1/128,scale=.4650187711726629,N=2048,fs_hz=512,
              generator_hashes={p.relative_to(PROJECT).as_posix():sha(p) for p in files},
              prior_comparison='no new forward; no reference at PG queries; no reuse as tuning',
              unknown='external realistic deployment distribution not specified')
    save('configs/PG_CONFIRMATION_LOCK.json',spec)
    law=source.Law()
    r=np.random.default_rng(spec['parent_seed'])
    theta=law.theta(r,spec['parents'])
    h,modal=law.h(theta,r)
    J=np.asarray(source.drawJ(np.random.default_rng(spec['impulse_seed']),spec['nmembership'])).reshape(32,4)
    gr=np.random.default_rng(spec['gain_seed'])
    boost=gr.random(J.shape)<.25
    gain=np.where(boost,np.exp(gr.uniform(np.log(.125),np.log(8.),J.shape)),1.)
    wave=(h[:,None,:]*(J*gain)[:,:,None]/spec['scale']).astype(np.float32)
    assert float(build_data.SCALE)==spec['scale'] and np.isfinite(wave).all()
    physical,clean_hist,family_examples=set(),set(),set()
    manifest=read(PILOT/'DATA/manifest.json')
    for split in manifest['sets']:
        path=PILOT/'DATA'/f'{split["name"]}.jsonl'
        assert sha(path)==split['metadata_sha256']
        for line in path.read_text(encoding='utf8').splitlines():
            m=json.loads(line)
            physical.add(identity(m['f_hz'],m['zeta'],m['Q']))
            clean_hist.add(m['clean_sha256'])
            if m['branch']=='local':family_examples.add(m['template_id'])
    rows=[]
    parent_keys=[]
    for i,(row,md) in enumerate(zip(theta,modal,strict=True)):
        f,z,phase=md['f'],md['zeta'],md['Q']
        key=identity(f,z,phase)
        parent_keys.append(key)
        family=int(row['latent']['anchor_template_id'])
        for k,w in enumerate(wave[i]):
            w_hash=digest(w)
            rows.append(dict(parent_id=f'pg-test-parent:{i:03d}',parent_sha256=key,sample_id=f'pg-test:{i:03d}-{k}',
                   branch=row['source'],template_family=family,shares_family_with_historical=family in family_examples,
                   m=len(f),f_hz=json.dumps(f.tolist()),zeta=json.dumps(z.tolist()),Q=json.dumps(phase.tolist()),
                   J=J[i,k],gain=gain[i,k],clean_sha256=w_hash,atom_probability=spec['atom_weight'],
                   exact_parent_overlap=key in physical,exact_clean_overlap=w_hash in clean_hist))
    assert len(set(parent_keys))==32 and not any(x['exact_parent_overlap'] or x['exact_clean_overlap'] for x in rows)
    assert len({x['clean_sha256'] for x in rows})==128
    table('audit/PG_STRUCTURE_SPLIT.csv',rows)
    archive('results/PG_TEST_CLEAN.npz',x=wave,unit_impulse_response=h,structure_sha256=parent_keys,
            sample_id=np.array([r['sample_id'] for r in rows]).reshape(32,4),J=J,gain=gain)
    spec.update(archive_sha256=sha(ROOT/'results/PG_TEST_CLEAN.npz'),split_sha256=sha(ROOT/'audit/PG_STRUCTURE_SPLIT.csv'),
                compared_history_mask='all MIX26 train/dev/test full (f,zeta,Q) identity and FP32 clean hashes',
                observed_parent_overlap=0,observed_clean_overlap=0,
                local_global_parent_counts=dict(Counter(r['source'] for r in theta)),
                shared_local_family_parents=sum(r['shares_family_with_historical'] for r in rows[::4]))
    save('configs/PG_CONFIRMATION_LOCK.json',spec)
    put('audit/PG_ESTIMAND.md','''# 结构确认 estimand

目标连续源律是历史单冲量 4 s 合成机械响应在同一 local/global 50/50 law 下的新结构。父结构 K 以连续频率、阻尼、模态数及独立正交耦合矩阵组成，局部支保留 16 个锚模板族及其扰动，广域支按原模态数分布和近频分支抽取。模态正交矩阵由独立高斯方阵 QR；有效观测为一条合成单输入单响应波形，无采集传感曲线或物理新装置。单冲量幅值绝对值 log-uniform [.7,1.3]，符号均匀，幅值增益以 1/4 概率 log-uniform [.125,8]，其余 1。父结构内的四份幅值独立。第二次冲量及其相关性不适用此单冲量源律。

未来验证主对象为固定 128 个样本等权的 PG_test 全局边缘 Score，σ 与样本独立，不把 K 传给模型；可直接遍历 128 支持点，作为条件可审计的有限参考。其对连续候选总体的近似误差未测。
''')
    put('reports/PG_CONFIRMATION_DESIGN.md',f'''# 未见结构设计与数据隔离

已锁定 32 个新结构（local/global 各 16）、每父 4 个 clean。与历史 MIX26 全部 train/dev/test 的物理结构 f/zeta/Q 和 clean 哈希交叉检查，精确重合 0/0。新结构定义为连续三元组的新组合。按本定义 {spec['shared_local_family_parents']} 个新结构仍共享已见模板族，未覆盖新硬件或未见模板家族。种子先写入锁文件后生成冻结 clean。PG_test 尚未生成人工噪声、计算 Score 或比较模型。

未来可在 11 个已封存尺度为每父复制四份幅值及独立白噪，逐例全库求和。为区分有限参考近似误差和结构抽样误差，应以父结构为单位留独立结构副本或使用先封存的结构重抽样。固定经验参考的逐例计算误差与连续总体差异分开。此协议不把有限经验参考当作连续总体的精确 Score。

[设计锁](../configs/PG_CONFIRMATION_LOCK.json) · [结构划分](../audit/PG_STRUCTURE_SPLIT.csv) · [新 clean](../results/PG_TEST_CLEAN.npz)
''')
    return spec


def identity(f,z,q):
    return digest(np.r_[np.asarray(f),np.asarray(z),np.asarray(q).ravel()])
