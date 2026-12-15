# 传感器经验谱与模态读出配对开发审计

[完整结果](run01/RESULTS_REPORT.md) · [停止决定](run01/DECISION.md) · [分组统计](run01/SUMMARY.csv) · [逐条和逐父表格](run01/TABLES.zip)

仅重放 [原开发缓存](../run01/RESULTS_REPORT.md)。研究工作区对应目录为 `conv_cp_runs/teacher_p_sensor_covariance_pair_v1/modal_readout_pair`。仓库交付版为 `teacher_p_multistep/covariance_pilot/modal_readout_pair`。公开结果可以离线复核统计。完整复现依赖未公开的波形缓存、原工作区目录和历史逐阶根，单独下载交付版无法重新运行盲辨识。

## 在保留原始输入的研究工作区复现

从 denoise 工作区根运行，使用研究环境 Python 3.10.6、NumPy 2.2.6、SciPy 版本见 VERIFICATION.json。绘图使用 Matplotlib 和 Microsoft YaHei。保留原开发目录、chain_audit 和原辨识实现不变，将本目录的六个 Python 文件复制到同级**新的空目录**，不要复制 run01。需要保留原文件换行和字节哈希。若实验已完成请勿覆盖。

```powershell
$job = 'conv_cp_runs/teacher_p_sensor_covariance_pair_v1/modal_readout_reproduction'
$python = '.venv-scale-validation/Scripts/python.exe'
foreach ($step in 'cache','blind','evaluate','statistics_pair','finish','verify_release') {
    & $python -B "$job/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "Stopped at $step" }
}
```

1. cache 核对原缓存、波形类型、配对编号、极点、真值和原报告。拒绝已存在的输出目录。
2. blind 只替换相邻阶判据，保存四个盲清单及 SHA-256。首次用合成有理函数和首条记录核对公式。
3. evaluate 在封存后评分、拟合复系数、交叉预测和计算开发多报预算。statistics_pair 生成父级区间、身份变化和逐条表。
4. finish 核对恒等式、组装局部边、记录邻根分摊并绘图。verify_release 复核来源、计算压力条件配对区间、打包并记录本地哈希。报告与决定为据表撰写的人工研究记录。

## 字段与材料

- C 是 P4-C。perm 为错谱，est 为独立估谱，R 为只补噪。four 是同一观测上的 C 路由标记。R00、R01、R10、R11 的第一位控制相邻阶复响应，第二位控制报出后去重。数值空白表示无适格分母。
- TABLES.zip 内有 MATCHES、BY_PARENT、PARENT_CONTRASTS、REPORT_TRANSITIONS、FALSE_BUDGET 和 SPLIT_BY_MODE 六张 CSV。用 group、pid、spec、db、rep、arm、reader 联结。true_ids 是原始仿真下标。候选身份由 uid、读出和 candidate 共同定义，跨读出优先看真值身份或成员根。opposite_index 是对侧清单内序号。B_full 和 B_local 为删除该分量后对侧原始频谱增加的残差平方和，rawfit 列用本条原始频响拟合系数。
- 研究机另留 REPORT_LISTS.jsonl、EDGE_AUDIT.csv、SPLIT_EDGES.csv、REPLICA_PREDICTION.csv、local/ 逐阶根和分片中间表。完整边表用 uid 联结，前两门不合格的边在 BLIND_SEAL 按拒绝原因计数。links_01 表示仅新判据链接，links_10 表示仅原判据链接。局部邻根合成不参与判决。
- 仓库不分发传感器底噪、原始波形、力信号及可逆样本对。LOCAL_SHA256 记录研究机原件字节，Git 对文本换行规范化后可能有差异。
