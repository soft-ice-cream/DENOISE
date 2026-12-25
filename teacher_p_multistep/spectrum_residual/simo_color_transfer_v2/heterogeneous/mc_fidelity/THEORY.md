# 保幅约束的推导、梯度与失效边界

[冻结协议](PROTOCOL.md)　[前次诊断](../pole_isolation/DECISION.md)

## 1　成对噪声与幅值方向

固定完整条件 $Z$，包括结构、整段无噪响应、锤力、极点、观测尺度、添加噪声协方差和网络参数。只给单个 $G_{0j}$ 时，未固定的其他模态或输入尺度仍会使两次误差相关。用实内积 $(U,V)=\Re\,\mathrm{tr}(U^HV)$，取 $a_j=\|G_{0j}\|^2+c$，$d_b=(G_{0j},\widehat G_{jb}-G_{0j})/a_j$，$\bar d=(d_1+d_2)/2$。若条件均值同为 $\mu$、方差同为 $v$、协方差为 $r$，则

$$E[\bar d^2|Z]=\mu^2+(v+r)/2,\quad E[d_1^2|Z]=\mu^2+v,\quad E[d_1d_2|Z]=\mu^2+r.$$

独立时 $r=0$。任意两次加权平均的方差为 $v[w^2+(1-w)^2]+2rw(1-w)$，$r<v$ 时等权最小。偏差项权重不变，方差代价减半，不等于去掉方差；求导和期望可交换时同样成立。样本乘积在 $(t,-t)$ 趋向负无穷，尽管其条件期望可能非负，这只是潜在不稳定性，不能证明优化必然发散。

$$L_m=P^{-1}\sum_p m_p^{-1}\sum_j\bar d^2,\qquad
\nabla_{\widehat G_{jb}}L_m=\frac{\bar d}{P m_p}\frac{G_{0j}}{a_j}.$$

故沿实正交方向的一阶导数为零，含纯虚相移方向。输出层面只保护幅值投影，无相位保证。共享网络更新后的输出变化含 $J_iJ_j^\top G_{0j}$，一般既跨阶又跨方向。不能保证不干扰正交方向，需实测 $S_\perp$。令 $r_0=\|G_0\|$，则 $r_0/(r_0^2+c)\le1/(2\sqrt c)$，要让方向因子不超过 $B$ 需 $c\ge1/(4B^2)$；还需控制误差与算子范数。c 与响应能量同量纲，本试验采用模拟单位，换单位时 B 反比缩放。$L_A$ 和 $L_m$ 均无量纲。给定同一批次的未裁剪梯度，令

$$\lambda_0=\sqrt{\sum_{p,s}\|\nabla_\theta L_{A,ps}\|^2/\sum_{p,s}\|\nabla_\theta L_{m,ps}\|^2}.$$

这只匹配初始梯度尺度，非盲任务的最优权重。梯度范数为零则停止标定。

## 2　固定极点的实线性算子

记 DFT 为未归一化 $D$，频带选择为 $P$，每锤位、通道的 $X_h=PDx_h$。固定力谱后 $H=\sum_h t_h X_h$，$t_h=\overline{F_h}/\sum_l |F_l|^2$，单锤时为 $1/F_h$。力谱接近零时不能直接作此推断。对于 $s=i2\pi f$，令 $a_j=(s-\lambda_j)^{-1}, b_j=(s-\overline{\lambda_j})^{-1}$，复设计矩阵列为 $[a+b,i(a-b),1,(s/|s|_{\max})^2]$。令 $S$ 将复频带上下堆为实部和虚部，$B=SA$，$D_c$ 为 B 列范数对角矩阵。逐锤位和通道解

$$u=KSH,\qquad K=D_c^{-1}(B D_c^{-1})^{+},\qquad R_j=u_j+i u_{m+j}.$$

在真实阻尼频率取这对极点的值 $G_j=a_j R_j+b_j\overline{R_j}=U_j u$，$U_j$ 对应列为 $a_j+b_j,\ i(a_j-b_j)$。留数 R 和复响应 G 分开报告。参照 $G_{0j}$ 对干净记录使用完全相同的算子。对实损失和任意复上游 $V$，

$$g_u=\Re(U^H V),\qquad g_H=S^{-1}K^\top g_u,\qquad
g_{x_h}=\Re[D^HP^\top(\overline{t_h}g_H)].$$

带内不含直流和 Nyquist 时，可用零填充正频带的 $N\,\mathrm{irfft}/2$，端点若被纳入还要单独补倍。这里的 $P^\top$ 放回正频率，不是双边重复。对称双锤经 $\bar d$ 已有 1/2。训练使用双精度实堆栈和自动微分，同时用独立手工伴随和中心差分检查。固定算子范数上界含 $\|U\|\|D_c^{-1}\|\sqrt N/(\sigma_{\min,\rm kept}\min_f\sqrt{\sum_h |F_h|^2})$。密集极点使列接近共线，不做正规方程求逆。沿用 SVD 相对截断 $10^{-10}$，失秩在训练前报错，记录条件数和实际验证误差。盲读出不向后传播梯度。

## 3　频率依赖增益怎样影响表观阻尼

仅在孤立轻阻尼洛伦兹峰与缓变非零乘性增益下，记 $t=(\omega-\omega_d)/\alpha$，$\ell(t)=\log|g(\omega_d+\alpha t)|$。忽略常数的对数功率为 $-\log(1+t^2)+2\ell(t)$。将增益的非恒定部分视为小扰动 $\varepsilon$，驻点 $t_p=\ell'(0)+O(\varepsilon^2)$，峰顶功率一阶不受位移影响。由半功率方程隐式求导，

$$t_\pm=\pm1\pm2[\ell(\pm1)-\ell(0)]+O(\varepsilon^2),\quad
\frac{\Delta\alpha}{\alpha}=\ell(1)+\ell(-1)-2\ell(0)+O(\varepsilon^2).$$

若带内还可做平滑窄带近似，右端为 $\alpha^2[(g''/g)-(g'/g)^2]_{\omega_d}$（实正幅值，导数按物理频率），另有四阶频率余项和二阶扰动项。只论一阶时不应孤立保留二阶斜率平方。峰移约 $\alpha^2\partial_\omega\log|g|$。以 $\zeta=\alpha/\sqrt{\alpha^2+\omega_d^2}$ 换算，$\Delta\zeta/\zeta\approx(1-\zeta^2)(\Delta\alpha/\alpha-\Delta\omega_d/\omega_d)$。常增益不改带宽。相对峰顶抬高两肩会加宽，压肩则变窄。白底孤立峰的维纳增益通常压肩，故不能由其收缩直接推出过阻尼。密集模态叠加、截断、相位和复有理拟合均超出此近似，须用盲读出实测。

## 4　噪声互谱误差的灵敏度

以正交 DFT、双边能量等价的正频谱表示，取 $m I\preceq K_f\preceq M I$，$\delta=\max_f\|\Delta K_f\|_2<m$。平方根的微分满足 $L\,dL+dL\,L=dK$，$dB=-B\,dL\,B$，$L=K^{1/2}, B=K^{-1/2}$。由 Sylvester 积分解，忽略二阶项，

$$\|dL\|\le l=\delta/(2\sqrt m),\quad \|dB\|\le b=\delta/(2m^{3/2}).$$

沿线段积分并把 m 换为 $m-\delta$ 给有限误差界。联合维纳以 $w_f=B_f y_f$，$C_f$ 为 9 格镜像共轭延拓的 $ww^H$ 局部均值，$\hat x_f=L_f h(C_f)w_f$，$h(a)=(a-1)_+/(1+(a-1)_+)$。对 Hermitian 矩阵，展开两组特征向量交叠加权的平方差可由标量 1-Lipschitz 推出 $\|h(A)-h(B)\|_F\le\|A-B\|_F$，故无需正特征间隙。取 $u=\max\|y_f\|,w=u/\sqrt m$，局部均值非扩张，则

$$\|\Delta\hat x_f\|\le l w+\sqrt M(bu+2w^2bu)+O(\delta^2).$$

神经头令 $C_0$ 为互谱实部的双边均值，$T=Q C_0^{-1/2}, L=C_0^{1/2}Q^\top$，$d_f=\mathrm{diag}(T\Re K_fT^\top)$。有 $\|dT\|\le b,\|dL\|\le l,\|\Delta d_f\|_\infty\le 2Mb/\sqrt m+\delta/m+O(\delta^2)$。记冻结白模型及修正的合成映射为 $F(tTy,d)$，内部 $t=0.03$，用整段 Frobenius 范数和谱形最大范数定义输入局部 Lipschitz 常数 $J_y,J_d$。对每组反变换，

$$\|\Delta\hat x\|_F \le \{l\|F\|_F+\sqrt M[J_y t b\|y\|_F+J_d(2Mb/\sqrt m+\delta/m)]\}/t+o(\delta).$$

多视角和奇对称平均取各上界均值。门函数在白谱处用 Lipschitz 差界，不能假设处处可微。未测算全局网络常数，此界只说明小特征值会放大误差，不保证神经头或维纳谁更鲁棒。独立安静片段数小于通道数时，单频样本互谱必奇异；重叠窗和频格相关降低有效自由度。若进入工程阶段，所有方法共享由独立安静窗得到的 Hermitian 互谱，邻频平滑、向对角或等方差阵收缩及正特征值下限均须预先固定。尾段未充分衰减会混入模态。当前已知的是人为叠加项，不等同于已知实物全部底噪。
