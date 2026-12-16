# CCF-A/B 论文日报 2026-12-16 | 扩散模型的训练信号与偏好对齐

## 快速导读

**1. RLR。让图片或视频的最终评分影响去噪过程的各个阶段。** 只回传最后几步会漏掉早期布局，反传整条链又很占显存。作者对末步直接求梯度，在随机选中的一小段用模型自带的噪声估计后续影响，在剩余步骤用参数扰动补上信号。[查看精读](#user-content-paper-rlr)

**2. Neon。用模型自己的样本测出它倾向于忽略哪些变化。** 作者先让模型出一批图，用这些图短暂微调，再把原模型沿着这次参数变化的反方向移动。采样器偏爱常见图像时，短训会加重偏好，反向移动有机会恢复多样性。[查看精读](#user-content-paper-neon)

**3. CM。为训练集中少见的图像类别腾出表达空间。** 作者将参数拆成通用部分和一个小的补充部分。训练时，常见类别应当仅用通用部分就能预测得差不多，稀有类别则更依赖补充部分。生成时把两部分重新合在一起。[查看精读](#user-content-paper-imb)

**4. Diffusion Blend。让用户换一组偏好就能生成不同的图。** 作者先分别训练关注各项偏好的模型。生成时在每一步按用户偏好合成它们的去噪方向，还可调整和原模型的距离。论文也给出每步只选一个模型的近似模式。[查看精读](#user-content-paper-blend)

**5. LFPO。用可检验的答案反馈来训练扩散语言模型。** 先生成多条答题路线并检查最终答案，再在路线的早、中、晚阶段抽取中间状态。训练在这些状态上用两组方向处理高分和低分答案，并分块计算以控制显存。[查看精读](#user-content-paper-lfpo)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Half-order Fine-Tuning for Diffusion Model: A Recursive Likelihood Ratio Optimizer](#user-content-paper-rlr) | A · Oral | 2025-02-02（arXiv v1） | 10 |
| [Neon: Negative Extrapolation From Self-Training Improves Image Generation](#user-content-paper-neon) | A · Oral | 2025-10-04（arXiv v1） | 8 |
| [Improving Diffusion Models for Class-imbalanced Training Data via Capacity Manipulation](#user-content-paper-imb) | A · Oral | 2025-11-11（公开记录） | 7 |
| [Diffusion Blend: Inference-Time Multi-Preference Alignment for Diffusion Models](#user-content-paper-blend) | A · Poster | 2025-05-24（arXiv v1） | 14 |
| [Efficient Token-Level Policy Optimization for Masked Diffusion Models via Velocity Alignment](#user-content-paper-lfpo) | B · Poster | 2026-03-02（arXiv v1） | 4 |

2026 年主会正式录用，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。ICLR 和 EMNLP 在 CCF 第七版目录物理第 57、58 页。主会和展示形式分别核对会议论文集与官方节目。引用为北京时间 2026-12-16 查询的 OpenAlex 记录，公开时间和子领域不同，数字仅作选题参考。正文中的手算和 GPU-hours 换算由本期推演，实验指标来自原论文。未运行模型或复现实验。

[CCF 正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 日程](https://2026.emnlp.org/program/)

<a name="paper-rlr"></a>
<a name="user-content-paper-rlr"></a>

## 1. RLR 让最终奖励穿过多步去噪

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/53fe824f289060ce705ed7c01dae59d2-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10011023) · [作者代码](https://github.com/RTkenny/RLR-Optimizer)

### 为什么要混合三种梯度

生成一张图时，早期可能决定人物和背景的位置，后期才补纹理。评分只看成品，但训练要给许多步分配信用。设 $`x_T`$ 为起始噪声，$`x_0`$ 为成图潜变量，$`x_{t-1}=\phi_t(x_t,z_t;\theta)`$ 为用网络参数 $`\theta`$ 和噪声 $`z_t`$ 完成的一步。目标是最大化最终评分 $`J(\theta)=\mathbb E[R(x_0)]`$。整条链求导占大量显存。仅保留末段反向传播会遗漏早期路径，单步似然比的奖励信号又会随采样大幅波动。

设 $`j`$ 为随机局部起点，$`h`$ 为窗口长度，$`C`$ 为以参数扰动估计的步骤集合，$`f_t`$ 为相应的噪声密度。依原式（6），概括写为

```math
\begin{aligned}
G={}&(D_\theta\phi_1)^\top\nabla_{x_0}R\\
 &-R(x_0)(D_\theta\phi_{j:j+h})^\top\nabla_z\log f_j(z_j)\\
 &-R(x_0)\sum_{i\in C}\nabla_z\log f_i(z_i).
\end{aligned}
```

首项从评分函数直接反传到最后一步，$`D_\theta`$ 表示对参数的雅可比。第二项对短段正常求导，窗口外的下游影响由评分乘噪声的 score 估计。第三项使用参数扰动，不保留对应步骤的长反传图。论文把局部链称为 half-order。高斯 $`z=\sigma\epsilon`$ 时，$`-\nabla_z\log f(z)=z/\sigma^2`$。对噪声积分分部，把局部路径后方的导数转移到噪声密度上，得到似然比项。无偏分析依论文对噪声、平滑性及目标的条件，注入参数噪声时也要区分扰动目标和零扰动目标。

**手算。** 只有一步 $`x=\theta+z`$、$`R(x)=x`$、$`z\sim\mathcal N(0,1)`$，令 $`\theta=2`$。等概率的两点示意取 $`z=1,-1`$，则 $`Rz`$ 为 3、−1，均值 1，与真实导数 1 一致。高斯积分的一般结果是 $`\mathbb E[(\theta+z)z]=1`$，单个样本的波动来自与参数有关的零均值项。

![RLR 原算法流程](assets/rlr-fig4.png)

图 1-1（原 Fig. 4，正式 PDF 物理第 3 页）。从噪声到成图的同一链上找三种颜色，分别对应参数扰动、局部梯度、可微评分直传。整条生成路径仍需前向。

```text
采样提示与去噪轨迹，随机挑选短窗口
末步对成图评分反传，窗口用内生噪声和局部梯度
剩余步骤用参数扰动；合成梯度后更新生成模型
发布时使用微调权重与原有采样接口
```

### 数据、实验与开销

图像提示来自 Pick-a-Pic、HPD v2 等，视频用生成的描述及 VBench 提示。图像底座 SD 1.4 与 2.1，视频比较包含 VADER、DDPO 和外部系统。图像使用 Adam、学习率 $`5\times10^{-4}`$、批量 4、梯度累积 2、DDIM 50 步，视频对应 $`10^{-4}`$、批量 1、累积 8、25 步。两路局部长度 2。SD 底座版本已给出，未在本文统一估计训练参数总数。已静态读训练器、奖励相关 loss 和配置。

![RLR 奖励对照](assets/rlr-table2.png)

图 1-2（原 Table 2，物理第 6 页）。分底座和训练目标读行。SD 1.4 右半组 RLR HPSv2 29.22、AlignProp 27.02、DDPO 22.79。VBench 加权分在另一张表，RLR 84.63、VADER 83.45，动态程度权重为 0.5，不直接拿来对比图像分。

![RLR 窗口长度消融](assets/rlr-table9.png)

图 1-3（原 Table 9，物理第 22 页）。$`h=2`$ 的 ImageReward 76.55、记录的内存 22.4GB、每步 1.61 分钟。$`h=3`$ 为 76.62、32.6GB、5.65 分钟。性能边际收益和资源增长应一起看，表中的内存口径直接沿用原文。

论文设定单机 8 张 V100 32GB。附录相同分数对照报告 RLR 75 步、121 分钟，DDPO 600 步、492 分钟，属于达到指定分数的运行口径。若 RLR 整段独占 8 张卡，则约 16.1 GPU-hours，属于本文换算。其他设置的端到端成本、费用未披露。结果取决于评分是否可微、噪声尺度及奖励代理，不能从评分涨幅推定全面改善。


<a name="paper-neon"></a>
<a name="user-content-paper-neon"></a>

## 2. Neon 反转合成自训练的参数变化

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a9456f2962b306f99be4a0f99448df4b-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10007747) · [作者代码](https://github.com/VITA-Group/Neon) · [模型权重](https://huggingface.co/sinaalemohammad/Neon)

### 从采样偏差找更新方向

生成器往往用引导、低温等手段偏重高密度样本。反复喂回这些样本，训练会进一步集中于常见模式。Neon 从原权重 $`\theta_r`$ 生成一批固定图像 $`S`$，以原训练目标和较小学习率得到短训权重 $`\theta_s`$，然后沿反方向外推，强度为 $`w`$。

```math
\theta_{\mathrm{Neon}}=\theta_r-w(\theta_s-\theta_r)
=(1+w)\theta_r-w\theta_s .
```

这是张量逐元素同结构合并。设较小的短训预算使 $`\theta_s-\theta_r\simeq-\eta g_s`$，$`g_s`$ 为合成损失梯度，$`g_r`$ 为真实分布风险梯度，$`\eta`$ 概括步长和有效步数。一阶泰勒展开原目标，风险变化约 $`\eta w\langle g_r,g_s\rangle`$。当梯度内积为负，且步子小到二阶项受控，外推才有局部收益。论文分析的是模式偏好的采样器和相应分布假设，过大的 $`w`$ 或本来倾向扩大覆盖的采样可能不符合推导。

**手算。** 原标量 2，自训降为 1.8，取 $`w=0.5`$ 得到 2.1。若真实风险是 $`L(\theta)=(\theta-2.2)^2`$，风险从 0.04 降为 0.01；若真实最佳点是 1.8，则会从 0.04 升至 0.09。同一个合并式需要对采样偏向的判断。

![Neon 方向示例](assets/neon-fig2.png)

图 2-1（原 Fig. 2，物理第 4 页）。二维高斯玩具实验依两条由数据短训得到的方向扫描。横向看由合成退化反向累加，另一轴是真实数据增量的对照，颜色是对真实分布的距离而非图像 FID。

```text
固定公开底座和采样参数，只生成一次合成集合
使用原任务训练目标短训并保存同结构权重
用外推系数对齐两个检查点张量并合并
评估时沿用相应模型的原始采样流程
```

训练涵盖 CIFAR-10、FFHQ-64、ImageNet。EDM 与连续流保留各自的回归目标，xAR 与 VAR 延续底座的训练目标，IMM 延续矩匹配。EDM-VP 在 CIFAR-10 用 18 步出图、学习率 0.0001 短训，在 FFHQ-64 用 40 步出图、批量 256、学习率 0.000004。已阅 EDM 和 xAR 训练入口。10k 生成样本用于选参、50k 用于最终 FID。

![Neon 短训预算](assets/neon-fig3.png)

图 2-2（原 Fig. 3，物理第 6 页）。横轴是短训看过的样本预算，颜色区分合成集合大小，每点 FID 已对外推系数搜索。EDM 在 CIFAR-10 为 1.78 到 1.38，FFHQ-64 为 2.39 到 1.12，后者约 18k 合成图与原训练预算的 0.85%。

![Neon 精确率与召回率](assets/neon-fig4.png)

图 2-3（原 Fig. 4，物理第 7 页）。EDM-VP 的 CIFAR-10 变化随外推强度展开。与原权重点比较，部分区域 FID 下降来自召回率改善，同时精确率下降，体现质量与覆盖的取舍。

ImageNet 256 的 xAR-L 报 FID 1.02、短训开销约原训练 0.36%，CIFAR-10 上连续流模型对应约 3.2%，所以摘要中的低于 1% 不能概括所有模型。样本预算以全局步数乘批量计，不等于 GPU-hours。论文附录按架构给复现配置，未找到可统一比较的完整卡时、墙钟、实测训练峰值或费用。若采样器、底座训练成熟度或验证集不同，外推系数需重新选。

<a name="paper-imb"></a>
<a name="user-content-paper-imb"></a>

## 3. CM 将稀有图像类别的学习留出空间

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/75c411b0a06fa9e78f2a516b57b2ce62-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006729) · [作者代码](https://github.com/Feng-Hong/ImbDiff-CM) · [作者机构项目页](https://www.microsoft.com/en-us/research/publication/improving-diffusion-models-for-class-imbalanced-training-data-via-capacity-manipulation/)

### 让通用和补充参数分工

猫照片比罕见类别多几十倍时，模型会频繁用参数改进猫的特征。作者在 U-Net 后半部将权重 $`W`$ 分成全秩通用部分 $`W^g`$ 和低秩专家部分 $`BA`$，秩为 $`r`$。通用预测 $`\epsilon_g`$ 走通用路径，合并预测 $`\epsilon_f`$ 用 $`W=W^g+BA`$。令 $`N_c`$ 为类别 $`c`$ 的样本数、$`C`$ 为类别数、$`y`$ 为当前标签，定义

```math
\begin{aligned}
\omega_y^{\rm con}&=\frac{CN_y}{\sum_cN_c},&
\omega_y^{\rm div}&=\frac{C/N_y}{\sum_c 1/N_c},\\
L&=L_{\rm base}+\lambda\mathbb E\left[
(\omega_y^{\rm con}-\omega_y^{\rm div})\|\epsilon_f-\epsilon_g\|^2
\right].
\end{aligned}
```

常见类的第一项大，优化压低两个预测的距离。稀有类的第二项大，符号翻转。基础项 $`L_{\rm base}`$ 保持合并后的噪声预测靠近真实加噪残差，避免仅追求偏离。数据平衡时两权重都是 1，附加项为零。$`\lambda`$ 是约束强度；负项仍可能推动不稳定更新，应结合基础目标与消融看。

**手算。** 两类样本数 100、10，一致权重分别 1.818、0.182，差异权重分别 0.182、1.818。两类预测差都是 0.5 时，附加项在 $`\lambda=1`$ 下约为 +0.409 与 −0.409。通用权重 0.7 加低秩贡献 0.1，则推理存 0.8。

![CM 参数拆分与训练流程](assets/imb-fig2.png)

图 3-1（原 Fig. 2，物理第 4 页）。查看右图同一样本进入通用与合并支路的分叉，各类权重调节两条支路输出差。生成阶段的显式权重合并消除双前向。

```text
按类别统计样本数，将后半部权重分成通用和低秩分量
前向得到通用去噪预测与合并预测
用全数据的基础去噪误差和类别加权差异更新
推理先合并权重，再按标准扩散采样
```

### 对照、数据与计算

CIFAR 和 ArtBench 以按类别指数降采样控制最大最小类别比，另测 ImageNet-LT、iNaturalist 和 CelebA-HQ。主 U-Net 是 Wide ResNet 骨干，秩为较小权重维度的十分之一，$`\lambda=1`$，默认基础目标采用 OC。Adam 学习率 $`2\times10^{-4}`$、批量 64、训练 300,000 步含 5,000 步预热、DDIM 50 步采样。论文报告 A100/H200，未给各实验实际卡数、显存峰值、时间、卡时或价格，正文未找到统一参数总量。仓库训练和采样入口可追溯。

![CM 长尾基准结果](assets/imb-table2.png)

图 3-2（原 Table 2，物理第 7 页）。IR=100 时 CIFAR-10 的 FID 7.727，DDPM 10.697、CBDM 8.233。CIFAR-100 对应 7.519、10.163、10.051。一起看 FID、KID、召回率和 IS，分清两个不平衡比。

![CM 组合与超参数消融](assets/imb-fig4.png)

图 3-3（原 Fig. 4，物理第 10 页）。先读与不同训练基线组合的变化，再看训练超参数对结果的影响。比较应在同数据与指标下进行。

表 1 单加低秩分量并不保证改善，例如 CIFAR-100 的 CBDM 10.051，参数拆分而目标不变为 10.231；表 3 才区分 Many、Medium、Few。样本过少时，腾出容量无法替代数据证据。理论的梯度冲突模型和 CIFAR 人为长尾不能覆盖所有真实偏差。该论文没有找到可核验 arXiv ID，日期按 ICLR 公开讨论日程给出，精确到单篇的首发时间未核实。


<a name="paper-blend"></a>
<a name="user-content-paper-blend"></a>

## 4. Diffusion Blend

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/54093759b45e92c1f68ccfc655820464-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10009983) · [作者代码](https://github.com/bluewoods127/DB-2025) · [DPOK 背景](https://arxiv.org/abs/2305.16381)

### 从为每个偏好重新训练，到为每种奖励训练一次

图像生成器同时要满足两个可能冲突的偏好，比如准确画出蓝色三明治和让图像更好看。不同用户的取舍不同。最直接的多目标强化学习为每组权重重新训练。Diffusion Blend 在训练阶段为每种奖励分别微调一个扩散模型，推理时让多个模型在**同一中间状态**上各提一个去噪方向，再混合这些方向。混合的时机在每次去噪更新前，对最终两张图像做像素插值会产生不同结果。

### 奖励、分布和混合近似

设 $`p_{\rm pre}(x_0)`$ 是基模型的清洁图像分布，$`p`$ 是待优化分布，$`r(x_0)`$ 是终点奖励，$`\alpha\gt 0`$ 是 KL 惩罚权重。论文式 (3) 的最优分布可由一次代换得到。

```math
\begin{aligned}
p_*(x_0)&=\frac{p_{\rm pre}(x_0)e^{r(x_0)/\alpha}}{Z},\\
Z&=\mathbb E_{x_0\sim p_{\rm pre}}[e^{r(x_0)/\alpha}],\\
\mathbb E_p[r]-\alpha D_{\rm KL}(p\|p_{\rm pre})
&=\alpha\log Z-\alpha D_{\rm KL}(p\|p_*).
\end{aligned}
```

把 $`\log p_*=\log p_{\rm pre}+r/\alpha-\log Z`$ 代入 KL 的对数比即可检验。$`Z`$ 让概率和为 1。最后一项最多为零，因此 $`p_*`$ 使目标最大。精确反向漂移需计算 $`\nabla_x\log \mathbb E[e^{r(x_0)/\alpha}\mid x_t=x]`$，其中 $`x_t`$ 是加噪状态，梯度对该状态求导，论文再以噪声强度 $`\beta(t)`$ 缩放控制项。直接算这个条件期望需要对可能的终点积分。用 $`e^{\mathbb E[r\mid x_t]/\alpha}`$ 近似条件期望后，对数变成 $`\mathbb E[r\mid x_t]/\alpha`$，对奖励线性。Jensen 不等式显示两者通常有差值，尤其当给定中间状态后终点奖励仍很分散时。

```math
\begin{aligned}
f_{\rm MPA}(x,t)&=\sum_i w_i f^{(r_i,\alpha)}(x,t),\qquad
w_i\ge 0,\quad \sum_i w_i=1,\\
f_{\rm KLA}(x,t)&=f_{\rm pre}(x,t)
+\lambda\bigl(f^{(r,\alpha)}(x,t)-f_{\rm pre}(x,t)\bigr).
\end{aligned}
```

$`f`$ 是用于更新当前样本的反向漂移，$`w_i`$ 是第 $`i`$ 个偏好的权重。DB-KLA 面向单奖励，$`\lambda`$ 将偏好造成的漂移按比例伸缩，近似把 KL 权重从 $`\alpha`$ 改到 $`\alpha/\lambda`$。当 $`\lambda\gt 1`$ 时基模型的系数为负，不能把这两个系数直接作为抽签概率。

**手算。** 两个模型的单维漂移是 2 和 6，权重是 0.75 和 0.25，DB-MPA 每步用 3。轻量版 DB-MPA-LS 每步只抽一个模型，期望仍是 3，方差却是 $`0.75(2-3)^2+0.25(6-3)^2=3`$。这是本文的单步计算，经过有限步采样，输出分布也可能不同。若基模型漂移为 1、某个奖励模型为 2，DB-KLA 用 $`\lambda=2`$ 得到 3。

![Diffusion Blend 训练和推理流程](assets/blend-fig1.png)

图 4-1（原 Fig. 1，物理第 2 页）。先看左侧如何得到各奖励的微调模型，再看右侧在同一去噪状态上调整方向。各个模型的预测在每步合并。

```text
对每种奖励，用相同基模型和 KL 权重在线训练一个适配器
生成时从同一带噪潜变量开始
逐步去噪：
    DB-MPA：分别计算各适配器在当前状态的漂移，加权
    DB-MPA-LS：按当前权重抽一个适配器，只计算其漂移
    DB-KLA：计算基模型与单奖励模型，缩放两者的差
    用所得漂移和该步噪声更新潜变量
解码最终潜变量
```

### 数据、性能和复现代价

Short-DrawBench 取颜色类别 25 条训练提示，另用 GPT-4 构造 1,000 条独立的颜色与物体组合。GenEval 用 550 条官方训练提示并用其官方脚本生成 700 条留出提示。奖励包括 ImageReward（图文匹配）、VILA（审美）、PickScore，另用 JPEG 可压缩性检验冲突。主实验固定 Stable Diffusion v1.5，附录用 SDXL 做单提示验证。LoRA 秩 4，A100 混合精度，AdamW 策略学习率 $`10^{-5}`$，每卡策略批量 2、采样批量 6、梯度累积 12。每外层迭代做 5 次策略和 5 次价值更新，策略用裁剪损失，价值更新批量 256、学习率 $`10^{-4}`$，回放缓冲容量 1,000。Short-DrawBench 收敛使用约 96,000 条在线样本。主实验的参数总量、峰值显存、训练时长与实际费用未找到；附录 SDXL 两种奖励的训练曲线标注约 72 A100 GPU-hours，不把这个数字作为 v1.5 的训练花费。

![Diffusion Blend 多目标奖励与推理耗时](assets/blend-table1.png)

图 4-2（原 Table 1，物理第 8 页）。1,000 条留出提示，KL 权重 0.1。偏好权重 0.5 时，DB-MPA 两项原始得分 0.27／0.21、DB-MPA-LS 为 0.31／0.14、重训的 MORL 为 0.34／0.14。最后一行记录每图 11.11、5.64 和 5.46 秒。比较论文正文的相对提升时应先确认是否有减去基线水平，和直接加权的原始值口径不同。

![Diffusion Blend GenEval 偏好前沿](assets/blend-fig5.png)

图 4-3（原 Fig. 5，物理第 9 页）。700 个 GenEval 留出提示上同时看图文匹配和审美，曲线右上侧较好。逐点比较 DB-MPA、轻量版、随机选一种偏好及树状／多候选基线，不把不同权重对应的点当成同一实验条件。

消融还显示两、三和四种奖励时，完整版与轻量版的平均收益比为 1.02、1.15、1.08。代码中分别核对在线目标、综合管线和单方向轻量测试入口。结果建立在共同基模型、可用奖励和相近训练强度上；视觉偏好指标存在代理误差，若奖励冲突更大、条件方差更强或训练尚未收敛，插值近似的可靠性需要另测。

<a name="paper-lfpo"></a>
<a name="user-content-paper-lfpo"></a>

## 5. Efficient Token-Level Policy Optimization for Masked Diffusion Models via Velocity Alignment

[正式论文及补充说明](https://aclanthology.org/2026.emnlp-main.1910/) · [EMNLP 官方日程](https://2026.emnlp.org/program/) · [首次公开版本](https://arxiv.org/abs/2603.01563v1) · [掩码扩散背景](https://arxiv.org/abs/2406.07524)

### 如何给一条去噪轨迹中的词元分配奖励

自回归模型从左到右预测下一个词元，用这一串选择的乘积描述序列概率。掩码扩散模型从被遮住的答案出发，反复并行填入词元。同一个最终答案可沿多条解遮盖路线生成，因此拿终点的对错去计算整条回答的精确概率比很困难。LFPO 逐个检查采样轨迹所访问的中间状态，用当前策略和移动参考策略的差构建词元目标。正确答案提供“拉”的目标，失败答案提供“推”的目标。均匀覆盖早、中、晚去噪阶段，再分块前向和更新，控制显存。

### 用停止梯度的分布做词元级对齐

设 $`z`$ 是某个被处理位置的当前 logits，$`p=\mathrm{softmax}(z)`$ 是词表分布，$`e_y`$ 是目标词元的 one-hot 向量。对交叉熵 $`-\log p_y`$ 求 $`z`$ 的梯度得到 $`p-e_y`$。把概率单纯形上的同一个原点 $`o`$ 同时减去，可写成 $`(p-o)-(e_y-o)`$。所以局部更新减小两向量之差。若用软目标 $`q`$，同样求导得 $`p-q`$。这个梯度恒等式帮助理解局部的“速度”一词，不能推出任意离散轨迹的全局似然相同。

```math
\begin{aligned}
\Delta &= \log\pi_\theta-\log\pi_{\rm ref},\\
q_+&=\mathrm{softmax}(\log\pi_{\rm ref}+\beta\Delta),\\
q_-&=\mathrm{softmax}(\log\pi_{\rm ref}-\beta\Delta),\\
L&=r\,\mathrm{CE}(\mathrm{sg}(q_+),\pi_\theta)
 +(1-r)\,\mathrm{CE}(\mathrm{sg}(q_-),\pi_\theta).
\end{aligned}
```

$`\pi_\theta`$、$`\pi_{\rm ref}`$ 是同一提示、位置和去噪状态下的当前与参考概率，$`\Delta`$ 是逐词元对数概率差，$`\beta`$ 是扰动尺度，$`r\in\{0,1\}`$ 表示最终解答是否通过可验证判据，$`\mathrm{sg}`$ 冻结目标梯度。软目标按词表归一化，loss 再跨参与更新的词元和采样状态汇总。参考参数通过指数移动平均更新。

**手算与复现疑点。** 令参考分布 (0.5, 0.5)，当前 (0.75, 0.25)，取 $`\beta=1`$。正目标是 (0.75, 0.25)，负目标是 (0.25, 0.75)。错答的 logits 梯度为 (0.5, −0.5)，正确分支在目标刚构建、参数尚未更新时梯度为零。若两个策略在每个状态的分布都完全相同，在上述停止梯度写法里两个目标都等于当前分布，即使轨迹奖励有差异，这一刻的梯度仍为零。这是本文的数学推演。论文承认冷启动依赖，讨论了滞后参考和采样多样性；要复现精确同权重初始化如何迈出第一步，仍需确认实现细节。

![LFPO 生成、对比和分块更新流程](assets/lfpo-fig1.png)

图 5-1（原 Fig. 1，物理第 2 页）。按从左到右的顺序看分层采样、成功／失败的词元目标和分块更新，参考分支提供慢变化的预测。

```text
参考策略为每个提示采样多条解遮盖轨迹，最终答案由可验证奖励打分
把时间轴分层，各层取一个去噪状态
按论文 Algorithm 1 分块：
    算当前与移动参考策略的词元分布
    由正确或错误选择拉近或推远的冻结目标
    累积块内词元交叉熵，更新当前策略并释放计算图
所有块完成后，用当前策略更新移动参考
推理从掩码出发，按余弦调度并行解码，触发阈值或耐心条件时停止
```

### 训练与结果如何对齐比较

代码任务以 AceCode-87K 训练，测 HumanEval、MBPP、EvalPlus 等。数学推理训练使用 GSM8K、MATH 的训练部分，测试还覆盖常识题。模型为 DiffuCoder 7B、LLaDA 8B。默认每提示 10 条轨迹，各取 8 个分层时间点，块大小 8，AdamW 学习率 $`10^{-6}`$，参考更新系数按 $`\min(10^{-3}\cdot {\rm step},0.5)`$ 调度。统一推理余弦日程上限 2,048 步，答案长度最多 512，置信阈值 0.99，耐心值 3。论文报告 8×H20（96 GB／卡），每随机种子约 18 小时和 42 小时。假设全程占用 8 卡，对应约 144 和 336 卡时，是本文按占用时间算的。论文另在 HumanEval 消融表报告默认配置 92.7 GB 峰值与 96 卡时，属于不同实验口径。未找到实际费用或适用于所有任务的总训练步数。

![LFPO 与多个基线的推理任务结果](assets/lfpo-table2.png)

图 5-2（原 Table 2，物理第 7 页）。LLaDA 8B、同解码协议。LFPO 在 GSM8K 为 79.6±0.3，AGRPO 为 78.3±1.3，六项平均 67.1±0.2 比 66.6±1.0。GPQA、WinoGrande 的 LFPO 点估计稍低。± 项为五个随机种子的标准差，附录对主要比较给出的 95% 置信区间跨零。

![LFPO 达到相近准确率的时间](assets/lfpo-fig3.png)

图 5-3（原 Fig. 3，物理第 8 页）。横轴是同硬件的训练小时，虚线是 AGRPO 最终准确率。论文的 HumanEval 和 MATH 约 8 倍说的是到达这条虚线的时间。另在附录 GSM8K 的总训时口径中，AGRPO 152 小时、LFPO 约 42 小时，JustGRPO 的约 153 小时含外推。

消融表中 HumanEval 的完整目标 75.6，只有正目标 73.2，只有负目标 73.1；弃用动态 EMA 并改硬更新降到 60.1。GSM8K 在同硬件和最大答案长度下，论文报告有效吞吐从基模型约 23 到 LFPO 约 29 token/s。短步数不保证所有任务都有更好的吞吐。未定位到作者公开训练实现，可按论文算法和附录重建，但初始化和训练细节仍需验证。已读完整论文和附录。该篇的 arXiv 初版标题作去重别名保留。

## 背景阅读

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) 用于理解前向加噪和反向采样。
- [Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301) 用于理解终点奖励和策略梯度。
- [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) 用于理解掩码状态和并行生成。
- [原始图表、录用、代码与引用记录](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-16/assets/SOURCES.md)。
