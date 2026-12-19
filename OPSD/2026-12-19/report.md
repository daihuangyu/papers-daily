# OPD 与 OPSD 论文精读 · 2026-12-19

## 先读这五篇

**MemOPSD。** 推荐模型既要记得很多人走过的购买路径，也要能处理没见过的组合。作者先标出在其他用户训练记录里重复出现的商品转移，训练一个专门记这些转移的教师。然后让学生自己试写商品编号，在自己会走到的前缀上接受教师提示。所有样本仍保留原来的推荐训练，以减轻偏科。 [跳到 MemOPSD](#user-content-paper-mem)

**Merge-Guided MOPD。** 把多个专家的权重先合并，学生就能带着一部分能力开始蒸馏。可是一旦学生在某些题上已有更好的解法，按专家逐字照抄可能反而损伤它。论文让合并模型也参与提供偏好，单独学习何时停止；遇到已经验证正确但专家不喜欢的写法，就减轻惩罚。 [跳到 Merge-Guided MOPD](#user-content-paper-merge)

**Depth-MOPD。** 模型最后说出哪个词，只透露了学习过程的结果。作者让老师也读出中间层倾向，比较每位专家建议是否与它自己擅长的能力一致，再按权重把建议合在一起。训练每轮只挑较需要监督的层，并留一个位置探索其他层，减少全程监督所有层的开销。 [跳到 Depth-MOPD](#user-content-paper-depth)

**AC-OPD。** 图像模型若只用固定的训练状态做概念擦除，学生真正生成时走到别的去噪状态，还可能重新画出该概念。作者让学生按原请求生成，在它走过的早期状态问冻结模型，如果把这条请求换成一个中性的提示，下一步该怎么走。监督集中在早期，后续细节尽量留给原模型能力。 [跳到 AC-OPD](#user-content-paper-anchor)

**PhotoDAgger。** 在模拟器里，驾驶教师大量练习的是系统状态，学生部署面对的是照片。作者先把同一地点的渲染和照片配对，学习把渲染特征转到照片一侧。然后让学生在模拟器亲自走、教师现场标记下一步，并用转换后的特征训练学生。单独标记哪些标签来自人类，最终用人类标记并舍掉转换器。 [跳到 PhotoDAgger](#user-content-paper-photo)

## 检索与去重

北京时间 2026-11-19 00:00 至 2026-12-19 09:15。采用 arXiv 提交与修订检索和分类公告，逐项核对原文 v1 和代码入口，按去版本 arXiv ID、DOI、规范 URL 与标题对照全仓。五篇均为窗口内首次公告，日期采用 arXiv 分类公告日，单独记录 v1 提交时间。研究范围为 OPD／OPSD 方法，包含在线蒸馏在不同任务的实现。 [arXiv 公告规则](https://info.arxiv.org/help/availability.html#announcement-schedule)

<a name="paper-mem"></a>
<a name="user-content-paper-mem"></a>

## 1. Generalize or Remember? Rethinking Generative Recommendation from a Data-Centric Perspective

首发 2026-12-18。作者仓库有训练入口、分类脚本和模型实现。本期核查公开文件，未独立重训。 [原文](https://arxiv.org/abs/2612.28748) · [v1 PDF](https://arxiv.org/pdf/2612.28748v1) · [代码](https://github.com/wangyu0627/MemOPSD)

### 原文 · 只在存在跨用户记忆的样本上教学生记

生成式推荐给商品分配若干离散编号位。作者发现，在其他顾客中重复出现的商品转移有复用价值，只练这种转移却会牺牲没见过的组合，梯度分析也见到两个子集方向冲突。先全部样本训练学生，另外用重复转移子集训练同架构教师并冻结。继续训练时，每条样本的记忆标签按真实目标事先算好；只有记忆类接入从学生采样前缀取得的蒸馏损失。不会因学生采到另一个商品而重贴标签。

![MemOPSD 原文 Figure 2](assets/mem-fig2.png)

图 2（PDF 第 5 页）左边用其他用户训练历史分类和训练两份模型。右边学生先无梯度采多条完整商品编号，再由师生对同一前缀打分。下方全体样本的监督与记忆子集的蒸馏在同一学生合流。

### 公式与推导

```math
\begin{aligned}
p_\theta(v\mid x)&=\prod_{\ell=1}^L p_\theta(z_\ell^v\mid x,z^v_{\lt\ell}),\\
m_{ut}&=\mathbf1[(v^u_{t-1},v^u_t)\in\mathcal R_{\rm tr}^{(-u)}],\\
\widehat z_{i,\ell}^{(r)}
 &\sim \mathrm{Cat}\bigl(\mathrm{softmax}(g_\theta(h_{ir\ell})/T_s)\bigr),\\
h_{ir\ell}&=(x_i,\widehat z_{i,\lt\ell}^{(r)}).
\end{aligned}
```

$`v,x,z^v,L`$ 是物品、交互前缀、其语义 ID 及编号长度，$`\ell`$ 为编号位。自回归链式概率是前缀条件概率的乘积。$`u,t`$ 为用户及序列位置，$`\mathcal R_{\rm tr}^{(-u)}`$ 是其他用户训练部分的相邻产品对，$`m=1`$ 表示跨用户出现过。训练、验证、测试都只用训练历史建该集合。$`i,r`$ 为样本和独立采样索引，$`g_\theta`$ 是学生 logits，$`T_s`$ 是采样温度。允许不同采样获得相同编号，推理原样用底座解码器。

```math
\begin{aligned}
q_\phi^\tau(h)&=\mathrm{softmax}(g_\phi(h)/\tau),\quad
p_\theta^\tau(h)=\mathrm{softmax}(g_\theta(h)/\tau),\\
L_i^{\rm OPSD}&=\frac{\tau^2}{RL}
 \sum_{r=1}^R\sum_{\ell=1}^L
 \mathrm{KL}(q_\phi^\tau(h_{ir\ell})\Vert p_\theta^\tau(h_{ir\ell})),\\
L_{\rm joint}&=L_{\rm GR}+\lambda\frac{\sum_{i\in B}m_iL_i^{\rm OPSD}}
                                      {\max(1,\sum_{i\in B}m_i)}.
\end{aligned}
```

$`\phi,\theta`$ 为冻结教师和学生，$`\tau`$ 是另一项只管软目标的温度，$`R`$ 是编号条数，$`B`$ 是批。前向 KL 对教师分布的每个词加权，对学生等价于软标签交叉熵加常数。温度缩放使 logit 梯度有 $`1/\tau`$ 因子，大温度师生差也约按 $`1/\tau`$ 缩小，原文用 $`\tau^2`$ 补偿。$`L_{\rm GR}`$ 保留各底座原始有标签目标和辅助项，$`\lambda`$ 控蒸馏强度，分母处理零记忆样本批。无独立强化学习奖励。附录给共同前缀的局部分析：同时收到权重 $`\alpha`$ 的真值独热 $`e_y`$ 与权重 $`\beta`$ 的教师 $`q`$ 时，展开交叉熵得到等效目标 $`(\alpha e_y+\beta q)/(\alpha+\beta)`$。温度与支路归一化不同的设置需要按原文局部假设使用这一结论。

**本文算例。** 两件物品共享编号首位，第二位教师给真实编号 0.3、竞争编号 0.7。同一前缀的硬标签与软目标并且权重各一，则真编号等效目标是 0.65、竞争为 0.35。若本条转移未在别的用户训练数据出现，则它只有真实标签目标，推理无需知道这条标签。

### 实现、数据、实验

```text
build cross-user transition set using training histories only
fit student on all examples and same-architecture teacher on memory examples
for each post-training batch:
    compute the original supervised loss on true IDs
    sample current-student IDs with rollout temperature
    score both models on identical sampled prefixes
    mask and normalize forward KL over memory examples
    update the student only; deploy unchanged decoding
```

Amazon Reviews 2023 的工业科学品、电子游戏、办公用品。TIGER、CARE、LatentR3 使用三层 256 码本和冲突位共四个 token，LETTER 保有自定义编号机制。主实验轻量 T5 两层编码、两层解码，宽 128，FFN 1,024，主尺度为 2.4M；附录还比较更深模型。学生预训练学习率千分之一，最多 300 轮。后训练最多 30 轮，学习率十万分之二，采样温度 0.7、蒸馏温度 1。验证集选择一到四条采样。原实现整批计算后掩码、逐步重算无 KV 缓存，开销随全批规模变化；表 3 的一条采样实验需 5–26 轮，学生预训练 108–300 轮。按阶段分别计时，TIGER 在工业科学品约 52 分钟初始学生训练、21 分钟后训练，在电子游戏为 128 和 36 分钟，未计教师训练。未见统一总 GPU 小时或 GPU 型号。

![MemOPSD 原文 Table 1](assets/mem-table1.png)

表 1（PDF 第 7 页）每域列 Recall@5/10 与考虑名次折扣的 NDCG@5/10，使用五次平均。相同底座成对比较：电子游戏 TIGER 的 NDCG@10 从 0.0452 到 0.0485，办公品 CARE 从 0.0250 到 0.0255。SASRec、BERT4Rec 等为独立离散 ID 对照。表 2 同一 CARE 的工业科学 NDCG@10，原底座 0.0228，真值前缀 KD 0.0224，完整法 0.0240；可将在线状态和继续训练效应区分开。

![MemOPSD 原文 Figure 5](assets/mem-fig5.png)

图 5（PDF 第 9 页）按三个数据集和两指标看，各色分别是一、二、四条采样，并列为四种底座。加采样并非必然涨分，工业科学的 LatentR3 偏好一条。划分只衡量历史中末相邻转移的复现，不能推出全面的分布外泛化。复现需锁定用户切分、编号映射、采样与 beam 搜索设定，以免跨用户标签泄漏。

<a name="paper-merge"></a>
<a name="user-content-paper-merge"></a>

## 2. Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation

首发 2026-12-18。论文链接的仓库可访问，核验时根目录只有 README。 [原文](https://arxiv.org/abs/2612.28478) · [v1 PDF](https://arxiv.org/pdf/2612.28478v1) · [作者仓库](https://github.com/WalkerWorldPeace/merge-guided-mopd)

### 原文 · 合并专家选择好的起点，再限制模仿造成的退步

直接从共同 SFT 出发，在线反复合并专家参数能提高恢复速度。若先用 SWUDI 或 TIES 做强初始化，试验显示重复合并的增益小得多。新风险是合并体在某些领域已经领先教师，普通 OPD 仍把教师不喜欢的学生 token 判负。作者用冻结的合并体提供相对于共有底座的偏好偏移，把停止概率单独还给领域专家，并用可核验的好答案对负信用减半。

![Merge-Guided MOPD 原文 Figure 4](assets/merge-fig4.png)

图 4（PDF 第 7 页）左边只合并专家一次。中间对同一学生前缀用领域专家、合并体和共有底座构造目标；右边已验证正确且被目标压低的内容 token 减轻惩罚。结束推理、结束全文、继续三类沿所有有效前缀单独对齐。

### 公式与推导

```math
\begin{aligned}
z_Q(v\mid h,d)&=z_{E_d}(v\mid h)+\rho_d[z_M(v\mid h)-z_B(v\mid h)],\\
Z_Q&=\sum_{u\in\mathcal V_{\rm cont}}\exp z_Q(u),\\
q_d(v)&=\begin{cases}
p_{E_d}(v),& v\in\mathcal T_{\rm stop},\\
(1-P^{\rm stop}_{E_d})\exp z_Q(v)/Z_Q,&v\in\mathcal V_{\rm cont},
\end{cases}\\
\bar p&=(p(k_{\rm think}),p(k_{\rm eos}),1-P^{\rm stop}).
\end{aligned}
```

$`d,h,v`$ 是领域、学生采样前缀、候选词。$`E_d,M,B`$ 为该领域专家、冻结合并体、共有底座，$`z`$ 为各模型词表 logit。$`\rho_d`$ 表示合并体偏好介入量，设零还原专家内容条件分布。$`\mathcal T_{\rm stop}`$ 含两种停止码，$`\mathcal V_{\rm cont}`$ 为其余内容，$`P^{\rm stop}`$ 为两种停止概率总和。$`Z_Q`$ 对内容重新归一化，再乘专家的继续概率，保证总质量 1。内容词对的 log-odds 差仅取决于 $`z_Q`$ 之差，因此有效保留偏移。

```math
\begin{aligned}
A_{it}&=\log q_{d_i}(y_{it}\mid h_{it})-\log p_\theta(y_{it}\mid h_{it}),\\
w_{it}&=\begin{cases}
1/2,&J_{d_i}(x_i,y_i)=1,\ y_{it}\in\mathcal V_{\rm cont},\ A_{it}\lt0,\\
1,&\text{otherwise},
\end{cases}\\
L_{\rm stop}&=\frac1{|{\cal B}|}\sum_i\frac1{T_i}\sum_t
\mathrm{KL}(\bar p_{E_{d_i}}(h_{it})\Vert \bar p_\theta(h_{it})),\\
L&=-\frac1{|{\cal B}|}\sum_i\frac1{T_i}\sum_t
       \mathrm{sg}[w_{it}A_{it}]\log p_\theta(y_{it}\mid h_{it})+L_{\rm stop}.
\end{aligned}
```

$`i,t,T_i,\mathcal B`$ 表示样本、位置、有效回复长度和批；$`y_{it}`$ 为学生生成词，$`J`$ 只在正常结束且通过该域验证时为一。$`A`$ 设置停梯度，采样时对它取期望是负逆 KL；$`w`$ 缩放已验证回答的负内容信号，正值与终止词不减。原文截断回复不加采样优势，仍算停止损失。$`L_{\rm stop}`$ 对停止三分类做前向 KL，因而学生即使很少采到 EOS，这一项也能改其概率。验证只作调权，未给独立强化学习奖励。

**本文算例。** 专家两个停词权 0.05 与 0.15。偏移后内容两词相对权 3 比 1，归一后各取 0.60、0.20。学生给第二内容词 0.40，则优势约为 −0.693；续写后来通过验证，更新所用为 −0.347，仍保留纠正但不把可用写法强抹掉。

### 实现、成本和实验

```text
merge aligned expert checkpoints once and initialize the trainable student
for each domain-balanced prompt batch:
    sample a fresh student response and cache its token probabilities
    build proxy content logits; preserve the expert stop mass
    verify the final answer when that domain has a verifier
    mask truncation and attenuate negative content credits on valid replies
    take one student update with the separate three-way stopping KL
deploy the student without the experts or the merge reference
```

SmolLM3-3B 三位 RL 专家教数学、代码、指令遵循。Qwen3-4B 五位共享 OpenThoughts3 SFT 的专家涵盖医、法、金融、指令与工具，其中混有 SFT 和 RL。复用 Open-MOPD 或 IM-MOPD 训练池，排除验证测试重叠；每步 128 题，100 步 12,800 题，每题一条，温度 1、top-p 1、上限 16,384。SmolLM3 三域 $`\rho=0.5`$，Qwen 只对法和指令用 0.5。原文称一次合并低于两分钟、同硬件 25 步对 100 步有 4.1 倍实际时长比，未提供可外推到不同 GPU 的总卡时。

![Merge-Guided MOPD 原文 Table 3](assets/merge-table3.png)

表 3（PDF 第 10 页）定义每域恢复为 $`100(S_d-B_d)/(T_d-B_d)`$，其中 $`S,B,T`$ 是学生、SFT 与专家的域分。超过 100 代表超专家差距标尺，分母小使比值敏感。三域 SWUDI 普通 96.11 对完整算法 102.49，Qwen 表 4 分别 95.66 和 99.96。主要比较同初始化、同题顺序、三种种子。外部 Open-MOPD、IM-MOPD 的起点、题数和训练设置不同，外部恢复仅作参照。

![Merge-Guided MOPD 原文 Figure 5](assets/merge-fig5.png)

图 5（PDF 第 11 页）左图横轴千条题，右图为步，纵轴为平均恢复。星号 25 步证据是合并初始化后做**普通** MOPD，说明速度首先来自起点。表 5 的一个种子消融，在已有偏移和减权时加停止校正，Qwen 中途平均 96.84 → 97.83，IFBench 截断 0.97% → 0.58%。完整方法期末并非所有域都最好；验证错误与模型之间 token 兼容性仍限制复现，目前无完整代码可查。

<a name="paper-depth"></a>
<a name="user-content-paper-depth"></a>

## 3. A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth

首发 2026-12-18。作者仓库有训练、推理、配置和评估目录。 [原文](https://arxiv.org/abs/2612.28238) · [v1 PDF](https://arxiv.org/pdf/2612.28238v1) · [代码](https://github.com/ModalityDance/Depth-MOPD)

### 原文 · 在学生经过的中间层融合多位专家

作者把每层的隐向量经各模型已有的最终归一化和词表头读成词概率。相对底座，有些专家在中后层的改动远大于输出层，普通 MOPD 做完后内部差距仍可能很大。Depth-MOPD 总是训练输出，另外每步选三层。每个被选层只在学生当时觉得可能的候选词上对比三个专家。某教师相对其共有底座学到的方向若与它建议学生移动的方向一致，给更大权重；最后在每层复用这次损失，下一步优先监督最近仍有大差距的层。

![Depth-MOPD 原文 Figure 3](assets/depth-fig3.png)

图 3（PDF 第 5 页）左图灰向量是教师相对初始底座的变化，橙向量是给当前学生的建议。方向一致的教师在中间获得较宽权带；右图是层的在线调度，优先并保留探索，不额外跑全词表诊断。

### 公式与推导 · 从候选词优势到按层调度

```math
\begin{aligned}
z_{X,t}^\ell(v)&=\log\mathrm{softmax}\!
     \bigl(W_X\,\mathrm{Norm}_X(h^\ell_{X,t})\bigr)_v,\\
\mathcal K^\ell_t&=\mathrm{TopK}(p^\ell_{S,t},K),\qquad
q(v)=p^\ell_{S,t}(v)/\sum_{u\in\mathcal K}p^\ell_{S,t}(u),\\
s_m(v)&=z_{T_m}(v)-z_B(v),\qquad d_m(v)=z_{T_m}(v)-z_S(v),\\
\langle a,b\rangle_q&=\sum_{v\in\mathcal K}q(v)(a(v)-\mathbb E_q a)(b(v)-\mathbb E_q b),\\
c_m&=r_m\left[\frac{\langle s_m,d_m\rangle_q}{\|s_m\|_q\|d_m\|_q}\right]_+,\\
w_m&=\frac{c_m}{\max(\sum_jc_j,\epsilon_{\rm norm})},\qquad
\widehat z_T(v)=\sum_m w_m z_{T_m}(v).
\end{aligned}
```

$`X,\ell,t,v`$ 为模型、深度、响应位置与词，$`h^\ell_{X,t}`$ 为隐状态，$`W_X`$ 和归一化是本模型已有层。$`z_X`$ 是全词表 logprob，$`\mathcal K`$ 是每层随学生前缀的 top-$`K`$，$`q`$ 在该集合中归一。$`T_m,S,B`$ 是第 $`m`$ 位专家、学生和初始底座。两差向量 $`s_m,d_m`$ 分别反映专家特化与纠偏。$`r_m`$ 仅在加权协方差和两个范数都超过阈值时为一，否则直接令 $`c_m=0`$，避免零分母；原文阈值分别为百万分之一、亿分之一。$`[z]_+=\max(0,z)`$。加权居中令所有词同加常数不变；余弦取正后归一成 $`w_m`$。附录推导，logit 改变引起一阶概率变化 $`\delta p_v\approx p_v(\delta z_v-\mathbb E_p\delta z)`$，局部 Fisher 内积就有这种加权居中形式。$`\widehat z_T`$ 是对数加权和，等价于取概率几何积的对数，原公式不额外做 teacher logits 的 softmax。无专家通过时中层复制停梯度的学生目标，产生零更新。

```math
\begin{aligned}
\widetilde L_\ell
 &=\frac{\sum_t \widetilde m_t\sum_{v\in\mathcal K^\ell_t}
       \mathrm{sg}[q(v)(z_S(v)-\widehat z_T(v))]\,z_S(v)}
       {\sum_t\widetilde m_t},\\
L&=L_{\rm out}+\frac1k\sum_{\ell\in S_n}\widetilde L_\ell,\\
Q_\ell&\gets\beta Q_\ell+(1-\beta)\mathrm{mean}_b|\widetilde L_{\ell,b}|,
 \qquad N_\ell\gets N_\ell+1 .
\end{aligned}
```

$`\widetilde m_t`$ 需同时位于最后 2,000 个响应 token 且有输出层指导，末层对所有响应位置使用原纠正目标，路由用未加权、未居中的余弦。概念上输出损失是词表逆 KL 对回复位置取均值，实际只在学生 top-16 候选上计算。$`\mathrm{sg}`$ 冻住 KL 风格的各词系数，梯度只从第二个 $`z_S`$ 回到语言头和学生块。$`S_n`$ 是第 $`n`$ 步选中的层，$`k=3`$。$`Q_\ell,N_\ell,\beta,b`$ 是损失平滑值、访问计数、0.9 EMA 系数和微批。选一层访问最少的探索，再选两层当前分最高的利用，只更新已选层。老师信号本身是本轮损失，无额外结果奖励。

**本文算例。** 两个候选词各有 0.5，专家甲强化第一个、压第二个，给学生也沿相同方向，余弦 +1；专家乙的两种方向相反，余弦 −1，归零。若只有甲留下，中层直接用甲目标。如果三位都没过门，目标等于学生，继续由已分配的输出训练和其他层提供信号。

### 实现、成本和实验

```text
sample two student trajectories per prompt in three balanced domains
choose the least-visited block plus two blocks with largest recent losses
record the student's top-16 at these blocks and at the output
run frozen base and specialist readouts on the same visited prefixes
fuse per-layer targets, mask inactive positions and backpropagate
reuse batch losses for the selector and checkpoint its state
at inference run only the trained student
```

DeepSeek-R1-Distill-Qwen 1.5B、7B 同架构 28 层，SmolLM3-3B 为 36 层。同尺度老师三位，源数据为 DAPO-Math-17K、DeepCoder、Rubrics-To-Tokens HIR；Qwen 各用平衡 2,400 题，3B 为 49,869 提示，分别 150、100、150 步。全词表归一化逐 32 token 块避免同时驻留各层的大张量。表 2 的 1.5B 相同硬件和步数：全层 18.25 GPU 小时，动态层 11.00，随机层 10.93；综合恢复分别 88.82%、93.42%、86.57%。论文定量成本口径是该消融，未见所有尺度的 GPU 总账。

![Depth-MOPD 原文 Table 1](assets/depth-table1.png)

表 1（PDF 第 6 页）按尺度、数学、代码、指令读。Overall Rec. 对各域差值先相加再取比，和 Mean Rec. 各域取比再平权不同。1.5B 域路由 MOPD 77.29，Depth-MOPD 91.79；7B 两者 78.11、89.86；3B 为 80.77、88.94。3B Latent-MOPD 的 101.82 在该尺度高于本法，说明结论主要相对只看输出的基线。某些 Qwen 对照锚点沿用已有评估设置，训练对照内部仍共享锚点。

![Depth-MOPD 原文 Figure 4](assets/depth-fig4.png)

图 4（PDF 第 6 页）横轴训练步、纵轴从第一层到输出的归一深度。只画两条利用层，非最少访问探索层。相同规则在 1.5B 最后留在约 0.8，在 3B 从中段移到约 0.6 至 0.7。表 3 在匹配消融中，用词预测比直接对齐归一隐向量恢复更高。现有机制依赖共享词表及层形状，不能直接宣称可跨异构教师；层损失幅度也只是一种选择信号。

<a name="paper-anchor"></a>
<a name="user-content-paper-anchor"></a>

## 4. Anchor-Conditioned On-Policy Distillation for Concept Erasure in Text-to-Image Generative Models

首发 2026-12-18。作者仓库有训练入口、配置和评估目录。下面聚焦概念抑制及保留能力，实验数字为论文测试条件。 [原文](https://arxiv.org/abs/2612.28284) · [v1 PDF](https://arxiv.org/pdf/2612.28284v1) · [代码](https://github.com/Coffeeloveman/AC-OPD)

### 原文 · 先纠正学生自己走到的早期生成状态

从噪声到图像的连续模型反复预测一步速度。作者先把传统概念擦除模型作为冻结教师，两者读同一目标提示，在学生自己的早期转移上匹配。AC-OPD 则不需额外训练擦除教师：固定原底座、给它中性锚点提示；学生仍根据待压制目标的提示滚动，再用教师在同一状态的锚点转移纠正它。只在早期下注入损失，部署沿整个时间轴用同一个 LoRA 学生生成。

![AC-OPD 原文 Figure 2](assets/anchor-fig2.png)

图 2（PDF 第 5 页）左侧现场产生学生的带噪状态，中间红色学生目标提示与绿色教师中性提示分开，横向两个预测都来自同一个状态。右侧匹配转移均值，回传只到学生的 LoRA，教师与滚动路径冻结。

### 公式与推导

```math
\begin{aligned}
\dot x(t)&=v(x(t),t,c),\qquad \Delta t_i=t_{i+1}-t_i,\\
\mu_s(x_i,t_i,c_e)&=x_i+\Delta t_i v_s(x_i,t_i,c_e),\\
\mu_\star(x_i,t_i,c_\star)&=x_i+\Delta t_i v_\star(x_i,t_i,c_\star),\\
L_\star&=\mathbb E_{\tau_s\sim p_s(\cdot\mid c_e)}
 \frac1{T_{\rm early}}\sum_{i=0}^{T_{\rm early}-1}
 \left\|\mu_s(x_i,t_i,c_e)-\mu_\star(x_i,t_i,c_\star)\right\|_2^2 .
\end{aligned}
```

$`x(t),v,c`$ 是潜变量、速度和提示条件，$`i`$ 为离散滤噪步，$`\Delta t_i`$ 含采样方向的正负。学生从高斯噪声采 $`x_0`$，由自身速度 Euler 迭代；$`\tau_s,p_s`$ 指学生路径及其分布。$`c_e`$ 为待压制目标条件。普通擦除教师 OPD 的 $`\star=E,c_\star=c_e`$，AC-OPD 的 $`\star=0,c_\star=c_a`$，$`c_a`$ 为中性锚。$`T_{\rm early}`$ 只计噪声起点后的早期转移。展开同一个 $`x_i`$ 的两边，状态项抵消，损失等于 $`(\Delta t_i)^2\|v_s-v_\star\|_2^2`$；所以即使每项分母相同，大时间步也可能有更强的梯度。原文全程通式是每步半平方和，具体早期目标是上式按步平均。没有单独奖励或反传穿过这条 ODE 轨迹。

**本文算例。** 标量状态 1.0，时间步 −0.1，学生提议速度 2，教师给 0.5。两下一状态分别 0.80 和 0.95，平方差为 0.0225，与 $`0.01(2-0.5)^2`$ 一致。改到步长 −0.05，其余相同，平方差仅四分之一。

### 实现、成本和实验

```text
initialize student LoRA and freeze a reference copy of the base
for each optimization batch:
    run the current student under the target prompt from random noise
    save the early Euler states and stop rollout gradients
    evaluate the frozen copy with a neutral anchor at those states
    regress one-step means and update LoRA once
infer with the adapted student for all denoising steps
```

主底座 FLUX.1-dev，另测 Z-Image Turbo。FLUX 用 28 步 Euler 推理，训练只用头 10 步，前 10 个单流块内 LoRA rank 8、缩放 8，AdamW。单次采样批四张，主实验两类抑制任务分别 20 步和 100 步，学习率千分之一和万分之一。原文在 RTX PRO 6000 Blackwell 上跑，未列总训练 GPU 小时。训练从噪声与提示现场形成轨迹，目标提示在训练中打乱词序，锚点固定。角色实验每类构造 1,000 条评价提示，单图判定用 Qwen3.5-9B；保留用 COCO 图文匹配与 GenEval 组合能力。论文以模型型号报告底座，未在方法表报告有效被更新参数量。

![AC-OPD 原文 Table 2](assets/anchor-table2.png)

表 2（PDF 第 7 页）左侧是五目标每千张的被检出个数，越小代表该测试中越少出现；右侧为 GenEval 越大越好。FLUX.1-dev 平均 949.40 个、GenEval 65.97，CA 39.00、60.44，加同状态 OPD 后 1.80、64.81；AC-OPD 0.60、64.30。其他擦除对照包括 ESD、EraseAnything 与 EraseFlow。不能把自动判定中低值当作彻底删除，仍可能有漏检或条件外出现。

![AC-OPD 原文 Table 13](assets/anchor-table13.png)

表 13（PDF 第 23 页）固定底座，比 5、10、15、20、28 步监督，按平均残留率和 GenEval 一起读。AC-OPD 的 10 步为 1.76%／65.86，28 步为 21.05%／66.61；表 14 固定损失分母的 28 步仍有 6.67% 残留率。原文也以不同锚点和有无在线状态做对照，锚的语义仍可能影响保留。结论限于评测里的概念、提示和底座，不等于鲁棒删除保证。复现时比对调度时间网格、LoRA 位置、随机种子及同预算离线对照。

<a name="paper-photo"></a>
<a name="user-content-paper-photo"></a>

## 5. PhotoDAgger: On-Policy Distillation of Self-Play Driving Policies into End-to-End Planners via Render-to-Photo Feature Translation

首发 2026-12-18。未核实本论文专用训练仓库。论文另引用模拟器 PufferDrive，这不是本文的完整实现。以下为仿真研究解读。 [原文](https://arxiv.org/abs/2612.28250) · [v1 PDF](https://arxiv.org/pdf/2612.28250v1) · [上游模拟器](https://github.com/Emerge-Lab/PufferDrive)

### 原文 · 把在线专家标签搬到照片特征里

教师先在只读结构化状态的模拟器用自博弈强化学习。学生用四路图像。学生在模拟器自己开到的状态只有渲染图，历史人类地图状态却可配照片和同位置渲染。作者分成四格：学生走到的状态由教师标记渲染；历史状态的渲染由人类轨迹标记；历史照片另有教师标记和原人类标记。先四格共同训练编码器和规划器，再在成对历史状态拟合渲染到照片的特征转换器，最后用它转换学生刚走到的新状态，仅继续训练规划器。部署直接读照片。

![PhotoDAgger 原文 Figure 3](assets/photo-fig3.png)

图 3（PDF 第 4 页）从左往右是自博弈教师、四格共训、历史成对拟合、学生访问状态上的规划器更新和推理。蓝色冻结节点与橙色训练节点要分阶段读。第三阶段只有在线渲染状态经过转换器，照片和其他历史输入走原编码器；推理图不含转换器。

### 公式与推导

```math
\begin{aligned}
E_s&=E(x_s),\qquad E_r=E(x_r),\\
L_{\rm reg}&=\|\Phi(E_s)-E_r\|^2+\|\Psi(E_r)-E_s\|^2,\\
L_{\rm cyc}&=\|\Psi(\Phi(E_s))-E_s\|^2+\|\Phi(\Psi(E_r))-E_r\|^2,\\
L_{\rm fun}&=\mathrm{mean}_{\tau\in\{\mathrm{teach},\mathrm{human}\}}
 d(f(\Phi(E_s),\tau),f(E_r,\tau)),\\
L_\Phi&=L_{\rm reg}+\lambda_{\rm cyc}L_{\rm cyc}+\lambda_{\rm fun}L_{\rm fun}.
\end{aligned}
```

$`x_s,x_r`$ 为同一记录状态的渲染和照片，$`E`$ 为共有编码器，$`f`$ 为规划器，$`\Phi,\Psi`$ 是双向各自学习的转换，$`\Psi`$ 对应原文 $`\Phi^{-1}`$，没有数学上强制精确可逆。$`\|\cdot\|^2`$ 实现按特征与 token 取均方。$`\tau`$ 是标签来源，作为可学习向量加到 ego query，$`d`$ 对单预测为轨迹 L1，评分型还比较候选轨迹及对应分数。$`\lambda_{\rm cyc}=0.1,\lambda_{\rm fun}=1`$。单方向平方误差的最优值接近从渲染可预测的照片条件均值，可能丢可选细节；循环回归约束可逆性，功能损失再保留冻结规划器真正使用的特征。模型分别输出 0.87M 参数的正逆转换网络，残差出口零初始化，因此开始时近恒等。

**训练目标的区分。** 原文教师用 PPO 优化折扣累积模拟奖励，包括路径进度、行驶区域合规、碰撞或逆向惩罚和舒适性等，附录表 S1 给各项权。学生首段与末段做教师和人类的轨迹监督；评分规划器的候选轨迹分支依赖不同来源标注，评分分支使用从模拟场景估出的碰撞、路域、进度与舒适度指标等，不把来源当作分数真值。对候选执行的选择可简写为 $`a^*=\arg\max_{a\in\mathcal A_\tau}\widehat s(a)`$，$`\mathcal A_\tau`$ 是该来源条件下的 64 个建议，$`\widehat s`$ 是学得的评分。部署用人类来源的候选，但评分学习也用教师见过的状态。详尽优化和数据去噪见原文附录，不能把此得分替代真实安全保证。

**本文算例。** 为便于手算令 $`E_s=1,E_r=2,\Phi(e)=e+0.8,\Psi(e)=e-0.6`$，正反残差分别 −0.2 和 0.4，$`L_{\rm reg}=0.20`$。回环偏差各 0.2，$`L_{\rm cyc}=0.08`$。若临时简化冻结规划器为 $`f(e)=2e`$，绝对输出误差 0.4，$`L_\Phi=0.608`$。这个例子展示接近照片的特征仍可因下游敏感性产生更大规划差异。

### 实现、数据、成本和限定

```text
train a frozen self-play simulator teacher on vector state
co-train encoder and planner on four cells of logged and visited states
freeze both and fit forward/inverse feature mappings on paired logs
run the student again in the simulator with frozen translated features
fork visited states for teacher labels and adapt the planner on those
keep logged data and source tags in the adaptation mix
evaluate from photos with the human source tag and no translator
```

训练教师约万亿 agent steps、8 GPU。教师看有特权的结构化状态，八张合成地图、12 个城市切片。学生模拟器使用 22 个较细地图切片，历史数据为 NAVSIM navtrain 的 85K nuPlan 帧、四路照片。教师分叉在同一状态预测，异常或明显离开道路的标注过滤。学生 DINOv2 ViT-S/14、LoRA 与学习场景 token，每相机 16 个 256 维；共训先低像素 50M 模拟器步、再高像素 25M，末段 5M。共训初期按递减概率混合教师接管，末段学生访问为主。原文未披露总学生参数、统一训练 GPU 小时和真实道路试验。数据的在线性是仿真访问分布的属性，照片历史配对仍是离线的。

![PhotoDAgger 原文 Table 1](assets/photo-table1.png)

表 1（PDF 第 6 页）按是否有人类标注、是否有学生访问、是否用特征转换读。在 345 个 HUGSIM 重建情景中，行为克隆 HD 0.322、路线完成 0.431，完整法 0.408、0.498；Gigapixel 风格 0.320、RAP 风格 0.310。NAVSIM navhard 的 EPDMS 为 44.8 对行为克隆 42.9，对无转换带来源标签共训 45.0。三个种子报告误差，薄弱项包括舒适度。外部对齐对照是论文重实现，不能与原论文数字作无条件比较。

![PhotoDAgger 原文 Table 3](assets/photo-table3.png)

表 3（PDF 第 6 页）末段同 5M 步，从同一共训开始。无转换 HD 0.334、只回归 0.384、完整 0.408；末段解冻转换器掉到 0.337，改在历史而非学生访问状态用转换则为 0.276。前三个损失并非效果可加，循环项单独叠加也未提高。因渲染域对齐只拟合记录对，访问状态隐含外推。评测为模拟回路和图片条件基准，实际道路泛化、额外传感条件、独立重训资源仍未检验。

## 基础阅读

- 先了解为什么用学生在线前缀询问教师，以及在词表上比较哪种分布。 [Thinking Machines Lab 团队文章](https://thinkingmachines.ai/blog/on-policy-distillation/) · [GKD 基础论文](https://proceedings.mlr.press/v235/agarwal24a.html) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)
- 想理解跨层读出和专家权重合并，可以从 Transformer 的中间预测与任务向量干涉读起。 [Tuned Lens 论文](https://arxiv.org/abs/2303.08112) · [TIES-Merging 论文](https://arxiv.org/abs/2306.01708)
- 图像研究中的连续速度与闭环规划中的状态采样可分开入门。 [Flow Matching 基础论文](https://arxiv.org/abs/2210.02747) · [Diffusers 调度器文档](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete) · [DAgger 基础论文](https://proceedings.mlr.press/v15/ross11a.html)
