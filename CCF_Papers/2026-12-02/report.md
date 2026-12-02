# CCF 论文图文精读 · 2026-12-02

## 快速导读

**1. Polar Express**　Muon 要把矩阵梯度调整成各个有效方向更均衡的更新，但每次精确分解太贵。作者先估计这些方向的强度范围，再为每一轮挑一个变换，尽量缩小最难处理方向的误差。系数可以提前算好，训练时只做矩阵乘法；接近目标后再做几轮更精细的调整。[查看精读](#paper-polar)

**2. WASI**　微调时，权重和反传需要暂存的激活都占空间。作者先找出每层权重里最重要的方向，把原矩阵换成两个较小的矩阵；再对一批样本的激活分别压缩样本、位置和特征三个维度。更新后由上一轮方向出发做校正，省去反复完整分解。推理时继续使用压缩后的权重。[查看精读](#paper-wasi)

**3. 低精度 Flash Attention**　每一步只有很小的舍入误差，训练为什么仍会突然崩溃？作者固定数据顺序并替换单个运算，找出多个注意力分数并列最高时容易出错的位置，再追踪误差如何在许多步里沿相似方向累积。修复只改变并列时算指数所用的偏移量，让精确算术下的注意力保持等价。[查看精读](#paper-flash)

**4. Riemannion**　一对 LoRA 因子可以换成另一对，乘积不变，但普通优化器下一步可能走向不同地方。作者在实际更新矩阵上找能保持低秩的小步方向，把过去的动量转到当前方向空间，再做 Muon 式调整。最后把更新压回既定秩，并借第一批数据的梯度选择起始方向。[查看精读](#paper-riem)

**5. W2T**　有很多现成的 LoRA，逐个加载运行才能知道哪个好，代价很高。作者先把等价的 LoRA 因子整理成同一种矩阵表示，再把每层的主要更新方向编码成小段信息，聚合成整个适配器的表示。随后用它预测属性或分数，也可以拿一个小样本适配器去检索更合适的候选。[查看精读](#paper-w2t)

## 篇目与核验

| 论文 | 2026 主会 | CCF | 展示 | 首次公开 | OpenAlex 引用 |
| --- | --- | --- | --- | --- | ---: |
| [Polar Express](#paper-polar) | ICLR | A | Oral | 2025-05-22 | 167 |
| [WASI](#paper-wasi) | ICLR | A | Oral | 2025-10-10 | 2 |
| [低精度 Flash Attention](#paper-flash) | ICLR | A | Oral | 2025-10-05 | 17 |
| [Riemannion](#paper-riem) | ICLR | A | Poster | 2025-07-16 | 26 |
| [W2T](#paper-w2t) | EMNLP | B | Poster | 2026-03-16 | 9 |

等级据 CCF 正式第七版物理页 57、58。录用和展示形式来自 ICLR 正式论文集及日程、ACL Anthology 及 EMNLP 主会日程。OpenAlex 引用为北京时间 2026-12-02 快照，W2T 的预印本 DOI 与会议 DOI 匹配同一索引。首发日期据可核验的 arXiv v1 UTC 日期。[CCF 目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 日程](https://2026.emnlp.org/program/)

实验数字来自所列正式论文。手算、推导简化和伪代码为本文解释。代码做静态阅读。清单保留原图页码、版本和哈希。

<a name="paper-polar"></a>
## 1. The Polar Express: Optimal Matrix Sign Methods and their Application to the Muon Algorithm

**直觉与问题。** 把很强和很弱的两个梯度方向放在一起，只用全局倍数缩放，弱方向相对仍然很弱。Muon 取动量矩阵的极因子，在非零奇异方向上把各奇异值移到一附近。GPU 适合大量乘加，训练中反复做完整 SVD 很贵。Polar Express 用少数矩阵乘法逼近这个操作，特别关注前几轮能做到什么。

```math
\begin{aligned}
M&=U\Sigma V^\top,\qquad \mathrm{polar}(M)=UV^\top,\\
p_t(x)&=a_t x+b_t x^3+c_t x^5,\\
X_{t+1}&=a_tX_t+b_tX_t(X_t^\top X_t)
                      +c_tX_t(X_t^\top X_t)^2,\\
p_t^\star&=\arg\min_{p\in\mathcal P^{\rm odd}_d}
                      \max_{x\in[\ell_t,u_t]}|p(x)-1|.
\end{aligned}
```

$`M`$ 是某权重矩阵的动量；$`U,V`$ 为左右奇异向量矩阵，$`\Sigma`$ 保存非零奇异值。$`X_t`$ 是迭代结果，$`a_t,b_t,c_t`$ 为五次多项式系数，$`\mathcal P_d^{\rm odd}`$ 限定为次数至多 $`d`$ 的奇多项式，$`\ell_t,u_t`$ 给出当前区间。将 SVD 代入 $`X_t(X_t^\top X_t)^j`$，中间因子消掉，得到对每个奇异值独立施加 $`x^{2j+1}`$。在精确运算和区间假设下，极因子的谱范数误差就等于最大标量误差。每轮求最小最大误差，用多项式像集的最小和最大值更新区间。论文证明这个逐轮选择对给定次数和轮数的组合在最坏情形下最优；实用 BF16 版加入缓冲系数，目的在于稳健性。

**手算。** 以 $`M=\mathrm{diag}(0.2,0.8)`$ 举例。在一阶奇多项式 $`p(x)=ax`$ 中，对称化两端误差解出 $`0.2a-1=-(0.8a-1)`$，所以 $`a=2`$。结果 0.4、1.6 的最坏误差为 0.6，小于原先 0.8。实际五次多项式多出自由度，直接逐点套一阶系数不能复现原算法。

```text
interval = initial_singular_value_bounds
for iteration in range(T):
    polynomial = solve_scalar_minimax(interval, odd_degree=5)
    save_coefficients(with_precision_safeguards(polynomial))
    interval = next_bounds(interval, polynomial)
for matrix_momentum in optimizer_step:
    x = normalize_by_frobenius(matrix_momentum)
    for coefficients in cached_coefficients:
        x = apply_odd_matrix_polynomial(x, coefficients)
    use_x_as_muon_direction()
```

![最小最大多项式如何改变区间](assets/polar-fig2.png)

图 原文 Fig. 2，ICLR 正式 PDF 物理第 5 页。黑线为目标 1，横轴为输入奇异值，左端下界 0.03。看各轮的整个像区间，展示的是数学构造而非模型得分。

![极因子谱范数误差](assets/polar-fig3.png)

图 原文 Fig. 3，ICLR 正式 PDF 物理第 8 页。左右是合成矩阵和 GPT-2 权重梯度。相同五次多项式预算下对比 Newton-Schulz、Jordan、You；下界误设会拖慢初期，误差轴表示相对极因子的谱范数误差。

![训练步时与极分解迭代数](assets/polar-fig5.png)

图 原文 Fig. 5，ICLR 正式 PDF 物理第 10 页。用同一 GPT-2-Small 和 1B FineWeb tokens 对比迭代轮数与精确 SVD，左轴看最终验证损失，右图看中位单步秒数。

**数据、训练、效果。** GPT-2-Small 124M 与 Large 774M，词表 50,257、上下文 1024。在 FineWeb 的 1B tokens 上训练一轮，batch 32，4 张 H100、BF16。学习率前 40% 保持，之后线性衰减。矩阵参数通常用 Muon，词嵌入、输出嵌入等用 AdamW。训练仍是下一 token 交叉熵，Polar Express 改的是更新方向。离线以 float64 求系数，在线代码使用缓存的五次多项式和 BF16。正式版实施例假设奇异值下界 1e-3，并加入 1.01 的系数缓冲与初始缩放余量。已核对 GPT-opt 的 polar 分支如何选择极因子近似，并将词嵌入等参数交给 AdamW。1B、无权重衰减的小模型扫参中，最佳验证损失 3.588，对 You 3.629、Jordan 3.639、AdamW 4.197。另有 Large 10B token 对照。超过约五到六轮，精确极因子未在该消融带来更低损失。论文有单步计时与硬件口径，未找到每次主实验的总 GPU-hours、峰值显存和费用。下界不准、矩阵近秩亏、超大模型或不同低精度内核，都会改变实际表现。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/df88b275bef31ac96c85f0c4013734fc-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006554) · [作者极分解实现](https://github.com/NoahAmsel/PolarExpress) · [训练分支](https://github.com/modichirag/GPT-opt/tree/polar) · [SVD 基础](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/)

<a name="paper-wasi"></a>
## 2. Efficient Resource-Constrained Training of Transformers via Subspace Optimization

**直觉与问题。** 微调时，一个大矩阵可能只需要少量方向就能保留多数信息。训练还要存很多激活，光减少可训练参数不一定减少这些临时量。WASI 同时压缩线性层权重和反传保存的激活，分别用矩阵子空间和张量子空间控制误差。训练小步更新时复用上一批的基，减少反复分解成本。

```math
\begin{aligned}
k&=\min\left\{j:\frac{\sum_{m=1}^j\sigma_m^2}
                              {\sum_m\sigma_m^2}\ge\epsilon\right\},\\
Q_{t+1}&=\mathrm{orth}(W_{t+1}W_{t+1}^\top Q_t),\\
\widetilde W&=QR,\qquad R=Q^\top W,\qquad
Y=X R^\top Q^\top .
\end{aligned}
```

$`\sigma_m`$ 是降序奇异值，平方和是权重 Frobenius 能量，$`\epsilon`$ 是阈值。$`Q_t`$ 是上一更新后的左正交基，$`R`$ 把输入映入低维子空间。乘 $`WW^\top`$ 会放大主奇异方向，再用 $`\mathrm{orth}`$ 重新正交化。实际实现先用 SVD 初始化，之后通过两次瘦乘法避免构造大矩阵。上式用了正交基记号，与论文把奇异值吸收到左因子的表示等价。前向两次小乘法；对 $`Y=X\widetilde W^\top`$ 的梯度链式法则为 $`\nabla_W\mathcal L=(\nabla_Y\mathcal L)^\top X`$ 和 $`\nabla_X\mathcal L=(\nabla_Y\mathcal L)\widetilde W`$。压缩复原则用近似 $`X,\nabla_Y\mathcal L`$ 参与计算，目标函数仍是具体下游任务的监督损失。

```math
\widetilde X=\mathcal G\times_1 U_1\times_2 U_2\times_3 U_3,\qquad
\mathrm{size}(\widetilde X)=r_1r_2r_3+\sum_{m=1}^3 D_m r_m.
```

$`D_m`$ 是批次、序列和通道三个维度的大小，$`r_m`$ 是相应保留秩，$`\mathcal G`$ 是压缩核，$`U_m`$ 是每个维度的方向，$`\times_m`$ 表示沿该轴相乘。每个轴先展开成矩阵求子空间。预调时逐层用同一批数据比较完整激活与重建激活导出的权重梯度，取差的 Frobenius 范数作误差代理，论文称为 activation perplexity。动态规划用这个代理筛选激活秩，训练时复用并更新上轮方向。该存储公式算的是元素数，部署还要加上优化器状态、未压缩层和工作区。

**手算。** 奇异值 4、3、1 的平方和是 26，保留一项只得 16/26，保留两项得 25/26，阈值 0.9 会选两项。一个 $`8\times16\times32`$ 的激活共有 4096 元素，保留 $`2,4,8`$ 后核为 64，三个基为 16、64、256，共 400 元素。约 10.24 倍只适用于该张量。

```text
calibrate_layer_ranks(model, permitted_quality_drop)
for batch in fine_tuning:
    compressed_weights = update_weight_subspaces(warm_start=True)
    activations = forward_with_low_rank_weights(batch)
    store_tucker_factors_for_backward(activations)
    update_using_approximate_backward()
infer_with_factored_weights()
```

![WASI 正反向总览](assets/wasi-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 1 页。权重和激活是不同路径，图中标的 WSI 与 ASI 在反向计算时相接。流程图没有实测基线。

![TinyLlama 的局部资源口径](assets/wasi-fig7.png)

图 原文 Fig. 7，ICLR 正式 PDF 物理第 9 页。由右往左可看到资源减少的同时比较准确率。每个点只统计从末端开始被微调的层，不能外推为整机峰值下降。

![端侧单迭代耗时](assets/wasi-fig8.png)

图 原文 Fig. 8，ICLR 正式 PDF 物理第 9 页。Raspberry Pi 5 上 ViT 的 CIFAR-10 单迭代，batch 128。每组的蓝、橙柱分别是训练和推理耗时，右端原版是对照。

**数据、实验与代价。** 视觉任务以预训练 ViT、SwinT 转到 CIFAR-10、Pets 等数据，附录通用实验 80/20 分割、50 epoch、常规交叉熵。模拟用 Quadro RTX A4500 20 GB。Pi 5 为 Cortex-A76 / 8 GB，阈值 0.9 时单批 WASI 训练 16.57 秒、推理 5.58 秒，原版 23.87、7.87 秒。附录同阈值仅压激活 ASI 为训练 25.52 秒，说明压缩并非越多越快。TinyLlama 约 1.1B 在 BoolQ 最多微调后五层，阈值 0.1，论文报告被调层的 activation memory 最多 953.86 倍压缩，同文还给出该口径的权重内存最多降 30.12 倍、训练和推理 FLOPs 分别降 13.11 和 30.27 倍。视觉侧在相同分割与微调层范围内对照 ASI、SVD-LLM 与 vanilla。附录用 Jetson Orin 板载传感器测单批能耗，阈值 0.9 的训练为 120.98 J，对照为 141.87 J。未找到 TinyLlama 的端到端设备历时、整模峰值显存、GPU-hours 或费用。代码提供低秩 linear 的前向和自定义反传。主实验多在 MLP 线性层，更多层或更大的权重漂移可能需要更高秩；高秩时分解与存储开销能吃掉收益。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/80a3e084ea06328d59a8a160c5265d02-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10011897) · [作者代码](https://github.com/Le-TrungNguyen/ICLR2026-WASI) · [张量分解基础](https://www.kolda.net/publication/TensorReview.pdf)


<a name="paper-flash"></a>
## 3. Why Low-Precision Transformer Training Fails: An Analysis on Flash Attention

**直觉与问题。** Flash Attention 分块扫过键和值，边读边更新同一行的 softmax 分母与加权值。在 BF16 中，近似并列的最大分数容易得到相同的指数权重 1。若对应的值分量反复同号，BF16 相加的舍入可能积累出方向性误差。误差经反传集中到同一组参数方向时，训练损失可能突然上升。论文固定数据顺序重放失败训练，并替换局部运算来定位这条因果链。

```math
\begin{aligned}
S&=\alpha QK^\top,\quad \alpha=1/\sqrt{d},\qquad
\bar P_{ij}=\exp(S_{ij}-m_i),\\
O_i&=\frac{\sum_j\bar P_{ij}V_j}{\sum_j\bar P_{ij}},\qquad
\delta_i=\sum_c (dO)_{ic}O_{ic},\\
dQ_{\rm hp}-dQ_{\rm lp}
&=\alpha\,\mathrm{diag}(\delta_{\rm lp}-\delta_{\rm hp})\,PK .
\end{aligned}
```

$`Q,K,V`$ 是查询、键和值，$`d`$ 为单头键宽，$`m_i`$ 为分块算法中第 $`i`$ 行当前的偏移。$`S`$ 是打分，$`\bar P`$ 是未归一化指数，$`P`$ 是归一化后的权重，$`O_i`$ 是第 $`i`$ 行注意力输出，$`dO`$ 为输出梯度，$`c`$ 遍历头内特征。$`\mathrm{diag}`$ 把逐行标量变为对角矩阵，$`\mathrm{hp},\mathrm{lp}`$ 是替换对照中的高、低精度。$`\delta_i`$ 源自 softmax 雅可比的行内减均值项。固定其余量时有 $`dS_{ij}=P_{ij}((dO)_i\cdot V_j-\delta_i)`$；两种精度相减再右乘 $`\alpha K`$，得到最后一行。若采用 $`Q=XW_Q^\top`$，链式求导得 $`dW_Q=(dQ)^\top X`$，所以偏差能否相消还取决于 $`PK`$ 和输入 $`X`$ 的方向结构。原文在失败模型的特定注意力头中观察到低秩结构和随训练积累的梯度异常。

```math
r_i=\max_j S_{ij},\quad n_i=\sum_j \mathbf{1}_{r_i-S_{ij}\leq\epsilon},
\qquad m'_i=
\begin{cases}
\beta r_i & n_i\gt 1,\ r_i\gt 0,\\
0 & n_i\gt 1,\ r_i\lt 0,\\
r_i & \text{otherwise}.
\end{cases}
```

$`r_i`$ 是当前块行最大值，$`n_i`$ 数距它不超过 $`\epsilon`$ 的元素，$`\mathbf{1}`$ 为指示函数，$`\beta\gt 1`$ 是放大倍率。代码取 $`\epsilon=0.001`$、$`\beta=2`$，候选偏移 $`m'_i`$ 与旧偏移取较大值。恰好 $`r_i=0`$ 时分支没有上移它。用偏移差同比例调整已累计分子和分母，精确算术下公共因子可约去。放大过多可能下溢，论文实验采用 2 到 8。

**手算。** 分数为 2、2、0 时，减 2 后权重为 1、1、0.1353。减 4 后是 0.1353、0.1353、0.0183。两组归一化后均约为 0.4683、0.4683、0.0634，但参与低精度乘加的数字已经改变。

```text
for query_tile in query_tiles:
    numerator, denominator, shift = empty_online_state()
    for keys, values in causal_tiles:
        scores = masked_scaled_dot_product(query_tile, keys)
        adjusted = adjust_shift_if_row_maxima_are_nearly_tied(scores)
        new_shift = rowwise_max(shift, adjusted)
        weights = exp(scores - new_shift)
        numerator = exp(shift - new_shift) * numerator + weights @ values
        denominator = exp(shift - new_shift) * denominator + row_sum(weights)
        shift = new_shift
    output = numerator / denominator
```

![从定位失败到验证修复的证据链](assets/flash-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 3 页。按箭头读失稳定位、BF16 乘加偏差和梯度放大。这是作者分析流程，定量对照见 Fig. 7。

![三组预训练的验证损失](assets/flash-fig7.png)

图 原文 Fig. 7，ICLR 正式 PDF 物理第 9 页。横轴为训练步，纵轴为验证损失。三栏分别是 GPT-2S 与 AdamW、GPT-2S 与 Muon、GPT-2M 与 AdamW。各栏比较经典 Flash Attention 与改偏移后的验证曲线。

**数据、训练和成本。** OpenWebText 由 GPT-2 tokenizer 处理，目标是下一 token 交叉熵，无额外奖励。定位实验用 GPT-2S，12 层、12 头、宽 768、上下文 1024。4 张 A100 80 GB，每卡微批 32、累积 4 次，每步等效 524,288 token，前向 BF16、反向 FP32。AdamW 动量系数 0.9/0.95、权重衰减 0，预热 2,000 步，学习率从峰值 0.001 余弦降至 0.00001，裁剪 1。稳定性实验用 GPT-2S 训练 600K 步、GPT-2M 训练 100K 步；RMS 匹配 Muon 学习率 0.0005、衰减 0.01，嵌入、语言模型头和一维参数仍用 AdamW。原文未给单次统一的端到端耗时、峰值显存、GPU-hours 或费用。

**消融、局限与复现。** 固定批次重放并分别替换局部计算精度，支持原文对数值误差的定位。Fig. 7 验证三个配置在改动后未出现原有验证损失爆炸。有限精度下的效果取决于值的分布和 kernel 的舍入路径。作者代码用 PyTorch 自定义前反向实现 512 分块，便于核查累计偏移与重标定。生产融合 kernel 需要单独测吞吐和稳定性，论文没有覆盖任意低精度格式或规模。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/733209a1f12071a7ec979e8ffaeb1d99-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10011904) · [作者代码](https://github.com/ucker/why-low-precision-training-fails) · [FlashAttention 基础](https://arxiv.org/abs/2205.14135)

<a name="paper-riem"></a>
## 4. LoRA meets Riemannion: Muon Optimizer for Parametrization-independent Low-Rank Adapters

**直觉与问题。** 把 LoRA 左因子乘二、右因子除二，得到同一个权重增量。若两组因子各自被普通优化器更新，实际增量却未必相同。Riemannion 在定秩增量本身上求方向，再借瘦因子完成运算，避免每步构造稠密增量。

```math
\begin{aligned}
X&=U\Sigma V^\top,\quad G=\nabla_X L(W'+X),\\
\Pi_X(Z)&=UU^\top Z+ZVV^\top-UU^\top ZVV^\top,\\
M_t&=\beta\Pi_{X_t}(M_{t-1})+\Pi_{X_t}(G_t),\\
D_t&=\Pi_{X_t}(\mathrm{polar}(M_t)),\qquad
X_{t+1}=\mathrm{trunc}_r(X_t-\eta D_t).
\end{aligned}
```

$`X`$ 是适配器增量，$`r`$ 是固定秩，$`U,V`$ 张成列、行空间，$`\Sigma`$ 储存奇异值。$`\Pi_X`$ 把待处理矩阵 $`Z`$ 投影到切空间，$`G_t`$ 是当前任务损失 $`L`$ 的梯度，$`M_t`$ 为动量，$`\beta`$ 是保留比例，$`\eta`$ 为步长。$`\mathrm{polar}`$ 把非零奇异值设为 1，$`\mathrm{trunc}_r`$ 保留前 $`r`$ 个奇异方向。按两侧是否属于 $`U,V`$ 分成四块，双侧都垂直的那一块不能靠一阶改变瘦因子得到，从 $`Z`$ 中扣掉它即得第二式。动量先转入新切空间，取极因子后再投影，最后截断回原秩。上式省略了权重衰减与因子实现细节。

**手算与初始化。** 取 $`X=\mathrm{diag}(3,0)`$，若 $`Z`$ 四个元素按行依次为 1、2、3、4，投影后前三项保留，右下的 4 变 0。设梯度为 $`G=\mathrm{diag}(4,3)`$，$`r=1`$。若初始化的左方向为第一轴、右方向为第二轴，梯度两个对角分量都能进切空间；若左右都选第一轴，只留下 4。作者用这一思路做 LOI，具体取首批梯度近似 SVD 的前 $`r`$ 个左向量及第 $`r+1`$ 到 $`2r`$ 个右向量。

```math
X_0=\alpha U_{1:r}V_{r+1:2r}^{\top},\qquad W'=W-X_0.
```

$`\alpha`$ 是非零尺度，$`W`$ 是预训练权重。有效初值 $`W'+X_0=W`$ 保持不变。算法用反向传播取得与随机探针的乘积，近似前 $`2r`$ 个奇异方向，耗时集中在初始化。定秩理论从非零定秩点推出；论文也做了零增量的普通 LoRA 式起步，实际由因子选择初始子空间。

```text
if use_LOI:
    left, right = backward_randomized_svd(initial_batch, target=2 * rank)
    X = compose_crossed_singular_directions(left, right, rank)
    freeze_shifted_base(original_weight - X)
for batch in training_data:
    grad = tangent_gradient_from_factor_backprop(batch, X)
    momentum = beta * project(X, momentum) + grad
    direction = project(X, compact_polar(momentum))
    X = low_rank_retraction(X, direction, step_size, weight_decay)
save_factors()
```

![Riemannion 每步的正式算法](assets/riem-alg5.png)

图 原文 Algorithm 5，ICLR 正式 PDF 物理第 8 页。按反传、动量转运、极分解和低秩回缩读。右栏的复杂度描述对应操作；训练时间还包括整模计算。

![Llama 3 8B 八项常识正确率](assets/riem-table1.png)

图 原文 Table 1，ICLR 正式 PDF 物理第 9 页。适配器均设秩 16，八任务的训练集合并、测试集分别测量。逐行比较 Adam、DoRA、因子 Muon 等；最右列为百分比汇总。

![同一训练步比较主体生成](assets/riem-fig2.png)

图 原文 Fig. 2，ICLR 正式 PDF 物理第 10 页。给定两种主体和相同的提示词，比较 600 步下 LoRA 与作者方法在秩 4、8、16 时的样例。该图允许逐组看主体保真与提示词遵循，定量总体趋势需另看原文 Fig. 1。

**数据、损失和成本。** Llama 3 8B 的 MLP 和注意力层挂适配器，监督答案的 token 交叉熵，无奖励模型。推理可保留因子或合入有效权重。Stable Diffusion 2 的主体定制以少样本 DreamBooth 设置对照秩 4、8、16 的 LoRA，论文在 600 步时展示结果。作者报告 V100 32 GB、A100 80 GB，全部实验合计约 2,000 GPU-hours。附录短程计时排除初始化，随秩与批量变化，对每组合跑四次取最短。未找到单方法总时长、统一峰值显存或费用。

**结果、消融和局限。** 八任务汇总 Riemannion 88.1±0.2、Adam 87.1±0.6、DoRA 86.6±0.3、因子 Muon 83.0±0.6。附录 Table 9 固定 Riemannion、秩 32 时，随机初始化得 86.9、LOI 得 88.2；秩 64 时是 86.2 对 87.9。该表和主表使用不同秩，主表的优化器比较无法单独分离 LOI 的贡献。紧凑 QR/SVD 把额外优化复杂度控制在 $`O((m+n)r^2+r^3)`$，其中 $`m,n`$ 为被适配矩阵两维。秩较大或批较小时，相对开销更明显。代码可检查定秩回缩、优化器和随机 SVD 回调。正式 PDF 的仓库账号少了一个 v，下面链接到已读的作者库。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8505a7e1da40320bf5692d7edec5aa45-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10009014) · [作者代码](https://github.com/Bogachevv/RiemanianFinetune) · [LoRA 基础](https://arxiv.org/abs/2106.09685)

<a name="paper-w2t"></a>
## 5. W2T: LoRA Weights Already Know What They Can Do

**直觉与问题。** 要从已有适配器挑出擅长某任务的候选，逐一加载跑评测很贵。直接拼接因子也会让实现同一增量的两个适配器看起来不同。W2T 先提取乘积的主要方向，再学习方向组合与任务属性和分数的关联。

```math
\begin{aligned}
\Delta W&=BA=(BG)(G^{-1}A),\\
B&=Q_BR_B,\quad A^\top=Q_AR_A,\quad
R_BR_A^\top=\hat U\Sigma\hat V^\top,\\
\Delta W&=(Q_B\hat U)\Sigma(Q_A\hat V)^\top
          =\sum_{k=1}^{r}\sigma_k u_kv_k^\top .
\end{aligned}
```

$`B,A`$ 是秩预算 $`r`$ 的因子，$`G`$ 是任意可逆的 $`r\times r`$ 换基矩阵。$`Q_B,Q_A`$ 列正交，$`R_B,R_A`$ 是薄 QR 的小三角矩阵。$`\hat U,\hat V`$ 为小矩阵 SVD 的方向，$`\Sigma`$ 的对角值为 $`\sigma_k`$。代入两个 QR，可知 $`Q_B\hat U,Q_A\hat V`$ 保持列正交，从而是完整增量的左右方向 $`u_k,v_k`$。等价因子在精确算术有相同的奇异谱和子空间。已读代码以左向量最大绝对坐标固定符号，同步翻转右向量。若奇异值严格重复，子空间内部可旋转，单独固定每列符号并不能消除这种差异。

```math
\begin{aligned}
z_{pk}&=W_f[\phi_u(u_{pk})\Vert\phi_v(v_{pk})],\\
(\gamma_{pk},\beta_{pk})&=\mathrm{MLP}_{\sigma}(\log(1+\sigma_{pk})),\\
\tau_{pk}&=z_{pk}\odot(1+\tanh(\gamma_{pk}))+\beta_{pk},\\
t_p&=\sum_k \frac{\sigma_{pk}}{\sum_j\sigma_{pj}} h_{pk}.
\end{aligned}
```

$`p`$ 是层与模块位置，$`k`$ 是秩分量编号；$`\phi_u,\phi_v,W_f`$ 分别为左右投影和融合层，$`\Vert`$ 是拼接。$`\gamma,\beta`$ 用奇异值生成，$`\odot`$ 是逐元素乘。秩层 Transformer 从秩 token $`\tau`$ 生成 $`h`$，再按奇异值权重汇成 $`t_p`$。上式采用论文的加权池化说明，分母为零时需掩码或兜底。位置 token 加入层深和模块编码，再进入位置层 Transformer。代码中还可见用奇异值作先验的可学习池化及可选符号增强。

**手算。** $`B=(2,0)^\top`$ 和 $`A=(0,3)`$ 的乘积只有第一行第二列等于 6。换成 $`(4,0)^\top`$ 和 $`(0,1.5)`$，仍得到 $`\sigma_1=6`$ 和同一对方向。编码强度是 $`\log 7\approx1.946`$。若同一层两个奇异值为 6 和 2，按上式池化的权重为 0.75 和 0.25。

```text
for adapter in checkpoint_collection:
    position_tokens = []
    for position, B, A in adapter:
        left, sigma, right = thin_qr_then_small_svd(B, A)
        left, right = fix_paired_signs(left, right)
        tokens = modulate(project_and_fuse(left, right), log1p(sigma))
        position_tokens.append(run_rank_encoder_and_pool(tokens, sigma))
    embedding = run_position_encoder(position_tokens)
    train_prediction_head_on_checkpoint_labels(embedding)
rank_gallery_by_cosine_similarity(query_embedding, gallery_embeddings)
```

![将 LoRA 因子转成秩与位置 token 的完整流程](assets/w2t-fig2.png)

图 原文 Fig. 2，ACL Anthology 正式 PDF 物理第 4 页。自左至右读等价因子转为奇异分量、分量 token 化、秩层聚合和位置层预测。各任务共享表示，监督定义不同。

![ARC-Easy 预测与跨任务检索结果](assets/w2t-table23.png)

图 原文 Table 2、Table 3，ACL Anthology 正式 PDF 物理第 6 页。左表区分 Valid 与 Test。右表的学习型表示用 ARC-Easy 预测训练，迁移时未做检索微调；RawCos 直接比较原始因子。Average 为四任务平均，可分读 GSM8K 与 MBPP。

![规范化、秩层和位置层的消融](assets/w2t-fig4.png)

图 原文 Fig. 4，ACL Anthology 正式 PDF 物理第 7 页。固定 CelebA-LoRA 比较完整模型、分别移除秩层或位置层，以及移除 QR–SVD 后直接拼接原始因子。纵轴越高越好，每组在同一种属性分类指标下横向比较。

**数据、监督和成本。** 语言底座是 Llama-3.2-3B，图像底座是 Stable Diffusion 1.4；主语言 LoRA 秩 8，训练 q/v。GoEmotions 用 20,000 个单样本适配器的 28 维标签做分类；ARC-Easy 以 10,000 次全量训练试验及真实准确率作回归标签。检索用 ARC-Challenge、BoolQ、GSM8K、MBPP 的 1,296 个全数据候选与 600 个小样本查询，相关性按任务身份。下游通常按检查点划分 8∶1∶1。分类代码用 logits 版二元交叉熵，回归用均方误差拟合准确率，检索以余弦相似度排序，无在线奖励。代表性 CelebA 编码器宽 128、一个秩层和两个位置层、四头，用 AdamW、批量 64 训练 45 个 epoch，先预热四轮。推断只读适配器，标签构造仍需用底座。全文未找到端到端硬件、总时长、峰值显存、GPU-hours 和费用的完整披露。

**结果与局限。** ARC-Easy 测试中 W2T 的 MAE 0.32、RMSE 0.67，GLNet 分别为 0.43、1.90。Pearson 与 Spearman 分别为 98.98、95.35，单位按论文为百分数。检索平均 NDCG@10 为 65.71，GLNet 为 43.97，RawCos 为 35.73。87.96 是 W2T 的 MBPP 单项；GSM8K 上 RawCos 领先。NDCG 按相关候选出现的位置折扣，排得越靠前贡献越大；再与同样相关候选的理想排序归一化。CelebA 去掉规范化退化最大，去掉秩层或位置层的影响较小。泛化仍受训练池、底座和近重根数值稳定性约束。已核对分类、回归、QR–SVD 和编码器实现。[正式论文](https://aclanthology.org/2026.emnlp-main.158/) · [Poster 日程](https://2026.emnlp.org/program/) · [作者代码](https://github.com/xiaolonghan2000/Weight2Token) · [作者论文页](https://zehong-wang.github.io/publications.html) · [SVD 入门](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition/)

## 检索和去重

本期查找 ICLR 2026 正式 Oral 与 Poster 中的优化器、压缩训练和注意力数值精度论文，并检查 EMNLP 2026 主会适配器论文。官方日程区分正式 Oral 和同一论文的配套 Poster。

结合主题相关度与公开时间比较 OpenAlex 引用，收录 4 篇 A、1 篇 B，其中 Oral 3 篇、Poster 2 篇。全仓按标识、规范 URL 和归一化标题查重。首期指定论文的剔除记录在清单中。[清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-02/manifest.json) · [证据索引](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-02/assets/SOURCES.md)
