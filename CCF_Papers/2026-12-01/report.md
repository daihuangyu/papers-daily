# CCF 论文图文精读 · 2026-12-01

## 快速导读

**1. PAPL**　扩散语言模型通常用随机遮盖来训练，实际生成却经常先填它最有把握的空格。作者先说明这两种填空顺序为什么对应不同的训练目标，再用模型对正确答案的把握程度调整每个空格的训练权重。这样可以继续用便宜的随机遮盖造样本，也能让训练多关注实际推理常走的路径。[查看精读](#paper-papl)

**2. 掩码扩散的推理能力**　一次能填好多个空格，究竟能让哪些问题求解得更快？作者把填空拆成选位置和填词两步，再用额外空格保存本轮计算结果。他们证明这套过程能互相模拟反复计算的 Transformer，并举例说明怎样把相邻小段并行合并，减少有依赖的计算轮数。[查看精读](#paper-reason)

**3. GLASS Flows**　给图像生成加奖励筛选时，既需要在中间状态生成不同候选，也要控制重复调用模型的成本。作者先把一次随机转移变成一个局部生成问题，再把当前图像和新加入的噪声合成预训练模型能读懂的输入。这样每次可以从不同噪声出发，用确定的求解器推进，最后按奖励选出值得继续的候选。[查看精读](#paper-glass)

**4. 扩散模型与最优并行采样**　如果一份随机结果同时有独立部分和相互依赖的部分，采样器应该并行到什么程度？作者让扩散模型按层模拟计算，每轮写下同一层的结果。有些中间值用完就能擦掉或覆盖，从而复用空间。论文还构造了一个所有输出必须凑成偶数个一的例子，展示固定长度下允许改写有何不同。[查看精读](#paper-parallel)

**5. DFlare**　让小模型并行起草一段文本，大模型一轮核验，速度很大程度取决于有多少草稿能连续通过。作者让小模型的每层分别选择该借用大模型的哪些信息，并把草稿和原上下文分开处理。训练先把容易导致整段作废的开头练准，再逐步关注后段，并用更大的样本集培养更深的草稿模型。[查看精读](#paper-dflare)

## 篇目与核验

| 论文 | 2026 主会 | CCF | 展示 | 首次公开 | OpenAlex 引用 |
| --- | --- | --- | --- | --- | ---: |
| [PAPL](#paper-papl) | ICLR | A | Oral | 2025-09-27 | 20 |
| [掩码扩散的推理能力](#paper-reason) | ICLR | A | Oral | 2025-10-15 | 13 |
| [GLASS Flows](#paper-glass) | ICLR | A | Oral | 2025-09-29 | 26 |
| [最优并行采样](#paper-parallel) | ICLR | A | Poster | 2025-12-31 | 9 |
| [DFlare](#paper-dflare) | EMNLP | B | Poster | 2026-06-01 | 20 |

CCF 等级使用正式第七版第 57、58 物理页。录用和展示逐篇按 ICLR 论文集及官方日程、ACL Anthology 主会论文集及 EMNLP 官方日程核验。引用为北京时间 2026-12-01 的 OpenAlex 快照，DFlare 的预印本与会议 DOI 对应同一条索引记录。首次公开采用能核对的 arXiv v1 日期。 [CCF 正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

正文的实验数字来自论文。手算和伪代码为本文解释。发布包保留完整 PDF 的读取版本、哈希、原图裁切位置、引用快照和代码静态复核记录。

<a name="paper-papl"></a>
## 1. Planner Aware Path Learning in Diffusion Language Models Training

**直觉和问题。** 掩码扩散从一串空格开始，逐轮把一些空格变成 token。去噪器给每个空格候选分布，规划器决定先填哪里。随机填空适合训练，但推理中的贪心顺序由置信度决定。对不完美的去噪器，先填左边和先填右边可能给同一序列不同的概率。论文构造了反例，说明均匀路径的证据下界在规划路径上可能失效。

**带规划的下界。** 令 $`x_0`$ 为训练目标整句，$`x_k`$ 为已填 $`k`$ 个位置的中间串，$`z`$ 为对所有空格提议的一组 token，$`D_\theta^i`$ 为第 $`i`$ 个位置的去噪分布。实际一次转移先提议 $`z`$，再从 $`G_\phi(z,x_k)`$ 选位置。固定该位置提议为 $`y`$ 并对其他提议积分得到 $`F_i(x_k,y)`$，即给定这个 token 时，该位置被选中的概率。

```math
\begin{aligned}
Q_\theta(i,y\mid x_k)&=D_\theta^i(y\mid x_k)\, F_i(x_k,y),\\
\log p_\theta^G(x_0)&\ge
 \mathbb E_{r^G}\sum_k \left[
 \log D_\theta^{i_k}(x_0^{i_k}\mid x_k)
 +\log\frac{F_{i_k}(x_k,x_0^{i_k})}{G_\phi(i_k\mid x_0,x_k)}
 \right].
\end{aligned}
```

$`r^G`$ 是参考路径分布，用知道完整答案的规划器选 $`i_k`$，填对应的真值。对所有能结束在真值的路径求和，把每条路径的模型概率除以参考路径概率，再对参考分布求期望并对 log 用 Jensen。不在参考支持集内的合法路径只会让这一下界变松。路径概率逐步相乘，取 log 后分成加权交叉熵和规划概率的校正。均匀且不依赖提议时，$`F_i`$ 与 $`G_\phi`$ 的位置概率相同，校正消失。

```math
\begin{aligned}
p_i&=D_\theta^i(x_0^i\mid x_k),\quad
w_i\propto p_i^{1/\tau},\\
\mathcal L_{\rm PAPL}
 &=\mathbb E\left[\frac{1}{L-k}
   \sum_{i\in\mathcal M_k}(1+\alpha\,\mathrm{stopgrad}(w_i))(-\log p_i)\right].
\end{aligned}
```

$`L`$ 是句长，$`\mathcal M_k`$ 是空格集合，$`\tau`$ 控制权重的尖锐度，$`\alpha`$ 控制额外加权强度。实际 PAPL 用随机掩码保留一次前向，并对权重断梯度，省掉精确校正和模拟路径。静态核对的轻量作者样例使用 $`w_i=\exp(-\ell_i)`$、$`\ell_i=-\log p_i`$；代码中直接平均 token loss，接入原模型时须处理 padding 和 loss 位置。论文完整下界和简化训练目标分别成立，使用简化目标时不主张严格优化精确下界。

**手算。** 两个空格真值概率为 0.8、0.2，交叉熵约 0.223、1.609。按作者简化样例加权 $`1+p_i`$，两项约 0.402、1.931，均值 1.166。均匀交叉熵为 0.916。原始数值换了权重尺度，应读同一个 token 的相对梯度系数，不能据总损失判断变差。提高易填位置的相对系数也不代表它自动贡献最大梯度。

```text
for clean_text in corpus:
    masked, mask = sample_uniform_mask(clean_text)
    probabilities = denoiser(masked)
    token_loss = cross_entropy(probabilities, clean_text, mask)
    weight = stop_gradient(planner_score(probabilities, clean_text, mask))
    update(mean((1 + alpha * weight) * token_loss))
generate_with_planner(trained_denoiser)
```

![PAPL 规划路径](assets/papl-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 4 页。两侧从相同全掩码出发，左边等权，右边强调规划器偏好的转移。图表示训练和推理分布差异，不是质量曲线。

![PAPL 文本采样原表](assets/papl-table2.png)

图 原文 Table 2，ICLR 正式 PDF 物理第 8 页。按 32、64、128 轮，各读 MAUVE、生成困惑度和熵。PAPL 对比 MDLM、校正器版本与 ReMDM，AR 为参考。

![PAPL 代码评测原表](assets/papl-table4.png)

图 原文 Table 4，ICLR 正式 PDF 物理第 9 页。同 0.5B 初始化比较末两行，按题集区分 pass@1 与 pass@10。更大模型与引用数据只作参考。

**数据、结果与代价。** OpenWebText 文本由 GPT-2 BPE 编码并切至 1024 token，另留语料计算 MAUVE、生成困惑度、熵。附录报告 AdamW 3e-4、预热 2.5K、梯度裁剪 0.1，16 张 H100 每张 32 个序列，训练 228K 步、每 19K 存检查点。推理用 P2、nucleus 0.9、64 位数值和每组 5,000 个样本。代码组使用 FineCode，在 Qwen2.5-Coder 0.5B 上改双向注意力，对等 DLM 的 HumanEval pass@10 从 31.1 到 38.4，但 MBPP pass@1 从 17.6 到 16.7。表 3 的 oracle 长度只有参考真值时可用。文本 128 轮时 PAPL 的 MAUVE 0.067，对 ReMDM 0.057、AR 0.760。报告的至多约四倍 MAUVE 为相对比例，受低基数和预算影响。作者提供 Open-dLLM 的代码训练入口。人类评测、端到端训练历时、峰值显存、GPU-hours 和费用未找到。应按相同 tokenizer、初始化方式、训练步数和规划器比较，还可核验纯加权损失高方差的附录消融。本文重点阅读文本与代码生成。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cdc1d08ee82d4818758d229abb7f1ce8-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10007708) · [作者最小实现](https://github.com/pengzhangzhi/PAPL) · [作者代码训练仓库](https://github.com/pengzhangzhi/Open-dLLM) · [掩码扩散基础](https://arxiv.org/abs/2406.07524)

<a name="paper-reason"></a>
## 2. On the Reasoning Abilities of Masked Diffusion Language Models

**直觉和问题。** 做一串加法，可以从左到右累加，也可以先把相邻的两个数各成一组。两人并行先算组内结果，再合并组间结果。论文问：在精度和网络宽度都受限时，选空格和填空分开的掩码扩散模型，能否使用这种分层计算，也能否模拟传统逐步 CoT？

**形式模型与推导。** 规划器从当前串选出本轮待更新位置，预测器在这些位置并行给类别分布，两者都可以由 Transformer 实现。模型允许重采样已填位置；附录另给用更多输出空间模拟重采样的做法。PLT 是带额外 padding 的循环 Transformer，它反复更新连续残差状态。$`N`$ 是输入长，$`P`$ 是额外位置数，$`T`$ 是步数，$`D`$ 是 PLT 宽度，$`L`$ 是实现 MDM 的 Transformer 层数。

```math
\begin{aligned}
\mathrm{MDM}[T,P]&\subseteq\mathrm{PLT}[T,P],\\
\mathrm{PLT}[T,P]&\subseteq\mathrm{MDM}[T,(N+P)D],\\
\mathrm{pCoT}[T,P]&\subseteq\mathrm{MDM}[T,P+(N+P)^2],\\
\mathrm{MDM}[T,P]&\subseteq\mathrm{pCoT}[T,LT(P+N)].
\end{aligned}
```

$`\mathrm{pCoT}`$ 可一次生成一块，普通 CoT 每轮写一个符号。PLT 可在状态里保存离散符号并执行位置更新，模拟 MDM；反过来 MDM 把每个有限精度残差向量拆到多个位置，代价是 $`D`$ 倍的画布。由因果注意力到无注意力掩码的模拟，论文构造需扩展到平方级额外位置；这与扩散顺序本身不同。以 pCoT 模拟任意位置重写时要写出每轮状态，带来 $`T`$ 倍损耗。

```math
\begin{aligned}
f_a &: Q\to Q,\qquad f_a(q)=\delta(q,a),\\
f_{ab}(q)&=(f_b\circ f_a)(q),\\
f_{a_1\ldots a_N}&=f_{a_N}\circ\cdots\circ f_{a_1}.
\end{aligned}
```

有限状态自动机的状态集合是 $`Q`$，$`\delta`$ 是读一个符号后的转移，$`f_a`$ 是符号 $`a`$ 诱导的变换。函数合成有结合律，可把相邻对子并行合成。深度只需对数级，额外位置可以线性分配，得到论文对正则语言的具体上界。有限精度、对数宽、统一模型族等前提约束可计算的函数。论文在常数步和多项式 padding 下给出 L-uniform AC0；在通常复杂度分离假设下，有一类正则语言能在对数步 MDM 计算而不能用同量级的 CoT。这个分离是条件性的。

**手算与伪代码。** 判断 1011 中一的个数奇偶。状态取 0、1，读 1 翻转，读 0 保持。第一轮并行合成 10 和 11，前者翻转，后者不变；第二轮合为翻转。从 0 开始得到 1，即奇数。对四个输入先写四个单字符转移，再两轮合成；开销包括初始化与结果读取，而逐字符的链长是四次状态转移。

```text
cells = [transition_map(token) for token in input]
while len(cells) > 1:
    pairs = adjacent_pairs(cells)
    cells = parallel_compose(pairs, carry_unpaired=True)
return cells[0](initial_state) in accepting_states
```

![掩码扩散与循环 Transformer 定理关系](assets/reason-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 1 页。看箭头方向与对应定理编号，含义是模型类包含，空间条件列于正文。

![并行化表达式示例](assets/reason-fig3.png)

图 原文 Fig. 3，ICLR 正式 PDF 物理第 2 页。左边同时完成可独立的子式，右边依次写出。图对比依赖链长度，无硬件实测。

**复现和限制。** 论文无训练数据、优化损失、模型 checkpoint、硬件或 GPU-hours，比较的是推理模型类的步数及空间。未找到独立作者实现；可以按附录 B 的状态编码和附录 E 的模拟构造做小型验证。定理证明存在合适规划器与预测器，普通训练能否学到这些策略、显存或端到端延迟是否改善，需要实证；理论中的 padding 成本须计入实际推理。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e20a65c7308b7b94ed1178eebc45bf76-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10010942) · [作者机构存档](https://www.research-collection.ethz.ch/items/b8c65eee-6bed-430a-a2d1-57f5051f3ea0) · [正则语言与自动机基础](https://ocw.mit.edu/courses/6-045j-automata-computability-and-complexity-spring-2011/)


<a name="paper-glass"></a>
## 3. GLASS Flows: Efficient Inference for Reward Alignment of Flow and Diffusion Models

**直觉与问题。** 已经生成到一半的图片，可以继续成不同的成品，强化奖励筛选就需要这种分支。如果只有一条确定性 ODE 轨迹，复制中间状态也只能得到同一后继；SDE 可以继续随机分叉，但小步积分较费模型调用。GLASS 在每一次外层转移开始时抽噪声，后续用确定性内层流推进。正式论文集页面保留上面的题名，其 PDF 首页和 arXiv 的题名是 GLASS Flows: Transition Sampling for Alignment of Flow and Diffusion Models。

**条件高斯与充分统计。** 令 $`z`$ 为干净样本；外层时刻 $`t,t'`$ 的图像潜变量分别为 $`x_t,x_{t'}`$。给定 $`z`$，各潜变量坐标的联合高斯均值是 $`\mu z`$，两时间的噪声协方差是 $`\Sigma`$。$`\alpha_t,\sigma_t`$ 分别是信号和噪声调度，$`\rho`$ 决定跨时间噪声的相关强度。固定两个边缘分布后仍能调整相关性，从而改变转移核。

```math
\begin{aligned}
S(x)&=\frac{\mu^\top\Sigma^{-1}x}{\mu^\top\Sigma^{-1}\mu},&
v&=(\mu^\top\Sigma^{-1}\mu)^{-1},\\
g(t)&=\sigma_t^2/\alpha_t^2,& t^\star&=g^{-1}(v),\\
D_{\mu,\Sigma}(x)&=D_{t^\star}\bigl(\alpha_{t^\star}S(x)\bigr).
\end{aligned}
```

$`x`$ 堆叠两次测量，$`S`$ 是精度加权后的一个观测，$`v`$ 是其噪声方差，$`D`$ 为后验均值估计器。展开高斯指数的二次型 $`(x-\mu z)^\top\Sigma^{-1}(x-\mu z)`$，与 $`z`$ 有关的项可配方成 $`(z-S(x))^2/v`$；其余项抵消在后验的归一化中。因此先把两次观测压成一次，再按 $`g`$ 找到预训练模型理解的等效时刻。$`g^{-1}`$ 要在调度的有效范围内使用，奇异协方差的端点需要极限或特判。

```math
\begin{aligned}
\bar\gamma&=\rho\sigma_{t'}/\sigma_t,\qquad
\bar\alpha=\alpha_{t'}-\bar\gamma\alpha_t,\qquad
\bar\sigma^2=\sigma_{t'}^2(1-\rho^2),\\
\bar X_0&\sim\mathcal N(\bar\gamma x_t,\bar\sigma_0^2 I),\\
\frac{d\bar X_s}{ds}
 &=w_1\bar X_s+w_2 D_{\mu,\Sigma}(x_t,\bar X_s)+w_3x_t,\\
w_1&=\dot{\bar\sigma}_s/\bar\sigma_s,\quad
w_2=\dot{\bar\alpha}_s-\bar\alpha_s w_1,\quad
w_3=-\bar\gamma w_1 .
\end{aligned}
```

上式前三个带横线的量来自联合高斯条件分布，分别表示旧状态保留系数、干净样本系数与剩余噪声方差。内层时间 $`s`$ 从 0 到 1，$`I`$ 为单位矩阵，$`\bar\alpha_s,\bar\sigma_s`$ 是内层调度。用内层样本表示式消去噪声后，对 $`s`$ 求导；对未知干净样本用当前两观测的后验均值，就得到三个速度系数。随机性来自每个转移重新抽样的 $`\bar X_0`$。外层 Feynman-Kac steering 用奖励势给粒子加权并重采样。例如势为 $`\exp(r_{\rm new}-r_{\rm old})`$，表示奖励增长越大越可能留下。推进期间冻结预训练模型。

**手算。** 令 $`\mu=(1,1)^\top`$、$`\Sigma=\mathrm{diag}(1,4)`$，两观测为 3 和 1，则 $`S=(3+1/4)/(1+1/4)=2.6`$，$`v=0.8`$。第二观测更嘈杂，权重只有第一观测的四分之一。对线性插值调度 $`\alpha_t=t,\sigma_t=1-t`$，解 $`g(t^\star)=0.8`$ 得 $`t^\star=1/(1+\sqrt{0.8})\approx0.528`$。这只演示等效输入，不是图像指标。

```text
for outer_interval in schedule:
    for particle in particles:
        inner = sample_correlated_gaussian(particle, rho)
        for step in inner_grid:
            equivalent_input, time = gaussian_statistic(particle, inner)
            zhat = frozen_denoiser(equivalent_input, time)
            inner = ode_step(inner, zhat, particle)
        proposed.append(inner)
    particles = resample(proposed, reward_potentials)
```

![GLASS 内层流](assets/glass-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 2 页。左侧画随机起点和内层确定性推进，右侧对比 Flow 和 GLASS 的图像样例。读图时区分外层时刻和内层时刻。

![随机转移的生成质量](assets/glass-fig3.png)

图 原文 Fig. 3，ICLR 正式 PDF 物理第 9 页。左边是 FLUX 样例，右侧分别报告 SiT 的 ImageNet 指标与 FLUX 的 GenEval；各方法总预算为 50 次网络调用。

![相同预算下的奖励筛选对照](assets/glass-table1.png)

图 原文 Table 1，ICLR 正式 PDF 物理第 10 页。每两列是一种奖励和对应 GenEval，同列比较；FKS 或 Best-of-N 的预算为 400 次，单样本 flow 基准仅 50 次。

**实现、结果与限制。** 作者以 SiT、DiT 与 FLUX 做生成、后验估计、GenEval / PartiPrompts 奖励对齐。FKS 用八粒子，以 CLIP、Pick、HPSv2、ImageReward 分开运行。以 ImageReward 为例，同 400 次调用，FKS-SDE 为 1.19 / 63.8，Best-of-N ODE 为 1.31 / 71.8，FKS-GLASS 在相关系数 0.4 时为 1.40 / 74.3，后数为 GenEval。附录在不同相关系数下有稳定性消融；选择 0.4 是 FLUX 实验设定。高分辨率的梯度奖励受 A100 80GB 内存限制，另用 672×672 比较。论文不给该组端到端 GPU-hours、费用或峰值实测；NFE 不能直接等价于用时。作者 notebook 演示内层 ODE，不足以复现全部 FLUX 奖励基准。有限模型误差、非连续时间模型的重参数化与有限积分步都会影响实际质量。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ad6ac52e02e14e0f2ddc0d4587ab47f1-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006825) · [作者教程代码](https://github.com/PeterHolderrieth/glass_flows_tutorial) · [Flow Matching 基础](https://arxiv.org/abs/2210.02747)

<a name="paper-parallel"></a>
## 4. Diffusion Language Models are Provably Optimal Parallel Samplers

**直觉与问题。** 并行采购可以同一时间下很多订单，但后续装配仍要等上游零件。电路深度度量依赖层数，宽度度量同时保留多少中间结果。论文建立一个以这些量衡量采样器的模型，问扩散模型能否生成同一随机分布，以及改写已经写过的位置能省下多少空间。

**模型、模拟与推导。** $`q`$ 是外部输入，$`R`$ 是均匀随机比特，$`C(q,R)`$ 是布尔电路的输出。若电路深 $`d`$、宽 $`w`$、节点数 $`N`$，朴素扩散模拟给每个节点一个 token，$`F`$ 选择本轮计算的层，$`p_i`$ 根据共享旧状态在第 $`i`$ 个位置采样。电路同层只依赖已经就绪的前层。为每个相应位置生成独立随机位，然后执行确定性门，按层归纳即可得到最终同分布。在论文的空间定理中，宽度采用适合分层模拟的定义。

```math
\begin{aligned}
L_{\rm write\ once}&=N,\qquad T_{\rm write\ once}=d,\\
L_{\rm remask}&=2w+2\lceil\log_2(d+1)\rceil,\\
L_{\rm revise}&=w+\lceil\log_2(d+1)\rceil,\qquad
T_{\rm remask}=T_{\rm revise}=d+1.
\end{aligned}
```

这里 $`L`$ 是整个工作串，$`T`$ 是解码轮数。重掩码在两块宽度为 $`w`$ 的画布之间交替写入与擦除，直接改写则在旧快照上并行算新值后原地写回。记录轮次所需附加位置按对数增长。首次写入定理中预测器和选位器是常数深电路；空间复用构造的内部电路允许随 $`\log d`$ 增长。解码轮数与实现这些电路每轮的运算量是两种成本。

**固定长度的手算。** 用定理里的偶数奇偶分布举例。设 $`y_0=y_n=0`$，独立均匀抽 $`y_1,\ldots,y_{n-1}`$，第二轮原地写 $`z_i=y_{i-1}\oplus y_i`$。$`\oplus`$ 是异或，所有输出的异或为 $`y_0\oplus y_n=0`$，因为每个内部 $`y_i`$ 恰好出现两次。这个变换在偶数奇偶串与内部比特间一一对应，故均匀。若 $`n=4`$，取内部比特 1、0、1，输出 1111；若为 1、1、0，则输出 1010。每种偶数奇偶结果概率为 1/8。论文另给常数轮重掩码构造，并用 AC0 的奇偶相关性界排除同样长度、不能重写且只用常数轮的模型。

```text
state = initialize_scratchpad(q)
for layer in layers_of_circuit:
    snapshot = read(state)
    updates = parallel_eval(layer, snapshot, fresh_random_bits)
    state = write_fresh_or_reuse_cells(state, updates)
return output_slice(state)
```

![并行采样模型的原始算法框](assets/parallel-alg1.png)

图 原文 Algorithm 1，ICLR 正式 PDF 物理第 4 页。逐行看位置选择、并行写回，以及可选重掩码。各轮读相同旧状态，算法框没有实验轴或实测基线。

**复现和局限。** 论文是理论构造与下界，因此没有训练数据、模型规模、奖励、显存、运行时间、GPU-hours 或费用。未找到独立作者实现。可枚举小规模偶数奇偶例子的完整联合分布来核对公式，也可按附录构造逐层对照概率电路。AC0 假设、长度等于输出长度的限制及随机位独立性都参与分离结论。系统上还要计算全序列注意力和数据搬运开销，不能把轮数上界解释成硬件速度。

[正式论文集及附录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2f992baabfee60ab6add5e4f63b414b1-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10011442) · [作者页](https://astro-eric.github.io/publications/) · [计算复杂度课程](https://www.cs.princeton.edu/theory/complexity/)


<a name="paper-dflare"></a>
## 5. DFlare: Scaling Up Draft Capacity for Block Diffusion Speculative Decoding

**直觉与问题。** 大模型验证草稿时，若它认可第一到第三项，却否决第四项，第五项即使看似正确也未在正确前缀下核验。提高连续通过率，往往比提高尾部独立准确率更能提速。DFlash 把少数目标层融合一次，给所有草稿层看同一上下文。DFlare 让每层学自己的融合，并分开投影目标上下文和正在去噪的草稿状态。

```math
\begin{aligned}
a_{ij}&=\frac{\exp W_{ij}}{\sum_{\ell=1}^T\exp W_{i\ell}},&
F_t^{(i)}&=\mathrm{RMSNorm}\left(\sum_{j=1}^T a_{ij}h_t^{(j)}\right),\\
K&=[F^{(i)}W_K^t;\,x_t W_K^d;\,\widehat X W_K^d],\\
V&=[F^{(i)}W_V^t;\,x_t W_V^d;\,\widehat X W_V^d].
\end{aligned}
```

$`i`$ 是草稿层，$`j,\ell`$ 是选取的目标层，$`T`$ 是目标层数，$`W`$ 是可学习的层权重矩阵。权重经 softmax 后每行和一。$`h_t^{(j)}`$ 是目标模型第 $`j`$ 层在位置 $`t`$ 的隐藏向量。$`F^{(i)}`$ 为相同草稿层在所有上下文位置的矩阵，归一化约束尺度。$`x_t`$ 是最新目标 token 的表示，$`\widehat X`$ 是当前草稿中空格的表示。$`K,V`$ 为沿序列拼接的键和值。上标 $`t,d`$ 标记目标上下文与草稿块的独立投影；查询来自 $`x_t,\widehat X`$，草稿块里用双向注意力。层权重对同层所有位置共用，推理时固定，可按层编码目标上下文。

```math
\begin{aligned}
\gamma(s)&=\gamma_0+(s/S)(\gamma_{\max}-\gamma_0),\\
w_k(s)&=\exp[-(k-1)/\gamma(s)],\\
\mathcal L_{\rm draft}&=\mathbb E\sum_{k=1}^{B-1}
  w_k(s)\big[-\log p_\phi(y_k\mid \mathrm{context},\mathrm{mask\ block})\big].
\end{aligned}
```

$`s,S`$ 是训练进度、总步数，$`B`$ 包括目标种子 token 的块长，$`y_k`$ 为第 $`k`$ 个真实后续 token，$`p_\phi`$ 为草稿分布。草稿每块并行产生 $`B-1`$ 个候选，用位置权重乘交叉熵。$`\gamma`$ 变大时衰减变慢，后位置相对更受重视。论文式 (5) 给线性时间表，附录实现描述按 epoch 把 $`\gamma`$ 从 4.5 每轮增一；GPT-OSS 附录报告固定 4、块长 8。将具体实验的附录设置和系统默认分开。

**手算。** 若两目标层向量在某个维度是 4 和 12，一层草稿以 3:1 的相对权重读取，该维度融合为 6，另一层以 1:3 读取则为 10，之后再归一化整个向量。若块内前三个草稿 token 的条件连续命中概率分别是 0.9、0.8、0.5，接受草稿数的期望等于至少接受一、二、三个的概率之和，即 $`0.9+0.72+0.36=1.98`$，还要另计核验后目标模型产生的额外 token。

```text
for response in training_data:
    target_states = frozen_target(response)
    blocks = sample_anchor_blocks(response, masked_suffix=True)
    logits = drafter(blocks, layer_fusion(target_states))
    update(position_weighted_ce(logits, response.labels))
while generating:
    block = draft_in_parallel(target_state, seed_token)
    accepted_prefix, next_token = target_verify(block)
    commit(accepted_prefix, next_token)
```

![DFlare 逐层融合](assets/dflare-fig2.png)

图 原文 Fig. 2，ACL Anthology 正式 PDF 物理第 5 页（印刷 34337）。看每个草稿层的独立融合、目标与草稿的键值路径及块内去噪。图表示结构与训练流程。

**数据、成本与结果。** 作者用 Nemotron Post-Training V2、CodeAlpaca、Step-3.5-Flash-SFT 混约 2.4M。附录说明过滤与测试有至少 32-gram 重合的训练样本。截到 3072 token，每条随机最多 512 个 anchor，按各自前缀注意、块内双向，块间隔离。复用冻结的目标 embedding 与 LM head。目标 Qwen3-4B、8B、GPT-OSS-20B，主模型草稿七层，Qwen 取九个目标层、块长 16。六 epoch、AdamW 6e-4、梯度裁剪 1、余弦预热比例 0.04、全局 batch 64。正式版在 32 卡上分别报告 100、160、90 小时，按卡全程占用约 3,200、5,120、2,880 GPU-hours；实验默认 H20，单卡 Qwen3-8B 完整评测约四小时。总优化步数、草稿参数总量、峰值显存和实际费用未披露或未找到。对照含 GSM8K、MATH500、AIME25、HumanEval、MBPP、MT-Bench。

摘要的平均速度为 5.52×、5.46×、3.91×。这些是相对于自回归解码的倍数。相对于 DFlash 的贪心增益约 10.6%、8.1%、5.4%。单格可退化，例如随机温度下 Qwen3-4B 的 AIME25，DFlare 3.84× 对 DFlash 4.02×，尽管接受长度 5.20 高于 5.18。相同训练数据控制下，附录 Table 7 的 Qwen3-4B 平均 3.18× 对 DFlash 3.10×、EAGLE-3 3.06×；EAGLE-3 在该组接受长度更长（4.78 对 4.48）。性能收益要和草稿耗时、并发、KV 注入路径一起核对，不能由接受长度直接推出。公开 AngelSpec 保留逐层融合与分离 KV 投影。所核对的 smoke YAML 使用固定 gamma 7，复现实验需区分该配置和正式论文的位置权重调度。本文未复跑训练或推理基准。

![DFlare 主结果](assets/dflare-table1.png)

图 原文 Table 1，ACL Anthology 正式 PDF 物理第 7 页（印刷 34339）。分贪心和随机温度两组，同一目标模型同一任务对比 wall-clock speedup 与接受长度。两者应一起看。

![目标层及草稿层的扩展](assets/dflare-fig3.png)

图 原文 Fig. 3，ACL Anthology 正式 PDF 物理第 8 页（印刷 34340）。左边增加草稿层，右边增加供融合的目标层，对比 DFlash 与 DFlare 的收益。此消融的数据和主实验中 2.4M 配置不同，详见正文 6.1、6.2。

[ACL Anthology 主会论文](https://aclanthology.org/2026.emnlp-main.1503/) · [正式 PDF](https://aclanthology.org/2026.emnlp-main.1503.pdf) · [作者 AngelSlim 文档](https://angelslim.readthedocs.io/zh-cn/latest/features/speculative_decoding/dflare.html) · [作者 AngelSpec 实现](https://github.com/Tencent/AngelSpec) · [推测解码基础](https://proceedings.mlr.press/v202/leviathan23a.html)
