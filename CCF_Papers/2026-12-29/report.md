# CCF-A/B 论文精读 · 2026-12-29

## 快速导读

**1. RealUID** 把需要反复去噪的图像教师压成一步生成器。只学教师会复制教师漏掉的图像种类，另加判别器又增加训练负担。作者把真实图和生成图按不同权重加入同一套速度回归，让辅助模型学习混合数据，再让生成器缩小辅助模型与教师的损失差。训练结束后，生成器一次前向就能出图。 [查看精读](#user-content-paper-uid)

**2. Omni-Reward** 让奖励模型按自然语言要求评判文字、图像、视频、音频和三维输出。同一对结果可能因为评价要求不同而交换胜负。作者收集多模型样本、写评价标准并请人工标胜负或平局，再汇总通用偏好对，用多模型筛选合成的细粒度标准。训练得到两类裁判，一类直接打分，另一类先解释再选择。 [查看精读](#user-content-paper-omni)

**3. MF-GIA** 要让图模型只看少量示例就能给新图分类。不同图的特征坐标和类别编号各有含义，原始资料还可能拿不到。作者先测量同一个小网络在各图上会往哪个方向更新，用这个信号调整特征与类别的表示。然后反复用少量已知例子预测剩余样本。部署时用同一套对齐方法和新图示例推断，已训练的权重保持冻结。 [查看精读](#user-content-paper-graph)

**4. Gumbel Distillation** 把逐字生成的教师能力交给一次能填多个位置的学生。难点是几个词必须互相搭配。作者把教师每步的随机选择还原成可共享的噪声信号，或者给现成文本补出能产生该结果的噪声，再让学生根据已知文字和噪声同时补词。部署时换成新噪声，仍可反复填词，或者让学生先提议一组词再交给教师验证。 [查看精读](#user-content-paper-gumbel)

**5. The Art of Efficient Reasoning** 研究怎样让模型少写推理步骤又答得对。作者观察到模型通常先学会缩短，再在较短的范围内恢复准确率。他们分别改题目难度、每题采样数、长短答案的奖励和旧样本复用量，再对比不同推理预算。让正确且简洁的答案更常出现，通常比一开始就用最难的题更稳。 [查看精读](#user-content-paper-art)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Universal Inverse Distillation for Matching Models with Real-Data Supervision (No GANs)](#user-content-paper-uid) | A · Oral | 2025-09-26（arXiv v1） | 6 |
| [Omni-Reward: Towards Generalist Omni-Modal Reward Modeling with Free-Form Preferences](#user-content-paper-omni) | A · Oral | 2025-10-27（arXiv v1） | 17 |
| [Modality-free Graph In-context Alignment](#user-content-paper-graph) | A · Oral | 2026-02-06（会议页面） | 4 |
| [Gumbel Distillation for Parallel Text Generation](#user-content-paper-gumbel) | A · Poster | 2026-02-06（会议页面） | 5 |
| [The Art of Efficient Reasoning: Data, Reward, and Optimization](#user-content-paper-art) | B · Poster | 2026-02-24（arXiv v1） | 6 |

共收录 4 篇 CCF-A、1 篇 CCF-B，含 3 篇 Oral、2 篇 Poster。引次为 2026-12-29 OpenAlex 快照。

见 [图源、官方排期和代码证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-29/assets/SOURCES.md)。

阅读了五篇正式论文和附录，并静态检查四套作者代码。数值来自原论文，手算例子属于本文推演。

<a name="paper-uid"></a>
<a name="user-content-paper-uid"></a>
## 1. Universal Inverse Distillation for Matching Models with Real-Data Supervision (No GANs)

ICLR 2026 主会 · CCF-A · Oral。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6ef5b62827e9640cec61f8484b39c0ea-Abstract-Conference.html)、[官方口头报告](https://iclr.cc/virtual/2026/oral/10011204)和 [作者代码及权重](https://github.com/David-cripto/RealUID)。

**直觉与问题。** 流匹配模型学的是每个噪声程度上该往哪里移动。教师执行多次积分才能出图。学生只走一步，目标是让许多随机输入生成的图片整体分布接近真实图像。常见数据无关蒸馏追随教师学出的速度，教师从未学好的模式难以靠模仿找回。RealUID 让真实数据参与训练速度辅助模型，再用这个模型对生成器提供梯度，实用配置无需额外判别头。

![RealUID 正式论文 Figure 1](assets/uid-fig1.png)

图 1-1。ICLR 正式论文 Figure 1，PDF 物理第 6 页。沿噪声入口追踪一步生成样本，再分辨真实样本与合成样本如何进入同一个去噪回归。蓝色教师冻结，绿色辅助模型随生成分布而变。

**原文目标。** $`f`$ 是可训练的速度或去噪函数，$`f^\star`$ 是冻结教师。生成参数为 $`\theta`$，$`P_\theta`$ 是生成样本及其加噪训练对，$`P_\star`$ 是真实样本及其加噪训练对。$`x_t`$ 表示噪声时间 $`t`$ 的输入，$`v`$ 是可由未加噪端点和噪声算出的条件训练目标，流匹配直线路径下为端点差。简写原文式（16）如下。

```math
\begin{aligned}
L(f,\theta)&=\alpha\,\mathbb E_{P_\theta}\!\left\|f(x_t,t)-\tfrac{\beta}{\alpha}v\right\|^2\\
&\quad +(1-\alpha)\,\mathbb E_{P_\star}\!\left\|f(x_t,t)-\tfrac{1-\beta}{1-\alpha}v\right\|^2 .
\end{aligned}
```

$`\alpha`$ 分配两类平方项的权重，$`\beta`$ 控制与速度目标的交叉项权重。若两类数据的联合分布相同，展开可得 $`\|f\|^2`$ 的系数相加为 1，交叉项的比例系数也相加为 1，剩余常数与 $`f`$ 无关，所以最优辅助函数恢复为同分布匹配的解。数据无关边界 $`\alpha=\beta=1`$ 直接取第一项。生成器最小化下面的差，内层 $`f`$ 拟合给定生成器下的混合目标，差值因此非负。

```math
\min_\theta\bigl[L(f^\star,\theta)-\min_f L(f,\theta)\bigr].
```

**手算。** 假设有同一带噪输入，两种来源条件速度分别是 2 和 4，各自只有一个样本。取 $`\alpha=0.8`$、$`\beta=0.9`$，缩放后目标为 2.25 和 2，求平方损失导数为零得到加权平均 2.2。如果两端速度都是 2，最优值回到 2。这也说明真实样本影响的不仅是进入小批量的次数。作者提醒 $`\beta/\alpha=1`$ 时，理论上等价于旧距离的缩放，即使表面上用了真实样本。

```text
freeze teacher; initialize one-step generator from teacher
repeat:
    sample real images, noise, and time
    alternate: fit auxiliary flow with real and generated pairs
    update generator by the teacher-auxiliary loss gap
inference: draw noise and apply the generator once
```

**数据、训练与复现。** 实验用 CIFAR-10 32×32 与 CelebA 64×64。CIFAR-10 按附录使用 Adam、批量 256、学习率 0.00003、500 步预热，每 5 次辅助更新做 1 次生成器更新。50 万梯度更新约 5 天，单张 65GB Ascend 910B，按持续占用推算约 120 NPU 小时，两种计量应与 GPU 小时区分。表 5 的 36.784M 参数、18.636 ms 和 165 MB 最大已分配内存来自单图、fp32 的单次推理测量，训练峰值显存及实际费用未找到。代码 `train_distil.py` 在两个优化器间切换，`src/losses.py` 仅在辅助回合直接计算真实分支。需区分可选 GAN 对照开关与正文 RealUID 设置。

![RealUID 正式论文 Figure 2](assets/uid-fig2.png)

图 1-2。ICLR 正式论文 Figure 2，PDF 物理第 9 页。横轴为 CIFAR-10 蒸馏迭代数，纵轴为 5 万生成样本的 FID，越低越好。左无条件、右有条件，竖线后是继续微调，水平线对应教师和 GAN 对照，需要与曲线分开比较。

**结果与边界。** 作者在同一实现内观察到优选配置约 10 万次达到无真实数据基线约 30 万次才到的区间。无条件从头蒸馏表 1 中，最佳 RealUID 的 FID 为 2.23，无真实数据 UID 为 2.58，GAN 对照最优 2.29。继续微调后才得到 1.98，对照继续微调的 GAN 是 2.10。不同参数量的 SiD 与本方法测得的推理内存差有架构混杂；解析距离的结论也不能直接外推到高分辨率大规模文生图。 [基础阅读：Flow Matching](https://arxiv.org/abs/2210.02747)

<a name="paper-omni"></a>
<a name="user-content-paper-omni"></a>
## 2. Omni-Reward: Towards Generalist Omni-Modal Reward Modeling with Free-Form Preferences

ICLR 2026 主会 · CCF-A · Oral。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b0832cc57899cfd2d3fedeb3f330ba80-Abstract-Conference.html)、[会议程序](https://iclr.cc/virtual/2026/oral/10011137)、[作者代码](https://github.com/HongbangYuan/OmniReward)和 [作者数据](https://huggingface.co/datasets/HongbangYuan/OmniRewardBench)。

**直觉与问题。** 理想的多模态裁判要读懂同一输入的两个候选，并根据不同的用户偏好调整排序。评测涵盖 9 种任务和 5 类模态，保留 3,725 个经筛选的人工偏好对，支持平局。训练数据约 248K 通用偏好对，加 69K 自由描述偏好对。后者从已有成对输出出发，用 GPT-4o 生成支持某一候选的评价指令，再用 GPT-4o-mini、Qwen2.5-VL-7B 和 Gemma-3-12B-it 检查与标签是否一致。这个训练管线扩展了可表达的偏好，合成标准覆盖面仍受候选和评审模型限制。

![Omni-Reward 正式论文 Figure 2](assets/omni-fig2.png)

图 2-1。ICLR 正式论文 Figure 2，PDF 物理第 6 页。上半图从解码器和价值头为两候选打分，以分数差训练。下半图让模型对候选共同生成评价说明，再以最终预测是否匹配标签产生奖励。

**原文公式与推导。** $`c`$ 是评价指令，$`x`$ 是输入，$`y_c`$、$`y_r`$ 是被选与被拒候选，$`r(c,x,y)`$ 是标量分数。若在两个分数的指数间做归一化，被选候选的概率可改写为分差的 sigmoid。最小化负对数等于最大化已标胜负的概率。生成式分支令 $`p'`$ 为输出判定、$`p`$ 为标签，用相等指示量做 GRPO 奖励。

```math
\mathcal L_{\rm BT}=-\log\sigma\!\left(r(c,x,y_c)-r(c,x,y_r)\right),\qquad
R_{\rm R1}=\mathbf 1[p'=p].
```

**手算。** 若优选评分为 2、落选为 1，胜率为约 0.731，负对数约 0.313。对调两个分数后损失约 1.313。只要两个评分同时加同一个常量，分差和损失都不动。说明这组监督教会排序，绝对分数与跨题校准仍需另验。

```text
curate general preference pairs and free-form criterion pairs
BT: freeze audio and vision encoders; train decoder and scalar value head
R1: generate critique and final label; reward label agreement with GRPO
evaluation: rank by scalar score or parse the generated decision
```

**硬件与复现。** BT 以 MiniCPM-o-2.6 为底座，R1 用 Qwen2.5-VL-7B-Instruct，其中 R1 选约 10K 训练对，每题 6 条 rollout。附录 G 写 4 张 A100 80GB，两分支各 2 个 epoch，学习率分别为 0.000002 与 0.000001。总步数、时长、峰值显存、GPU 小时和付费调用账单未找到。官方 BT 训练器 `trainer.py` 按掩码提取候选最后有效位置的价值，再计算分差的对数 sigmoid。R1 的训练框架与设置以论文附录为准。

![Omni-Reward 正式论文 Table 3](assets/omni-table3.png)

图 2-2。ICLR 正式论文 Table 3，PDF 物理第 9 页。使用含平局的 Omni-RewardBench，按任务看准确率，最后一栏看整体。比较同为 MiniCPM-o-2.6 底座的单一数据类型、完整数据和仅通用偏好数据。整体值按支持的任务平均。

**实验解读。** 全量 BT 为 65.36%，仅偏好对 58.67%，底座分数 46.67%。同一张表内，单用图像和视频生成数据在 T2V 为 64.84%，略高于全量的 64.08%。主表中 Claude 3.5 Sonnet 为 66.54%，但缺少部分任务，整体分数需要对照覆盖范围。判别式平局准确率按变化阈值取最大值，直接部署应在独立验证集选阈值。生成裁判的判对奖励约束最终标签，解释文字本身没有逐步正确性标签。 [基础阅读：奖励模型](https://huggingface.co/docs/trl/reward_trainer)

<a name="paper-graph"></a>
<a name="user-content-paper-graph"></a>
## 3. Modality-free Graph In-context Alignment

ICLR 2026 主会 · CCF-A · Oral。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/23fcc63005ac1a6e460ec4e209d17607-Abstract-Conference.html)、[会议程序](https://iclr.cc/virtual/2026/oral/10008532)和 [作者代码及权重](https://github.com/JhuoW/MF-GIA)。

**直觉与问题。** 同为编号 0，论文引用图中可能指某个学科，商品图中则指某类商品。若只知道边、特征向量和编号，难以把它们翻译成统一文本做小样本学习。MF-GIA 先用维度压缩对齐输入形状，再测量共享初始化的一层图网络在该图的任务上会怎么更新。将更新压成领域描述，用它生成对齐特征和标签的缩放、偏移。之后用两组提示感知注意力从支持样本提取特征和类别证据，预测查询项。部署时额外利用邻接结构传播软标签并稳定预测。

![MF-GIA 正式论文 Figure 1](assets/graph-fig1.png)

图 3-1。ICLR 正式论文 Figure 1，PDF 物理第 3 页。左为图域对齐，中间为从已知图抽取支持组和查询组训练，右为冻结后的新图预测。图中火焰与雪花用于区分训练与冻结状态。

**原文目标。** $`\theta_0`$ 为共享探针初始矩阵，$`L_i`$ 为图 $`G_i`$ 已标注样本上的任务损失，$`\eta`$ 为探针步长。指纹 $`\Delta_i`$ 是一步损失下降造成的参数位移。编码器 $`f_{\rm de}`$ 将其压成域向量 $`e_i`$，用成对距离拟合，保留指纹之间的相对关系。

```math
\Delta_i=-\eta\nabla_\theta L_i(\theta_0),\quad e_i=f_{\rm de}(\Delta_i),\quad
L_{\rm de}=\sum_{i,j}\bigl(\|\Delta_i-\Delta_j\|_F-\|e_i-e_j\|_2\bigr)^2.
```

**手算。** 如果两个图在一个探针权重上的梯度分别为 2 与 −1，步长 0.01，则指纹为 −0.02 和 0.01，距离是 0.03。如果投影后的两个域向量相距 0.02，该对距离项为 0.0001。对齐后的特征使用逐维缩放加偏移。情节训练中，$`s_j`$ 是查询与第 $`j`$ 类提示原型的分数，$`y`$ 是正确类，$`\tau`$ 是温度，$`m`$ 是类别数。给各类打分并归一化，对正确类应用交叉熵。

```math
\ell(q)=-\log\frac{\exp(s_y/\tau)}{\sum_{j=1}^{m}\exp(s_j/\tau)} .
```

```text
fit domain embedder to distances between gradient fingerprints
for each training graph episode:
    build support and query sets; align features and labels with FiLM
    attend from queries to support evidence; fit query labels
inference: probe new graph using support labels, freeze model weights
    refine class prototypes and predictions with graph propagation
```

**数据、训练与复现。** 预训练图为 WikiCS、PubMed、ogbn-Arxiv、Amazon-ratings。附录固定压缩宽度和域向量维度 64，使用双层卷积与 MLP 的域描述器，1 层 1 头的提示注意力，10-way 5-shot，10,000 个 episode，AdamW 学习率 0.005。代码 `model/fingerprint.py` 定义可配置探针与卷积投影，`model/FiLM.py` 生成特征调制，`run_ICL_node.py` 加载预训练权重执行节点任务。总参数量、训练硬件、墙钟时间、显存峰值、GPU 小时和费用未找到统一口径的披露。冻结预测仍需要输入支持标签，且计算指纹需要梯度操作。

![MF-GIA 正式论文 Table 2](assets/graph-table2.png)

图 3-2。ICLR 正式论文 Table 2，PDF 物理第 9 页。五个图各有 1、3、5-shot，记录十次运行的均值及标准差。横向比较时要对齐同一图和 shot 数。短横线表示缺少原始文本或其他条件而不适用。

**结果与局限。** Cora 5-shot 为 63.98 ± 7.13%，GraphAlign 为 52.64 ± 7.53%。Computers 1-shot 为 41.49 ± 7.49%，低于 GCOPE 的 43.02 ± 6.36%。表 4 的 Cora 5-shot 从 GraphSAGE 微调的 42.40，到特征对齐 45.26、加标签对齐 49.16、再加提示注意力和情节目标 63.98。几项同时加入，因此最后一跃只能归因于组合。指纹受共同初始化、标签及任务影响，传播也依赖图连边质量。 [基础阅读：特征调制](https://distill.pub/2018/feature-wise-transformations/)

<a name="paper-gumbel"></a>
<a name="user-content-paper-gumbel"></a>
## 4. Gumbel Distillation for Parallel Text Generation

ICLR 2026 主会 · CCF-A · Poster。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f94fd2bfa6ed18837739950150dc4750-Abstract-Conference.html)、[会议程序](https://iclr.cc/virtual/2026/poster/10008724)和 [作者代码](https://github.com/hxixixh/gumbel-distill)。

**直觉与机制。** 自回归教师能按前文选择后词，学生若同时填许多空，彼此搭配的概率分布难以直接学习。Gumbel-Max 把采样写成给每个候选字的分数加独立噪声后取最大值。给定这些噪声，教师的递归输出是确定的。学生学习从可见词和当前噪声到目标词的映射。在离线语料上，作者用教师一次前向得到各位置分数，再给已知正确词抽取带条件的噪声。这样保留了哪个词必须获胜的约束。

![Gumbel Distillation 正式论文 Figure 1](assets/gumbel-fig1.png)

图 4-1。ICLR 正式论文 Figure 1，PDF 物理第 4 页。左边展示加上噪声再取最大值，中间用教师构造文本与噪声训练对，右边学生以交叉熵恢复目标位置。按蓝色词块和绿色噪声块追踪输入来源。

**原文公式与手算。** $`\ell_k`$ 是候选词 $`k`$ 的教师 logit，$`g_k`$ 是独立标准 Gumbel 噪声，$`x`$ 为选中的词。为理解为何服从 softmax，把 $`e^{-g_k}`$ 写成独立的单位指数随机变量。最大化 $`\ell_k+g_k`$ 等价于最小化 $`e^{-g_k}/e^{\ell_k}`$，这些随机量的速率是 $`e^{\ell_k}`$，指数竞争最先到达的概率就是指数权重除以总权重。例取两个 logits 0 与 $`\log 3`$，第二个词采样概率 0.75。若此次噪声分别取 1.4 和 0.1，分数是 1.4 和约 1.20，第一个词获胜。

```math
x=\arg\max_k(\ell_k+g_k),\qquad
\Pr(x=k)=\frac{\exp(\ell_k)}{\sum_j \exp(\ell_j)}.
```

后验采样中，$`p_k`$ 为教师 softmax 概率，$`z_0,z_k`$ 是独立标准 Gumbel 随机量。原文算法将获胜词设在共同上界处，给其余词构造严格低于该上界的分数。$`I`$ 为待补位置集合，$`x_{\neg I}`$ 为可见上下文。学生用在 $`I`$ 上条件于噪声的负对数似然监督，通常实现成掩码位置的交叉熵。

```math
g_x=z_0-\log p_x,\qquad
g_k=-\log\!\left(e^{-z_k}+p_k e^{-z_0}\right)\quad (k\ne x).
```

```text
teacher-force the corpus through the autoregressive teacher
sample posterior noise per position conditioned on the observed token
mask prediction positions; train student on context and noise
sample fresh noise to fill several masked positions per inference update
for multi-token proposal heads, verify candidate words in order
```

**数据、硬件与复现。** 掩码实验用 LM1B（128 token）和 OpenWebText（1,024 token），教师为 GPT-2-Large，学生和质量参考 AR 均约 110M 参数（不计词嵌入）。H100 上跑 100 万步 AdamW，批量 512、固定学习率 0.0003、预热 2,500 步。论文写 65B 和 524B 处理 token，分别约 73 与 60 个数据 epoch。卡数、墙钟、峰值显存、GPU 小时和费用未找到。官方 `main_gumbel.py`、`dataloader.py` 与 `diffusion.py` 落实数据、噪声条件和去噪迭代。复现还要固定块大小、采样器和 nucleus 0.9。

![Gumbel Distillation 正式论文 Table 1](assets/gumbel-table1.png)

图 4-2。ICLR 正式论文 Table 1，PDF 物理第 7 页。分别看同训练步数和模型规模的 LM1B、OpenWebText，无条件文本的 MAUVE 越高越好，生成困惑度越低越好。AR 行只用来比较质量，蒸馏教师规模更大。

**结果与局限。** OpenWebText 的 MDLM 加噪声条件后 MAUVE 从 0.217 到 0.282，生成困惑度 38.34 到 34.33。相同语料 AR 的 0.691 和 14.10 显示质量差仍大。表 4 将噪声条件蒸馏与输出蒸馏及 APD 对照，表 3 的典型接受规则下 Vicuna-7B 的平均接受长度为 1.745 到 1.891。接受长度和去噪函数调用次数不是端到端时延。离线文本被近似当作教师抽样而使用，文本语料、教师分布和掩码调度改变后都需要重测。 [基础阅读：Gumbel-Max 采样](https://lips.cs.princeton.edu/the-gumbel-max-trick-for-discrete-distributions/)

<a name="paper-art"></a>
<a name="user-content-paper-art"></a>
## 5. The Art of Efficient Reasoning: Data, Reward, and Optimization

EMNLP 2026 主会 · CCF-B · Poster。10 月 26 日 Hall H，Session 6 Poster Session D，254 号展板。见 [ACL Anthology](https://aclanthology.org/2026.emnlp-main.819/)、[官方排期](https://2026.emnlp.org/program/)、[作者项目](https://wutaiqiang.github.io/project/Art)和 [作者中文解读](https://zhuanlan.zhihu.com/p/2011889371075352032)。

**直觉与问题。** 推理链越长不一定越有效。模型若为了少写而过早停止，又可能丢掉校验和关键推导。论文在统一的 GRPO 训练协议下观察两阶段，前段主要适应长度，后段才在受限范围改进推理。作者拆分正确和错误回答的长度，并用 2k、4k、8k、16k、32k 的测试预算区分准确率和长度变化。训练难度、每题采样次数、长度惩罚、旧轨迹复用均单独做了对照。

![The Art of Efficient Reasoning 正式论文 Figure 1](assets/art-fig1.png)

图 5-1。ACL Anthology 正式论文 Figure 1，PDF 物理第 1 页。看一条题目如何得到多条候选，每条通过长度和正确性评分，再由策略梯度更新。图例是流程图，实际动态由正文 Figure 3 给出。

**原文公式与手算。** $`x`$ 是题目，$`y_i`$ 是第 $`i`$ 条回答，$`L(y_i)`$ 是 token 长度，$`L_T`$ 是奖励认可的最长长度，$`L_R`$ 是实际生成上限。$`c_i`$ 为可验证正确与否，$`\mathbf1`$ 是条件真值。用同题若干轨迹的均值与标准差把奖励变成组相对优势，再用裁剪后的策略比率做 GRPO。式中 $`\bar R`$ 为同组奖励平均数，$`s_R`$ 为组内标准差，$`\varepsilon`$ 避免除零。

```math
R_T(x,y_i)=\mathbf 1[c_i=1]\,\mathbf 1[L(y_i)\le L_T],\qquad
A_i=\frac{R_T(x,y_i)-\bar R}{s_R+\varepsilon}.
```

若上限 4,000 token，四条回答分别为正确 3,000、正确 5,000、错误 2,000、错误 3,800，得到 [1, 0, 0, 0]。按总体标准差且忽略稳定项，第一条优势约 1.73，其余约 −0.58。全错或全超长时，奖励全零，组相对信号消失。这解释了太多难题或过严预算会稀释有效更新。$`L_R`$ 贴近 $`L_T`$ 时，减少生成最终完全不给正奖的超长候选。

```text
filter DeepScaleR prompts by base-model solve rate
for each batch: sample several rollouts per prompt within rollout budget
verify answers, apply length-aware rewards, and update with GRPO
monitor correct and incorrect lengths separately across training
evaluate matched test budgets with Mean@8 and Pass@8
```

**数据、训练与复现。** 主控实验是 DeepSeek-R1-Distill-Qwen-1.5B，在 DeepScaleR 上批量 128、每题 8 条、生成上限 16k、奖励上限 4k，学习率 0.000001，clip-high 0.28。Qwen3 验证覆盖 0.6B 至 30B-A3B，使用 DeepScaleR-Easy 和每题 24 条，最终设置没有使用旧样本复用，按奖励曲线选收敛检查点。报告约 20 万 GPU 小时是全研究累计，不能作为单个模型训练耗时。附录 C 也给出某项对照约 67 小时的相近预算设置。卡型、单配置总 GPU 小时、峰值显存与账单未找到可对照细目。作者发布数据、权重和配方，未找到对应的完整训练代码。

![The Art of Efficient Reasoning 正式论文 Table 2](assets/art-table2.png)

图 5-2。ACL Anthology 正式论文 Table 2，PDF 物理第 8 页。按相同 Qwen3 底座比较 AIME’25 的平均单样本正确率、八次至少答对一次的通过率及长度。读表时区分基础聊天版和 Thinking 版。

**结果与局限。** 4B-Instruct 2507 从 9.1k 缩到 4.8k，Mean@8 45.42% 到 46.67%，Pass@8 66.67% 到 70.00%。4B-Thinking 2507 从 20.9k 缩到 16.0k，Mean@8 略升，但 Pass@8 90.00% 降到 86.67%。数据显示较短回答能更稳定，同时可能减少偶尔答对的机会。难题单独训练可出现长度崩塌，扩大每题采样数多改善已能解的题，过高的旧样本复用仍可能在训练后段发生熵反弹。论文结果主要来自可验证数学与代码任务，私有跨域实验的复现范围受数据权限限制。 [基础阅读：GRPO](https://arxiv.org/abs/2402.03300)
