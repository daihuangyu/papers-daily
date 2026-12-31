# VLM 训练与后训练论文精读 · 2026-12-31

## 论文速读

### 1. Lightning Vision｜让模型读对图，少做重复检查

小模型看图时可能把柱高看错，即使算式写得很长也无济于事。作者让冻结模型分别看原图和全黑图，找出哪些词确实受到视觉证据支持。再给同家族的另一个模型加一句“确认答案后就停”，比较它加提示前后的选词偏好。把两种变化合进一个蒸馏目标，六个学生平均准确率提高 1.54 个百分点，回答用词元减少 21.2%。[读精读](#paper-light)

### 2. VISPO｜让验算员去找证据，再决定是否叫停

模型验算往往只有对和错两种答案，遇到看不清的图就容易自信地判错。作者让验算员调用工具并区分支持、证据不足和矛盾，把证据质量和最终判断分别计入训练。再冻结验算员，训练解题模型逐步修正。8B 版本七项平均从同骨干的 62.1 升到 68.2，额外验算也增加了推理时间。[读精读](#paper-vispo)

### 3. ReferAnything｜先为每个物体留证据，再并行画框

顺序输出坐标时，模型找第十个物体前得先写完前九个框，还可能重复圈选。作者先用粗定位找到每块证据，把它保存成可用于下一步的视觉状态，再用四轮并行补齐所有框。训练时，一个老师提醒还有什么没找，另一个纠正框的位置。4B 在长描述 Ref-L4 上达到 94.8，原 4B 基线是 87.7。[读精读](#paper-refer)

### 4. TopoBound｜先弄清哪条线路相连，再按段奖励路线

地图上两条线交叉，看起来很近，却不一定能换乘。作者先定位题目提及的站点，保留相关线路、淡化干扰线，再用标注的连通图分别检查选线、换乘、站序和格式。这样，后面数错一站也能保留前面找对线的训练信号。8B 的长路线加权准确率从 20.40% 到 44.44%。[读精读](#paper-topo)

### 5. Q-Dual｜直觉打分与诊断失真，分两条路训练

有时一眼就能看出照片够不够清晰，硬要求先写推理容易让模型凭空找瑕疵。作者让同一个模型独立做快速打分和慢速诊断，两路各自比较训练样本的好坏。推理时，按置信度和失真严重程度合并分数，严重噪声时多听诊断。7B 在五套图像质量数据上的平均排名相关为 0.761。[读精读](#paper-qdual)

## 技术精读

本期首次公开时间窗为 2026-11-30 至 2026-12-31，日期按 Asia/Shanghai 记录。五篇均核查 arXiv v1、作者链接及仓库历史。实际执行环境为 macOS 本机补位，沿用既有 SSH。原文结果与下文手算示例分开标注。

<a name="paper-light"></a>

### 1. Lightning Vision · 原图对黑图，普通指令对短答指令

2026-12-29 首发，覆盖两类 2B–9B 推理 VLM。论文列出代码仓库，但当日 GitHub API 返回 404。附录给出固定轨迹、评分缓存和训练目标。[原文 v1](https://arxiv.org/pdf/2612.46155v1) · [论文列出的代码](https://github.com/jet-ai-projects/Lightning-Vision) · [PyTorch softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)

#### 1.1 从模型自身抽取两种监督

常规蒸馏让学生模仿教师分布。本文用成对条件改变带来的概率差作为要迁移的能力。准确性锚点从冻结初始学生读取有图和黑图的差值，目的在于突出图片支持的读数和相对位置。效率锚点用冻结的同家族 4B，比较加简洁指令和原指令的预测。作者先用初始学生生成答案，然后固定这批轨迹。因此它保留学生真实前缀，优化阶段的采样分布不会随参数每步刷新。

![Lightning Vision 实例与目标](assets/light-method.png)

图源为 [Lightning Vision v1 Figure 1，PDF 第 2 页](https://arxiv.org/pdf/2612.46155v1#page=2)。同一 MathVision 折线图左到右比较初始模型、只训准确、只训效率、联合训练。联合在这个案例保持正确并减少重复读图。案例的生成长度不等于数据集平均。

#### 1.2 联合目标怎样从两个对数差推导

令 $`I`$ 为原图，$`I_b`$ 为黑图，$`h`$ 为问题与学生已生成的前缀，$`h_s`$ 为给问题附上简洁指令的前缀，$`a`$ 为候选 token。$`\pi_0`$ 是冻结初始学生，$`\pi_c`$ 是冻结同家族 4B。原文式 1–3 为

```math
\begin{aligned}
\Delta_{\mathrm{acc}}(a)&=\log\frac{\pi_0(a\mid I,h)}{\pi_0(a\mid I_b,h)},\\
\Delta_{\mathrm{eff}}(a)&=\log\frac{\pi_c(a\mid I,h_s)}{\pi_c(a\mid I,h)},\\
q_t(a)&=\frac{b_t(a)\exp(\Delta_{\mathrm{acc}}(a)+\lambda\Delta_{\mathrm{eff}}(a))}{Z_t}.
\end{aligned}
```

$`b_t`$ 是冻结学生该位置的原图基分布，$`Z_t`$ 把所有候选及剩余桶的权重加起来，使新分布和为 1；$`\lambda`$ 调效率强度。取指数后，两个对数差变成两个概率比相乘，其中效率概率比取 $`\lambda`$ 次幂。因此某个 token 只有在看图更合理、且不和简洁提示冲突时，两种信号才会同向。作者在 Top-16 候选外合并一个 OTHER，其信号为零。跨 tokenizer 的候选须和教师单 token 的字节串精确匹配，否则该锚点分数置零。

用 $`S_t`$ 表示候选和 OTHER 合集，$`m_t`$ 为 Top-16 的原始质量，$`p_{\theta,t}`$ 是更新后的学生分布，附录式 S1 为

```math
\mathcal L=\mathbb E_t\!\left[\frac1{2m_t}
 \sum_{a\in S_t}b_t(a)\big(\log p_{\theta,t}(a)-\log q_t(a)\big)^2\right].
```

该损失在对数概率空间拟合教师，以基分布质量为权重。除以 $`m_t`$ 可按显式候选覆盖率重新缩放当前位置。这个训练目标是加权平方损失，不需要在线的正误奖励。

**手算示例。** 两候选 A/B 初始概率为 0.4/0.6。图像对比把 A 的赔率权重乘 2，简洁对比给 A 乘 1.5，B 两项均为 1。取 $`\lambda=1`$，未归一化为 1.2/0.6，目标 A 概率升至 2/3。若简洁对比改为 0.4，目标就会变成约 0.348，说明相反信号能抵消。

```text
sample eight traces per prompt from the initial student
cache base top-16 probabilities and residual mass at each position
score candidates with original/black and concise/original anchors
normalize the tilted target on the cached support
fit student log probabilities to the fixed target
```

#### 1.3 数据、成本和读表

每个学生用 ViRL39K 的 2,880 个视觉题，每题采 8 条、最多 2,048 token，共 23,040 个固定轨迹，32 题/更新、90 个 AdamW 更新，学习率 $`2\times10^{-6}`$。文本对照用 Skywork-OR1 数学子集。Qwen3-VL 用 2B、4B、8B，Qwen3.5 用 2B、4B、9B；图像准确锚点各用自己的底座。评测的生成上限为 40,960，和训练缓存的截断长度不同。论文给出训练规模与采样预算，未核验到总 GPU 小时。

![六个学生的精度和生成长度](assets/light-main.png)

图源为 [Lightning Vision v1 Table 7，PDF 第 7 页](https://arxiv.org/pdf/2612.46155v1#page=7)。每个学生看最右两列，准确率越高、千 token 越低。2B Qwen3-VL 从 56.98/9.54k 到 58.27/8.41k；4B Qwen3.5 从 76.86/8.79k 到 78.00/6.37k。后者的 VCSD offline 为 78.54/8.68k，表明作者选的是精度与长度的组合，单列准确率并非始终第一。在六组的基模型和五个测试集条件下，论文报告平均 +1.54 个百分点、输出长度相对减少 21.2%。

![两类监督的组合对照](assets/light-ablation.png)

图源为 [Lightning Vision v1 Table 6，PDF 第 6 页](https://arxiv.org/pdf/2612.46155v1#page=6)。同一个 Qwen3-VL-4B 在 MathVision 上，只训准确性 63.36/17.6k、只训效率 62.14/10.6k、联合 64.14/11.8k。Qwen3.5-4B 联合为 75.69/11.7k，准确性单项 75.76/15.3k，体现长度与准确率之间的取舍。

**复现与边界。** 分别记录固定轨迹、黑图置换、颜色归一化、候选质量和跨 tokenizer 的覆盖率。黑图会改变视觉输入分布，并不能精确识别某张图片的因果作用。对每个模型在独立验证集调 $`\lambda`$，同时报分任务准确率、截断率和实际延迟。作者观察准确信号集中于开头，不能直接外推到需要晚期工具检索或动态视频的任务。

<a name="paper-vispo"></a>

### 2. VISPO · 三态验算与区域级优势分配

2026-12-29 首发。主实验 Qwen3-VL-4B/8B，补充 Qwen2.5-VL-7B。未核验到专用公开训练实现。[原文 v1](https://arxiv.org/pdf/2612.46157v1) · [TRL GRPO 入门](https://huggingface.co/docs/trl/grpo_trainer)

#### 2.1 验证器判断一段推理，推理器负责修正

看图题中，“图里有三根柱子”可能确实可确认，也可能因为裁切看不清，还可能被证据明确推翻。SUPPORT 要求推理与最终答案可支撑，CONTRADICT 表示明确错误，INSUFFICIENT 留给证据欠缺或尚未完成。验算员在图文题、待验步骤与工具状态下生成分析、动作及标签，并解释证据。推理器读取冻结验算员反馈再继续。两模型对环境返回的 token 均屏蔽更新，避免模型学习预测自己没有生成的工具结果。

![VISPO 验证和推理模块](assets/vispo-method.png)

图源为 [VISPO v1 Figure 2，PDF 第 3 页](https://arxiv.org/pdf/2612.46157v1#page=3)。上半从多条工具轨迹到三态奖励和局部信用，下半把验算员冻结后作为推理反馈，右下汇总多次验证的投票。训练时的区域权重和推理时的投票是两个独立环节。

#### 2.2 同一条轨迹的奖励为何需要分给不同区域

验证器先按状态正确率和解释质量计分，$`\hat z_i,z_i^\ast`$ 为预测与真状态，$`R_{i,e}`$ 是理由分。叠加格式 $`R_{i,f}`$ 和工具项 $`R_{i,u}`$，再加上限 $`C_i`$ 和超长惩罚 $`R_{i,l}`$。论文式 2–4 的核心如下。

```math
\begin{aligned}
R_{i,\mathrm{acc}}&=\lambda_s\mathbf 1[\hat z_i=z_i^\ast]+\lambda_e R_{i,e},\\
R_i&=\min(C_i,\lambda_a R_{i,\mathrm{acc}}+\lambda_fR_{i,f}+\lambda_uR_{i,u})+R_{i,l},\\
\widehat A_i&=(R_i-\mu)/(\sigma+\epsilon).
\end{aligned}
```

$`\mu,\sigma`$ 是同一问题采样得到的奖励均值及标准差，$`\epsilon`$ 防零除。令 $`M_{i,t}^{(s)}`$ 选出区域 $`s`$ 的语义 token，$`n_{i,s}=\sum_t M_{i,t}^{(s)}`$ 是这个区域长度，$`m_{i,t}`$ 是模型动作掩码，$`L_i=\sum_t m_{i,t}`$。$`\alpha_s`$ 表示区域优先级，$`w_{i,s}`$ 按质量与优势符号调整。式 5–6 为

```math
\begin{aligned}
p_{i,t}&=(1-\rho)\frac{\sum_s\alpha_s w_{i,s}M_{i,t}^{(s)}}
                              {\sum_s\alpha_s w_{i,s}n_{i,s}}
              +\rho\,\frac{m_{i,t}}{L_i},\\
A_{i,t}^{V}&=\widehat A_i p_{i,t}.
\end{aligned}
```

$`\rho=0.2`$ 给所有动作留共同份额，分母为零就退回均匀。对时间位置求和，第一项的分子求和等于分母，第二项的动作和等于 $`L_i`$，故 $`\sum_t p_{i,t}=1`$。同一条答复的总优势保持，正优势更偏向高质量片段，负优势更偏向差片段。验证策略用当前/采样概率比的裁剪目标与参考 KL，只更新动作位置。

**手算示例。** 有两个区域，每区两个动作 token，优先级相同，质量权重为 3 对 1。第一种区域每 token 权重是 $`0.8(3/8)+0.2/4=0.35`$，第二种为 0.15。假设轨迹优势 2，每 token 依次分到 0.7、0.7、0.3、0.3，和仍是 2。

#### 2.3 推理端把状态改善分给对应步骤

冻结验算员后，设 $`\Phi`$ 把矛盾、证据不足、支持映成 0、0.5、1。第 $`j`$ 步局部得分是 $`\Phi(z_{i,j})-\Phi(z_{i,j-1})`$，首步用自身状态分。轨迹聚合奖励考虑最后状态与所有回退损失，正部分除以 $`\sqrt{N_i}`$，其中 $`N_i`$ 为该轨迹的判断次数。局部转移在单条轨迹内归一化，轨迹奖励在同题组内归一化，最后用

```math
A_{i,t}^{R}=\alpha A_i^{\mathrm{traj}}+(1-\alpha)A_{i,j(t)}^{\mathrm{loc}} .
```

$`j(t)`$ 是生成位置所在的步骤，$`\alpha`$ 平衡最终答案和局部纠错。临时轨迹可因局部修正获得正信号，但同一步的好工具调用仍可能被这步整体错误拉负，这是论文承认的粒度限制。

```text
mine hard multimodal prompts and generate step-level tool demonstrations
train verifier by SFT and compute state, evidence and region rewards in RL
freeze verifier, train reasoner to revise against the three labels
redistribute trajectory reward and local state changes to actor tokens
mask tool observations and verifier outputs during reasoner updates
```

#### 2.4 实验与成本

FGMV 由难题筛选后，让 Qwen3-VL-8B-Instruct 主要生成解题步骤、GPT-5.5 主要工具验算，经协议检查和拒绝采样生成示范。验算 SFT/RL 用 2.5K/7K，推理器 SFT/RL 用 4K/10K。原文未给可核实的训练总 GPU 小时。推理默认三个验证样本，以票数判定，平票比较状态 token 平均对数概率。

![七个任务的总表](assets/vispo-main.png)

图源为 [VISPO v1 Table 1，PDF 第 5 页](https://arxiv.org/pdf/2612.46157v1#page=5)。读最右七项非加权均值，4B 基线 57.8、VISPO 61.5、VISPO-R 63.6，8B 为 62.1、66.1、68.2。8B 的 HallusionBench 从 65.1 到 72.9。主表跨方法配置不同，更接近匹配的 Table 2 固定推理器比较同一 8B 的自验证、GRPO 验证和 VISPO 验证，五项均值为 60.7、62.1、64.1。

![验证器和推理器的对照](assets/vispo-ablation.png)

图源为 [VISPO v1 Figures 3–4，PDF 第 7 页](https://arxiv.org/pdf/2612.46157v1#page=7)。左图按三个任务和平均值比较。8B 验算的三项均值，GRPO 为 63.6，去工具和去区域重新分配为 64.4 和 65.7，完整为 66.7。右图在 8B 推理中去层次优势为 67.6，去状态转移奖励为 68.6，完整为 69.3。Table 5 的 1、3、5 个验证样本耗时分别 5.7、15.9、28.6 秒/题，MathVerse 62.6、63.4、63.6，显示多采样收益与等待时间一并递增。

**复现与边界。** 先做三态混淆矩阵，尤其验收“证据不足”与“明确矛盾”的边界，再测工具错误和修正的净收益。论文主样本数以公开描述为准，训练种子及全部训练成本未核验。若图像看错，验证和推理可能共同依赖错误证据，工具验证需要独立观察标准。

<a name="paper-refer"></a>

### 3. ReferAnything · 先推理区域状态，再并行细化坐标

2026-12-26 首发。作者项目页和 GitHub 均可访问。仓库根目录可见说明、素材和文档，尚未核验完整训练实现。[原文 v1](https://arxiv.org/pdf/2612.42564v1) · [作者项目页](https://v-insight-ai.github.io/ReferAnything/) · [作者仓库](https://github.com/V-Insight-AI/ReferAnything) · [SciPy 匈牙利匹配接口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)

#### 3.1 为什么先留视觉证据再写框

要指认“右侧靠近门的两个红杯子”，首先要区分门与可能的干扰区域，后续还要记得标过哪个杯子。直接把坐标当文字顺着输出，坐标上的失误可能污染后续定位。AGLR 在 5×5 网格选择粗锚点，每个区域生成两个连续视觉潜变量，读图证据能沿同一文字-潜变量序列传给后续定位。训练时的辅助区域解码器让它们保留图中局部特征和空间位置。SGPD 用每块区域的证据和前文预测离散坐标，按几何有效性四轮补齐，跨框同时发生。

![ReferAnything 的区域状态与并行坐标预测](assets/refer-method.png)

图源为 [ReferAnything v1 Figure 3，PDF 第 8 页](https://arxiv.org/pdf/2612.42564v1#page=8)。上半是区域潜变量如何加入轨迹，下半是条件掩码和四轮解码。右侧画出了空间锚点与距离感知监督；定位文本和区域状态仍需按序构造，四轮深度只适用于每批坐标的解码。

#### 3.2 监督怎样反映坐标误差大小

令 $`u`$ 为归一化坐标、$`b`$ 为离散坐标格，$`b^\ast`$ 为真值所在格。训练坐标分布的直观写法为

```math
Q(b\mid b^\ast)=\frac{\exp(- (b-b^\ast)^2/(2\sigma^2))}
                     {\sum_j\exp(-(j-b^\ast)^2/(2\sigma^2))}.
```

$`\sigma`$ 控制容许误差的尺度，$`j`$ 遍历候选坐标。平方距离越大，目标的权重指数衰减。这是论文距离感知软标签的教学写法。假设 $`\sigma=2`$，偏 1 个格子与偏 4 个格子的未归一化权重约为 0.882 和 0.135，避免把两种误差视作一样严重。解码时，SGPD 还限制左右、上下边界的合法顺序。

#### 3.3 两个教师在同一个前缀上怎么分工

调用教师前，学生先生成完整轨迹与各框，教师参数在每次更新前冻结。Referring teacher 看经过 IoU 核实的已找到框。设 $`C_s`$ 是学生前缀 $`s`$ 下尚未匹配真框的候选格，$`p_c`$ 是加提示后教师给格 $`c`$ 的概率。根据原文式 19–20，

```math
\begin{aligned}
w_c&=\frac{p_c}{\sum_{j\in C_s}p_j+\max_{j\notin C_s}p_j}\quad(c\in C_s),\\
\alpha_s&=\sum_{c\in C_s}w_c,\qquad q_s(c)=w_c/\alpha_s,\\
\mathcal L_{\mathrm{ref}}(s)&=\alpha_s D_{\mathrm{KL}}(q_s\Vert p_\theta^{\mathrm{anc}}).
\end{aligned}
```

$`q_s`$ 把正确候选内部重新归一化。$`\alpha_s`$ 衡量候选相对于最强错误格的置信度；把 $`w_c`$ 的分母消掉，$`q_s(c)=p_c/\sum_{j\in C_s}p_j`$。例如两个正确格概率 0.3 与 0.2，最强错误格 0.4，则 $`q_s=(0.6,0.4)`$，整体置信系数 0.5/0.9 约 0.556。$`p_\theta^{\mathrm{anc}}`$ 用原问题预测，不拿带真值的提示。

Geometry teacher 只细化单真框候选格。以 $`z_m`$ 为第 $`m`$ 个区域潜变量，$`\delta_m`$ 是需优化的偏移，采用 $`z'_m=z_m+\mathrm{RMS}(z_m)\delta_m`$，让不同尺度的潜变量收到可比较的调整。设 $`v^\ast_{c,k}`$ 是格 $`c`$ 的第 $`k`$ 个真坐标，$`Q_{c,k}`$ 是第一轮对该坐标的预测，原文式 21 为

```math
\mathcal L_{\mathrm{corr}}
  =-\frac14\sum_{k=1}^4\log Q_{c,k}(v^\ast_{c,k}\mid \delta)
   +\frac{\lambda_\delta}{Md}\lVert\delta\rVert_F^2 .
```

$`M`$ 是区域潜变量数，$`d`$ 为维度，$`\lambda_\delta=0.1`$。冻结模型，只对偏移作 4 个 Adam 步；IoU 至少 0.5 且相对原框提高至少 0.05，才在真坐标概率上升的位置蒸馏教师分布。两项教师损失都是教师到学生的前向 KL。原文式 25 加上响应级 GRPO 与真值交叉熵：

```math
\mathcal L_{\mathrm{RL}}=\mathcal L_{\mathrm{GRPO}}+
  \lambda_{\mathrm{ref}}\mathcal L_{\mathrm{ref}}+
  \lambda_{\mathrm{geo}}\mathcal L_{\mathrm{geo}}+
  \lambda_t\mathcal L_{\mathrm{GTtxt}}+\lambda_b\mathcal L_{\mathrm{GTbox}}.
```

最后四个系数均为 0.1。GRPO 奖励用匈牙利匹配后框 IoU 或归一化点距离，再与短语、图像 ID 和数量是否对齐的结构奖按 0.8/0.2 合并。组优势作用在 AGLR 生成的文本、锚点和 EOS，坐标头由几何教师、真值监督及参考 KL 约束。KL 的目标是冻结 SFT 策略。

![ReferAnything 的双教师训练](assets/refer-teachers.png)

图源为 [ReferAnything v1 Figure 4，PDF 第 11 页](https://arxiv.org/pdf/2612.42564v1#page=11)。上方由已验证前序框提示剩余锚点，下方用当前真框求潜变量偏移，中间是一份实际采样轨迹。右侧 GRPO 与两条逐步蒸馏信号并存。

```text
sample an interleaved text, anchor and region-latent trajectory
decode boxes together across four geometry-constrained rounds
replay student prefixes and match prior boxes to ground truth
distill the remaining-anchor distribution using verified prior boxes
refine eligible latent offsets, then distill improved coordinates
add grounding/structure GRPO and ground-truth cross-entropy
```

#### 3.4 看模型体积，也看数据与机器预算

底座是 Qwen3-VL-2B/4B-Instruct，冻结视觉编码器和 merger。SFT 三阶段分别 151.6M、68.8M、9.6M 样本，含公开数据与 LAION、COYO、SA-1B 图像生成的监督，任务从感知定位到推理及找不到目标的拒绝。各阶段报告 160、160、32 张 GPU，采样课程逐步替换成模型自己的区域状态。后续 RL 用 32 张 A800 训练一轮，批次 32 题、组大小 8、温度 0.9，学习率 $`10^{-6}`$。小的是参数规模，单次完整训练预算并不小。论文未给出所有阶段完整用时。

![ReferAnything 单目标定位对照](assets/refer-main.png)

图源为 [ReferAnything v1 Table 4，PDF 第 18 页](https://arxiv.org/pdf/2612.42564v1#page=18)。Ref-L4 的 F1@0.5，Qwen3-VL-2B 85.4 至 ReferAnything-2B 93.3，4B 从 87.7 至 94.8。RefCOCO val 从 91.3 至 94.2，仍要按列检查不同集。Table 5 的复杂 GroundingME，2B/4B 分别 65.5/68.2，其多目标、拒绝设置和单目标 F1 分开评估。

**对照与复现。** 主表同时改了数据、模型结构和后训练，无法单凭该表识别每个教师的增量。论文给出四轮坐标解码机制及全面任务对照，本文未核验到固定数据预算的双教师分别移除消融。低成本复现可先测区域锚点召回、坐标四轮耗时和多框重复率，再在等样本下测只加 referring 或只加 geometry。两类教师依赖带框训练数据，测试时不给真框。目标多时计算仍随框数量增长。

<a name="paper-topo"></a>

### 4. TopoBound · 让强化学习根据图结构给不同决策发反馈

2026-12-29 首发。作者写明代码将公开，暂未核验到公开的训练仓库。[原文 v1](https://arxiv.org/pdf/2612.46826v1) · [NetworkX 图与路径入门](https://networkx.org/documentation/stable/tutorial.html) · [PEFT LoRA 文档](https://huggingface.co/docs/peft/main/conceptual_guides/lora)

#### 4.1 为什么扩大地图分辨率仍会识别错路线

地图的视觉相邻与图上的连通是两种距离。单纯裁图可以看清标签，却仍会被交叉线、错误地铁颜色诱导。作者先用冻结模型的跨模态注意力找问题实体，再用颜色和前景特征分离候选线路。若定位锚点和选中色线不一致则由空间门控关闭掩码。保留下来的视图进入训练或推理。训练另用权威连通图自动生成路径决策的过程监督，推理时不提供真连通图。

![TopoBound 视觉与后训练阶段](assets/topo-method.png)

图源为 [TopoBound v1 Figure 2，PDF 第 3 页](https://arxiv.org/pdf/2612.46826v1#page=3)。左上比较实体词与背景词注意力，左下做线路掩码与回退。右上把结构化解题做成 SFT，右下把图校验结果送回相应决策。箭头中训练专用的图校验不要理解成测试时调用路网 API。

#### 4.2 用实体注意力减去背景，再保护正确线路

第 $`m`$ 层的实体词和非实体词注意力均值为 $`A_q^{(m)},A_b^{(m)}`$。式 1 把差裁到非负。候选前景颜色集合为 $`C`$，图例颜色为 $`c_{\mathrm{leg}}`$，局部模型识别色为 $`c_{\mathrm{sem}}`$，筛选式 2 为

```math
\begin{aligned}
\Delta A^{(m)}&=\max(0,A_q^{(m)}-A_b^{(m)}),\\
c^\ast&=\arg\min_{c\in C}
  \{\lambda\lVert c-c_{\mathrm{leg}}\rVert_2+
     (1-\lambda)\lVert c-c_{\mathrm{sem}}\rVert_2\}.
\end{aligned}
```

$`\lambda=0.65`$ 让图例更有权重，$`c^\ast`$ 划出候选目标线路。用前景和跨模态锚点是否相符判断是否应用掩码。将可见度 $`M(p)\in[0,1]`$ 与原局部像素 $`I_{\mathrm{loc}}(p)`$、浅背景 $`c_{\mathrm{bg}}`$ 插值，得到 $`\widetilde I(p)=M(p)I_{\mathrm{loc}}(p)+(1-M(p))c_{\mathrm{bg}}`$。目标线保清晰，其他线在默认设置下仅保留 0.36，可见度在目标附近渐变以保护标签。单色图触发颜色线索不足时，门控保留局部视图。

#### 4.3 分段优势消掉长度偏差

SFT 以结构化路线的交叉熵暖启。RL 每题从旧策略采样 $`G`$ 条，连通图 $`G^\ast`$ 分别检验线路成员、换乘合法、边的顺序、总体结构。$`r_{i,k}`$ 是第 $`i`$ 条的决策 $`k`$ 分数，$`S_{i,k}`$ 为相应的 token 段，$`T_i`$ 为长度。式 5–6 如下。

```math
\begin{aligned}
\widehat A_{i,k}&=\frac{r_{i,k}-\mathrm{mean}_{j}(r_{j,k})}
                          {\mathrm{std}_{j}(r_{j,k})+\delta},\\
\widetilde A_{i,t}&=\gamma_k\,\frac{T_i}{|S_{i,k}|}\widehat A_{i,k},
   \qquad t\in S_{i,k}.
\end{aligned}
```

$`\delta`$ 防止零除，$`\gamma_k`$ 是分支预算、和为 1，默认线路、换乘、站序、结构为 0.25、0.35、0.20、0.20。对长度归一化后的优势求和，单段贡献为 $`|S_{i,k}|\,\gamma_k T_i\widehat A_{i,k}/(|S_{i,k}|T_i)=\gamma_k\widehat A_{i,k}`$。实际训练还限幅长度补偿及优势，避免过短 span 被过度放大。具体目标使用逐 token 新旧策略概率比、PPO 式裁剪、到 SFT 参考的 KL；最小化该目标的相反数。

**手算示例。** 一条路线 20 个 token，换乘名称占 2 个，若换乘优势为 1，补偿前两词只拿总均值 0.1；按式 6 原始权重每词 3.5，均值中合计 0.35。实做触发限幅时合计会小于此值，这个例子用于解释分配目标。

```text
probe cross-modal attention and crop around question entities
segment foreground and infer target line, with consistency fallback
build route spans and demonstrations using the training graph
SFT on route structure, then sample multiple routes for each map
aggregate local correctness within each span and apply clipped GRPO
decode using only the image and question at test time
```

#### 4.4 哪些指标真的上升

ReasonMap/ReasonMap-Plus 共覆盖 30 城市，训练、验证、测试按城市区分，11 个未见城市用于公开测试，共 312 条路线题和 1,448 个拓扑问答。短路线评估线路和换乘，长路线还评中间站数。五个 4B–9B 骨干用 NF4 LoRA，只训语言解码器，不超过总参数 1.1%。4 张 24 GB RTX 4090，2 轮 SFT 后 40–80 步 RL，各模型总训练 6.6–12.9 GPU 小时。典型 rank 16、组大小 4、clip 0.2、KL 权重 0.008，Qwen3.5-9B 用 40 步、较强的 KL 0.04。

![TopoBound 主基准表](assets/topo-main.png)

图源为 [TopoBound v1 Table 1，PDF 第 5 页](https://arxiv.org/pdf/2612.46826v1#page=5)。同一个 Qwen2.5-VL-7B，三项准确率综合从 RewardMap 45.84 到 TopoBound 50.47；Qwen3-VL-8B 的 Long Acc 从 20.40 到 44.44，Long MapScore 8.22 到 16.13。9B 的 Short MapScore 9.96 高于 GPT-5 的 9.48，Long Acc 52.43 仍低于 GPT-5 的 62.50。各列区分细粒度质量分和整条路线有效率。

![TopoBound 同骨干消融](assets/topo-ablation.png)

图源为 [TopoBound v1 Table 2，PDF 第 6 页](https://arxiv.org/pdf/2612.46826v1#page=6)。8B 同骨干，只有视觉子图重建、无训练的 Long Acc 为 36.11；取消区域定位降至 28.73，SFT-only 为 43.75，完整版 44.44。无长度补偿的 44.79 及二值 GRPO 的 Strict 14.42 均有单列优势，完整版的 Long MapScore 16.13 相对更强。人为错线路掩码，打开一致门控为 44.44，关掉为 38.28。比较须保留干净或人为损坏输入条件。

**复现与边界。** 先按城市隔离，复用同图同题的候选对照，记录裁剪漏掉跨图例锚点、错误遮蔽和无色线稿的门控率。需要训练用图结构及可标记的输出段。主消融中部分差异只有约半个百分点且作者提示随机波动，分种子和城市密度复测。跨域管线图的精准读取测试不等于所有网络图都能迁移。

<a name="paper-qdual"></a>

### 5. Q-Dual · 在同一视觉骨干上独立优化直觉和诊断

2026-12-27 首发。任务为无参考图像质量评估，也就是没有原始无失真图时估计质量分。作者未提供可核验的独立训练仓库。[原文 v1](https://arxiv.org/pdf/2612.43271v1) · [Spearman 排名相关教程](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html) · [PEFT 可训练参数与 LoRA](https://huggingface.co/docs/peft/main/conceptual_guides/lora)

#### 5.1 快慢两条路为何不应该写在同一个回答里

让模型先给直觉分、再解释、最后给分析分，后两步能直接看到第一分。作者在同一序列的对照里发现，模型常把第一分抄到第三步，并生成套话。Q-Dual 用两个独立提示在同一图像上分别采样，快路只给分，慢路先输出失真类型与严重度、证据、再给分。两条路共享骨干参数，组内统计却分开，诊断做差不会直接拖低快路正确分数的优势。视觉 LoRA 与 merger 能把定位失真的梯度传给两路共同使用的特征。

![Q-Dual 两路训练](assets/qdual-method.png)

图源为 [Q-Dual v1 Figure 2，PDF 第 3 页](https://arxiv.org/pdf/2612.43271v1#page=3)。左边由真实图和合成失真图构造例子，中间从共享 VLM 独立生成，右边快路仅有格式、分数项，慢路再加诊断和解释约束。

#### 5.2 高斯分数、序数诊断与分组 GRPO

令 $`y`$ 为归一化到 1–5 的人类平均意见分 MOS，$`s`$ 是预测分。$`\sigma=0.35`$ 是容许误差尺度。快路 $`f`$ 和慢路 $`s_l`$ 各有格式奖励，以及

```math
\begin{aligned}
R_{\mathrm{acc}}(s,y)&=\exp\!\left(-\frac{(s-y)^2}{2\sigma^2}\right),\\
R_f&=R_{\mathrm{fmt}}^{f}+R_{\mathrm{acc}}^{f},\\
R_{s_l}&=R_{\mathrm{fmt}}^{s_l}+R_{\mathrm{acc}}^{s_l}
       +w_{\mathrm{diag}}R_{\mathrm{diag}}+R_{\mathrm{div}}+R_{\mathrm{len}} .
\end{aligned}
```

无 MOS 时分数项为零。诊断先对六种失真类型判准，再按严重度相差 0、1、至少 2 级给 1、0.7、0.4 分，错类型给 0；干净图虚报中度及以上罚 0.25。$`w_{\mathrm{diag}}`$ 在有 MOS 时 0.35，无 MOS 时 1.0。重复模板被多样性项扣分，超过 80 个词的理由按词数线性扣分至 0.5 封顶。若目标 4.0，预测 3.65 时差一个 $`\sigma`$，高斯奖励约 0.607，预测 3.30 为两个 $`\sigma`$，奖励约 0.135。近似正确能学习，容忍度也不会无限扩大。

对每条路径 $`k`$ 的第 $`g`$ 个采样，以组均值 $`\bar R_k`$ 和组标准差 $`\mathrm{std}_k`$ 正规化：

```math
A_{k,g}=\frac{R_{k,g}-\bar R_k}{\mathrm{std}_k+\epsilon}.
```

$`\epsilon`$ 防止全组同分时出错。组相对优势配当前/采样策略逐 token 比率、裁剪和冻结参考 KL，两个分支的优化信号回到共同模型。不同分支使用相同图像也不混合这两组的统计量。

#### 5.3 用置信度和严重程度合并两种分数

推理同时请求两路，按数字位权重合成连续分 $`s_1,s_2`$。对路径 $`k`$，以评分数字处的 $`\exp(-H)`$ 平均为置信度 $`c_k`$，其中 $`H`$ 是数字 token 的预测熵。慢路报告严重度 $`v`$，偏置 $`\delta(v)`$ 干净时为 -0.12，随五级失真从 0 升至 0.20。论文式 5 为

```math
\begin{aligned}
w&=\mathrm{clip}\!\left(\frac{c_2}{c_1+c_2}+\delta(v),0.1,0.9\right),\\
\hat s&=(1-w)s_1+ws_2 .
\end{aligned}
```

这个融合可看成对两个估计取带边界的凸组合。本文算例，若 $`s_1=3.8,s_2=3.0,c_1=0.6,c_2=0.4`$，严重失真时 $`\delta=0.2`$ 得 $`w=0.6`$，合成 3.32。换成无失真偏置得到 0.28，合成约 3.576。置信度也是模型自身给出，错误但高置信的诊断仍可能带偏最终分。

```text
attach LoRA to the language model and last eight ViT blocks
for each image, sample independent fast-rating and slow-diagnosis groups
reward format and score where human MOS exists
apply ordinal diagnosis and rationale penalties only to the slow group
normalize each group separately, then update the shared parameters
at test time fuse both scores using confidence and severity
```

#### 5.4 哪些数据适合诊断，哪些更适合直觉评分

用约 7,000 张训练 KonIQ 图携带 MOS 与附加失真标签，外加约 7,000 个 DQ-495K 的单失真图。Qwen2.5-VL-Instruct 3B/7B 用 rank 32、alpha 64 的 LoRA，覆盖语言模型和最后 8 个 ViT block，merger 全量微调。3 轮 AdamW，初始学习率 $`6\times10^{-6}`$、每组 8 轨迹、KL $`3\times10^{-3}`$。论文 Table 3 的 7B 训练 130.9M 参数（1.6%），推理 1.93 秒，对手 Q-Insight 同底座全量更新 8292M 参数、10 轮、2.33 秒。文中比较为作者同类测试条件，训练 GPU 小时与推理硬件型号未核验。

![Q-Dual 质量相关性主表](assets/qdual-main.png)

图源为 [Q-Dual v1 Table 1，PDF 第 5 页](https://arxiv.org/pdf/2612.43271v1#page=5)。PLCC 衡量线性相关，SRCC 衡量排名相关，均越大越好。7B 平均 PLCC/SRCC 0.775/0.761，与 Q-Insight 的 0.776/0.759 接近；合成失真 KADID 上 SRCC 0.752 对 0.736，PIPAL 上则 0.462 对 0.474。训练主要在 KonIQ，其余四集用于检查跨域。

![Q-Dual 解耦的两个诊断指标](assets/qdual-ablation.png)

图源为 [Q-Dual v1 Figure 3，PDF 第 4 页](https://arxiv.org/pdf/2612.43271v1#page=4)。上图横轴两路绝对分差，纵轴累计比例，零分差占比从单序列 100% 降至双路 23%。下图统计最高频解释模板，前 6 个覆盖从 99% 到 39%。Table 2 的 3B 适配移除 ViT LoRA 和 merger 时，KonIQ SRCC 0.898 降到 0.850；去诊断奖励时 KADID 0.692 降到 0.680。

**复现与边界。** 分数据集对比快路、慢路、等权和自适应融合，记录分差和空诊断比例。真实图常混有多种失真，单主类单严重度无法细述全部原因。人类 MOS 也因内容与用途变化，排名相关的提升不能推出个体打分逐图更准确。解释模板多样性只能揭示复制和套话，是否正确识别细节还需人工核验。

## 按问题选精读

准确与简洁 [Lightning Vision](#paper-light) · 工具验算 [VISPO](#paper-vispo) · 多目标框选 [ReferAnything](#paper-refer)

地图连通 [TopoBound](#paper-topo) · 质量诊断 [Q-Dual](#paper-qdual)

版本、代码和图表裁取见 [来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-31/manifest.json) 与 [图表索引](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-31/assets/SOURCES.md)。
