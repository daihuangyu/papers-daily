# OPD 与 OPSD 论文精读 · 2026-12-12

## 先读这五篇

**1. 推理自蒸馏为什么让模型过早结束思考？** 老师看到完整解题过程，学生只能看到题目。训练时，学生自己写草稿，老师在草稿的每个位置给出下一步的建议。论文换用最终答案、人工解题过程和模型自己的旧回答当作老师的提示，发现学生尤其容易学会跳过自己原本会做的检查。作者又用图搜索把「真正能帮助解题的线索」和「提示变长」拆开，再用难题与强制续写区分有效缩短和推理能力退化。[跳到推理自动化](#user-content-paper-thinking)

**2. 一张图要同时好看、写对字、摆对物体，如何向多个老师学习？** CARE-OPD 给图片审美、文字和物体组合各找一位专长老师。学生自己画到中途，作者把老师与底模的差当成改进方向，根据验证集把方向稍微拉长。每次训练只在随机选中的一个步骤请老师看图，从而少做许多高度相似的重复计算。论文同时比较了成图质量和达到同样质量所需的时间。[跳到 CARE-OPD](#user-content-paper-care)

**3. 视频配音怎么兼顾音效、乐器和背景音乐？** AudioMixdown 先为三类声音各训练一位专家。音效专家重视声音与画面贴合，乐器专家还要判断音色和动作，背景音乐专家要让音乐氛围适合场景。统一模型自己生成音频，把这段音频加回一些噪声，再请对应专家指示如何去噪。最终部署只需一个模型，仍可以按类别配音。[跳到 AudioMixdown](#user-content-paper-audio)

**4. 机器人怎么练习示教视频里没有出现的搬运路线？** Emelia 让只知道目的地的学生自己在仿真里尝试，合格轨迹既要送到目的地，也要保持可用的步态和接触过程。另一个能看到完整动作参考的老师学会闭环纠偏，再到学生实际走到的位置给出下一步动作。学生学会这些纠偏动作后，继续试更稀疏的目的地，轨迹库和策略共同扩展。[跳到 Emelia](#user-content-paper-emelia)

**5. 模型反复拿自己的输出训练，为什么句子越写越不正常？** 掩码扩散语言模型会同时填几个空。并行填空会遗漏一些空格之间的依赖，生成这些样本再训练，相当于把遗漏传给下一代。论文分别用能算真分布的小模型和真实大模型，比较一次只填一格、一次填多格，以及训练后模型的变化，发现过早出现结束标记既和采样有关，也和模型没有学准训练分布有关。[跳到采样漂移](#user-content-paper-drift)

## 本期范围与核对

以北京时间 2026-11-12 至 2026-12-12 09:15 为检索窗口，核对 arXiv 公告、原文 v1 与代码入口，按去版本 arXiv ID、DOI、规范 URL、标题与全仓历史清单去重。本期收录五篇。Emelia 的 OPD 是 DAgger 在线动作标注，Sampler Drift 是对本人模型逐轮重采样的自训练分析。两条路线的训练机制在正文中分别说明。

<a name="paper-thinking"></a>
<a name="user-content-paper-thinking"></a>

## 1. On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models

**首发** 2026-12-11 · [arXiv](https://arxiv.org/abs/2612.17319) · [PDF v1](https://arxiv.org/pdf/2612.17319v1) · [官方 SDFTTrainer](https://huggingface.co/docs/trl/sdft_trainer)

### 问题与机制

**原文事实。** 很短的推理既可能来自熟练，也可能来自少做了必需的步骤。论文对同一个底模做 OPSD。老师使用冻结副本，能额外看到答案、完整解答或模型自己的历史推理。学生只看到题目，用当前策略写轨迹。老师在同一个学生前缀上给出词表分布，训练把学生的预测往老师的预测拉。AO 给最终答案，FS 给完整参考解答，RC 给同模型筛过正确的推理，RU 给同模型未经正确性筛选的推理，RC-R1 和 RC-G4 给外部模型轨迹，RC-LEN-G4 检查匹配短长度之后的效应。BASE 不经过该后训练，离线 SFT 直接拟合正确历史回答，用于拆分学生前缀的作用。论文是一项机制分析，原文没有新的网络架构图。

### 目标、推导与例子

令 $`x`$ 为题目、$`c`$ 为老师私有上下文、$`y`$ 为学生采样的回答、$`h_t=(x,y_{\lt t})`$ 为学生前缀。$`p_t`$ 与 $`q_t`$ 分别是学生对 $`h_t`$、冻结老师对 $`(h_t,c)`$ 的下一 token 分布，$`\theta`$ 为学生权重。

```math
\mathcal L(\theta)=\mathbb E_{x,c;\,y\sim p_\theta(\cdot\mid x)}
\left[\sum_{t=1}^{|y|}\mathrm{JS}(p_t,q_t)\right],\qquad
\mathrm{JS}(p,q)=\tfrac12 D_{\mathrm{KL}}(p\Vert m)+\tfrac12 D_{\mathrm{KL}}(q\Vert m),\quad
m=\tfrac12(p+q).
```

$`m`$ 是两边的中间分布，KL 定义为 $`D_{\mathrm{KL}}(p\Vert q)=\sum_v p(v)\log[p(v)/q(v)]`$，$`v`$ 枚举词表。训练使用冻结的采样 token 与教师目标，在这些前缀上反传。**本文推演。** 固定一个前缀和教师时，直接对 JSD 的第 $`v`$ 个坐标求导，来自中间分布的两项合起来抵消常数项，得到 $`\tfrac12\log[p(v)/m(v)]`$。真正对 logits 更新时还要通过 softmax，概率仍归一化。若改用采样反向 KL，固定前缀上其负值是 $`\mathbb E_{v\sim p}[\log q(v)-\log p(v)]`$，于是逐 token 的对数比可写成奖励形式。该式解释通用 OPD 联系，论文主要训练用全词表 JSD，正确性筛选来自数据构造。

```math
\begin{aligned}
I_{\mathrm{BFS}}(e_k)&=1-\frac{C(e_k)}{C(s)},\\
\mathrm{PVI}&=\log_2 p_\theta(a^\star\mid x,c,z_c)-\log_2 p_\theta(a^\star\mid x,z_0),\\
b&=\frac{\mathrm{Cov}(\log L_{\rm base},\log L_{\rm student})}
{\mathrm{Var}(\log L_{\rm base})}.
\end{aligned}
```

**原文事实。** BFS 指广度优先搜索。$`s`$ 是原路径起点，$`e_k`$ 是已透露路线的终点，$`C`$ 是从该点找到目标所需的搜索扩展数。扩展下降越多，提示携带的任务信息越多。PVI 中 $`a^\star`$ 是标准答案，$`z_c,z_0`$ 是有、无提示各采样一次的推理轨迹，以同一个模型逐 token 计算标准答案对数似然。它测量这个模型能利用多少信息，取决于模型和生成轨迹。弹性 $`b`$ 来自带截距的一元最小二乘，将误差平方和对截距和斜率求导得到协方差除以方差。$`L`$ 指每道题的推理长度，BASE 长度是难度代理。**本文推演。** 提示让答案似然从 0.25 变为 0.50 时，PVI 增加 1 bit。若难题比易题需要四倍 BASE 长度，弹性 0.75 对应学生约 2.83 倍，意味着难题的计算相对压缩更多。

### 实现、数据和成本

```text
冻结同底模作为老师
对每批 OpenThoughts-Math 题目准备一种私有提示 c
用当前学生仅凭题目生成推理与答案
在每个学生前缀并行评估学生和冻结老师
累积全词表 JSD，更新学生
评测时只给题目，单独统计准确率和推理长度
```

**原文事实。** 4,765 题来自两个底模都能解的 OpenThoughts-Math 子集，域内留出 300 道。Qwen3-8B 共 8B，Gemma-4-E4B 总参数约 8B、活跃参数约 4B。共享训练配置有每题采样一条、有效批量 64、一个 epoch、学习率 $`2\times10^{-6}`$、BF16，生成上限 16,384 tokens、提示上限 24,576。框架为 TRL SDFTTrainer，使用 Liger JSD。图搜索干预使用 25 张 25 节点图，令最短路径为十跳，分别调节有效路径前缀和 32 到 20,480 个随机填充 token。**原文未披露。** 未找到论文专属训练代码或机器总用时。公开 Trainer 与附录参数可用于独立搭建，精确复现仍需题目筛选和各分支生成的精确快照。

### 实验与读图

![原论文图 1，推理长度和正确率](assets/thinking-fig1.png)

**图 1，PDF 第 4 页。** Qwen3-8B 在 AIME24 与 ZebraLogic 上比较各提示训练版本和 BASE。按颜色先看同一评测内的准确率，再看推理长度。AIME24 的平均长度由 14,691 降至 RC 的 6,719 或 RU 的 6,605 tokens。ZebraLogic 的 XL 题上，RC 和 RU 约将 BASE 的 38% 正确率降至 5% 和 7%，简单题明显更稳定。参考长度匹配的轨迹组有助于排除「老师收到更长的文本」这一解释。

![原论文图 5，填充与信息干预](assets/thinking-fig5.png)

**图 5，PDF 第 8 页。** 左图每行是 BFS 信息密度，每列是填充长度，颜色显示相对 BASE 的 PVI。右侧将同一批格点的 PVI 与准确率和长度变化对应。给出有效路径前缀时，填充可提高模型利用线索的程度。零信息行不应据此推断填充自带知识。图 4 的独立干预还显示，只有无关填充时仍可能缩短推理，但准确率可下降。

![原论文图 6，缩短、努力弹性与推理收益](assets/thinking-fig6.png)

**图 6，PDF 第 9 页。** 左图按教师提示条件比较训练题 PVI 与留出题学生缩短，9 个点的 Spearman 相关为 0.75。中图虚线为斜率 1，RC、RU、RC-R1 约 0.76–0.77，答案与解答型控制约 1.00–1.12。FS 加填充让学生少写 49%，域内 pass@1 为 94.2%，BASE 为 94.0%。RC 少写约 60%，pass@1 降至 90.6%。右图及论文图 7 的续写干预提示，被迫写更长也经常只能增加循环或重复。**局限。** PVI 是模型相关的代理量，BASE 长度也受到解码预算影响，相关系数不能单独推出因果。受控 BFS 支持部分因果解释，模型族和训练复杂度的推广仍待验证。

<a name="paper-care"></a>
<a name="user-content-paper-care"></a>

## 2. CARE-OPD: CAlibrated Reward Extrapolation for Multi-Teacher On-Policy Distillation of Flow-Matching Models

**首发** 2026-12-11 · [arXiv](https://arxiv.org/abs/2612.16783) · [PDF v1](https://arxiv.org/pdf/2612.16783v1) · [作者声明的代码入口](https://github.com/tankuccino/CARE-OPD)

### 问题与机制

**原文事实。** 一位图像老师可能善于把字写对，另一位善于摆对物体。联合奖励训练会让改善一种指标的更新伤害另一种。CARE-OPD 按任务取其专门老师，把老师与同底模参考模型的差量按任务放大，再蒸馏给共享学生。在随机选中的求解步骤，老师与参考模型评估同一个由当前学生生成的状态。额外评估计算被限制到一个点。三位专家分别为偏好审美、文字渲染和构图，文字老师使用 GRPO-Guard，构图老师使用 DiffusionNFT 训练。

![CARE-OPD 原论文图 2](assets/care-fig2.png)

**图 2，PDF 第 4 页。** 从左到右看提示和老师槽位、学生轨迹、冻结的老师与参考分支、外推目标及更新。只有学生参与梯度更新。图中把老师与参考的差画成一条方向，本体是高维流匹配去噪增量。

### 目标、推导与例子

```math
\begin{aligned}
z_\sigma&=(1-\sigma)x+\sigma\varepsilon,\qquad
\mu_{m,j}=z_j-\Delta\sigma_j v_m(z_j,c,\sigma_j),\\
\widetilde\mu_{m,j}&=\mu_{0,j}+\lambda_m(\mu_{m,j}-\mu_{0,j}),\\
\ell_{m,j}&=\tfrac12\|\mu_{\theta,j}-\widetilde\mu_{m,j}\|_2^2
=\tfrac12(\Delta\sigma_j)^2\|v_\theta-[v_0+\lambda_m(v_m-v_0)]\|_2^2 .
\end{aligned}
```

$`x`$ 是干净图像 latent，$`\varepsilon`$ 是高斯噪声，$`\sigma`$ 是噪声插值比例，$`z_j`$ 是学生第 $`j`$ 步状态，$`\Delta\sigma_j`$ 是正的降噪步长。$`c`$ 为提示，模型 $`m`$ 是专门教师，$`0`$ 为参考，$`\theta`$ 为学生。速度 $`v`$ 决定该步更新，老师差量乘 $`\lambda_m`$。两边替换欧拉更新，公共输入 $`z_j`$ 抵消，得到等价速度回归。**本文推演。** 若一维参考下一步为 0.40，OCR 老师为 0.50，$`\lambda=2`$ 则目标 0.60，学生为 0.54 时损失 $`\tfrac12(0.06)^2=0.0018`$。这个外推是训练目标，成图得分仍要实测。

```math
\begin{aligned}
p_m(z)&\propto p_0(z)\exp(R_m(z)/\beta),\\
p_\lambda(z)&\propto p_0(z)^{1-\lambda}p_m(z)^\lambda,\\
\mu_\lambda&=(1-\lambda)\mu_0+\lambda\mu_m .
\end{aligned}
```

第一式由最大化 $`\mathbb E_{p_m}R_m-\beta D_{\rm KL}(p_m\Vert p_0)`$ 得出。对每个概率求导，加归一化乘子，就有 $`\log(p_m/p_0)=R_m/\beta+\text{const}`$。奖励乘 $`\lambda`$ 得到第二式。应用于同协方差高斯转移，展开两项二次型，二次项系数之和为 1，一次项给出第三式。$`\beta`$ 是参考约束强度；实际教师近似训练了奖励优化策略，逐步相同协方差是分析假设。确定性训练使用均值回归，不采样分析用的高斯转移。若改成同方差高斯 KL，单步 MSE 乘方差倒数。配合论文的噪声日程，速度 MSE、速度 KL、均值 MSE、均值 KL 的相对权重分别为 $`1,\ 1/s_j^2,\ (\Delta\sigma_j)^2,\ (\Delta\sigma_j)^2/s_j^2`$，$`s_j^2`$ 为分析中的步转移方差。

```math
\mathbb E_{J\sim\mathrm{Unif}(\{1,\dots,K\})}[\nabla\ell_J]
=\frac{1}{K}\sum_{j=1}^K\nabla\ell_j,\qquad
K_{\rm eff}=\frac{K}{1+(K-1)\rho}.
```

固定采样轨迹，均匀抽一个步骤的期望梯度与逐步平均相同，前提是梯度不穿过 rollout。若每步某个梯度分量方差相同为 $`s^2`$，两两相关为 $`\rho`$，求和时有 $`K`$ 个方差项和 $`K(K-1)`$ 个协方差项，平均的方差为 $`s^2[1+(K-1)\rho]/K`$。**本文推演。** 9 个步骤、相关系数 0.5 时，全部点评估约 1.8 个独立点的统计信息。如果 9 点版每步 19.7 秒、单点 6.4 秒，同样时间反而可收集约 3.08 个单点梯度。真实相关并不恒定，这只解释单点可能更划算。

### 实现、数据与成本

```text
从训练数据抽取任务 m 与提示 c
在九个非末尾步骤中均匀抽取 J，同一批共享 J
用当前 LoRA 学生按确定性欧拉法生成到 z_J，冻结采样路径
评估 v_teacher、v_reference 和可训练的 v_student
用任务校准的外推目标算均值 MSE，更新学生 LoRA
推理时只使用蒸馏学生
```

**原文事实。** SD3.5-Medium（约 2.5B）共享底模，学生用 rank-32 LoRA。三组数据来自 Pick-a-Pic、FlowGRPO OCR 提示与 GenEval；论文训练 512 分辨率、10 步欧拉，蒸馏使用 CFG 4.5，正式质量评估采用 40 步、CFG 4.5，偏好、OCR、构图分别使用 2,048、1,018、2,212 个官方提示。校准选 $`\lambda=(1.25,2,2)`$，按偏好、OCR、GenEval 排列。单步 6.4 秒，稠密 19.7 秒。四张 GH200 上达到 GenEval 96.5% 所需时间约 0.59 vs 1.98 小时，论文收敛时刻约 1.3 vs 4.1 小时。**本文推演。** 后一组为约 5.2 vs 16.4 GH200 GPU 小时，仅算蒸馏实验。**原文未披露。** 教师训练与全部校准扫描的总成本不能用该数字反推。arXiv 指向的作者仓库本次访问返回 404，原文算法、教师来源与附录设置可核对，公开实现无法确认。

### 实验与读图

![CARE-OPD 原论文表 2](assets/care-table2.png)

**表 2，PDF 第 6 页。** Teachers 行逐指标取对应专长老师，Base、DiffusionOPD、DanceOPD、Flow-OPD 与本文双配置分别报告。先按列比较，再看相同质量的时间。单点版 PickScore 23.68、OCR 95.01%、GenEval 97.19%，对应专长老师为 23.70、93.77%、95.08%，稠密版为 23.70、95.09%、97.00%。扩散教师的结构增益可以保留，但偏好指标并非同步上升。论文表 3 的四种权重消融也说明同样的最优速度方向，在一个共享学生内换相对权重可能改变实际取舍。

![CARE-OPD 原论文图 7](assets/care-fig7.png)

**图 7，PDF 第 20 页。** 横轴是训练墙钟时间，三个子图分别比较 GenEval、OCR、PickScore；看水平阈值与曲线的交点，避免只看训练终点。对比稠密监督、单点监督及其他 OPD 或联合训练基线。将外推移到推理阶段作对照，论文给出的匹配预算结果约为 OCR 84.0、GenEval 90.4，说明直接修改推理场在该实验配置下没有复现蒸馏收益。**局限。** 主要证据来自同一共享底模、同一任务配方。Aesthetic 和 ImageReward 在作者训练之外用于检测投机。单点重复实验的 OCR 与 GenEval 摆幅最高达 1.5 和 0.6 个百分点；小差异应结合运行变异判断。外推系数仍依赖验证设置。


<a name="paper-audio"></a>
<a name="user-content-paper-audio"></a>

## 3. AudioMixdown: Specialize with Multi-Reward RL, Then Distill into One Video-to-Audio Generative Model

**首发** 2026-12-11 · [arXiv](https://arxiv.org/abs/2612.16135) · [PDF v1](https://arxiv.org/pdf/2612.16135v1) · [作者项目与音频示例](https://sichenzhu.github.io/audiomixdown/)

### 问题、方法与原图

**原文事实。** 音效（SFX）应贴近动作和时点，乐器声（INS）应在正确音色中保持同步，背景音乐（BGM）则要贴合场景。作者分别从 AudioX 训练具有专用奖励的三位教师，再训练一位统一学生。训练提示带领域标签，用它选择老师。学生先生成最终干净 latent，再在各训练时刻把这段自产样本重新加噪，老师和学生在同一加噪状态预测速度。这样的状态取自学生生成的结果；加噪样本与求解器先前保存的中间状态是两种不同构造。

![AudioMixdown 原论文图 1](assets/audio-fig1.png)

**图 1，PDF 第 2 页。** 左侧按三行展示共享底模、不同数据及奖励。右侧选择对应颜色的老师，对学生自产轨迹构造的状态给监督。最终仅部署右下角统一模型。正文表 5 用同训练步数下的离线 SFT 与联合 RL 比较右半边的作用。

### 奖励、损失及推导

```math
\begin{aligned}
x_t&=\alpha_t x_0+\sigma_t\varepsilon,\qquad
\alpha_t=\cos(\pi t/2),\quad\sigma_t=\sin(\pi t/2),\\
v&=\alpha_t\varepsilon-\sigma_t x_0,\qquad
\widehat x_0=\alpha_t x_t-\sigma_t v_\theta(x_t,t,c),\\
v_{\rm CFG}&=v_u+s(v_c-v_u).
\end{aligned}
```

$`x_0`$ 为音频 latent，$`\varepsilon`$ 为单位高斯噪声，$`t`$ 是达到某个噪声水平的时刻，$`c`$ 是视频及文本条件，$`v_u,v_c`$ 是无条件与有条件预测，$`s`$ 是引导强度。将定义好的真实 $`v`$ 代入重建式，交叉噪声项抵消，$`x_0`$ 的系数等于 $`\alpha_t^2+\sigma_t^2=1`$。将真实速度换成预测速度即可训练重建。$`s=1`$ 时引导式等于普通条件预测。

```math
\begin{aligned}
R_{\rm SFX}&=(4C+2B_{\rm SFX}+S)/7,\qquad
R_{\rm INS}=(4I+4C+B_{\rm INS}+S)/10,\\
R_{\rm BGM}&=(6z_{\rm CMI}+2z_B+z_M+0.5z_C+0.5z_H)/10,\qquad
z=(r-\mu)/\sigma,\\
S&=1-\mathbb E|\Delta|/(2\ \mathrm{s}),\qquad
I=g(0.7s_{\rm inst}+0.3s_{\rm fam}),\quad
g=\min(p_{\rm fam}^{\rm gen}/p_{\rm fam}^{\rm ref},1).
\end{aligned}
```

$`C`$ 是 MS-CLAP 语义相似度，$`B`$ 是 Audiobox 美学分数。SFX 负向计复杂度、INS 省略复杂度、BGM 正向计入复杂度。$`S`$ 用 Synchformer 对偏移 $`\Delta`$ 的分布求绝对误差。$`I`$ 由 BEATs 标签概率得到，乐器与家族两项是 1 减以 2 为底的平均 JSD，家族概率取 56 类中的最大值，门控 $`g`$ 防止没有足够乐器信号的样本仅靠标签比例拿高分。$`z_{\rm CMI},z_B,z_M,z_C,z_H`$ 分别是标准化的文本音乐契合/音乐质量综合、审美、音乐性、语义和节奏同步。$`r`$ 是原始分数，$`\mu,\sigma`$ 为 480 个 FineVideo 校准窗口的参考与底模生成音轨统计。**本文推演。** 若一个音效的 $`(C,B,S)=(0.6,0.8,0.7)`$，则奖励 4.7/7，约 0.671。这个分数只在该类教师训练中参与排序。

```math
\begin{aligned}
A_k&=\mathrm{clip}\big((R_k-\bar R_c)/s_R,-A_{\max},A_{\max}\big),\quad
o_k=\tfrac12+\frac{A_k}{2A_{\max}},\\
v^+&=(1-\beta)v_{\rm old}+\beta v_\theta,\qquad
v^-=(1+\beta)v_{\rm old}-\beta v_\theta,\\
\widehat x_0^\pm&=\alpha_t x_t^k-\sigma_t v^\pm(x_t^k,t,c),\\
\mathcal L_{\rm NFT}&=\mathbb E_{k,t,\varepsilon}
\left[o_k\frac{\|\widehat x_0^+-x_0^k\|^2}{w^+}
+(1-o_k)\frac{\|\widehat x_0^--x_0^k\|^2}{w^-}\right],\\
\mathcal L_{\rm OPD}&=\mathbb E_{i,k,t,\varepsilon}
\left[\|v_\theta(x_t^{ik},t,c_i)-v_{\phi_{d_i}}(x_t^{ik},t,c_i)\|^2\right].
\end{aligned}
```

$`k`$ 枚举每题样本，$`i`$ 枚举提示，$`\bar R_c`$ 是同提示均值，$`s_R`$ 是批内标准差。剪切后线性映射到 $`[0,1]`$；$`v_{\rm old}`$ 是 rollout 时的旧策略，$`\beta`$ 控制新旧偏移。把正负支写成 $`v_{\rm old}\pm\beta(v_\theta-v_{\rm old})`$ 就能看出负支梯度会沿相反方向回到学生；$`w^\pm`$ 是不反传的样本平均绝对重建误差。OPD 中 $`d_i`$ 是领域标签，$`\phi_{d_i}`$ 是冻结老师，平方差对学生速度的导数是两倍残差。教师阶段用领域奖励训练，学生蒸馏没有 RL 奖励或显式 KL 惩罚。

### 实现、数据与训练耗时

```text
从 AudioX 复制三位老师
对每个领域：自产音频，算领域奖励并更新 DiffusionNFT，选领域检查点
平均 SFX 和 INS 教师权重作为统一学生的起点
让学生按每个提示生成最终 latent
在训练时刻将该 latent 加噪，按领域选老师，匹配其速度
推理时用学生和视频或视频加文字条件
```

**原文事实。** VisualSound 筛出 31,707 段 SFX 和 22,196 段乐器，FineVideo 得到 12,642 段 BGM。评估的视频源及评估文本条件按基准构造。AudioX 约 2.2B，使用全参数训练、8 张 H100、BF16、学习率 $`10^{-6}`$。老师每步 48 提示 ×24 个样本，$`\beta=0.1`$、$`A_{\max}=5`$，取第 300、300、100 步检查点。学生每步 192×6，前 100 步以 80、80、32 个提示混合三类，后 200 步再用两位老师。训练用 20 步确定性采样、CFG 1。老师耗时约 17、19、4.5 节点小时，学生两段约 7、14 节点小时。**本文推演。** 合计 61.5 节点小时或约 492 H100 GPU 小时，不包含未报告的预处理等成本。作者项目提供听音样例，论文给出算法与配置。**原文未披露。** 核查时未找到该论文的公开完整训练实现。

### 实验、消融与局限

![AudioMixdown 原论文表 2](assets/audio-table2.png)

**表 2，PDF 第 6 页。** VidAudio-Bench 的 V2A 传视频与通用类别提示，VT2A 还传场景描述。AudioX 与 AudioMixdown 使用 20 步 ODE、CFG 5，MMAudio、PrismAudio 等按各自设定。看同一输入模式和类别下的对应列。V2A SFX 类别命中率由 0.838 增至 0.880、CLAP 由 0.239 至 0.285；BGM 的杂音 12.6% 降至 5.2%，但人声 1.7% 升至 2.2%、音乐性 0.633 降至 0.627。VT2A BGM 类别命中率 0.753 增至 0.931，CLAP 0.210 降至 0.179。各指标的改善方向并不完全一致。

![AudioMixdown 原论文图 2](assets/audio-fig2.png)

**图 2，PDF 第 7 页。** 比较不需要的声音占比，条越短越少，深色部分对应讲话或唱歌。子图类别及横轴尺度各异，需在同一格内读。表 5 同样用两位老师、200 步、CFG 1 比较 OPD、离线 SFT、联合 RL，整体平均名次为 1.53、2.26、2.83，名次数值越低越好；语义指标中 SFT 胜于 OPD（1.54 对 1.83）。表 4 同为 CFG 1，单独检查统一学生保留多少专长。**局限。** 自动听音判定和各奖励不能代表全部听觉偏好，CFG、类别标签和音量会影响比较。作者聚焦三种领域，语音与唱歌不在专长蒸馏范围。

<a name="paper-emelia"></a>
<a name="user-content-paper-emelia"></a>

## 4. Emelia: An Exploration-Mastery-Distillation Loop for Generalizable Humanoid Locomanipulation

**首发** 2026-12-11 · [arXiv](https://arxiv.org/abs/2612.16207) · [PDF v1](https://arxiv.org/pdf/2612.16207v1) · [作者项目](https://nangongyeee.github.io/Emelia/)

### 问题与机制

**原文事实。** 全身跟踪策略依赖已有动作参考，少量示教往往只覆盖有限方向。Emelia 的探索学生只拿目标位置，在仿真中尝试。通过目标和动作质量双重筛选的轨迹放入参考库。拥有相位对齐参考的 mastery 教师用 PPO 练习跟踪和纠偏。DAgger 阶段由当前探索学生驱动模拟器，冻结教师在访问状态上给纠偏动作作为监督。论文还让同一个扩散主干学习未来状态，未来状态来自学生在模拟器中真正走过的后续帧；推理时仅保留动作分支。

![Emelia 原论文图 2](assets/emelia-fig2.png)

**图 2，PDF 第 2 页。** 从探索、筛选和入库、教师练习、学生接收纠偏，再回到探索。图中覆盖圆盘展示一项任务逐轮扩张，最终跑过的轨迹才有机会进入库。

![Emelia 原论文图 3](assets/emelia-fig3.png)

**图 3，PDF 第 3 页。** 当前状态及目标、短期历史由条件编码器输入共享 DiT。看动作和状态两条支路，遮罩隔开动作 token 到未来状态 token 的注意力。虚线支路训练预测接下来的 30 帧，执行时移除。

### 循环公式、目标与数值例子

```math
\begin{aligned}
\mathcal T_k&=\mathrm{Explore}(\pi_E^k,\mathcal B_k),\\
\mathcal A_k&=\{\tau\in\mathcal T_k:S(\tau,g_\tau)=1,\ \tau\in\mathcal Q_{k+1}\},\\
\mathcal B_{k+1}&=\mathcal B_k\cup\mathrm{Select}(\mathcal A_k),\\
\pi_M^{k+1}&=\mathrm{Master}(\mathcal B_{k+1}),\qquad
\pi_E^{k+1}=\mathrm{Distill}(\pi_M^{k+1},\mathcal B_{k+1}).
\end{aligned}
```

$`k`$ 为轮数，$`\pi_E,\pi_M`$ 分别是探索与参考跟踪策略，$`\mathcal T_k`$ 为本轮访问轨迹，$`g_\tau`$ 是被指派的目标，$`S`$ 是到达判定，$`\mathcal Q_{k+1}`$ 是过程检查（交互、静止结束及分轮收紧步态等），$`\mathcal A_k`$ 是合格候选，$`\mathcal B_k`$ 是参考库。Select 按格子配额保留样本。有了更宽的库，下一轮才能训练更广的闭环参考纠偏。

```math
\begin{aligned}
P_{\rm cell}(c)&=1-\prod_{g\in G_c}(1-p_k(c\mid g))^K,\\
M_k&=\Pr_{\pi_M^{k+1}}[S=1\mid\Delta\mathcal B_k],\qquad
R_k=\frac{\Pr_{\pi_E^{k+1}}[S=1\mid\mathcal B_{k+1}]}
{\Pr_{\pi_M^{k+1}}[S=1\mid\mathcal B_{k+1}]},\quad
\Delta\mathcal B_k=\mathcal B_{k+1}\setminus\mathcal B_k .
\end{aligned}
```

$`c`$ 是落点格子、$`G_c`$ 是可能覆盖该格的测试目标集合、每个目标尝试 $`K`$ 次，$`p_k`$ 是一次同时通过两种检查且落到 $`c`$ 的概率。独立时将每次均失败的概率相乘，再取补集，即论文式 (2)。$`M_k`$ 衡量新轨迹上的老师掌握率，$`R_k`$ 是全库上学生与老师的成功率比。**本文推演。** 一种目标每次合格概率 0.1，独立尝试 3 次，至少覆盖一次为 $`1-0.9^3=0.271`$。若全库老师 98%、保留率 92%，学生全库约 90.16%；不能将新入库的 $`M_k`$ 直接乘 $`R_k`$。同一个策略反复尝试时，环境和重置条件也决定独立近似是否成立。

**奖励与损失。** 教师 PPO 使用身体姿态、物体运动、相对几何和接触一致性的稠密模仿奖励。作者说明两个扩散去噪分支等权。**本文推演。** 用常见的噪声预测记号写出这种监督，令 $`a`$ 是同状态的教师动作，$`u`$ 是学生执行后的未来状态片段，$`o`$ 为学生观测，分别给标签加噪后得 $`a_t,u_t`$。同一主干按模式估计两份噪声，损失可写成：

```math
\mathcal L=\tfrac12\mathbb E\|\epsilon^a-\epsilon_\theta(a_t,t,o,\mathrm{action})\|^2
+\tfrac12\mathbb E\|\epsilon^u-\epsilon_\theta(u_t,t,o,\mathrm{state})\|^2.
```

$`\epsilon^a,\epsilon^u`$ 为对应标签上的采样噪声，平方差期望在给定噪声观测下由条件均值最小化。这里的式子说明等权监督，论文正文没有为这两个分支列出完整带系数的目标，也未公开所有奖励权重和各阶段随机种子。

### 实现、训练数据与成本

```text
从 ULTRA 重定向 651 条种子动作
按当前参考库稀疏位置选目标，让探索学生执行
到达、接触及步态检查通过后，按格子配额把轨迹加入库
使用 PPO 训练可读取相位参考的 mastery 教师
在学生访问的状态跑冻结教师取动作标签，同时记录未来 30 帧
训练共享扩散动作和状态模式，循环三轮
执行时移除状态头，动作四步 DDIM 去噪
```

**原文事实。** 平面覆盖按 8 个径向区间和 16 个角扇区共 128 格。WAM 约 19.5M 参数，编码器 2 层、宽 384、8 头，DiT 5 层。mastery 是 1024/1024/512 MLP，输出 29 维关节目标，PPO horizon 32、minibatch 16,384，学习率 $`2\times10^{-5}`$。五项训练仿真任务、三轮约 50 RTX 4090 GPU 小时。真实部署还另用带有策略解码的冻结 SONIC 控制器及渐进参考遮蔽等训练，50 Hz，不能把仿真三轮成本当作部署总成本。

### 实验、消融与局限

![Emelia 原论文图 5](assets/emelia-fig5.png)

**图 5，PDF 第 4 页。** 横轴是轮数，三格分别看训练仿真达到目标、满足步态的成功、跨仿真性能。蓝色为过程检查，橙色为只检查结果。两者训练仿真成功接近（77.9% 与 76.7%），但步态口径（69.5% 与 35.5%）和 MuJoCo 零样本（74.1% 与 40.7%）拉开。结合表 I，五任务平均覆盖由 40.8 格到 128 格，库增至 8,211 条，OOD 由 52.85% 到 77.93%，ID 由 85.92% 到 87.74%。表 II 同参考库下只对记录的成功动作做 BC 为 57.67%，闭环方案首轮 71.49%；同规模 MLP、仅扩散动作、WAM 的探索对比为 25.72%、38.66%、52.85%。

![Emelia 原论文表 III](assets/emelia-table3.png)

**表 III，PDF 第 5 页。** Unitree G1 在六种任务合计成功 122/128，记录零次跌倒。读每行的分子分母判断测试覆盖，例如搬运与推拉动作重复次数不同。硬件报告没有与图 5 相同的对照，所以应单独读。**局限。** 网格衡量落点覆盖，不能代替对陌生物体和环境的泛化。过程过滤阈值可能依赖动力学模型、机器人和任务；真实部署试验规模有限。作者代码入口可访问，核对的公开提交只有 README 与网站文档，项目页仍将部署代码、检查点和参考库列为待发布。 [作者仓库快照](https://github.com/Nangongyeee/Emelia/tree/c05995f3e01d85c84fd265a19b8308add4b2d039)


<a name="paper-drift"></a>
<a name="user-content-paper-drift"></a>

## 5. Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models

**首发** 2026-12-01 · [arXiv](https://arxiv.org/abs/2611.39463) · [PDF v1](https://arxiv.org/pdf/2611.39463v1) · [LLaDA 官方代码](https://github.com/ML-GSAI/LLaDA) · [Dream 官方代码](https://github.com/DreamLM/Dream)

### 问题与训练机制

**原文事实。** 掩码扩散语言模型一次填多个空能提升吞吐，但同一步的空之间通常独立采样。在自己的快速采样结果上反复训练，误差来自两处。一处是采样器把本来有关联的输出打散，另一处是更新后的模型没有拟合真实训练分布。论文在每轮用当前学生采样，定住这份伪标签继续训练，因此具有逐轮 on-policy 自数据闭环。轮内沿用固定样本和硬标签，没有独立的老师 logits。作者用可精确计算条件分布的小模型刻画「学生学到一模一样」时的像，再跟 LLaDA 和 Dream 的训练结果对照。原文沿用已有架构，核心是原图中的采样和训练分解。

### 分组采样、依赖衰减与推导

```math
\begin{aligned}
\mathrm{proj}_G(q)(x)&=\prod_{k=1}^{K}\prod_{i\in G_k}q(x_i\mid x_{G_{\lt k}}),\\
q_{s+1}&=\Phi(q_s)=\lambda p+(1-\lambda)S[q_s],\\
q(x)&=\mu(x)(1+\epsilon u(x)),\qquad
\rho_B=\Pr_G\!\left[\big|B\cap G_{\max\{k:G_k\cap B\ne\varnothing\}}\big|=1\right].
\end{aligned}
```

$`q`$ 为联合分布，$`x`$ 为完整序列，$`G=(G_1,\ldots,G_K)`$ 是有顺序的位置分组，$`G_{\lt k}`$ 指此前已解码的位置，$`S`$ 代表用设定分组规则运行采样器。单个组里若有多个位置，式中的乘积忽略它们的联合条件相关。每组只有一个位置时，乘积恢复概率链式法则。$`p`$ 是真实数据分布，$`\lambda`$ 是每轮真实数据混入比例，$`s`$ 指轮次。第二式假设学习精确。$`\mu`$ 为独立近似，$`\epsilon`$ 为小扰动，$`u`$ 描述依赖结构。按位置子集 $`B`$ 将 $`u`$ 展成各坐标边际均值为零的相互作用。展开某位置条件分布的分子和分母到一阶，较早已知位置的项相减；只有最后一组恰好含相互作用的一位时，该项才被条件概率恢复。$`\rho_B`$ 是随机分组时这种情况的概率。

```math
a_{s+1}=\lambda+(1-\lambda)\rho_B a_s,\qquad
a_\star=\frac{\lambda}{1-(1-\lambda)\rho_B}.
```

$`a_s`$ 是以固定真实数据项为单位的归一化依赖系数，固定点由令下一轮等于当前轮求得。均匀块内分组时，两个位置搭上同组的概率为 $`(n-1)/(L-1)`$，$`L`$ 是块长，$`n`$ 为组大小。二者分开才保留一阶成对项。**本文推演。** 一块 4 个位置，每组 2 个时，$`\rho_B=2/3`$。只用自产样本时，原本 0.30 的小相关项一轮后约 0.20。混回一半真实数据时，相对真实依赖固定在 0.75 左右。这里的近似在接近独立分布时成立，不能用于强稀有触发。论文的反例中，两位在数据里以概率 0.01 不同，使第三位出现稀有标记；将两位独立并行抽样后，不同概率升为 0.5。随机掩码平行解码和依预测置信度选择位置也有差别，后者会集中答案、影响边际。

### 结束标记上界与误差拆分

```math
\begin{aligned}
P_n(e)&\geq \mathbb E_z[P_{1,z}(e)^n]\geq \big(\mathbb E_zP_{1,z}(e)\big)^n,\\
\psi(q_t)-\psi(q_0)&=A_t+B_t+C_t,\\
A_t&=\psi(\Phi^t(q_0))-\psi(q_0),\qquad
B_t=\sum_{s\lt t}[\psi(q_{s+1})-\psi(\Phi(q_s))],\\
\psi(D_1)-\psi(D_0)&=[\psi(Q_1)-\psi(D_0)]+[\psi(D_1)-\psi(Q_1)] .
\end{aligned}
```

$`e`$ 是完整解码块的末端，$`P_n(e)`$ 是最多每步填 $`n`$ 位时第一次结束标记未早于 $`e`$ 的概率，$`P_{1,z}(e)`$ 是题目 $`z`$ 的逐位置参考概率。当结束风险只依赖已出现的标记位置而不依赖具体内容，并且条件来自同一联合分布，固定分组证明如下：给定先前分组都没有结束标记，本组在联合分布里都未结束的概率 $`g_k`$ 不大于每一位置均未结束的边际概率。并行独立填最多 $`n`$ 位，因此至少为 $`g_k^n`$，跨组连乘得到第一个下界。题目间由 $`v\mapsto v^n`$ 的凸性给出第二个下界。**本文推演。** 对某个满足假设的题，顺序概率 0.80、四位并行时单步采样结构不应将它压到 0.4096 以下。句子逻辑导致结束标记依赖具体内容时，这个假设可以失效。

$`\psi`$ 是指标（边际、协方差等），$`A_t`$ 是理想学习链漂移，$`B_t`$ 为逐轮当场注入的学习误差，$`C_t`$ 为其后续传播的余项。从左侧总变化中扣掉前两项得到余项定义。对于真实大模型的一轮，$`D_0`$ 是旧模型训练用的并行样本分布，$`D_1`$ 是新模型并行样本，$`Q_1`$ 是新模型顺序样本；加减中间项 $`\psi(Q_1)`$ 把变化拆成训练与采样。同一题的并行步检查可用对数边际 $`\log P_{D_1}(e)-n\log P_{Q_1}(e)`$。实测近零或正仅表示该项数值落在所比较的范围；理论假设并未在所有大模型上得到验证。

### 实现、数据与成本

```text
固定 GSM8K 训练题及测试题，初始化预训练掩码扩散模型
每轮让当前模型按指定掩码规则为每道训练题生成一个回答
视条件保留全部回答、只留正确回答，或混入真实数据
随机遮盖回答 token，以旧样本为监督继续拟合 LoRA
分别用新模型的并行采样和顺序采样评估相同指标
```

**原文事实。** LLaDA-8B-Instruct 与 Dream-7B 在 GSM8K 比较随机和低置信掩码。主配置固定 2,000 训练题、250 测试题，每测试题采 4 次。256 token 窗，32 一块，每步填 4 位，温度 1，不启用 CFG。LLaDA 用 rank 16、alpha 32、dropout 0.05 的 LoRA，每轮 250 个优化步，批量 16，AdamW、学习率 $`10^{-4}`$、10 步预热。训练只遮盖回答位置，包括模型生成的结束标记。**本文推演。** 损失可理解为在掩码位置用 $`-\log q_\theta(x_i\mid x_{\rm shown})`$ 逐项拟合硬标签，具体权重遵从各上游模型的 SFT 约定。没有外部 RL 奖励，正确性用于部分实验的筛选。**原文未披露。** 未找到该论文专属运行仓库和整体 GPU 小时；附录 H 列训练和测评细节，上游公开实现可作起点。

### 核心实验、对照与局限

![Sampler Drift 原论文图 1](assets/drift-fig1.png)

**图 1，PDF 第 2 页。** 四个面板横轴均为自蒸馏轮数。折线比较随机、低置信掩码与有过滤或混真实数据的对照。随机掩码下，LLaDA 和 Dream 的首个结束标记平均从 199.4、169.6 移到 47.0、52.9，四轮后都有 100% 的回答仍在结束标记后写出内容。pass@1 分别从 0.135、0.058 降至 0.030、0.023。截断评分使用第一个结束标记前的内容。随机采样底模基线本身偏低，不能把这里的绝对准确率与通常低置信采样混算。

![Sampler Drift 原论文图 2](assets/drift-fig2.png)

**图 2，PDF 第 6 页。** 长度 12、耦合 0.3 的 Ising 对照下有真条件概率。左图看邻位协方差相对初始值的衰减；随机每步 2 个时约 0.683、精确近似 0.682，每步 4 个为约 0.255、理论约 0.278。中图混真实数据或改置信规则，右图拆稀有触发概率，说明单纯用顺序训练作控制也可能漏掉采样漂移。

![Sampler Drift 原论文图 3](assets/drift-fig3.png)

**图 3，PDF 第 7 页。** 左两格按三个块末端比较起始和首轮，零线表示上述速率边界，低于零表示经验对数边际违反边界。逐题区间按重抽题目估计。LLaDA 整轮出现违规，拆开训练后模型的并行采样步时两模型均落在界内。右侧固定同顺序分组的控制仍显示学习误差，即使完美学习应在相同分组下复现。**局限。** 结论来自两套底模、一个主要任务和一套 LoRA 配方；速率界排除按即将采样的值选择位置的低置信重掩码，且依赖较强的结束标记假设。观察到的训练误差本身仍待解释。

## 补基础

- [Thinking Machines Lab 的 OPD 作者技术文章](https://thinkingmachines.ai/blog/on-policy-distillation/)从「学生自己生成，老师逐位置评估」切入，并对照序列级奖励。
- [GKD 原论文及作者实现说明](https://proceedings.mlr.press/v235/agarwal24a.html)介绍生成前缀与教师分布监督。[TRL 官方蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)与 [SDFTTrainer](https://huggingface.co/docs/trl/sdft_trainer)适合看训练入口和批数据组织。
- [DiffusionNFT 作者仓库](https://github.com/NVlabs/DiffusionNFT)用于理解专家如何通过偏好训练更新去噪速度。[SD3.5 Medium 官方模型卡](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)与 [AudioX 作者代码](https://github.com/ZeyueT/AudioX)给出本期两种生成底模的入口。
- [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)解释为何要在学习策略自己的状态分布标注动作。[OpenAI Spinning Up 的 PPO 教程](https://spinningup.openai.com/en/latest/algorithms/ppo.html)介绍教师训练所用的裁剪式策略更新。
- [arXiv 官方公告说明](https://info.arxiv.org/help/availability.html#announcement-schedule)解释提交时刻和公开日期的差异。清单保存每篇日期核验链接与原 PDF 校验值。
