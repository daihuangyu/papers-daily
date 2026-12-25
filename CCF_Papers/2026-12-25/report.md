# CCF-A/B 年度论文精读 · 2026-12-25

## 快速导读

**MomaGraph｜先看懂物体之间的关系，再给机器人排步骤。** 相似的按钮可能接着不同设备，单张图也可能挡住关键部件。作者先从多视角和任务说明中挑出相关物体，把位置和用途分别连成图，再根据图规划。环境发生变化时，用新观察删掉不符合事实的连线，然后重新规划。[查看精读](#user-content-paper-moma)

**EditVerse｜用同一个模型生成或编辑图片和视频。** 图像编辑数据多，视频编辑数据少，两类任务通常分开做。作者将文字、参考画面和待编辑片段排成同一串，保留每段在序列、帧和画面中的位置。训练时只给目标画面加噪，让模型根据其余内容恢复目标，再把自动构造并筛过的编辑对混入训练。[查看精读](#user-content-paper-edit)

**OpTI-BFM｜机器人用少量新反馈判断当前要做什么。** 已训练的行为模型能执行很多任务，但它需要知道当前奖励偏向哪种行为。作者边行动边根据每步得分更新任务猜测和不确定性，再试那些可能回报高、尚缺证据的行为。随着反馈增多，任务猜测收窄，策略转向当前最有把握的行为。[查看精读](#user-content-paper-opti)

**DIVER｜给同一道题多找几条正确解法。** 只奖励做对容易让一组答案都走同一条路。作者让模型一次答出多份解，比较不同答案的用词和公式，再只给正确而有差异的解额外奖励。奖金有上限，训练后期逐步减小，以免模型为了显得不同而堆砌内容。[查看精读](#user-content-paper-diver)

**DART｜一次拟出多个未来位置，再让大模型验收。** 常见推测解码要小模型一个词接一个词地出草稿，草稿本身也会拖慢生成。作者让小模型并行预测各位置，用短语接续统计挑出少数连贯路径，最后交给原模型一次验证。接不上的草稿由原模型补写。[查看精读](#user-content-paper-dart)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [MomaGraph: State-Aware Unified Scene Graphs with Vision-Language Models for Embodied Task Planning](#user-content-paper-moma) | A · Oral | 2025-12-18（arXiv v1） | 23 |
| [EditVerse: Unifying Image and Video Editing and Generation with In-Context Learning](#user-content-paper-edit) | A · Oral | 2025-09-24（arXiv v1） | 83 |
| [Optimistic Task Inference for Behavior Foundation Models](#user-content-paper-opti) | A · Oral | 2025-10-23（arXiv v1） | 8 |
| [Diversity-Incentivized Exploration for Versatile Reasoning](#user-content-paper-diver) | A · Poster | 2025-09-30（arXiv v1） | 35 |
| [DART: Low-Latency Parallel Drafting with Continuity-Aware Tree Pruning for Speculative Decoding](#user-content-paper-dart) | B · Poster | 2026-01-27（arXiv v1） | 35 |

本期按 2026 年正式主会录用收录。ICLR 为 CCF-A，EMNLP 为 CCF-B。共 3 oral、2 poster，口头报告的配套海报归到该场口头报告名下。日期取可核验 arXiv v1，引用为北京时间当日 OpenAlex 记录，可结合公开时长和研究主题比较。[CCF 第七版](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 口头议程](https://iclr.cc/virtual/2026/events/oral) · [ICLR 海报议程](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 议程](https://2026.emnlp.org/program/)

<a name="paper-moma"></a>
<a name="user-content-paper-moma"></a>
## 1. MomaGraph: State-Aware Unified Scene Graphs with Vision-Language Models for Embodied Task Planning

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9baf31febefde7bd76023c2d2f13cbd7-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10011624) · [作者项目](https://hybridrobotics.github.io/MomaGraph/) · [代码](https://github.com/HybridRobotics/MomaGraph)

**把物体和作用分开记。** 给定多视角 RGB 和任务 $`T`$，模型要找出该任务相关的对象、部件、位置及功能。节点 $`N_T`$ 可以包含电视和遥控器。空间边 $`E_s`$ 记物品在哪，功能边 $`E_f`$ 记某个部件能对哪个物品产生作用。时刻 $`t`$ 执行操作 $`a_t`$ 得到新观测 $`s_{t+1}`$，用 $`U(G_T^{(t)},a_t,s_{t+1})`$ 更新图，保留与观察一致的候选。这是论文定义的更新接口，实际选择如何干预属于另一个问题。

**奖励拆解。** 设 $`A`$ 为动作类型正确的指示值，$`P`$ 与 $`G`$ 是预测与标注图。把每条标准边 $`e`$ 的最佳语义匹配求均值，作为边分。$`S(e',e)`$ 衡量空间与功能标签相似性。节点分是集合交并比，故多报也会扣分。

```math
\begin{aligned}
R_e&=\frac{1}{|E_G|}\sum_{e\in E_G}\max_{e'\in E_P}S(e',e),\\
R_n&=\frac{|N_P\cap N_G|}{|N_P\cup N_G|},\\
R&=w_a(A+R_e+R_n)+w_fR_{\mathrm{format}}+w_lR_{\mathrm{length}} .
\end{aligned}
```

$`w_a,w_f,w_l`$ 是三项权重；后两项检查 JSON 格式和限制冗长。本文手算，标注节点是杯子、托盘、桌面，预测杯子、托盘、柜门，则交并比为 2/4。两条标准边最佳得分为 1、0.6，边分 0.8。若动作正确、格式 1、长度惩罚 0，按默认 $`(0.8,0.2,0.5)`$ 计算，总奖为 2.04。边分按目标边分别取最大，重复猜测与集合大小的影响需通过其他约束检验。

![MomaGraph 论文图 1](assets/moma-fig1.png)

图 1 · 图 1，正式 PDF 物理第 1 页。看中央多视角场景如何按不同指令生成局部图。相同物体可在不同任务下保留不同的功能边。

```text
按指令和多视角生成动作类型、节点及空间／功能边
训练时解析生成图，与标注图对齐并给 DAPO 奖励
推断先生成图，再根据图回答规划题或选技能
接收执行状态，更新有歧义的边并重新规划
```

训练集约 1,050 个子图、6,278 张图，覆盖 350 余室内场景和 93 类任务。来源包括实采、重标注和 AI2-THOR，区分 9 类空间边、6 类功能边。测评以未见环境出题，使用生成问题再人工复核，最终 1,315 题。底座 Qwen2.5-VL-7B-Instruct，EasyR1 DAPO、175 步、25 epoch、8 张 A100 80GB、约 13 小时，折合约 104 GPU-hours。学习率 $`10^{-6}`$，每题 5 个 rollout，低/高 clip 分别 0.20/0.28。表配置列 KL 系数 0.01，同时标明禁用。绝对峰值及费用未披露。公开实现核对了先图后答和直接问答两个分支，完整 RL 管线未见。

![MomaGraph 论文表 2](assets/moma-table2.png)

图 2 · 表 2，正式 PDF 物理第 9 页。对同一模型先横看有图与无图，再比较不同模型。MomaGraph-R1 从 65.1% 到 71.6%，有图的 Qwen 底座为 60.2%，差 11.4 个百分点。Claude-4.5-Sonnet 有图为 73.9%。表 6 改成权重 0.5、0.5、0.5 时整体为 68.2%。真实机器人使用每场景遥操作得到的任务技能，结果不能直接泛化为高层规划带来了通用低层控制。[基础：SceneFun3D](https://scenefun3d.github.io/)

<a name="paper-edit"></a>
<a name="user-content-paper-edit"></a>
## 2. EditVerse: Unifying Image and Video Editing and Generation with In-Context Learning

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ddde1b5ea09ec7f4a95352b82ec14979-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10008584) · [Adobe 研究页](https://research.adobe.com/publication/editverse-unifying-image-and-video-editing-and-generation-with-in-context-learning/) · [评估代码](https://github.com/adobe-research/EditVerse)

**把参考输入和目标放进同一序列。** 视频、图片通过时空压缩 VAE 进入潜空间，文字用 Flan-T5-XXL。投影后交错放入全注意力 Transformer，视觉段有起止标记。位置编码分别表达序列段序、时间、纵坐标、横坐标，避免同一画面位置的不同帧相互混淆。对序列只选一个目标段加噪，其余段保留清洁参考，让“参考图加修改指令”和“文字生成一段视频”共用流程。

```math
\begin{aligned}
X_t &= (1-t)X_0+tX_1,\qquad \frac{dX_t}{dt}=X_1-X_0,\\
L &= \mathbb E\!\left[
 \|u_\theta(C,X_t,t)-(X_1-X_0)\|_2^2\right].
\end{aligned}
```

$`X_0`$、$`X_1`$ 是噪声和干净目标 latent，$`C`$ 是其余序列条件，$`t`$ 从 0 到 1，$`u_\theta`$ 是模型预测的速度。第二式以目标段为简化写法，其他段差为零。本文手算，用噪声 0、干净值 4、$`t=0.25`$ 得样本 1，速度目标为 4；若预测 3，平方误差 1。推断从噪声出发数值积分，同一噪声初值下可比较只改指令的影响。训练目标是回归速度，无 RL 奖励。

![EditVerse 论文图 2](assets/edit-fig2.png)

图 3 · 图 2，正式 PDF 物理第 4 页。左边交错的段先统一线性映射，右边展示序列、时间和空间位置。观察干净参考与带噪目标在网络输入的不同位置。

```text
将文字、参考图／视频和目标编码成组
训练随机挑一段目标加噪，预测该段速度
推断时保留参考，把目标段初始化成噪声
按解算步积分并由 VAE 解码输出
```

数据先用检测和掩码构造局部修改，再用补全或首帧传播生成配对，按检测置信、面积、画质及指令一致性筛选。内部流程 130 万编辑候选保留 232k，另混合公开图像编辑、约 56k 筛后 Senorita、控制信号与生成数据。主干 2B，先做 360p 基础生成预训练，再按面积与比例重设样本，主实验约 56k 步、全局批量 256、AdamW 峰值 $`8\times10^{-6}`$、预热 2k，推断 CFG 5.0、50 步。附录的 17,652 token 用约 52 秒和 29.5 GB，110,822 token 约 873 秒和 44.8 GB，同为 50 步推断。训练硬件、总时长、峰值训练显存、GPU-hours 与费用未披露。公开仓核对了 VLM 编辑评分与 DINO 一致性脚本，未见完整训练实现。

![EditVerse 论文表 2](assets/edit-table2.png)

图 4 · 表 2，正式 PDF 物理第 8 页。200 个编辑对、20 类、横竖各半。EditVerse 的 VLM 编辑忠实度为 7.65、Runway Aleph 7.44，后者在 Pick Score 20.42 对 20.07 等多项领先。商业对照基础模型与训练资源不同。表 4、5 另做 20k 步数据及位置消融，不能直接混同完整模型。内部数据不可直接复现，复杂空间替换和超长输入依然有失效与成本。[进阶：Flow Matching](https://arxiv.org/abs/2210.02747)

<a name="paper-opti"></a>
<a name="user-content-paper-opti"></a>
## 3. Optimistic Task Inference for Behavior Foundation Models

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6a616eeef41984f3bb23f81c3b9cb689-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10007614) · [作者代码](https://github.com/ThomasRupf/opti-bfm)

**用当前奖励识别任务。** 行为基础模型预先学多套以向量 $`z`$ 为条件的策略。过去离线数据无当前任务奖励。测试时每个实际交互才得到 $`r_i`$，把它回归为状态特征 $`\phi_i`$ 与真实任务向量的内积。另有后继特征 $`\psi(s,z)`$ 表示从当前状态选该策略后未来会访问什么。这里回归特征与选策略的特征不同。论文讨论的监督是在线回报，不需要重新训练 FB 底座。

```math
\begin{aligned}
V&=\lambda I+\sum_i\phi_i\phi_i^\top,\qquad
\hat z=V^{-1}\sum_i\phi_i r_i,\\
\mathrm{UCB}(z)&=\psi(s,z)^\top\hat z+
       \beta\sqrt{\psi(s,z)^\top V^{-1}\psi(s,z)}.
\end{aligned}
```

$`V`$ 是信息矩阵，$`\lambda`$ 为正则强度，$`I`$ 是单位阵，$`\beta`$ 是置信半径。岭回归令平方损失对参数的导数为零得到首式。若兼容任务 $`w`$ 位于以 $`\hat z`$ 为心、$`V`$ 为度量的椭球，写成 $`w=\hat z+V^{-1/2}u`$ 且 $`\|u\|\le\beta`$，按柯西不等式最大化 $`\psi^\top w`$ 得第二式。本文手算，$`\hat z=(0.6,0.4)`$、$`V=\mathrm{diag}(4,1)`$、$`\beta=0.5`$，后继特征若分别为 $`(1,0)`$、$`(0,1)`$，得 0.85、0.90，选择第二种以验证较不确定方向。

![OpTI-BFM 论文图 1](assets/opti-fig1.png)

图 5 · 图 1，正式 PDF 物理第 2 页。上路线每次交互更新任务信念，下路线预先标一批数据后一次估计。看不同轨迹的观测如何改变下次选取的策略。

```text
在无任务奖励的离线数据上训练 FB，之后冻结
把当前观测及奖励增量更新到岭回归与 Cholesky 因子
从置信椭球取候选，评估后继特征上界并选动作
可改为从后验抽样，或让旧反馈随时间衰减
```

主实验 ExoRL 的 Walker、Cheetah、Quadruped 各 4 个奖励。FB 训练配置 2M 步、维度 50、批量 1024、Adam $`10^{-4}`$，在线 UCB 近似搜 128 个候选。代码对照候选评分、Cholesky 更新和后验抽样。RTX 4090 跳过 JIT 后，Oracle 单步 0.772 ms、UCB 3.567 ms、TS 2.756 ms。预训练硬件、总用时、总参数、峰值显存、GPU-hours 及费用未披露。固定任务权重和后验动态更新在不同实验单独比较。

![OpTI-BFM 论文图 2](assets/opti-fig2.png)

图 6 · 图 2，正式 PDF 物理第 7 页。横轴交互轮次，纵轴相对 Oracle 的任务表现，阴影为 3 个训练种子的极值区间。论文汇报 UCB 约 5 轮追至 Oracle，Cheetah 上 TS 早期较慢。Oracle 可用约 50k 有标签状态，LoLA 从未知任务起步；这个差异也是实验目的。可信区间取决于奖励可线性表达程度，候选只有有限覆盖，现实任务的反馈滞后也会影响结论。[基础：强化学习教材](http://incompleteideas.net/book/the-book-2nd.html)

<a name="paper-diver"></a>
<a name="user-content-paper-diver"></a>
## 4. Diversity-Incentivized Exploration for Versatile Reasoning

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/74164872c24945a391473a8da5415843-Abstract-Conference.html) · [海报议程](https://iclr.cc/virtual/2026/poster/10011130) · [作者代码](https://github.com/NJU-RL/DIVER)

**从词级别到答案级别。** 对同一问题生成 $`G`$ 份答案，记第 $`i`$ 份为 $`o_i`$。用 $`1-\mathrm{BLEU}(o_i,o_j)`$ 的同行均值量化文本差别；另把第 $`i`$ 份的公式集合 $`F_i`$ 和其他答案公式并集 $`F_{-i}`$ 比较。训练混合版结合这两类度量。词句与公式差别只能代理解题思路，近义改写和等价公式都会改变得分。

```math
\begin{aligned}
\mathrm{ED}_i&=|F_i\setminus F_{-i}|/|F_i|,\\
r'_i&=r_i+\lambda\mathbf 1_{\mathrm{correct}}(o_i)
          \,\mathrm{clip}(\gamma^{T_i}d_i,0,\sigma).
\end{aligned}
```

无抽取公式时 ED 定义为零。$`r_i`$ 是任务可验证奖励，$`T_i`$ 是答案终止步，$`d_i`$ 是终止态多样性，$`\lambda`$ 为衰减的奖金权重，$`\sigma`$ 为上限，$`\gamma`$ 为折扣。原文从每步势差 $`\gamma d(s_{t+1})-d(s_t)`$ 望远镜相消，剩 $`\gamma^{T_i}d_i-d(s_0)`$，固定题面使 $`d(s_0)=0`$。不变性证明使用固定势函数与折扣 Bellman 形式。有限时域截断时终点残差会留下；实际跨样本比较、只给正确答案、裁剪及衰减也改变了形式，应按消融评价。

本文手算，正确答案有 4 个公式，其中 3 个未在其他答案出现，ED 为 0.75。忽略折扣的例子里截到 0.65、权重 0.1，额外给 0.065 分；另一条答案即使新颖但验错也没有奖金。GRPO 以这一组新奖励算相对优势，较好的正确解获得更大更新权重。

![DIVER 论文图 2](assets/diver-fig2.png)

图 7 · 图 2，正式 PDF 物理第 3 页。从同题样本到互异矩阵，再查验哪几条奖励被遮住，读最右侧的组优势。

```text
从当前策略采同题一组回答，规则检验正确性
计算文本及公式差异，裁剪奖金并只加给正确解
用新奖励算组内优势，走 GRPO 裁剪更新
推断按测试预算采样；准确率和覆盖率分开报告
```

用 OpenR1-Math-220k 子集，问题沿 NuminaMath 1.5 口径，推理轨迹由当前策略采集。主 Qwen2.5-Math-7B 为 350 步；8 张 A100、8 个 rollout、响应上限 8,192，学习率 $`10^{-6}`$，KL 系数为零，探索系数初值 0.1。论文实测 29.75 小时，配置折算约 238 GPU-hours，GRPO Clip-Higher 对照 28.46 小时。0.85 是生成内存比例配置，峰值和费用未披露。作者实现静态核对了规则评分、公式矩阵及训练参数。

![DIVER 论文表 1](assets/diver-table1.png)

图 8 · 表 1，正式 PDF 物理第 8 页。按同底座比较，MIX 域内均值 43.1 对 Entropy-RL 41.8，域外 58.8 对 56.0；OlympiadBench 的 46.1 来自 ED、MIX 为 44.0。Minerva 的 MIX 29.4 低于 Entropy-RL 31.6。小集合报 avg@32，较大集合报 pass@1。Pass@k 另用多次生成口径。图 7 的奖励对象消融和图 8 的度量窗口有助于区分奖励与生成长度。结果受正确性判定与公式抽取准确率限制。[进阶：DeepSeekMath 与 GRPO](https://arxiv.org/abs/2402.03300)

<a name="paper-dart"></a>
<a name="user-content-paper-dart"></a>
## 5. DART: Low-Latency Parallel Drafting with Continuity-Aware Tree Pruning for Speculative Decoding

[正式论文](https://aclanthology.org/2026.emnlp-main.492/) · [EMNLP 主会名单](https://2026.emnlp.org/program/main_papers/) · [展示议程，查 1288-MAIN](https://2026.emnlp.org/program/) · [作者代码](https://github.com/fvliang/DART)

**把加速瓶颈从串行提案移走。** 小草稿模型看大模型已验证的前缀隐状态，同时预测后续多个位置。每个位置的概率只看已知前缀和相应 mask。并行候选的笛卡尔积很大，树搜索结合本地 token 分数与 N-gram 接续，剪掉难组合的路径。最终由目标模型验收。树中概率影响建议路径，生成分布取决于验证和拒绝后补采实现。

```math
L=\sum_{t=1}^{d}\gamma^{t-1}
 \mathrm{KL}\!\left(
 q_\theta(\cdot\mid x_{1:n+t-1})
 \,\Vert\,p_\phi(\cdot\mid x_{1:n},t)\right).
```

$`n`$ 是前缀长，$`d`$ 是并行监督窗口，$`t`$ 是未来偏移。$`q_\theta`$ 是目标模型在真实更长前缀下的软标签，$`p_\phi`$ 是草稿在短前缀的预测。前者有教师强制的额外信息，训练要用掩码隔离各块防止泄漏。KL 等于教师对学生交叉熵减教师自身熵，优化时后者是常数。本文手算，$`\gamma=0.6`$ 时前三个权重 1、0.6、0.36。若各处 KL 为 0.1、0.2、0.5，则合计 0.4。算法 1 累积路径 log 概率和接续分，再按宽度保留；代码还分别走贪心前缀匹配和温度采样分支。

![DART 论文图 3](assets/dart-fig3.png)

图 9 · 图 3，正式 PDF 物理第 4 页。沿标号看目标隐藏层提取、并行草稿和连续性剪枝、再到目标树注意力。草稿一次前向仍会有掩码位置计算和裁树成本。

```text
从目标前缀缓存取多层隐藏态，追加掩码
草稿一次前向输出未来各位置分布
逐深度扩展候选，用连续性加分裁剪路径
目标模型按树验证，更新接受前缀与缓存
```

训练基于过滤后的 ShareGPT 与 UltraChat 约 280k 例，草稿主要训练投影、定制解码器、输出头及 mask 表示，沿用冻结词嵌入，目标涵盖 LLaMA2-Chat-7B 和 Qwen3 1.7B 到 32B。上下文 6400、草稿长度 8、3 epoch、AdamW $`2\times10^{-5}`$、8 张 H20-3e 141GB。总训练步数、总用时、运行峰值和费用未披露。实际读了树构造、目标验证和缓存更新，未单独运行输出分布测试。

![DART 论文表 1](assets/dart-table1.png)

图 10 · 表 1，正式 PDF 物理第 7 页。同为 batch 1，Qwen3-14B、温度 0 时 DART 七集均值 2.77 倍、EAGLE3 2.02 倍，平均每轮 3.67 对 3.48。Qwen3-32B 在温度 1 为 2.19 对 1.97 倍，即使 DART 平均每轮 3.55 小于 EAGLE3 3.67。表 2 去 N-gram 后 HumanEval 接受长度从 3.63 降到 3.13。SPS 的草稿长度 5，需和长度 8 的两方法分开理解；低批量与特定硬件下的速度不能直接迁移到多请求服务。保留两版标题和共同 arXiv 号作去重。[基础：推测解码](https://arxiv.org/abs/2211.17192)

## 阅读证据与制品

全文以正式 PDF 和附录核对。计算小例和算力折算是本文推演，代码只做静态核对。图表直接取自原论文，物理页码、裁切坐标、文件哈希和条件见资产。[原图与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-25/assets/SOURCES.md) · [全文 PDF 检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-25/assets/QA.md)
