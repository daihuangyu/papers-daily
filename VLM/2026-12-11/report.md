# 2026-12-11 VLM 后训练论文精读

## 论文速读

### 1. SG-GRPO｜先试短框，再决定鼠标怎么动

手机界面任务里，同一组回答容易反复点错同一个地方，最后全拿相同的分数。作者让模型先写一个短框，表示准备点击的位置或用来判断的区域。先试许多短框，按与训练标注的接近程度分层，再从各层抽几个续写成完整动作。

最后仍按动作打分。如果几条失败回答指向相近区域，训练会额外压低这个重复选择。这样能把完整生成预算分到更多位置，也能区分「没试到正确位置」和「试得很多，但都在同一处」。[精读](#paper-sg)

### 2. Double Take｜复查答卷时，到底换了答案还是只改了格式

作者用九种能自动验算的图像题，训练模型一次作答，或按「作答、判对错、重答」运行。多轮训练给第一答、评论和第二答不同的反馈。第二答若从错变对，还能得额外分数。

单轮训练分数上升，多轮版本反而低于基座。作者回查每次改动，发现许多「纠错」只是把已经说对的选项装进要求的标签。若你在做多轮奖励，这篇的答案内容与输出格式审计最值得细读。[精读](#paper-double)

### 3. RC-OPD｜老师的结论跟规则冲突时，先修正老师再教学生

同一位老师有时一边说某条必备条件很可能不成立，一边判断整个案例应该通过。作者保留学生自己写的解释，分别问老师「整体结论是什么」和「必备条件是否满足」，把冲突的两份分数向中间修正。

普通答案仍学老师的逐词分数。只有判决位置多学一个修过的目标。训练过后，小学生模型独立作答，无需在每次预测时把所有规则再问一遍。[精读](#paper-rc)

### 4. GeoCompass｜把相机位置当输入，也当一道训练题

同一张椅子从远处和近处看大小不同，模型得把视角变化和物体本身分开。作者让模型读相机位置和视野，同时要求它从图像重建深度与点云，也预测相机。遇到没有相机参数的场景，就在相同位置用可学习的占位向量。

第二阶段继续训练空间问答，同时保留几何监督。这样做适合研究小模型怎样学会距离、大小和相对方向，论文也给出了只有 RGB 输入的对照。[精读](#paper-geo)

### 5. QuRe｜剪掉几层后，模型还能按题意看视频吗

作者把同一个视频分别配上真问题和一句通用描述指令，用两种提示给原模型的同一个答案评分。若剪掉一组层后，两种提示得到的分数变得接近，意味着那些层可能对「按问题找视频证据」很重要。

选择仍能区分问题的剪枝方案后，再用原模型的回答做监督微调。恢复训练很容易让语句重新流畅，但恢复对题意的敏感度更难。论文同时测试了服务器 GPU 和端侧 NPU。[精读](#paper-qure)

## 技术精读

选题窗口为 2026-11-11 至 2026-12-11。首次公开日期取 arXiv v1 UTC 提交日，归档日期取北京时间。页码指原始 PDF 的物理页。实验数值来自固定版本，算例和额外推导单独标出。今日执行环境为 macOS 本地补位，云端长期调度仍待完成仓库环境绑定。

<a name="paper-sg"></a>

### 1. SG-GRPO｜固定生成预算下的 GUI 空间探索

**SG-GRPO: Spatially Guided Group-Relative Policy Optimization for GUI Agents**，2026-12-09。Qwen2.5-VL-7B-Instruct，经 SFT 后再做强化微调。论文表示代码将随发表释放，当前未核验专用实现。[arXiv](https://arxiv.org/abs/2612.14921) · [原文 v1](https://arxiv.org/pdf/2612.14921v1)

#### 框选的价值在采样阶段

输入 $`x=(g,s_t,h_t)`$ 包括用户目标、截图和操作历史。输出先生成单一合法坐标框 $`b=(x_1,y_1,x_2,y_2)`$，再生成推理、文字指令和动作。点击任务用它指向元素，等待动作可用它标出应观察的区域。框是可独立检查的短前缀，参考框 $`t(x)`$ 来自离线标注。IoU 把交叠面积除以两框并集面积，作为训练时路由依据。

![SG-GRPO：空间前缀、分层候选和优势修正](assets/sg-method.png)

图源：原文 Figure 1，p.3。按左至右看训练中的框接口、候选分层、完整后缀和失败修正。最下面的推理路径走普通自回归生成。[原图所在页](https://arxiv.org/pdf/2612.14921v1#page=3)

**SPS。** 从旧策略抽 $`K=64`$ 个短前缀，按 $`u(b;x)=\mathrm{IoU}(b,t(x))`$ 降序。把每个候选作为一层，相邻层按平均效用差最小的规则合并到 $`J=4`$ 层。各层先有一个位置，之后按最大缺额加位置，直到选出 $`n=8`$ 个完成后缀。

```math
d_j=n\frac{|S_j|}{K}-q_j,\qquad 1\le q_j\le |S_j|,\qquad \sum_{j=1}^{J}q_j=n.
```

$`S_j`$ 是第 $`j`$ 层，$`q_j`$ 是已分名额。$`d_j`$ 是比例配额与实际配额的差。令 $`a_j=n|S_j|/K`$，给一层加一名，平方偏差变化是 $`(q_j+1-a_j)^2-(q_j-a_j)^2=1-2d_j`$，所以优先给最大缺额项，容量满的层跳过。按配额从每层保留对应数量的框。伪代码用均匀无放回抽样作为实现选项。手算例：四层有 8、16、24、16 个框时，理想配额恰好是 1、2、3、2。如果最差层只有很少候选，最低一名也保留了观察这个层的机会。每层内部保留随机性，分层改变了完整响应的采样分布。

#### 动作奖励、失败保护和策略梯度

```math
\begin{aligned}
r_i &=R_f\left[\omega_f+(1-\omega_f)(\omega_t R_t+\omega_p R_p)\right],\\
A_i&=\frac{r_i-\bar r}{\sigma_r+\epsilon_{\rm norm}},\qquad
c_i=\sum_{j\ne i}\mathbf{1}[\mathrm{IoU}(b_i,b_j)\ge\alpha],\\
\widetilde A_i&=A_i-\lambda\mathbf{1}[z_i=0]\mathbf{1}[A_i\le0]c_i .
\end{aligned}
```

$`R_f,R_t,R_p`$ 分别为格式、动作类型和参数得分，格式非法直接归零，$`\omega_t+\omega_p=1`$。点按检查落点是否在参考区，文字输入查 token F1 门槛，方向动作查一致性。$`r_i`$ 是标量奖励，$`z_i`$ 是基准判定的成功位，$`\bar r,\sigma_r`$ 是同组分数均值和标准差。全组同分时先置 $`A_i=0`$。$`c_i`$ 数与自己空间重叠的其他框，原文 $`\alpha=0.2,\lambda=0.1`$。只对失败且原优势非正的回答施加额外扣分。因 $`c_i\le n-1`$，扣分最多 0.7。手算：一全失败同分组，某框与另外三框过门槛，则该样本优势从 0 到 −0.3，孤立框仍为 0；组内只剩压低重复失败的梯度，尚无正确答案可提升。

```math
\mathcal L=-\frac1n\sum_i\frac1{|M_i|}\sum_{\ell\in M_i}
\min\left(\eta_{i,\ell}\widetilde A_i,\mathrm{clip}(\eta_{i,\ell},1-\epsilon,1+\epsilon)\widetilde A_i\right)
+\beta_{\rm KL}\mathcal L_{\rm KL}.
```

$`M_i`$ 是响应中参与损失的 token 集，$`\eta_{i,\ell}`$ 是该 token 在当前策略与旧策略的条件概率比，$`\epsilon`$ 是剪裁半径，$`\beta_{\rm KL}`$ 控制偏离参考模型的代价。负优势使已采样动作的相对概率受到向下更新。原文的零方差改善分析依赖层内奖励分布和独立近似，现实中同一截图的响应有相关性。复现时按截图统计，而非把组内回答当成独立样本。

```text
for goal, screenshot, history, verified_box in batch:
    boxes = sample_bbox_prefixes(old_policy, count=64)
    strata = merge_by_neighbor_mean_iou_gap(boxes, verified_box, count=4)
    prefixes = draw_without_replacement(strata, allocate_exactly(8))
    completions = finish_from_prefix(old_policy, prefixes)
    rewards, successes = evaluate_finished_actions(completions)
    update_with_clipped_grpo(completions, adjust_advantage(rewards, successes, prefixes))
```

#### 数据、成本和读图

离线先用已记录动作和截图改写指令，再由 grounding 模型与语言模型提出候选框，验证器对叠在截图上的候选做选择或校正，最后合成推理。RFT 数据见 Appendix Table 4：桌面、网页、手机定位约 1K、3K、2K 步，AndroidControl 约 5.2K 步、GUI-Odyssey 约 7.5K 步。SFT 全局批量 32、1 epoch、学习率 $`10^{-5}`$；RFT 用 verl、训练批量 256、小批量 128、2 epochs、学习率 $`10^{-6}`$。原文报告约 15 token 的额外短前缀，相对同配置 GRPO 增加约 5–10% GPU 时间，绝对 GPU 小时未列出。

![SG-GRPO：离线数据构造](assets/sg-data.png)

图源：原文 Figure 2，p.4。上方两条支路提供区域和指令，教师校验后得到给训练用的单框。校验失败和无明显空间参数的动作应分别记录。[原图所在页](https://arxiv.org/pdf/2612.14921v1#page=4)

![SG-GRPO：主实验与外部基线](assets/sg-main.png)

图源：原文 Table 1，p.6。TM 是动作类型匹配，EM 要求参数匹配。AndroidControl-High 的 EM 79.2%，GUI-Odyssey 为 76.2%，超过表内 Qwen2.5-VL-7B 的 62.9% 和 46.3%。AndroidControl-Low EM 为 89.8%，低于 InfiGUI-R1-3B 的 93.2%。外部模型的数据规模、训练设置有差异，适合对照绝对水平。[原图所在页](https://arxiv.org/pdf/2612.14921v1#page=6)

![SG-GRPO：困难子集消融和奖励信号](assets/sg-hard.png)

图源：原文 Table 2、Figure 3，p.7。Hard 协议先用 SFT 模型选择难例，和上表 Random 协议分开读。EM 从普通 GRPO 的 64.9 到完整方法 71.8，去 SPS 为 68.6，去 RAA 为 70.1。同一困难集的组内信息有效率 72.0%→88.2%→89.4%。这是逐步动作离线预测的证据。实际操作链长度、应用变化和标注框偏移仍需在线环境验证。[原图所在页](https://arxiv.org/pdf/2612.14921v1#page=7)

**复现入口。** 先在同一 SFT checkpoint 和同一 Hard 验证集上同时记录同分率、全失败率、逐步 EM、完整后缀数和 GPU 时间。框标注、动作校验器和是否保留非空间操作是最重要的对照项。[Qwen2.5-VL 基座](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) · [verl 工具](https://github.com/verl-project/verl) · [TRL GRPO 入门](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-double"></a>

### 2. Double Take｜多轮感知纠错的奖励和格式审计

**Double Take: Verifiable Perception Data and Multi-Turn GRPO for Visual Self-Reflection**，2026-12-09。四个训练分支都从 Qwen2.5-VL-7B-Instruct 开始。附录列出训练提交短哈希和配置，当前未核验公开专用代码或完整训练语料。[arXiv](https://arxiv.org/abs/2612.14444) · [原文 v1](https://arxiv.org/pdf/2612.14444v1)

![Double Take：数据、三个分支与评测](assets/double-overview.png)

图源：原文 Figure 1，p.2。左边的数据分为规则可判的感知任务和教师反馈 SFT，右侧的 BLINK 感知实验与常规基准分开。三个 RL 版本都从基座开始，SFT-Mix 是独立分支。[原图所在页](https://arxiv.org/pdf/2612.14444v1#page=2)

#### 先把「看对了」做成能自动判的任务

VeriPercept-9k 每类 1,000 道题，来自八个公开数据集，类型包括计数、拼图、目标定位、三种对应、相对反射率、艺术风格、视觉相似性。对需要比对多图的题先拼成一张图再输入，使用人工参考、已知几何变换或规则构造标准答案。对有共享图源风险的任务做去近重，覆盖 4 类。按基座每题 8 次采样的正解数分四档，课程集 6,404 题保留容易和中等题，以及极易和完全不会档的随机 15%。SFT-Mix 清洗并重排 FIRE-100K 的反馈、评论、多轮示范和单轮样本，再加入 LVLM-NLF 与若干 VQA 数据，共 260,442 行。

#### 同一 LoRA 的三段作答，各用各的奖励

RL-Answer 打一次分。$`c_1`$ 是首答正确指示，$`m_1`$ 是格式分，奖励 $`0.9c_1+0.1m_1`$。正确项允许从标签外提取。每题 $`K=16`$ 答，KL 系数 0.001。多轮链由首答 $`A_1`$、评语 $`F_1`$ 和重答 $`A_2`$ 组成，每个头组内减自己的均值。令 $`s_t\in\{-1,1\}`$ 表严格判分下的对错，$`u`$ 表评语对第一答的裁决是否正确，$`m_t,m_F`$ 是各段格式分。

```math
\begin{aligned}
R_{A_1}&=0.27s_1+0.03m_1,\\
R_{A_2}&=0.27s_2+0.03m_2+0.40(s_2-s_1),\\
D&=s_2+(s_2-s_1),\qquad
\widetilde D=\begin{cases}D&u=1\\ \min(D,0)&u=0,\end{cases}\\
R_F&=0.45(2u-1)+0.10m_F+0.45\widetilde D.
\end{aligned}
```

实际训练中，评论头计算 $`u,D`$ 另用一个宽松抽取器，可读取标签外选项。回复头继续用严格版本。手算例：第一答严格错、第二答严格对、第二答格式分为 1，$`R_{A_2}=0.27+0.03+0.8=1.10`$。若评论头也认定确实从错到对且裁决正确，$`D=3`$，给满格式分时 $`R_F=1.90`$。若首答已有正确选项但漏标签，回复头仍给 0.8 翻转加分，评论头的宽松抽取却可能看成对→对。两套判分在同一条轨迹产生不同语义监督。

```math
\widehat A_{j,t}=R_{j,t}-\frac1K\sum_{i=1}^K R_{i,t},\qquad
\nabla_\theta\mathcal J_t \approx
\frac1K\sum_{j=1}^K \widehat A_{j,t}\nabla_\theta\log\pi_\theta(y_{j,t}\mid h_{j,t})-\beta_t\nabla_\theta\mathcal L_{{\rm KL},t}.
```

$`j`$ 是链编号，$`t`$ 是三个轮次之一，$`h`$ 是这个轮次能见到的上下文。第二式为按论文实际实现写的梯度直觉式，省略了 token 聚合细节。作者发现每步用当前权重重算旧 log-prob，概率比在求值时为 1。带有梯度的当前策略项仍可更新，有效行为是组均值基线的 REINFORCE。复现时应核对缓存策略和评分解析器，分别复现实际训练和修正后训练。作者还披露，模型选择可能用到唯一的 BLINK 验证集，需要独立保留测试集判断改进。

![Double Take：多轮策略、奖励头和更新](assets/double-loop.png)

图源：原文 Figure 3，p.4。蓝色及紫色是两次回答，橙色是评论头。每条奖励按对应回答 span 更新，第一答用强 KL 锚定。图中各轮还共享同一组 LoRA 权重。[原图所在页](https://arxiv.org/pdf/2612.14444v1#page=4)

```text
chains = sample_same_policy(image, question, stages=[answer, critique, revise])
for chain in chains:
    strict = parse_tagged_answers(chain)
    permissive = parse_stated_options(chain)
    reward_answer_turns(chain, strict)
    reward_critique_turn(chain, permissive, verdict_gate=True)
for stage in stages:
    update_only_stage_tokens(stage, centered_rewards(stage), kl_to_base(stage))
audit_revisions(strict_counts, stated_option_counts, wrong_to_right, right_to_wrong)
```

#### 训练预算与核心负结果

每次运行 4 张 A100-80GB。RL 为 r=64、alpha=128 的全线性层 LoRA，含 ViT 和 merger，基权重冻结，学习率 $`10^{-5}`$，每步 8 个问题。RL-Reflect 用 $`K=8`$，首答 KL=14，前 280 步冻结首答策略项，评论及重答 KL=0.02。RL-Reflect-C 用 $`K=16`$、DAPO 动态采样及课程集。SFT-Mix 更新语言模型约 14.5 小时，约 58 A100 GPU 小时，视觉塔和对齐器冻结，batch 128、2,035 步、学习率 $`10^{-6}`$。多轮运行的完整墙钟时间及 C 版最终步数未公开。

![Double Take：BLINK 逐任务结果](assets/double-main.png)

图源：原文 Table 2，p.5。BLINK 13 个评分子任务宏平均，基座 60.3、RL-Answer 64.0，差 3.7 点，配对 bootstrap 95% 区间 [1.6, 5.8]。九个训练类型 +5.2，四个未训练类型 +0.4。仅保留双方均可解析项，整体 +2.8 点，论文给出 pooled exact McNemar $`p=0.014`$。多轮两支最终分别 57.7 和 56.1。各分支的任务训练数据与推理路径不同。[原图所在页](https://arxiv.org/pdf/2612.14444v1#page=5)

![Double Take：单轮收益和二次作答审计](assets/double-audit.png)

图源：原文 Figure 4、Table 3，p.6。先看两种解析列，再看对→错和错→对。RL-Reflect 严格判定 146 次错→对，其中 113 次经正文选项复核后已是对；RL-Reflect-C 为 97 次中的 82 次。严格指标里的提升因此大幅高估内容纠错。该观察无法单独隔离重答奖励、评论能力和抽取器口径的因果贡献。[原图所在页](https://arxiv.org/pdf/2612.14444v1#page=6)

**复现入口。** 固定模型、数据、算力后，先平行计算标签判分与选项判分，再训练同一算法的严格、宽松、内容与格式拆分三支。14 个 BLINK 子任务中的 IQ Test 从有效验证宏平均中排除，细节见原文评测协议及附录。样本少的任务需报告配对区间。[BLINK 作者仓库](https://github.com/zeyofu/BLINK_Benchmark) · [LoRA 基础](https://arxiv.org/abs/2106.09685) · [SCoRe 原文](https://arxiv.org/abs/2409.12917) · [TRL GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-rc"></a>

### 3. RC-OPD｜用逻辑约束修正老师给学生的软标签

**When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation**，2026-12-09。主要实验 Qwen3-VL-8B→2B。Hateful Memes 还测试了 InternVL2.5-8B→2B 和 Qwen3.5-27B→2B。论文提供采样与投影算法，尚未核验公开专用训练代码。[arXiv](https://arxiv.org/abs/2612.15222) · [原文 v1](https://arxiv.org/pdf/2612.15222v1)

![RC-OPD：学生采样、教师两种监督和投影](assets/rc-method.png)

图源：原文 Figure 2，p.3。上方逐 token 蒸馏保留原有监督。下方固定学生解释，对整体判断和规则分别读 Yes/No 的相对 logit，修正冲突，再构造判决位置上的辅助损失。[原图所在页](https://arxiv.org/pdf/2612.15222v1#page=3)

#### 单条必要规则的约束从何而来

假设事件 $`Y`$ 是「判定应该成立」，事件 $`R`$ 是「必要条件成立」。在同一输入和同一解释条件下，$`Y\subseteq R`$ 推出 $`P(Y)\le P(R)`$。老师输出的 $`q_Y,q_R`$ 由两个特定答案 token 的 logit 差经 sigmoid 得到，是在两选项之间归一化的分数。将其视为软概率做约束修复，要求教师对任务和规则的语义口径足够一致。

```math
\begin{aligned}
D_{\rm B}(r\|q)&=r\log\frac rq+(1-r)\log\frac{1-r}{1-q},\\
(r_Y^\star,r_R^\star)&=\arg\min_{r_Y\le r_R}
\left[(1-\alpha)D_{\rm B}(r_Y\|q_Y)+\alpha D_{\rm B}(r_R\|q_R)\right].
\end{aligned}
```

$`r_Y,r_R`$ 是待求的修正分数，$`q_Y,q_R\in(0,1)`$ 是老师原始分数，$`\alpha`$ 控制规则的相对权重。可行时两个 KL 同时为零。原始任务分大于必要条件分时，最优点落在边界 $`r_Y=r_R=r`$。分别对两个一阶条件应用导数 $`\partial_r D_{\rm B}(r\|q)=\mathrm{logit}(r)-\mathrm{logit}(q)`$，相加得到

```math
\mathrm{logit}(r)=(1-\alpha)\mathrm{logit}(q_Y)+\alpha\mathrm{logit}(q_R),\qquad
r=\frac{1}{1+\exp(-\mathrm{logit}(r))}.
```

$`\mathrm{logit}(q)=\log[q/(1-q)]`$。手算：$`q_Y=0.90,q_R=0.10,\alpha=0.85`$，两端 logit 分别约 2.197、−2.197，混合为 −1.538，概率 0.177。学生若已在 0.70，普通判决蒸馏的 logit 梯度为 −0.20，修复后约 +0.523，梯度下降方向从上调转成下调。原文用这个例子解释不同监督的实际作用。相同数值用概率直接平均会得到 0.22，因两种投影选择的几何不同。

![RC-OPD：规则投影如何改变更新方向](assets/rc-projection.png)

图源：原文 Figure 3，p.4。左图是潜在多规则分数，居中是原始判决蒸馏，右图坐标是规则与结论分数，阴影表示可行区域。绿色边界上的交点同时改变结论和规则投影值。最终只把结论软目标交给学生。[原图所在页](https://arxiv.org/pdf/2612.15222v1#page=4)

#### OR 和 AND 约束的差异

OR 用最高分支 $`q_R=\max_g q_{R,g}`$ 作运行上的支持代理，再应用单规则公式。例如整体 .90、规则最大 .60、$`\alpha=.85`$，得 .662。最高单支概率至多等于并集概率。两个互斥分支各有 0.4 时，并集是 0.8，最大只有 0.4；因此覆盖条件分散在多条政策时，最高分支约束可能过紧。附录另对比 noisy-OR，其概率解释还涉及分支独立性。

AND 要求每个必要步骤都支持整体。候选结论 logit $`z`$ 给定后，低于 $`z`$ 的步骤须抬到 $`z`$；其他步骤无须移动。对这些活跃步骤的目标一起求导，

```math
w_Y(z-z_Y)+\sum_{g=1}^{G}w_g[z-z_{R,g}]_+=0,\qquad [a]_+=\max(0,a).
```

$`z_Y,z_{R,g}`$ 是原始整体及每步 logit，$`w_Y,w_g`$ 为权重，$`G`$ 为步骤数。函数连续且严格递增，从最小规则 logit 开始扫描活跃集合，可一直用加权平均更新候选根。原文等权算例：整体 .85、步分 .95/.90/.10，只有 .10 激活，对应新整体 .442；再加 .20，集合增加一个差步骤，新整体 .351。多步骤方法会受长链、探针质量和任务规则定义影响。

#### 学生怎样反传，训练归因怎样检查

```math
\mathcal L=\frac1K\sum_{k=1}^{K}\frac1{T_k}\sum_{t=1}^{T_k}
D_{\rm KL}(q_{kt}\|p_{kt})
+\frac{\lambda_d}{K}\sum_{k=1}^{K}m_k
D_{\rm B}(\mathrm{sg}(q^\star_{Y,k})\|p_{S,k}).
```

$`K=4`$ 是学生当前策略采样的回答数，$`T_k`$ 为第 $`k`$ 条的长度，$`q_{kt},p_{kt}`$ 是同一前缀上的教师与学生全词表分布。$`m_k=1`$ 要求解释格式正确且非空，原最终判决标签损坏仍可读固定判决前缀的 logits。$`p_{S,k}`$ 是学生判决概率，$`\mathrm{sg}`$ 停止软标签的梯度，$`\lambda_d=1`$。补充伯努利损失采用教师软目标作第一项，因目标固定，对学生 logit 的导数为 $`p_{S,k}-q^\star_{Y,k}`$。监督来自教师与规则探针，开发集标签用来选 checkpoint 和阈值。

```text
for explanation in student_sample(context, k=4):
    add_forward_token_kl(teacher, student, explanation)
    if explanation_is_well_formed_and_nonempty:
        y, rules = score_yes_no_at_fixed_answer_prefix(teacher, explanation)
        corrected = project_only_if_conflicting(y, rules, single_or_and_mode)
        add_binary_kl(stop_gradient(corrected), student_decision(explanation))
update_student_only()
```

HM 为 8,500 训练、500 开发、1,000 测试条。EVADE 去重后有 7,332 训练图、500 开发和 2,000 测试，24 条规则用 Tree-Mask 一次并行共享视觉和文本前缀，各规则只读自己的后缀。额外探针前缀应对齐串行位置编码。ProcessBench 用 PRM800K 的 7,462 条训练轨迹及 98,667 步探针，测试有 3,400 个解，覆盖了从图文到纯文本过程验证的迁移验证。主在线设置八张 L20Y，AdamW $`10^{-6}`$、5 epochs、种子 41–43。Table A3 的学生训练时长口径略去离线缓存构建：HM 普通 OPD 23.28、RC-OPD 26.57 GPU 小时；EVADE 18.25→20.05；ProcessBench 均 15.54。论文另报 InternVL HM 缓存推理约 0.38 GPU 小时，不含加载。

![RC-OPD：三组视觉学生的审核结果](assets/rc-main.png)

图源：原文 Table 1，p.6。HM 主组 Qwen3-VL-8B→2B 中，普通 OPD 的 AUROC 69.61、宏 F1 61.34，RC-OPD 为 74.03、68.14，教师 AUROC 73.93。三种模型各自对比，离线和在线探针口径不同。Recall 与 FPR 的上标表示开发集阈值，当测试 FPR 分别达到 9.22% 和 11.57% 时，单运行 recall 分别为 23.88% 和 38.16%。固定实际 FPR 的视角见附录。[原图所在页](https://arxiv.org/pdf/2612.15222v1#page=6)

![RC-OPD：多规则审核和逐步验证结果](assets/rc-multirule.png)

图源：原文 Table 2，p.7。EVADE OR 的 AUROC 62.14→66.18，固定测试 FPR 10% 的 interpolated recall 21.87→28.29。ProcessBench AND 的 AUROC 83.61→85.17，宏 F1 75.56→77.05。原文 Figure 4 中 16+ 步的收益 +6.40 AUROC 点，该分桶证据仅 38 个正例。共享缓存的控制实验帮助隔离「探针信息」与「目标如何修正」，实际跨域上线仍要核验探针一致性和阈值漂移。[原图所在页](https://arxiv.org/pdf/2612.15222v1#page=7)

**复现入口。** 先用固定教师缓存重算原始判决、规则直接 KD、无条件混合和冲突触发四种分数，再运行相同训练种子。先验冲突严重的输入与阈值调试集应分开保存。[Qwen3-VL 模型系列](https://github.com/QwenLM/Qwen3-VL) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/en/distillation_trainer) · [KL 基础](https://www.stat.cmu.edu/~cshalizi/754/2006/notes/lecture-28.pdf)

<a name="paper-geo"></a>

### 4. GeoCompass｜把点云、相机和问答绑在同一条几何约束上

**GeoCompass: A Camera-Aware Geometric VLM for Spatial Perception and Reasoning**，2026-12-08。语言基座 Qwen2-1.5B，整套含几何与语义分支，1.5B 指语言基座。作者表示代码、检查点和数据将公开，当前没有核验到可下载的专用发布。[arXiv](https://arxiv.org/abs/2612.13697) · [原文 v1](https://arxiv.org/pdf/2612.13697v1)

![GeoCompass：相机 token、双专家和重建头](assets/geo-method.png)

图源：原文 Figure 2，p.4。看左侧相机输入和可学习占位向量如何进入同一个槽位，中间是几何与语义两条支路，下方分别输出姿态、本地点图、全局点图和语言答案。路由按 token 类型，允许在共享多模态注意力中交换信息。[原图所在页](https://arxiv.org/pdf/2612.13697v1#page=4)

#### 看懂相机 token，再看如何把像素反投影

各视角相机相对于第一帧表示。对于 camera-to-world 位姿 $`T_i`$，使用 $`T_1^{-1}T_i`$ 消去数据集的全局坐标原点。相机输入为 9 维，含尺度归一化平移三维、单位四元数四维、水平与垂直视野各一维。图高宽 $`H,W`$，焦距 $`f_y,f_x`$，对应 $`\phi_v=2\arctan[H/(2f_y)]`$，$`\phi_h=2\arctan[W/(2f_x)]`$。已知相机用编码器提供 token，无相机时用可学习查询；混合模式按序列采样，并为缺位帧保留可学习查询。M-RoPE 给同一帧的 patch 共享帧位置，同时保留 patch 行列位置。

作者令本地解码器为每个像素输出 $`a_i(u),b_i(u),\ell_i(u)`$，其中前两项是归一化射线坐标，第三项是对数深度。预测正深度 $`\widehat d_i(u)=e^{\ell_i(u)}`$ 乘射线。将本地坐标乘预测旋转，再加平移得到首相机系点云。

```math
\widehat P_i(u)=\widehat d_i(u)[a_i(u),b_i(u),1]^{\top},\qquad
\widehat X_i(u)=\widehat R_i\widehat P_i(u)+\widehat t_i .
```

$`i`$ 是视角，$`u`$ 是像素，$`\widehat R_i\in SO(3)`$ 是几何头经 SVD 投影后的旋转，$`\widehat t_i`$ 是平移。另有直接输出全局点图的独立解码头 $`\widehat G_i`$ 作监督。手算例：对一个深度为 2、归一化射线 (0.2,−0.1,1) 的像素，本地三维点为 (0.4,−0.2,2)，若旋转为恒等且沿 x 平移 0.3，首相机系坐标变为 (0.7,−0.2,2)。同一相机运动也约束其他像素的重建。

#### 一场景只有一个尺度，语义对齐时仍执行几何监督

对同一个场景，用局部预测和真值各自的点范数进行归一化，得到 $`\widetilde P_v,\widetilde P^{gt}_v`$ 等量。以深度倒数权重 $`w_v`$ 给前景更高权重，用重采样像素集合 $`\mathcal A`$ 估计共享尺度。

```math
a^\star=\arg\min_a\sum_{v\in\mathcal A}w_v\|a\widetilde P_v-\widetilde P_v^{gt}\|_1,\qquad s^\star=|a^\star| .
```

对每个非零预测坐标 $`p`$，该坐标的代价可写成 $`w|p||a-g/p|`$，其中 $`g`$ 是对应目标。于是 $`a^\star`$ 是坐标比值 $`g/p`$ 的加权中位点，零坐标项与尺度无关。这是对原文 Eq.6 的代数推演。若两项预测 0.4、0.5，目标 0.8、1.0，则都支持尺度 2，平移 0.3 也按这个系数变成 0.6。点图和相机位移同尺度，防止各自拟合得好却在同一坐标系无法对齐。优化中拟合后的尺度固定使用。

```math
\begin{aligned}
\mathcal L_{\rm pts}
&=\frac1{3|\mathcal V|}\sum_{v\in\mathcal V} w_v
\left(\|s^\star\widetilde P_v-\widetilde P^{gt}_v\|_1+
\|s^\star\widetilde G_v-\widetilde G^{gt}_v\|_1\right),\\
\mathcal L_{\rm cam}
&=\frac1{|\mathcal P|}\sum_{(i,j)\in\mathcal P}
\left[\frac{\lambda_{\rm trans}}3\sum_{k=1}^3 h_\delta(\Delta t_{ij,k})+\theta_{ij}\right],\\
\mathcal L_{\rm VG}&=\mathcal L_{\rm pts}+\lambda_{\rm normal}\mathcal L_{\rm normal}+\lambda_{\rm cam}\mathcal L_{\rm cam},\qquad
\mathcal L_{\rm joint}=\mathcal L_{\rm CE}+\mathcal L_{\rm VG}.
\end{aligned}
```

$`\mathcal V`$ 是全部有效像素，$`\widetilde G`$ 是直接预测的全局点图，$`\mathcal P`$ 为有序视角对集合，$`\Delta t`$ 是尺度对齐后相对平移残差，$`h_\delta`$ 是 Huber，$`\theta`$ 是相对旋转角误差。近零残差用平方型惩罚，大残差走线性段。$`\mathcal L_{\rm normal}`$ 约束远离深度不连续处的表面法向，按标注情况开启。只有相机轨迹的样本单独按轨迹 RMS 归一化并走相机分支。CE 只监督答案 token。训练没有 rollout 或 RL 奖励。

```text
for posed_views in geometry_batches:
    pack_per_view(camera_or_query_token, geometry_patch_tokens)
    predict_local_points_global_points_and_relative_cameras()
    geometry_update(shared_point_translation_scale, normal_mask, pose_only_mask)
freeze(camera_encoder, visual_encoders)
for spatial_qa in instruction_batches:
    prepend_semantic_image_tokens_and_append_question()
    update_experts(answer_cross_entropy + available_geometry_losses)
```

#### 训练量、实验与可复现性

几何数据含 ScanNet、ScanNet++、ARKitScenes、Hypersim 和带轨迹的 SpatialVID-HQ。Figure 3 的 3,835 是有场景目录计数的来源合计。语义对齐只用 VSI-590K 问答。单机 8 张 H20、AdamW bf16；几何阶段采 2–24 视角，224 方图 80K 步再切 518 方图 20K 步，峰值学习率 $`5\times10^{-5}`$、$`2\times10^{-5}`$；约 80% 场景给真实相机。问答阶段 15K 步，最多 32 视角，视觉与相机编码器冻结，峰值 $`2\times10^{-5}`$。实现以 4,096 个像素拟合尺度，$`\delta=.1,\lambda_{\rm trans}=100,\lambda_{\rm cam}=.2`$，三类注明数据 $`\lambda_{\rm normal}=1`$。绝对 GPU 小时与完整检查点未核验。

![GeoCompass：几何预训练语料的场景数](assets/geo-data.png)

图源：原文 Figure 3，p.7。左边是重建模型，右边是空间问答模型。纵轴有断点。柱顶是已公布场景数，问答数、梯度步数以及场景覆盖率需另查，不能直接从柱高换算。[原图所在页](https://arxiv.org/pdf/2612.13697v1#page=7)

![GeoCompass：RGB 条件下的 3D 几何结果](assets/geo-geometry.png)

图源：原文 Table 1，p.9。基准 RGB 输入，Sintel 和 NYU-v2 比较 AbsRel 和阈值内比例，ETH3D、7Scenes 比点云距离和覆盖，7Scenes 再比相机位姿。GeoCompass 在 NYU-v2 的 $`\delta\lt 1.25`$ 为 0.943，G2VLM 为 0.936。7Scenes 点云 Completion 为 0.022，低于 VGGT 的 0.064；ETH3D Accuracy 为 0.634，弱于 G2VLM 的 0.531 和 FLARE 的 0.464，作者指出室外数据与室内训练分布不同。[原图所在页](https://arxiv.org/pdf/2612.13697v1#page=9)

![GeoCompass：VSI-Bench 空间问答及同数据对照](assets/geo-main.png)

图源：原文 Table 2，p.10。VSI-Bench 数值题用平均相对准确率，多选题用准确率。RGB-only GeoCompass 均分 52.2，G2VLM-2B 在相同 VSI-590K 问答数据上做 CE 后为 37.4。RE-VSI 表 3 的配对优势为 16.7 点。原文 Table 6 的同架构 CE-only 43.60→同数据 VG+CE 52.20，房间大小 58.16→70.10。这里同时改了训练中是否有相机条件和几何损失，能验证完整训练方案的贡献，无法单独估计任一因素。[VSI 原图页](https://arxiv.org/pdf/2612.13697v1#page=10) · [消融原文页](https://arxiv.org/pdf/2612.13697v1#page=12)

**复现入口。** 首先核对 camera-to-world 与 world-to-camera、图像缩放后焦距更新，以及从第一视角归一化会怎样影响近零基线。端侧自采基准有 80 个真实场景、800 余问，自采相机位姿也有误差。需记录分辨率、输入帧数和延迟。Table 5 中有相机版与 RGB-only 版的输入配置有别，各子项收益方向也并不完全一致。[OpenCV 相机模型与标定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [VSI-Bench 作者项目页](https://vision-x-nyu.github.io/thinking-in-space.github.io/) · [VGGT 作者仓库](https://github.com/facebookresearch/vggt)

<a name="paper-qure"></a>

### 5. QuRe｜用反事实问题选剪枝位置，再做视频 VLM 恢复微调

**Query-Aware Layer Pruning for On-Device Video VLMs**，2026-12-08。主设置 Qwen3-VL-4B-Instruct 和 MiniCPM-V-4.7-1B，各自从发布基座生成恢复目标。论文给出具体 LoRA 和评测设置，当前无可核验的专用代码及剪枝权重发布。[arXiv](https://arxiv.org/abs/2612.12571) · [原文 v1](https://arxiv.org/pdf/2612.12571v1)

![QuRe：枚举删层、换问题评分和恢复微调](assets/qure-method.png)

图源：原文 Figure 2，p.4。上方是连续层块候选，右下以真问题和通用描述对同一个旧模型答案打分。左下训练一次选中的剪枝模型并合并适配器。每个候选只跑评分前向。[原图所在页](https://arxiv.org/pdf/2612.12571v1#page=4)

#### 衡量「原答案对问题有多敏感」

固定视频 $`v_i`$、原问题 $`q_i`$、原模型 $`f`$ 生成的答案 $`y_i`$。把问题替成通用描述提示 $`\widetilde q_i`$。对候选模型 $`g=f\setminus B`$，用 teacher forcing 在两套上下文中给同一答案打分。

```math
\begin{aligned}
\ell_g(y\mid v,q)&=-\frac1{|y|}\sum_t\log p_g(y_t\mid y_{\lt t},v,q),\\
\Delta_g&=\frac1N\sum_{i=1}^{N}\left[\ell_g(y_i\mid v_i,\widetilde q_i)-\ell_g(y_i\mid v_i,q_i)\right],\\
\rho_q(B)&=\frac{\Delta_{f\setminus B}}{\Delta_f}.
\end{aligned}
```

$`N`$ 是探针数，$`\ell_g`$ 是每词元的平均负对数似然。成对相减控制视频、答案、teacher forcing 前缀；若换掉问题后答案明显更意外，说明原问题的确给这个答案提供了额外信息。$`\rho_q`$ 算这种敏感度保留比例。手算例：完整模型真问 NLL 0.30、描述 NLL 1.10，差 .80。剪块甲后为 .40、.68，差 .28，保留 35%。剪块乙后为 .70、1.26，差 .56，保留 70%。按剪后原问损伤会选甲，按问题敏感度会选乙。若探针问题多为本来就能用字幕或先验回答的题，$`\Delta_f`$ 可能很小，比例不稳，是实践需要单独检查的情形。该分数不受 [0,1] 数值边界约束。

候选 $`B`$ 是连续的 $`k`$ 层，保留与视觉输入连接的层和架构要求。Qwen 36 层保留前三个 DeepStack 接入位，候选是从第 3 层及以后起始的 26 个八层块。MiniCPM 有 24 层，三层 Gated DeltaNet 加一层全注意力成一个周期，保持第一周期和最后层，候选 4 个周期。99（MiniCPM 97）条探针来自与训练、评测视频划分隔离的 QA；4B 每候选约 8 分钟、26 块约 3.5 A800 GPU 小时，较小配方的逐块训练总量约为它的 40 倍。

![QuRe：排序分数与剪后恢复分数](assets/qure-ranking.png)

图源：原文 Figure 3，p.5。蓝线为 $`\rho_q`$，橙线为未恢复时的 NLL 损伤，各读自己一侧的纵轴。标注数字是完成恢复的七个候选的 MMBench-Video。蓝线在 25–32 层的候选附近达到最高，橙线最小选 14–21，某个位置的恢复结果仅能从图上七个已复跑的位置验证。[原图所在页](https://arxiv.org/pdf/2612.12571v1#page=5)

#### 恢复损失与训练计算量

```math
B^\star=\arg\max_{B\in\mathcal C_k}\rho_q(B),\qquad
\mathcal L_{\rm SD}=-\sum_{t=1}^{|y_f|}\log p_{f\setminus B^\star}(y^f_t\mid y^f_{\lt t},v,q).
```

$`\mathcal C_k`$ 是合法的连续块集合，$`y_f`$ 是未剪的模型一次生成、固定下来的目标。只对答案 token 做交叉熵。Qwen 在剩余 attention 与 MLP 投影训练 LoRA，同时全训主视觉 merger 和三个 DeepStack merger。MiniCPM 还给线性注意力的投影加 LoRA，并全训最后 merger。视觉塔和 decoder 基权重保持冻结，适配器最后合并。原文比较教师 logits 的额外 KD 及 32B 教师，最终使用自生成答案的监督恢复，迭代中的剪枝模型不重新采样目标。

```text
teacher_answers = cache_full_model_answers(probe_videos, true_questions)
base_gap = paired_question_nll_gap(full_model, teacher_answers)
for block in valid_contiguous_blocks:
    candidate = remove_block(full_model, block)
    score[block] = paired_question_nll_gap(candidate, teacher_answers) / base_gap
student = remove_block(full_model, argmax(score))
fit_lora_and_mergers(student, answers_generated_once_by_full_model)
merge_adapters(student)
```

LLaVA-Video-178K 取等量描述与开放问答，一条源视频最多一条，按 ID 和感知哈希与测试隔离。主配方约 16K 数据，LoRA rank 64，AdamW 1 epoch，有效批量 16，LoRA LR $`10^{-4}`$、merger LR $`10^{-5}`$、warmup 3%、dropout .05。四张 A800 80GB：4B 的 4K 恢复约 79 分钟，16K 约 4.9 小时、峰值 23 GB，约 19.6 GPU 小时；MiniCPM 的 16K 约 67 分钟，峰值 5 GB。这里的恢复时间与离线教师答案生成、评分和部署的成本分开理解。

![QuRe：同恢复协议下的剪枝位置对照](assets/qure-sweep.png)

图源：原文 Table 1，p.6。4B 组七个复跑候选都用相同 32B 教师、16K、rank 64，QuRe 选 25–32，MMBench-Video 1.801，角距和去层 NLL 两基线皆为 1.243，最深层块为 1.700。MiniCPM 组用自蒸馏复跑全部四块，QuRe 和最深块都选 16–19，MMB 1.703。4B 的 Spearman 1.0 仅覆盖同一恢复配方下训练过的七块。[原图所在页](https://arxiv.org/pdf/2612.12571v1#page=6)

![QuRe：GPU、端侧 NPU 和四项精度](assets/qure-efficiency.png)

图源：原文 Table 2，p.7。最终模型用原模型自蒸馏，4B 从 4.44B/36 层到 3.63B/28 层，A800 单 token 41.9→32.8 ms，KV 3.23→2.52 GiB，嵌入式 RK3588 为 8-bit RKLLM 模型，190.8→152.0 ms/token。MMB 1.917→1.746，DREAM 35.0→33.4。原生 2B 同为 28 层，A800 32.0 ms/token，但 prefill 761 ms 对 1384 ms，且 NPU 更快。MiniCPM 从 1.55B→1.25B 含词表裁剪，单删层为 1.47B；图中同时比较内存和延迟。[原图所在页](https://arxiv.org/pdf/2612.12571v1#page=7)

![QuRe：从无恢复到监督蒸馏的消融](assets/qure-recovery.png)

图源：原文 Table 3，p.7。固定 Qwen 删层 25–32，MMB 无恢复 .31、标注 SFT .98、自蒸馏 4K 1.74、16K rank 16 为 1.77、rank 64 为 1.75。较大 rank 在该表的 MMB 上略降，32B 教师可到 1.80。原文还报告剪 16 层时，各候选保留的题意敏感度都较低，实测恢复表现随之下降。词表压缩上设备前应重新测少数语言及稀有字符。[原图所在页](https://arxiv.org/pdf/2612.12571v1#page=7)

**复现入口。** 先固定探针视频与问题，记录有反事实提示和移除反事实两种排名，再复跑两个最强基线。把生成质量、公开多选正确率、端侧 TTFT、解码时延分开量，另存视觉编码预处理配置。[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V) · [RKLLM 工具](https://github.com/airockchip/rknn-llm) · [PEFT LoRA 指南](https://huggingface.co/docs/peft/en/developer_guides/lora)

## 按问题选精读

| 你在解决的问题 | 跳转 | 先对照的量 |
| --- | --- | --- |
| 组内样本都在 GUI 同一处失败 | [SG-GRPO](#paper-sg) | 同预算下的奖励非零方差率和 EM |
| 模型二次答题的分数涨了 | [Double Take](#paper-double) | 按内容、按标签分别计算改对与改错 |
| 教师规则和结论矛盾 | [RC-OPD](#paper-rc) | 共享规则缓存的修复消融与固定 FPR 召回 |
| 只用 RGB 做小模型空间推理 | [GeoCompass](#paper-geo) | 同数据 CE 与联合几何损失对照 |
| 给视频模型剪层后继续部署 | [QuRe](#paper-qure) | 问题敏感度、恢复 SFT、不同硬件延迟 |

基础材料：[Hugging Face 监督微调课程](https://huggingface.co/learn/smol-course/unit1/1) · [TRL SFT 文档](https://huggingface.co/docs/trl/en/sft_trainer) · [GRPO 原始论文](https://arxiv.org/abs/2402.03300) · [Hugging Face 课程：GRPO](https://huggingface.co/learn/llm-course/chapter12/4)

原论文图表页码、版本、裁图范围及校验信息见 [图源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-11/assets/SOURCES.md) 和 [manifest](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-11/manifest.json)。
