# VLM 论文精读｜2026-12-01

本期 5 篇，核验 arXiv 首发窗口 2026-11-01 至 2026-12-01。覆盖 3B–9B 视觉语言模型及 8B 视觉语言动作模型。本期由 macOS 本机补位。实验数字均取对应的原文版本，教学算例另行标注。

## 论文速读

### 1. LogT｜先教模型怎么找，再让它自己练

面对一张大图，小模型容易裁错地方。LogT 用已知目标做出必须仔细看才能回答的问题。简单题直接回答，有线索就顺着线索逐级放大，没线索就分区搜索。

它把每次裁图、返回的画面和下一个决定串成示范。接着用答对和格式两个奖励练习。作者的对照里，数据只有几千条的示范训练已经超过一些做过强化学习的模型。[读精读](#paper-logt)

### 2. Gaze-RL｜把答对的功劳分到关键词

通常整段回答答对后，识别出关键物体和写一句套话，会收到同样的更新强度。Gaze-RL 找同时靠近视觉证据、又让模型拿不准的输出位置，并考虑前面几步的视觉线索。

它把同一条回答的更新强度向这些位置倾斜。题答错时惩罚仍是惩罚，只是分量变了。训练不用增加人工框或逐步奖励。[读精读](#paper-gaze)

### 3. What Grounding Is Useful For｜模型写坐标之后，真的用了吗

作者在模型继续想之前改掉它刚写出的坐标，观察答题表现。接着训练一对模型，一组把视觉线索写成坐标，一组只用文字，以同一道题测试两组。

坐标对数外观相似的目标最稳定。合成题加上可读的标签后，文字推理重新占优。判断要不要做坐标监督，可以先问任务里能不能用名字准确指代目标。[读精读](#paper-grounding)

### 4. Visual Agent Distillation｜把四段交互拆成能反复练习的决策

作者先找能覆盖多种技能场景的交互历史，再挑决策顺序有代表性的记录。学生在这些画面和旧动作构成的前缀上重写下一步，老师给学生实际写出的词打分。

两种训练一并比较。固定历史版反复练已见画面，在线版执行新动作、看新结果。四段历史在几个任务里就能让 4B 学生明显进步，长任务仍更容易暴露不足。[读精读](#paper-agents)

### 5. H2E｜把大代理的导航经历交给 8B 执行器

大规划器会发子指令、用地图和回退工具。H2E 把成功会话里的移动统一改成对原指令的训练标签，绕远的动作留在历史里，避免作为目标。

走到离目标很近时，动作标签改成停。训练后执行器自己看画面走路。主验证集上，到过目标区的比例略降，最终成功率却提高，因为它更会在合适的位置停下。[读精读](#paper-hte)

## 技术精读

<a name="paper-logt"></a>
### 1. LogT｜用有视觉依赖的示范教会裁图搜索

Yanjun Fu 等，2026-11-14。主要学生 Qwen2.5-VL-7B，附录跨基座验证 InternVL3.5-8B。研究对象是高分辨率图内的 Zoom-in 搜索，适合和图像工具 Agent 的 SFT 冷启动对照。放大改变实际可见输入，坐标写得像答案并不能替代视觉观察。[原文固定 v1](https://arxiv.org/pdf/2611.19200v1) · [发布日期](https://arxiv.org/abs/2611.19200)

#### 数据与示范机制

从 SA1B 原图和标注框出发。先去掉超过全图面积 1% 的框，再随机取一个用于单目标题，或取两个用于关系题。对同一区域保留完整图、上下文裁图和紧框裁图。紧框给生成器看小目标细节，上下文裁图给它实体关系，完整图防止问题依赖裁后才存在的场景。先排除格式或空间歧义，再用有高分辨率外部证据的视觉裁判过滤答案和指代。正反选项顺序重复核验，降低位置偏差。[原文第 4–5 页](https://arxiv.org/pdf/2611.19200v1#page=4)

对不开工具的 Qwen2.5-VL-7B 以 0.8 温度采样八次。全部答对的样本约占 24%，给予直接回答示范。其他题先给 GPT-OSS-120B 看问题和 VLM 生成的全图描述，生成两条带观察依赖的逻辑链。多跳链先找锚点，再裁锚点内部，链随时也可回原图。穷举链分区访问相似目标，直到证据足够。VLM 根据问题复杂度和工具效率二选一。执行时每个裁图真的产出图片，下步在新图上继续。7.1k 条训练样本里，94% 用三次或更少裁图，范围零到六次。

![LogT 官方数据构造和执行流水线](assets/logt-method.png)

图源：[LogT v1，Figure 3，第 4 页](https://arxiv.org/pdf/2611.19200v1#page=4)。上半部的勾和叉描述 QA 验证，下半部先选路线再执行。沿底部多个图标走一遍，能看到下一次裁图有时指向此前裁图，图像才是真正返回的工具观测。

#### 损失、训练与算例

SFT 可以用标准条件交叉熵理解。$`I`$ 为全图和已返回裁图，$`q`$ 为问题，$`y_t`$ 为第 $`t`$ 个目标输出词，$`m_t`$ 为输出监督掩码。模型要同时学会文本和正确的工具参数。下式是本文对训练类型的教学表示，原文没有给出输入 mask 的逐项实现。

```math
\mathcal L_{\rm SFT}=-\frac{\sum_t m_t \log \pi_\theta(y_t\mid I,q,y_{\lt t})}{\sum_t m_t}
```

RL 的可核验配置更具体。用微调后学生在每题采八条回应，输入来自 Mini-o3 的数据，表中有效 RL 数据量 6.4k。学习率 $`10^{-6}`$，veRL 跑 100 步，去除参考 KL，使用上下界不对称裁剪，上界超出旧策略的比例限制为 0.315。答案正确给 1，满足格式给 0.5。没有另加 IoG、裁图次数或感知奖励。

```math
R_i=\mathbf{1}[\mathrm{correct}_i]+\tfrac12\mathbf{1}[\mathrm{format}_i],\qquad
A_i\approx\frac{R_i-\bar R}{\sigma_R+\varepsilon},\qquad
\rho_{it}=\frac{\pi_\theta(y_{it}\mid s_{it})}{\pi_{\rm old}(y_{it}\mid s_{it})}
```

$`i`$ 是同题一条轨迹，$`s_{it}`$ 含问题、文本和当前图像历史，$`\bar R,\sigma_R`$ 是组均值和标准差，$`\varepsilon`$ 是教学式里的分母保护。PPO 式目标拿原始 $`\rho_{it}A_i`$ 与裁剪后的乘积取较小者再最大化，避免已合意动作被一次优化推得过远。若三条示例奖励为 1.5、0.5、0，均值约 0.667，中心化后约 +0.833、−0.167、−0.667。仅格式合规仍可能低于组内平均。原文训练使用八条，三条只用于算数。[训练配置](https://arxiv.org/pdf/2611.19200v1#page=6)

```text
prepare question, answer, full_image, context_crop, focus_crop
if no_tool_model_correct_on_all_8_samples:
    record direct_answer_trace
else:
    choose useful plan from multihop and exhaustive
    for each plan step:
        generate reasoning and a box with source_image_id
        execute crop and append the returned image to context
    record the final answer
SFT on validated traces, then grouped RL on external QA data
```

#### 结果、数据成本与可复现性

![LogT 七个测试集合性能对照](assets/logt-results.png)

图源：[LogT v1，Table 1，第 7 页](https://arxiv.org/pdf/2611.19200v1#page=7)。横向七格是 V*、VisualProbe 三个难度、HR-Bench 两种分辨率、MME-RealWorld-Lite。贪心 pass@1。7.1k 的 SFT 均值 59.59，Mini-o3-RL 57.69，普通 7B 基座 50.20，LogT-RL 67.28。等 5.4k 数据的 SFT 对照是 Chain-of-Focus-SFT 55.00 对 LogT 59.10。RL 后相对自身 SFT +7.69 点，VisualProbe Hard 39.62→51.89。跨模型 MME 列仍略低于 DeepEyes-RL。

![LogT 训练曲线和裁图定位准确率](assets/logt-crop.png)

图源：[LogT v1，Figures 4–5，第 8 页](https://arxiv.org/pdf/2611.19200v1#page=8)。左边比较不同 SFT 起点之后的 RL，右边只统计 V* 中应触发工具且有目标框的题。任一预测框 $`B`$ 对真值框 $`G`$ 满足 $`\mathrm{IoG}(B,G)=|B\cap G|/|G|\geq0.8`$ 就算成功。SFT 为 72.09%，RL 为 94.21%。例如真值面积 100、交集 80、预测面积 200，IoG 是 0.80，IoU 只有 0.36。大框可能覆盖目标，仍浪费视觉预算，因此还应看调用次数和框分辨率。

![LogT 工具调用次数和正确率](assets/logt-efficiency.png)

图源：[LogT v1，Figure 6，第 9 页](https://arxiv.org/pdf/2611.19200v1#page=9)。同一组七个集合，点越靠左调用越少，越靠上越准。作者报告 RL 相对 Mini-o3-RL 的调用约为其 $`1/2.3`$，图中的调用和端到端延迟是两个口径。把论文的训练账拆开，5.4k SFT 为 8 张 A100 × 3.2 小时，即 25.6 GPU 小时；120 倍的比较针对该 SFT 和另一方法训练开销。原始 7.1k 数据合成约 960 GPU 小时，较小开源标注模型版本约 120 GPU 小时，两条配置不能混算。SFT 3 epoch、有效 batch 128、学习率 $`10^{-5}`$。没有核实 LogT 作者独立代码和训练权重；复现时可先用相同基座加未扩张预测框，分开记 QA 合成、裁图和优化成本。[原文实现和成本附录](https://arxiv.org/pdf/2611.19200v1) · [Qwen2.5-VL 官方仓库](https://github.com/QwenLM/Qwen2.5-VL) · [veRL 基础文档](https://verl.readthedocs.io/en/latest/)

<a name="paper-gaze"></a>
### 2. Gaze-RL｜从视觉支撑和分支不确定性重分配优势

Lixuan He 等，2026-11-17。面向 Qwen2.5-VL 3B/7B 和 InternVL3.5-8B。标准结果强化学习能知道整条完成答得怎样，训练时要进一步决定更新落在生成中的哪个位置。这里从 rollout 自带的表示和 logits 计算权重，并和样本奖励分账。[原文固定 v1](https://arxiv.org/pdf/2611.22438v1) · [发布日期](https://arxiv.org/abs/2611.22438)

![Gaze-RL 核心架构](assets/gaze-method.png)

图源：[Eyes in the Update? v1，Figure 1，第 1 页](https://arxiv.org/pdf/2611.22438v1#page=1)。先看右侧的视觉锚定和带支持的分支，再回左下强化学习。中间一条完成只得一个奖励。右侧决定这个奖励产生的优势在内部如何分配。没有加一条人工逐词标签。

#### 从隐藏状态和预测分布得到每词权重

$`h^{\rm txt}_{\ell,t}`$ 是第 $`\ell`$ 层在预测第 $`t`$ 个生成 token 之前的文本状态，$`h^{\rm vis}_{\ell,m}`$ 是同层第 $`m`$ 个视觉位置。对各向量归一化后，再平均余弦；视觉和生成位置不要混进同一分母。Qwen2.5-VL-7B 用层 14、18、22、26。对一条回答做 min-max 得 $`\hat\alpha_t`$。由所选层的文本向量平均再归一化得 $`z_t`$。对当前词，只能从过去 $`\tau\lt t`$ 的词拉取视觉支持。

```math
\alpha_t=\frac{1}{|\mathcal L|M}\sum_{\ell\in\mathcal L}\sum_{m=1}^M\cos(h^{\rm txt}_{\ell,t},h^{\rm vis}_{\ell,m}),\qquad
K_{\tau t}=\mathrm{softmax}_{\tau\lt t}\!\left(\frac{\langle z_\tau,z_t\rangle}{\kappa}-\lambda_{\rm lag}\log(1+t-\tau)\right)
```

这里 $`M`$ 为视觉 token 数，$`\kappa`$ 使相关性分布更平或更尖，$`\lambda_{\rm lag}`$ 给较旧的历史衰减。把直接视觉相似度和历史支持按 $`\chi`$ 混合。第一词的历史项为空。$`H_t`$ 为预测第 $`t`$ 个词的 Shannon 熵，概率分布越分散熵越大。两信号相乘意味着视觉支持高但已几乎确定的词，或很犹豫但无视觉线索的词，都难获得最高分。

```math
\zeta_t=(1-\chi)\hat\alpha_t+\chi\sum_{\tau\lt t}K_{\tau t}\zeta_\tau,\qquad
H_t=-\sum_v p_t(v)\log p_t(v),\qquad b_t=H_t\zeta_t
```

$`v`$ 为字表候选。原文设 $`e_t=\log\max(b_t,10^{-12})`$，$`\bar e`$ 为回答内平均。$`\tanh`$ 保持方向并压缩极值；$`\eta`$ 调整最强和最弱词之间的比值。乘 $`T`$（有效回答长度），使 softmax 权重平均为 1，再以 $`\gamma`$ 向均匀分配混合。$`\hat A_i`$ 是同题归一化并 clip 后的完成优势，$`\tilde A_{it}`$ 是用于更新的逐词优势。

```math
\phi_t=T\,\mathrm{softmax}_t\!\bigl(\eta\tanh(e_t-\bar e)\bigr),\qquad
\Phi_t=(1-\gamma)+\gamma\phi_t,\qquad \tilde A_{it}=\Phi_t\hat A_i
```

由 $`\sum_t\mathrm{softmax}_t=1`$ 得 $`\sum_t\Phi_t=T`$，所以每条完成逐词优势平均等于 $`\hat A_i`$。$`\phi_t`$ 为正且 $`\tanh`$ 在 −1 到 1 内，未混合权重最高比最低至多 $`e^{2\eta}`$，符号也不会翻转。参数梯度还乘不同 logprob 的 Jacobian 以及 PPO 裁剪，均值守恒不能当成整体梯度守恒。默认 $`\gamma=.70,\eta=.25,\kappa=.5,\lambda_{\rm lag}=.10,\chi=.25`$。

教学算例：两个生成词的 $`b_t`$ 为 0.2、0.8，分别取对数并减均值得 −0.693、0.693，tanh 得 −0.6、0.6。把 −0.15、0.15 做 softmax 后乘二，得 0.851、1.149，混合后约 0.896、1.104。若整段优势 −1，两个词实际承受约 −0.896、−1.104。第二词模型更靠视觉也更拿不准，它在答错时被压得更多。

#### 工程实现、损失和训练成本

采样旧策略并记录各生成 token 的旧 logprob、预测 logits、指定层隐藏状态。只对完成 mask 算字段，停止梯度并缓存，用同一字段跑全部优化轮次。训练目标是常见 clip 目标加参考 KL，$`\rho_{it}`$ 为新旧概率比，$`\epsilon`$ 为左右裁剪区间，$`D_{it}`$ 是估计的逐词参考 KL。奖励由答对和可解析格式合成，主信号是答对。组内标准差使用总体口径，分母加 $`10^{-3}`$，整段优势先裁剪到 −2.5 至 2.5；奖励全同则优势为零。

```math
\mathcal L=-\mathbb E_{i,t}\!\left[\min\bigl(\rho_{it}\tilde A_{it},\mathrm{clip}(\rho_{it},1-\epsilon,1+\epsilon)\tilde A_{it}\bigr)-\beta D_{it}\right]
```

```text
for prompt_batch:
    old_policy generates G=8 completions and stores signals
    verifier scores each whole completion
    standardize and clip advantages within each prompt
    compute detached landing weights on completion positions
    optimize clipped objective with landing_weight * advantage
```

35% ViRL39K 图像、65% 经验证器筛选的 Video-R1，视频按 0.5 fps 采样。相同基座的对照使用相同 rollout 数、验证器和数据课表。200 次更新、4 张 H200、学习率 $`10^{-6}`$、新生成上限 512，$`\epsilon=.2,\beta=.001`$。附录对照中普通 GRPO 和 Gaze-RL 均 2.1 天，峰值分配显存 77.7→78.1 GB。若四卡占用持续全程，按墙钟折算约 201.6 卡时；附录给的是墙钟和显存。字段计算对回答长度做两两相似，朴素复杂度随 $`T^2`$ 增长，512 词预算的代价不能外推到万词。[优化和成本附录](https://arxiv.org/pdf/2611.22438v1#page=25)

#### 图像、视频结果和控制实验

![Gaze-RL OCR 和视觉推理对照](assets/gaze-image.png)

图源：[Gaze-RL v1，Table 2，第 7 页](https://arxiv.org/pdf/2611.22438v1#page=7)。7B 对 GRPO 的 Geometry3K 是 39.6→47.9，MathVista 是 68.6→70.4。相比 DAPO，Geometry3K 是 41.9→47.9，体现部分增量来自训练本身。3B 的 Geometry3K 25.0→29.1，也有小模型证据。一般视觉表里个别指标由其他训练法拿最高点。

![Gaze-RL 各视频任务](assets/gaze-video.png)

图源：[Gaze-RL v1，Table 3，第 8 页](https://arxiv.org/pdf/2611.22438v1#page=8)。7B 上 Video-MMMU 对 GRPO 是 47.2→48.3，NExT-QA 是 66.0→71.7，后者仍低于原基座 72.5。这里适合同时看「比另一个 RL 方法好多少」和「是否保住基座能力」。

![Gaze-RL 图像和视频扰动实验](assets/gaze-diagnostics.png)

图源：[Gaze-RL v1，Figure 4，第 10 页](https://arxiv.org/pdf/2611.22438v1#page=10)。横轴是遮去视觉单元的比例，纵轴为准确率下降。相同遮挡预算内比较按投影权重遮挡与随机遮挡，下降越大表明结果对所选区域越敏感。相似性和这种扰动都受层、表征以及遮挡离开数据分布影响。

![Gaze-RL 组件和权重消融](assets/gaze-ablation.png)

图源：[Gaze-RL v1，Figure 5，第 10 页](https://arxiv.org/pdf/2611.22438v1#page=10)。左侧拆组件，另两栏扫描混合和尖锐度。误差线只覆盖无视觉支持的熵权重和默认 Gaze-RL 的三个匹配种子；其余是单次对照。作者仓库有字段函数、优势更新示例、CPU toy 和推理入口。本期核到 README 和接口说明，未运行全量结果。复现首测可从 $`\gamma=0`$ 开始，断言每条有效回答权重均值为 1，padding 不获得权重。[作者实现](https://github.com/lixuan27/Gaze-RL-main) · [TRL 的 GRPO 入门](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-grounding"></a>
### 3. Where and Why is Grounded Reasoning Useful?｜坐标何时成为有用的工作记忆

David Yan、Le Xue 等，2026-11-05。团队以 Qwen3-VL-8B-Instruct 为主要受控基座，外加 TreeVGR、iVGR 和 DeepEyes 等已训练模型的干预。视觉 grounding 在这篇指推理中显式发出图上的点或框。论文把三个问题拆开：模型能否产生对的坐标，后文是否使用这个坐标，以及最终任务是否因此更好。[原文固定 v1](https://arxiv.org/pdf/2611.08485v1) · [发布日期](https://arxiv.org/abs/2611.08485) · [作者详解与数据入口](https://elorian.ai/blog/why-grounding)

![坐标帮助难以用语言指代物体的例子](assets/grounding-concept.png)

图源：[Grounded Reasoning v1，Figure 1，第 1 页](https://arxiv.org/pdf/2611.08485v1#page=1)。左侧多个对象几乎同样好描述，坐标能保留唯一索引；右侧对象有独特名称或版面标签。图中的任务划分是一条实验假设，覆盖不了一切空间推理。

#### 在生成途中改坐标，避免信息已经传给下文

每次检测到合法坐标，立刻随机替换该坐标，用编辑后的完整前缀重建 KV 缓存，然后继续采样。后文仍能读取原图；干预只破坏可见推理里的坐标通道。若在全文生成完再改坐标，已写好的「A 在 B 左」仍会泄露定位得到的结论。每题各条件采 20 条、温度 1，记 $`\Delta_{\rm corrupt}=\mathrm{Acc}_{\rm random}-\mathrm{Acc}_{\rm normal}`$。负值越大代表当前推理更依赖显式坐标。在 CountQA 上，TreeVGR-7B-RL 损失 3.19 点，iVGR-8B 损失 2.64 点。多跳空间和细粒度感知几项里多数原有模型的损失小。教学习题：正常 20 次答对 13 次，干预 20 次答对 10 次，准确率从 65% 到 50%，该题估计 −15 点。单题波动大，且随机点可能不符合正常解码分布。[解码干预和 Table 1](https://arxiv.org/pdf/2611.08485v1#page=4)

```text
while generation is unfinished:
    decode from image and current prefix
    if a complete coordinate was emitted:
        overwrite its span with a randomized coordinate
        rebuild KV cache on the edited prefix
score the completed answer under the same verification rule
```

#### 匹配的 SFT、RL 以及点落框奖励

从带真值定位的 SpatialMQA、MultihopSpatial 取 QA。Gemini 3.5 Flash 先写无坐标理由，再利用真值点把理由改写为有坐标版，过滤有错点和无关点的样本，得到 6,368 条。Appended 是在实体旁补坐标；Reflection 明确要求回看该坐标。RL 取 TreeVGR RL 的 V* 训练题、VisDrone，并补入两版 SFT 的 pass@8 都落在 $`[.2,.8]`$ 的题。两版先做输出 SFT，再用 veRL 强化。RL 包含格式和答案，两类共有，开放问答正确性用 Qwen3.5-9B 判定。有点版再加 grounding。SFT 用 LlamaFactory，附录表为 1 epoch、batch 64、学习率 $`10^{-5}`$；RL 5 epoch、batch 标列 $`512\times8`$、学习率 $`10^{-5}`$、参考 KL 系数 0.01、clip 0.2。原文未提供可核实的 GPU 总时数或 API 账单。[数据和对照设置](https://arxiv.org/pdf/2611.08485v1#page=5) · [奖励定义及超参数](https://arxiv.org/pdf/2611.08485v1#page=15)

```math
r_j=\max_i s(p_i,b_j),\quad C=\sum_{j=1}^{M}r_j,\quad
\mathrm{Rec}=C/M,\quad \mathrm{Prec}=C/N,\quad
R_{\rm gnd}=\frac{2\mathrm{Prec}\,\mathrm{Rec}}{\mathrm{Prec}+\mathrm{Rec}}
```

$`p_i`$ 是生成的第 $`i`$ 个不同坐标，$`N`$ 是去重后的数量，$`b_j`$ 是第 $`j`$ 个标注框，共 $`M`$ 个。$`s`$ 是点是否在框内的二值信用，$`r_j`$ 让每个框只取最好一次。分母非零且 $`C>0`$ 时可约成 $`2C/(M+N)`$。例如 3 个框，模型写 4 个点，命中其中 2 个不同框，召回 2/3，精度代理 2/4，奖励 4/7，约 0.571。附录公式是框级覆盖，没有声明一对一匹配，同一个点在重叠框里可能重复获信用。建议复现时为无点、无框和完全不命中写清边界规则，这是工程推演。

![训练集坐标加噪对准确率和坐标依赖的影响](assets/grounding-noise.png)

图源：[Grounded Reasoning v1，Figure 3，第 5 页](https://arxiv.org/pdf/2611.08485v1#page=5)。同一横轴是训练坐标的随机化率。右图 MultihopSpatial 的解码破坏敏感度 −3.63→−0.15 点；左图多条任务准确率近似水平，CountQA 则向下。分别观察干预敏感度和答题正确率，可避免把依赖坐标等同于获益。

#### 主结果、识别机制的合成实验与复现

![纯文本与 grounding 的 SFT 和 RL 对照](assets/grounding-results.png)

图源：[Grounded Reasoning v1，Table 3，第 6 页](https://arxiv.org/pdf/2611.08485v1#page=6)。读同阶段两组差值及 95% 区间。计数 CountQA 在 SFT 为 +3.6±2.4 点，在 RL 为 +3.4±3.3；FSC-147 为 +2.6±1.3 和 +2.1±1.4。空间关系 VSR 在 RL 为 −5.5±1.3。V* 的 +2.3±2.7 跨零。常规协议训练 3 个随机种子，每个 checkpoint 另采样 3 轮评测，计数用贪心解码，置信区间考虑图片聚类。CountQA 不能直接沿用同一个数到任意生成温度。

![有无文本标签时三种推理做法的对照](assets/grounding-probes.png)

图源：[Grounded Reasoning v1，Figure 4，第 7 页](https://arxiv.org/pdf/2611.08485v1#page=7)。三列分别是追线、同形计数、循箭头。上两行画面只改变是否有文字标签。无标签追线，坐标思路 69.3%，文字 24.4%。无标签的同形计数，坐标 95.2%，直接答题 34.4%。标出短名字后，三项文本推理均超过坐标推理。每种合成条件只训练一次，适合作为针对机制的演示。BrickVision 另有四个任务共 1,000 题，使用程序生成、风格迁移及对应分割标注。它把「同一画面有许多难以用词区分的砖堆」做成可测场景。派生图仍有几何偏移风险。[BrickVision 方法和结果](https://arxiv.org/pdf/2611.08485v1#page=8) · [作者 BrickVision 数据与评估说明](https://huggingface.co/datasets/elorian-ai/BrickVision) · [作者训练数据](https://huggingface.co/datasets/elorian-ai/why-grounding) · [KV 缓存官方入门](https://huggingface.co/docs/transformers/en/cache_explanation)

有意义的复现实验是给自己的图每个候选物体临时加 A/B/C 标签，比较同样训练预算的文字、坐标和直接三组，保持图片和任务几何不变。作者仓库有 SFT、GRPO 奖励、解码干预、BrickVision 评估和表图生成。README 的从头复现实验以 8 卡节点为前提，并要额外开开放题裁判服务。本文核到入口和配置指引，未执行端到端训练。真实场景里标签可读性、训练基座和坐标误差都会改变结论。[作者代码与复现命令](https://github.com/elorian-ai/why-grounding)

<a name="paper-agents"></a>
### 4. Distilling Visual Agents from Limited Interaction Experience｜固定观察前缀上的 on-policy 蒸馏

Siyu Zhou、Jing Jiang 等，2026-11-21。Qwen3.5-4B 和 9B 学生对 Qwen3.5-27B 冻结教师。研究的是 Navigation、Sokoban、SpatialGym 的模拟交互。训练有完整交互状态分布和学生回答分布两个来源的成本。固定历史让前者可重复，后者随学生更新。这样区分「回答 on-policy」和「环境访问 on-policy」。[原文固定 v1](https://arxiv.org/pdf/2611.28618v1) · [发布日期](https://arxiv.org/abs/2611.28618)

![代表性经历选择与固定回放、在线训练两条路径](assets/agents-method.png)

图源：[Visual Agent Distillation v1，Figure 2，第 3 页](https://arxiv.org/pdf/2611.28618v1#page=3)。沿上排看初始学生收集历史、两个角度标注、再拿回原始前缀。沿下排看 OPD 给学生新生成打分、SFT 生成教师答案。在线对照才执行新动作。标注用于选数据，不进入策略或教师提示。

#### 从训练池选少量完整轨迹

初始 4B 收集 Navigation 120 段、Sokoban 128 段、SpatialGym 32 段。标注模型先根据环境规则和样本定一份能力与情境配对清单，再逐步找观测支持的机会，例如导航中「动作没奏效，回看动作反馈再恢复」。是否成功另记，不参与排名。另一路只从当前及过去截图、过去已执行动作和反馈提取可见决策描述，不看当前决策文本、未来画面和结局。待选择的每段保留这些步骤顺序。

设 $`C_i`$ 是一条轨迹覆盖的全部不重复配对，$`S`$ 为已选历史，$`\Delta C(j\mid S)=|C_j\setminus\bigcup_{i\in S}C_i|`$。先选最大新覆盖，平手才选代表性。描述用带字段的 unigram/bigram TF-IDF 向量， $`c_{pq}`$ 是两段轨迹第 $`p,q`$ 步的余弦。允许跳过一步，但保留顺序，像软最长公共子序列。

```math
D_{pq}=\max\{D_{p-1,q},D_{p,q-1},D_{p-1,q-1}+c_{pq}\},
\qquad s(i,j)=D_{T_i,T_j}/\max(T_i,T_j)
```

边界 $`D_{0q}=D_{p0}=0`$，$`T_i,T_j`$ 为长度。全池代表性 $`F(S)=\sum_{i\in E}\max_{j\in S}s(i,j)`$，$`E`$ 为有机会标注的轨迹池，每条质量权重相同。平手比较 $`F(S\cup\{j\})-F(S)`$；任务 ID 不重复。举例：后选 B 的新增两个技能比 A 的一个多，就先选 B；若都是一个，B 让池中最佳相似度从 2.1 提到 3.0、A 只到 2.8，则仍选 B。Navigation 实际示例里首条已覆盖 11 个观察到的配对，后续用代表性选；四条共留下 66 个合法决策前缀。[选择公式与实际示例](https://arxiv.org/pdf/2611.28618v1#page=3)

#### 同一个前缀，新生成回答，逐词比较教师和学生

固定历史训练先均匀抽轨迹，再均匀抽该轨迹中的有效一步。$`p_S(i,t)=1/(|S|T_i)`$ 使长历史的总抽样概率与短历史一样。如果两条只有 2 和 6 步，短历史每步 1/4，长历史每步 1/12，各自总量 1/2。$`h_b`$ 是原始因果前缀，含任务、视觉观测、以前原始回答，去掉当前回答和未来。旧学生 $`\pi_{\rm old}`$ 生成新回答 $`y_b`$，教师 $`q`$ 在同样的前缀及已生成词上逐词打分，没有拿到未来环境状态。

```math
u_{b\ell}=(h_b,y_{b,\lt\ell}),\qquad
a_{b\ell}=\mathrm{sg}\!\left[\log q(y_{b\ell}\mid u_{b\ell})-\log\pi_{\rm old}(y_{b\ell}\mid u_{b\ell})\right],
\quad r_{b\ell}=\frac{\pi_\theta(y_{b\ell}\mid u_{b\ell})}{\pi_{\rm old}(y_{b\ell}\mid u_{b\ell})}
```

$`b`$ 是 batch 中的完成，$`\ell`$ 为第几个词，$`\mathrm{sg}`$ 截断梯度，$`r`$ 衡量学生新版本对采到的词改了多少。旧学生给「右转」概率 .2，老师给 .5，信用 $`\log(.5/.2)=.916`$；老师给 .05 则是 $`\log(.05/.2)=-1.386`$。对 $`r`$ 取 $`[.8,1.2]`$ 裁剪得 $`\bar r`$，先词内平均，再按回答平均。无环境奖励、无额外参考策略 KL、无优势标准化。

```math
\mathcal L=-\frac1B\sum_{b=1}^B\frac1{L_b}\sum_{\ell=1}^{L_b}
\min(r_{b\ell}a_{b\ell},\bar r_{b\ell}a_{b\ell})
```

直觉推导：把 $`-\log q+\log\pi_{\rm old}`$ 的样本平均视为学生到教师的反向 KL，老师更认可学生采出的词就推高它，老师不认可的词就压低。上面是原文采用的冻结信号及截断重要性目标；它在有限采样、裁剪和固定前缀时与完整 KL 有差异。SFT 对照使用相同前缀抽样，教师生成词作目标，逐词交叉熵。在线路线在选出的任务上执行新动作并刷新观察，沿用原生在线训练和最多一轮策略滞后。

```text
pool = initial_student.roll_out_on_training_tasks()
selected = greedy_coverage_then_sequence_similarity(pool, K=4)
for update in range(100):
    batch = sample_then_replay_original_prefixes(selected, size=64)
    tokens = old_student.sample_responses(batch)
    credit = teacher.logprob(tokens, batch) - old_student.logprob(tokens, batch)
    optimize_detached_clipped_credit(credit, response_only=True)
```

#### 训练量、可比基线与代码

![4B 与 9B 学生在三种模拟环境的主要对照](assets/agents-results.png)

图源：[Visual Agent Distillation v1，Table 1，第 5 页](https://arxiv.org/pdf/2611.28618v1#page=5)。4B 在标准导航原始 49.17%，同前缀 SFT 74.17%，四历史 OPD 82.08%，27B 教师 85.00%。推箱子 60.16→85.55%，教师 88.28%。两项对应教师差距恢复率 91.86% 和 90.28%，按 $`(\mathrm{adapted}-\mathrm{base})/(\mathrm{teacher}-\mathrm{base})`$ 算，和模型正确率本身是不同量。长导航只到 22.08%，训练题范围依然是一条限制。9B 上标准导航 67.08→74.17%，全任务在线 OPD 86.25%。更大不保证同样比例的迁移。表中 SpatialGym 用认知地图分数，不能和成功率相加。

![不同训练任务和固定历史数量下的迁移曲线](assets/agents-budget.png)

图源：[Visual Agent Distillation v1，Figure 4，第 6 页](https://arxiv.org/pdf/2611.28618v1#page=6)。橙色和青色分别变动历史数和在线任务数。横坐标类别不等距，只在 K4 验证同一组任务。多数是单次终点，离线 K1/K16 的在线任务配对未核实。独立导航评测原学生 45.83%、固定历史 76.67%、同四任务在线 79.58%，保留 91.36% 的在线增量。选择只用覆盖或只用代表性时，原标准导航为 79.17% 和 77.92%，完整 82.08%；独立面板可辅助检验开发集选择偏差。[追加消融与独立评测](https://arxiv.org/pdf/2611.28618v1#page=6)

Slime 0.4，100 次更新、batch 64、学习率 $`10^{-6}`$、最多 32,768 回答 token。每组 6,400 条训练回答，token 数、环境开销、教师打分与标注成本不同，按同响应预算比较合理。附表中推箱子 K4 OPD/SFT 生成约 8,715/5,210 万训练响应 token，说明等 6,400 回答仍不等长。论文未提供完整 GPU 卡时、标注墙钟和 API 成本账单。作者 repo 有离线 OPD、SFT、在线 OPD 和评测，接受给定轨迹，选择器前端未纳入发行，示例标注与选择可读。适合复现时先锁定两组共享的前缀采样、组别和结束规则，然后记录训练答词数，避免把匹配更新次数称为等算力。[作者训练/评测仓库](https://github.com/elated-sawyer/visual-agent-distillation) · [原始 PPO 教程论文](https://arxiv.org/abs/1707.06347) · [On-Policy Distillation 基础教程](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-hte"></a>
### 5. H2E｜让看图走路的 8B VLA 学到代理的收尾行为

Jinze Tao 等，初版 2026-11-12，元数据记录 2026-11-22 有 v4。本期的图表和所有报数固定自 v1，避免把不同版本混用。模型是 NavGPT 的 8B video VLA，任务 REVERIE-CE，在 Habitat 仿真中循语言找远端物体。H2E 属于交互轨迹重标注与动作监督，不是采样学生词后按教师概率做 OPD。[原文固定 v1](https://arxiv.org/pdf/2611.16246v1) · [版本和日期](https://arxiv.org/abs/2611.16246)

![H2E 的会话收集、轨迹标签与部署](assets/h2e-method.png)

图源：[H2E v1，Figure 2，第 3 页](https://arxiv.org/pdf/2611.16246v1#page=3)。左边 LLM 调小模型并能调用自己的工具，中间橙色区域是终点规则，虚线是从损失屏蔽的绕路，右边是最后独立运行的 VLA。导航时保留自己的视觉历史和原指令。

#### 怎样把大代理的行动变成学生的可学目标

原文用 GPT-6 Astra 作训练时规划器。规划器能读地点图、调用地图或全景，能把原指令改成子指令让执行器走，也能回退。只保留到达目标的完整会话，57 个训练场景共 2,395 段。1,538 首次调用直达，857 经规划器挽救，332,405 步里用原指令由 VLA 直接走的占 53.9%，子指令占 20.5%，规划器工具占 24.6%，余下为调用尾部步骤。把规划器工具移动折成渲染帧和固定步距。学生只输入每步四个 RGB 视角、最近 16 个观测及任务的原指令，预测 8 个路点，每点为局部平面偏移和朝向。实际走第一个再询问。由连续两次全零动作确定停下。

轮到第 $`t`$ 步，当前位姿 $`p_t`$，$`d(p)`$ 是训练仿真器里到目标的测地距离，$`\Phi_K`$ 把接下来 $`K=8`$ 个位置变换到机器人当前坐标系及路点间距。$`y_t`$ 是监督目标，$`m_t`$ 是损失掩码。若区间内有位置到目标小于等于 1 m，或者看未来八步后的距离退化不超过 0.25 m，就保留。所有近于 1 m 的当前位置都给零标签，测试成功半径则为 3 m。掩掉目标仍保留过去画面，避免凭空清理真实状态分布。[标签与目标推导](https://arxiv.org/pdf/2611.16246v1#page=4)

```math
y_t=\begin{cases}0& d(p_t)\leq1\\
\Phi_K(p_t;p_{t+1:t+K})&d(p_t)>1,\end{cases}
\quad
m_t=\mathbf1\!\left[\min_{0\leq j\leq K}d(p_{t+j})\leq1\ \lor\ d(p_{t+K})\leq d(p_t)+.25\right]
```

例如当前离目标 4.0 m，八步后 4.4 m，而且任何中间位置均不进 1 m 范围，该步不进损失。如果八步后 4.1 m，可容忍的小绕路仍进损失。若当前已在 0.9 m，标签就是停。本期把公式时间索引写成显式区间，原文用自然语言描述近目标例外。

#### 监督损失、停止为什么有用和复现成本

$`s`$ 分别是 H2E 代理经验、加入 DART 噪声的测地专家和 R2R-CE 跟路数据，混合权重 0.60/0.25/0.15。$`o_{\le t}`$ 是观测历史，$`l`$ 是原指令。$`\|\cdot\|_1`$ 对八个路点的各坐标取绝对误差。视觉编码器冻结，训练全量动作头，LLM 的注意力与 MLP 加 rank 16、scale 32 的 LoRA。$`W_0`$ 是被冻结的原权重，$`B,A`$ 是可训练矩阵，推理前能合并。这个训练过程是 L1 监督回归，没有词级交叉熵和 RL 奖励。

```math
\mathcal L(\theta)=\sum_s w_s\,\mathbb E_{t\sim D_s}[m_t\|\pi_\theta(o_{\le t},l)-y_t\|_1],
\qquad W=W_0+\frac{\alpha}{r}BA
```

为何 L1 对应停下？固定一个历史，预测标量 $`a`$，样本在 $`a`$ 左边贡献随 $`a`$ 增大的损失，在右边贡献随 $`a`$ 减小的损失，左右概率到中位数才平衡。对每个坐标应用此性质。若 5 条相似目标分别为 0、0、0、1、2，L1 最优是中位数 0，平方误差最优为 0.6，仍向前走。这是教学算例；实际模型共享参数且历史连续，精确零输出还依赖具体触发实现，原文的条件结论不能保证所有未见场景零误差。

```text
for successful_agent_session in training_scenes:
    for frame in session_under_original_instruction:
        future_motion = next_8_poses_in_current_robot_frame()
        keep_loss = is_near_goal_in_window() or has_progress()
        target = all_zero if current_distance <= 1m else future_motion
        store history, instruction, target, keep_loss
train action head and LoRA on weighted agent, DART, R2R mixture
serve vision-language-action model without the planner
```

9000 更新，batch 16，LoRA/动作头学习率分别 $`10^{-4}`$ 与 $`2\times10^{-5}`$。四张 L40、约 28 小时，按四卡同占用估算约 112 卡时，独立于规划器采集。结果另报一次 100 题部署对照中规划器中位 70k LLM token/题，作者没有提供完整 2,395 段采集账单或公开的 H2E 端到端代码。[训练与推理开销](https://arxiv.org/pdf/2611.16246v1#page=5)

#### 实验怎么区分找到了和停对了

![同一 8B 基座的 REVERIE-CE val-unseen 对照](assets/h2e-results.png)

图源：[H2E v1，Table 2，第 5 页](https://arxiv.org/pdf/2611.16246v1#page=5)。10 个未见场景、3,189 局。基座 SR 35.0、OSR 52.0、SPL 26.5，地理最短路适配 34.9/38.5/33.2，H2E 44.9/50.1/38.4。SR 是结束在 3 m 成功区的比例，OSR 是任何一步进过该区的比例。$`S_i`$ 为结束成功指示，$`l_i`$ 为最短路径，$`q_i`$ 为实际路径。$`\mathrm{SPL}=N^{-1}\sum_i S_i l_i/\max(l_i,q_i)`$，失败不贡献，绕远折扣。NE 为最终目标距离，基座 8.53→6.90 m。跨论文顶部对照的传感器和训练量各异。

![目标区到达、错过停止和成功分解](assets/h2e-reach.png)

图源：[H2E v1，Figure 4，第 7 页](https://arxiv.org/pdf/2611.16246v1#page=7)。先读条形的失败类别，再看右侧「曾经到达后成功停下」比例约 67%→89%。教学习题：100 局，旧模型到过 52 局且停对 35 局，新模型到过 50 局且停对 45 局。条件停对概率 35/52≈67.3% 到 45/50=90%，解释到达率稍降却净增 10 个成功。原文用 $`C=\mathrm{SR}/\mathrm{OSR}`$，将 $`\Delta\mathrm{SR}`$ 展为 $`(\mathrm{OSR}_c-\mathrm{OSR}_b)C_c+\mathrm{OSR}_b(C_c-C_b)`$，下标 $`c,b`$ 表示候选和基线。这只是把乘积相减后加减同一交叉项。相对基座，原表到达项 −1.7 点、停项 +11.6 点。

![导航成功增量分解和去标签、去掩码消融](assets/h2e-ablation.png)

图源：[H2E v1，Tables 7–8，第 7 页](https://arxiv.org/pdf/2611.16246v1#page=7)。表 7 是主验证集分解；表 8 是另 100 开发局。开发对照 H2E 为 53，去任务级标签或去掩码都 47，保留状态但换测地动作 46。主验证还给同场景、同更新次数的 504 段版本 SR 43.2，对照 34.9。与大规划器面板是另一组训练/评测设置，63 段适配时模型 57%，原代理 53%，中位 114 对 423 秒。不能直接将 3.7 倍速度加到所有主验证场景。

![同一起点的结束位姿与视觉观测实例](assets/h2e-stop.png)

图源：[H2E v1，Figure 5，第 8 页](https://arxiv.org/pdf/2611.16246v1#page=8)。图中三个质性例子展示走过头的情形，量化判断用上一张主表。只收成功轨迹限制困难失败状态的学习，进度筛选依赖仿真真值以及固定 1 m/3 m 口径。在真实机器人、不同传感器或新导航任务移植，需要先验证安全的停判和地理标签的替代来源。[NavGPT-3 基座论文](https://arxiv.org/abs/2610.10787) · [Habitat-Lab 官方文档](https://aihabitat.org/docs/habitat-lab/) · [PEFT 的 LoRA 入门](https://huggingface.co/docs/peft/en/conceptual_guides/lora) · [LoRA 原论文](https://arxiv.org/abs/2106.09685)

## 按问题选精读

| 你的训练瓶颈 | 优先看 | 最值得复查的对照 |
| --- | --- | --- |
| 小模型会答题，但不会在原图里找证据 | [LogT](#paper-logt) | 等 5.4k 数据的 SFT 对照 |
| 有结果奖励，想加强视觉关键词的训练 | [Gaze-RL](#paper-gaze) | 同基座 GRPO，外加按权重/随机遮挡 |
| 需要决定是否采集坐标标注 | [Grounding](#paper-grounding) | 同图加文字标签与解码中改坐标 |
| 环境交互贵，但教师还能打分 | [Visual Agent Distillation](#paper-agents) | 匹配前缀的 OPD/SFT 和独立评测 |
| 大规划器能导航，希望执行端便宜 | [H2E](#paper-hte) | 同基座最短路适配，分开到达与停对 |

本期图表全部截自固定版本原 PDF，图号、物理页码、裁图和哈希见 [图源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-01/assets/SOURCES.md)。作者实测与本文教学样例分开陈述。代码入口已抽查，未重跑作者实验。
