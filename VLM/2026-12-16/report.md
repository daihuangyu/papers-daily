# 2026-12-16 VLM 后训练论文精读

## 论文速读

### 1. R³-OPD

传统视觉蒸馏在训练时反复让学生生成长答案，再请教师逐词打分。作者只采一次学生答案。教师把原图看得更重，找出概率变化最大的词，为这些位置保存几个替代词及其概率，再离线训练学生。

2B 学生十项均分 60.1%，在线视觉蒸馏为 57.2%。H20 总用量从 115.74 降到 10.10 GPU 小时。[精读](#paper-r3)

### 2. PSCD

遮掉图像区域会同时破坏物体和空间关系。作者改用同一批图块，保留每块里的颜色和纹理，只打乱位置。教师对照打乱前后的判断。只有这种变化和教师给学生的纠正方向一致时，才用来改学生的预测。

4B 模型的空间与组合任务均分分别为 77.26 和 65.32，在同尺度对照中最高。[精读](#paper-pscd)

### 3. SPIRO

模型会编出图里没有的物体或属性。作者先用冻结模型的内部表示训练三个小分类器，判断是否首次提到物体、物体是否缺席、这段话是否有其他错误。然后用它们给强化学习打分，并把同张图的说明比较到相同长度。

3B 模型只用 1,200 张强化学习图片。COCO 的等长评估中，模型平均每条说明仍少写约 0.61 个评审判定的错误。[精读](#paper-spiro)

### 4. Evi-Seeker

多路视频的关键画面可能只出现一次。代理先扫缩略图，决定打开哪个视频、哪一路和哪段时间，再看原图验证。奖励同时看新增证据和答案质量，作者还用成功轨迹再做一次微调。

8B 版在 300 个候选画面条件下，答对且找对证据的联合分由同基座的 2.1 升到 22.0。[精读](#paper-seek)

### 5. Watching More or Saying Less?

作者让游戏视频模型少拿碰巧对得上的分。做法是从真实命中里扣掉换玩家、换片段和随机改时间也能拿到的分。模型的分数变好后，作者把两个模型输出的声明条数拉齐，重新检查结果。

对齐后，换玩家指标的改善有 47% 至 72% 消失。原来的得分改善有相当部分来自少说了几条。[精读](#paper-audit)

## 技术精读

检索窗口为 2026-11-16 至 2026-12-16（北京时间）。入选论文均采用固定 arXiv v1，页码为 PDF 物理页。作者实验、手算及本文给出的实现推演分别注明。本期由 macOS 本机补位，用仓库已有 SSH 发布。独立作者技术文章未核实，文中附已核验的作者项目和基础资料。

<a name="paper-r3"></a>

### 1. One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models

2026-12-14 · arXiv:2612.21623 · Qwen3-VL-2B 学生，比较 4B、8B、32B 冻结教师。作者仓库公开采样、重读、目标构造与训练脚本，本文核对公开版本，未跑 GPU 训练。[论文](https://arxiv.org/abs/2612.21623) · [作者实现](https://github.com/Pureeeee/R3-OPD)

**只缓存初始学生的轨迹。** 对每条 $`x=(I,q)`$ 用初始学生 $`\pi_{\theta_0}`$ 生成一个 $`y`$。之后教师 $`p_t`$ 和重读教师 $`\widetilde p_t`$ 都在同一前缀 $`y_{\lt t}`$ 上打分。教师重读时，在回复 token 查询视觉 KV 的连接上多放一份视觉键和值，保留其 RoPE 坐标。等价解释是对选定的视觉 logits 加 $`\log 2`$。若原图占注意质量 0.25，翻倍再归一化后为 $`0.5/(0.5+0.75)=0.4`$，图内和文本内各自相对比例不变。缓存来自初始学生的前缀，后续更新不重新采样当前学生。离线目标因此不覆盖所有可能的新前缀。

![Reread、Redirect 与 Reuse](assets/r3-method.png)

图源为原文图 3。上半只执行一次，以一个学生回复定位需改的位置并缓存替代词。下半反复在缓存上更新学生，已选位置用分桶监督，其他位置用普通采样词元蒸馏。[原论文第 3 页](https://arxiv.org/pdf/2612.21623v1#page=3)

**预算和重定向。** $`\mathcal V`$ 为词表，$`y_t`$ 为缓存词元，$`m_t`$ 是位置是否启用视觉损失。先在有效词汇位置上用缓存词元变化 $`\delta_t`$ 决定单条轨迹预算 $`k`$（满足 $`|\delta_t|>0.1`$ 的数量）。再用整个词表的总变差 $`D_t`$ 排前 $`k`$，相同分数优先早位置。

```math
\begin{aligned}
\delta_t&=\log\!\left[\tfrac12(p_t(y_t)+\widetilde p_t(y_t))\right]
 -\log p_t(y_t),\\
D_t&=\tfrac12\sum_{u\in\mathcal V}|\widetilde p_t(u)-p_t(u)|.
\end{aligned}
```

如果缓存词「桌」概率仍为 0.30，两个候选从 0.50、0.20 换成 0.20、0.50，则 $`\delta_t=0`$，$`D_t=0.30`$。只要同轨迹其他词产生非零预算，$`D_t`$ 仍可能把该处选入。选中后把词表分成六个互斥事件 $`\mathcal A_t`$，即缓存词、重读教师概率最高的四个不同候选、其余词汇。每事件概率 $`p(e)=\sum_{u\in e}p(u)`$，保留尾部总质量，避免对五词重新归一。

**混合损失。** 学生当前分布为 $`s_t`$，$`\mathrm{sg}`$ 表示停止梯度，$`Z`$ 是批中全部有效回复词元数，$`\lambda=1`$。未选位置沿用普通采样词上的反向 KL 代理形式，选中位置用六事件正向 KL 替换它。

```math
\begin{aligned}
\ell_t^{\rm ord}
 &=\mathrm{sg}\!\left[\log\frac{s_t(y_t)}{p_t(y_t)}\right]\log s_t(y_t),\\
\ell_t^{\rm vis}
 &=\sum_{e\in\mathcal A_t}\widetilde p_t(e)\log
       \frac{\widetilde p_t(e)}{s_t(e)},\\
L&=\frac1Z\sum_{x,y,t}
 \left[(1-m_t)\ell_t^{\rm ord}+\lambda m_t\ell_t^{\rm vis}\right].
\end{aligned}
```

对独立保留的词 $`j`$ 求导，目标项的导数为 $`s_t(j)-\widetilde p_t(j)`$。可从 softmax 的对数导数 $`\mathbf 1[u=j]-s_t(j)`$ 和各事件目标和为 1 得出。手算某替代词学生给 0.10、教师给 0.40，梯度为 −0.30，下降一步就提高该词 logit。尾桶内只得到总质量监督，桶内优先级保留局限。

```text
每个样本采初始学生回复 1 次 → 教师正常、重读各前向一次
词汇过滤 → 以生成词的变化决定预算 → 按全分布 TV 筛位置
缓存正常教师采样词 logp 与选中位置六事件目标 → 卸载教师
复用缓存训练学生 3 轮 → 推理只部署学生
```

**数据和成本。** Geometry3K 训练 2,101 输入，蒸馏不读取参考答案。约 558 万缓存回复词元，123,042 位置启用重定向，占 2.20%，紧凑缓存小于 30 MB。学生全参 AdamW，全局 batch 16、峰值学习率 $`10^{-6}`$。8B 教师完整计时 10.10 H20 GPU 小时，其中离线学生更新 0.68。在线 VA-OPD 每轮同题 4 采样为 115.74，改为每轮 1 采样仍为 49.23。比较应包含造缓存和不同在线 rollout 数。[附录计时](https://arxiv.org/pdf/2612.21623v1#page=13)

![十项结果与受控蒸馏组件消融](assets/r3-main.png)

图源为原文表 1–2。avg@8 是八次生成的平均准确率，和「八次任一次答对」不同。基础 54.9，VA-OPD 与 Lightning OPD 57.2，完整方法 60.1，OCRBench 与 DistiLLM-2 持平。五项数学均分从只复用轨迹的 52.7 升到 55.1。消融使用同样缓存及训练预算，有助于辨别「选哪里」与「改成什么」的贡献。[原论文第 6 页](https://arxiv.org/pdf/2612.21623v1#page=6)

![训练时间与准确率](assets/r3-cost.png)

图源为原文图 4。横轴为端到端训练 GPU 小时，条内可区分生成、教师打分与更新。结果来自几何训练集和三个教师规模，扩到开放式长文任务需确认词汇过滤、教师 KV 干预与初始轨迹覆盖。可先用作者测试核对六事件概率和为一及梯度方向，再跑同输入同温度的在线基线。[原论文第 7 页](https://arxiv.org/pdf/2612.21623v1#page=7)

<a name="paper-pscd"></a>

### 2. Patch-Shuffle Counterfactual Distillation for Visual Reasoning

2026-12-12 · arXiv:2612.19506 · Qwen3.5-4B/9B，各用初始模型副本当冻结教师。作者项目可访问，代码按钮标记即将公开。[论文](https://arxiv.org/abs/2612.19506) · [作者项目](https://itsqyh.github.io/pscd/)

**设计干预。** 学生看完整图，自己生成 $`y`$。教师对同一个语言前缀看两种证据图 $`c,c^\pi`$。$`c`$ 是包含答案依据的局部图，$`c_i^\pi=c_{\pi(i)}`$ 是对规则网格做固定随机置换。4B/9B 主实验采用 $`16\times16`$，512 像素图的块边长 32。局部色彩和纹理在块内保留，同时扰动相邻位置和属性绑定。块边切过物体、打乱制造拼接缝，均可能产生空间之外的影响。

![同一学生前缀上的两路教师和词元目标](assets/pscd-method.png)

图源为原文图 2。从左到右读完整图学生轨迹、教师完整裁图和乱序裁图、方向一致筛选和蒸馏损失。两份裁图用于训练打分，部署只看整图。[原论文第 3 页](https://arxiv.org/pdf/2612.19506v1#page=3)

**学生锚定概率目标。** 在同一前缀，$`p_S,p_c,p_\pi`$ 分别为学生、正常教师、乱序教师的分布。所有分布投到学生 top-100 加尾桶的共同支持 $`\mathcal V_t`$。$`\mathrm{ctr}`$ 表示减共享支持上 log-ratio 的算术均值。$`o(v)`$ 是恢复空间顺序对词 $`v`$ 的作用，$`r(v)`$ 是教师对学生给该词的纠正。只有两符号同向才将 $`o(v)`$ 加到学生 logit，裁剪幅度 $`\kappa=2`$。

```math
\begin{aligned}
 o(v)&=\mathrm{ctr}\left(\log\frac{p_c(v)}{p_\pi(v)}\right),\quad
 r(v)=\mathrm{ctr}\left(\log\frac{p_c(v)}{p_S(v)}\right),\\
 b(v)&=\mathbf 1[o(v)r(v)>0]\ \mathrm{clip}(o(v),-\kappa,\kappa),\\
 q(v)&=\frac{p_S(v)e^{b(v)}}{\sum_{w\in\mathcal V_t}p_S(w)e^{b(w)}}.
\end{aligned}
```

手算两候选「左」「右」，学生 0.4/0.6，正常教师 0.8/0.2，乱序教师 0.5/0.5。两组中心化变化对左均为正、对右均为负。$`o_{\rm left}=\log 2`$、$`o_{\rm right}=-\log 2`$。形成的权重是 0.8、0.3，归一后约 0.727、0.273。若某词恢复顺序反而将其推离教师对学生的纠正方向，它在重新归一化之前保留原相对权重。

**JSD 两个项。** $`\mathrm{JS}(a,b)`$ 为 Jensen–Shannon 散度，$`h=(a+b)/2`$ 是其混合分布。$`\mathcal T`$ 是有效回复位，$`q_t`$ 为倾斜目标，$`\eta=0.1`$，$`\mathrm{sg}`$ 冻结目标端。第二项传递完整裁图中的细节，而第一项集中于有方向支持的布局差异。

```math
\begin{aligned}
\mathrm{JS}(a,b)&=\tfrac12 D_{\rm KL}(a\|h)+\tfrac12D_{\rm KL}(b\|h),\\
L&=\frac1{|\mathcal T|}\sum_{t\in\mathcal T}
 \left[\mathrm{JS}(\mathrm{sg}(q_t),p_{S,t})
      +\eta\mathrm{JS}(\mathrm{sg}(p_{c,t}),p_{S,t})\right].
\end{aligned}
```

```text
构造合成问答及证据框 → 教师读取原裁图和固定乱序裁图
当前学生从整图采 8 条 → 在同一语言前缀取三路分布
聚合学生 top-100 与尾桶 → 中心化、方向掩码和限幅
在助手回复上优化两项 JSD → 部署学生单路生成
```

**实验和成本。** 跟随 Vision-OPD 的 6,241 条合成视觉 QA，作者报告和测试无交集。每题 8 条在线 rollout，batch 96，八张 AMD MI355X。4B/9B 学习率分别 $`2\times10^{-6}`$、$`5\times10^{-7}`$。正文未给完整训练 GPU 小时；统一原图推理说明避免两次教师推理成本，但训练仍有两种教师视图。

![空间和组合能力主表](assets/pscd-main.png)

图源为原文表 1。Qwen3.5 系列值是三种子均值。4B 的空间 77.26，相对最强同尺度 V-Zero 76.08；组合 65.32，相对同尺度基座 59.39，Vision-OPD 为 57.05。DA-2K 与 SugarCrepe++ 有单项例外。9B 对应 78.02、64.06。同一尺度、数据和任务比外部模型更适合归因。[原论文第 5 页](https://arxiv.org/pdf/2612.19506v1#page=5)

细粒度评估另用官方 Vision-OPD 流程与 GPT-OSS-120B judge。4B 六项均分 78.92，基座 70.85。两种规模结果不单调，PSCD-9B 的该均分为 78.76。 [原论文第 6 页](https://arxiv.org/pdf/2612.19506v1#page=6)

![负视图与组件消融](assets/pscd-ablation.png)

图源为原文图 4–5。上图只切换教师负视图，下图各点是空间、组合的平均分，箭头指向完整方法。打乱相对次强负视图分别高 2.15 和 3.86 点。4B 证据依赖标注裁图，复现应固定同裁图、同初始化和采样，增加等网格但保持顺序的对照，区分块边缘与空间改变。代码未公开部分尤其需要核对中心化范围和尾桶概率。[原论文第 7 页](https://arxiv.org/pdf/2612.19506v1#page=7)

<a name="paper-spiro"></a>

### 3. Probe-Guided Reinforcement Learning for Vision-Language Models

2026-12-12 · arXiv:2612.20130 · Qwen2.5-VL-3B/7B、LLaVA-1.5-7B/13B、Gemma 4 12B。作者仓库已核实有训练配置和数据分割，项目另链权重集合。[论文](https://arxiv.org/abs/2612.20130) · [作者项目](https://vishnusathwikreddy.github.io/SPIRO/) · [代码](https://github.com/vishnusathwikreddy/SPIRO) · [权重入口](https://huggingface.co/collections/sathwikreddy0400/spiro-6b1719fd1aeab07e4ac87126)

**把一次性标签编进模型的探针。** 在 1,000 张 COCO 图上冻住基座，每图采八条详细图像说明。GPT-5.1 给与视觉明确矛盾的文字片段做离线标注，COCO 物体真值给首次提及的类别标在图/不在图。将说明分成不重叠的五 token 片段 $`s`$，取总层数 $`L`$ 的 $`\lfloor3L/4\rfloor`$ 层平均隐藏状态，训练三个 MLP 预测首次物体声明 $`p_c(s)`$、物体缺席 $`p_o(s)`$、一般幻觉 $`p_h(s)`$。二元交叉熵分别优化头，图像级留出 10% 做 Platt 校准。主干保持冻结，探针看到的表征在 RL 时不会随策略更新而漂移。

![离线探针和同图等长 GRPO](assets/spiro-method.png)

图源为原文图 2。左侧 8,000 个离线 rollout 用于探针监督，右侧换一批无标签图产生 GRPO rollout。外部评审在造探针时使用，在线奖励由冻结基座和探针给出。[原论文第 3 页](https://arxiv.org/pdf/2612.20130v1#page=3)

**奖励和等长基线。** $`\mathcal S(y)`$ 是回复 $`y`$ 的片段集合。$`\tau`$ 控制相信首次声明的阈值，$`\theta_o`$ 是物体缺席的分界，$`\tau_r`$ 是幻觉阈值，$`\lambda`$ 是处罚强度。3B/7B 的 Qwen 用 $`\tau=\tau_r=0.35,\theta_o=0.3,\lambda=0.1`$。用 $`[a]_+=\max(0,a)`$ 写成

```math
R(y)=\sum_{s\in\mathcal S(y)}[p_c(s)-\tau]_+(\theta_o-p_o(s))
 -\lambda\sum_{s\in\mathcal S(y)}[p_h(s)-\tau_r]_+.
```

手算片段 $`p_c=.85,p_o=.10,p_h=.15`$ 得 $`0.5\times0.2=0.10`$。同样的首次声明若 $`p_o=.7,p_h=.6`$，则贡献 $`-0.20-0.025=-0.225`$。首次出现才计物体奖励，使重复说同类物体不容易得额外分。幻觉检测的边界依赖离线评审阈值与覆盖。

当说明 $`j`$ 有 $`n_j`$ 片段，用 $`m_j=\min(n_j,\max_{i\ne j}n_i)`$ 确定可匹配长度，$`C_j=\{i\ne j\mid n_i\ge m_j\}`$ 是可比较候选。$`y[:m]`$ 是前 $`m`$ 个片段。

```math
r_j=R(y_j[:m_j])-\frac1{|C_j|}\sum_{i\in C_j}R(y_i[:m_j]).
```

若两条比较到 10 段，得分分别是 0.24 和 0.10，则前者差值为 0.14。训练再把同图 $`r_j`$ 做组归一，送入 GRPO 的概率比裁剪和参考 KL。截到同长度只消除一类偏差，声明类型、位置线索或探索行为仍可影响奖励。

```text
冻结基座对 1,000 张 COCO 各生成 8 条 → 标注与片段对齐
训练并校准 3 个 MLP → 固定基座和探针
对无标签 RL 图采候选 → 冻结模型打分 → 对齐片段长度
计算同图相对奖励 → GRPO 更新语言层 LoRA
```

**训练和评估。** MLP 512/256/128、AdamW $`10^{-3}`$、三轮。RL 1,200 张图与 probe 训练分离，300 步，每步四张图各八条，LoRA rank 16、alpha 32、dropout .05，语言 Q/K/V/O，视觉塔冻结。学习率 $`2\times10^{-5}`$、KL .04、DAPO 按批有效 token 聚合。3B 单 RTX 6000 Ada 48 GB 约 2 小时 16 分，外部标签和生成训练资料成本另计。3B 的物体探针 AUROC .93，对用一般幻觉头识别缺席物体的 .66；评估仍需与位置基线一同看。[附录训练细节](https://arxiv.org/pdf/2612.20130v1#page=13)

![COCO 全长与等长主结果](assets/spiro-main.png)

图源为原文表 1。全长列按输出原长度评分，等长列把训练版与基座裁到可比长度。对 Qwen2.5-VL-3B，作者附录报告等长时评审错误变化约 −0.61/条、物体召回 −1.3 点、主要物体召回 +0.2 点。一般错误下降和所有物体覆盖改善要分别看。CHAIR 只覆盖 COCO 物体词表，标注之外的细节由人工/评审对照更适合核验。[原论文第 6 页](https://arxiv.org/pdf/2612.20130v1#page=6) · [等长明细](https://arxiv.org/pdf/2612.20130v1#page=22)

![冻结 COCO 探针的域外训练表](assets/spiro-transfer.png)

图源为原文表 2。左边域外目标用 COCO 探针奖，右边 COCO RL-test 检查迁移。训练只替换到 1,200 张 DOCCI 或 Open Images 图，域外对应测试各 300 张。论文摘要的 42.59% 和 41.14% 是其所报的域外降低，不能当作每个基座的相同增幅。复现应保留同图同长度、每类错误、正确对象覆盖与区分对含糊措辞的评审，避免只把模型训得更短。[原论文第 7 页](https://arxiv.org/pdf/2612.20130v1#page=7)

<a name="paper-seek"></a>

### 4. Look Before You Answer: Active Evidence Seeking for Multi-Video, Multi-Stream Reasoning

2026-12-12 · arXiv:2612.20142 · 重点看 Qwen3-VL-8B，对比 Qwen3-VL-32B、Qwen3.8-27B。未独立核实专项仓库或权重下载。本文是多视频证据工具代理训练。[论文](https://arxiv.org/abs/2612.20142)

**动作空间和监督。** HayStream 由 22 个公共数据来源构建，题目可要求跨视频、跨摄像头或跨模态查证。974 道正式测试题在 100/300/400/1,000 帧干扰规模上评估，训练有 7,618 条经真实工具执行的示范、10,576 道 RL 题（运行可重复抽到同题）。代理先读最多 120 张定位缩略图，提计划，调用 LOOK(video, stream, interval)，验证回传帧或终止。单次最多 16 帧，总共最多八次成功调用、12 次尝试，最多 128 回传帧。答案生成与证据访问都需要测量，联合分为逐题正确性乘逐题证据召回再平均。

![Evi-Seeker 三阶段训练和逐次修正](assets/seek-method.png)

图源为原文图 3。上方是 SFT、证据奖励强化学习及拒绝采样微调。下方示例逐次打开对应视频和流，前两次未给目标证据后调整，再答复。[原论文第 5 页](https://arxiv.org/pdf/2612.20142v1#page=5)

**先学语法，再学取证。** SFT 用 $`L=.5L_{\rm ans}+.4L_{\rm tool}+.1L_{\rm plan}`$，三个 $`L`$ 是答案、工具和计划目标 token 的 CE。RL 中，$`S_k`$ 是到第 $`k`$ 个调用看到的参考帧集合，$`C_k=\mathrm{Cov}(S_k)`$ 是平滑后的组证据覆盖。ANY 组任一个命中算完成，ALL 组计已获取比例，跨组用平滑调和平均。$`h_k`$ 是第 $`k`$ 次工具后历史，$`h^-_k`$ 将该次图像替换成占位，$`E_\phi(y^\star\mid h)`$ 是冻结 32B critic 在真值答案上的分字段平均 CE。

```math
\begin{aligned}
r_k^{\rm cov}&=C_k-C_{k-1},\\
r_k^{\rm info}&=\tanh\!\left(
 \frac{E_\phi(y^\star\mid h_k^-)-E_\phi(y^\star\mid h_k)}{\eta}\right),\\
R&=\sum_k(\lambda_1r_k^{\rm cov}+\lambda_2r_k^{\rm info}-\rho_k)+\Pi\\
 &\quad+C_K\bigl[\mu_1 f(\widehat y,y^\star)
                +\mu_2e^{-E_\phi(y^\star\mid h_K)}\bigr].
\end{aligned}
```

$`K`$ 是最终调用数，$`\eta`$ 调节 tanh 斜率，$`\lambda_1,\lambda_2,\mu_1,\mu_2`$ 为固定权重，附录给 $`(\lambda_1,\lambda_2)=(0.45,0.20),\eta=2`$，$`(\mu_1,\mu_2)=(1.2,0.2)`$。$`\Pi`$ 给正确流且时间足够近的调用小额信用。$`\rho_k`$ 为基础及无收益或非法调用的成本。$`f`$ 是答案核验，分类用精确判定，代码集可用 F1，计数按相对误差衰减。手算两项 ALL 的组完成度为 1 和 0。先用 $`\epsilon=0.05`$ 平滑成 1 和 .05，调和均值约 .09524，重新映射到 $`[0,1]`$ 后覆盖仅约 0.0476。两组各 .5 则覆盖正好 .5。此设计让只打开一组证据的捷径收益低。

**按调用分配优势。** $`R_{i,k}`$ 是第 $`i`$ 条轨迹自第 $`k`$ 步起至终止的回报，$`G=8`$、$`\sigma`$ 为同题回报尺度。按原文相同调用序号归因，缺失步骤以零计，最终答案只与其他答案比较。$`A_{i,k}`$ 给该步骤生成的 token，概率比以实际 rollout 版本为分母，裁剪区间 $`[.8,1.2]`$，参考 KL 权重 .02。

```math
 A_{i,k}=\frac{R_{i,k}-(G-1)^{-1}\sum_{j\ne i}R_{j,k}}{\sigma}.
```

这种分配比整轨迹同一优势更贴近「哪次找对了」，不同轨迹的第二次调用仍可能处在完全不同的状态。最终 RFT 只收答对、全调用合法且覆盖至少 .8 的首条成功轨迹，8B 版得 4,142 条，在代理输出上再次做 CE。

```text
执行示范 LOOK 并保存工具返回 → 角色加权 SFT
每题采八条 → 用参考帧、冻结 critic 和工具代价计算逐步回报
同问题同调用号形成优势 → 裁剪策略梯度与参考 KL
筛有效成功轨迹 → RFT → 评答对、召回及联合分
```

**成本和结果。** 8B 语言线性层 LoRA rank 16、alpha 32，SFT 一轮 batch 8、$`10^{-4}`$；GRPO $`10^{-6}`$、417 步，RFT 学习率 $`5\times10^{-7}`$、518 步。Wall clock SFT 30.4 h、GRPO 55.1 h、RFT 1.6 h，分别按文中 2/6/2 张 B200 配置对应约 395 GPU 小时（不含示范生成，按占用卡数计）。训练采用单固定种子，论文区间基于测试题。训练和评估的每步帧上限有差别，实际公平比较需对齐。[附录训练协议](https://arxiv.org/pdf/2612.20142v1#page=20)

![HayStream 与跨视频基准](assets/seek-main.png)

图源为原文表 1–2。候选 300 帧时 8B 版 A=22.6、R=94.1、联合指标 22.0。候选 1,000 帧时同基座从联合 0.4 到 20.6，27B 从 14.9 到 60.5。联合指标为逐题乘积平均。一次性答题基线按它引用的证据计召回，代理按工具取到的证据计召回；答题准确率可单独对比。更多取证使 recall 很高，8B 的答案正确率仍限制总分。[原论文第 7 页](https://arxiv.org/pdf/2612.20142v1#page=7)

![逐阶段和奖励项消融](assets/seek-ablation.png)

图源为原文表 5。8B 暂不训练、只给 skim 和工具，联合分 2.1→9.8。加入 SFT 为 20.1，GRPO 21.4，RFT 22.0。完整管线去证据奖励后 9.6，去逐步优势 18.9。复现优先固定同帧数和评分，检查重试、读取错误流、已经打开重复帧，以及只改变「证据被获取」定义的敏感性。[原论文第 8 页](https://arxiv.org/pdf/2612.20142v1#page=8)

<a name="paper-audit"></a>

### 5. Watching More or Saying Less? Auditing a Counterfactual Reward for Video-Language RL

2026-12-06 · arXiv:2612.19131 · Qwen2.5-VL-3B LoRA。作者承诺公布代码与原始评估输出，本次未核实公开仓库。论文是带真实训练的消融研究，关注视频依赖与奖励投机。[论文](https://arxiv.org/abs/2612.19131)

**任务和反事实。** Overcooked 视频每段 10 秒、2 fps。模型给至多 12 条含时间、玩家、类型和文本的动作声明。游戏日志给真值，声明与时间在两秒内的同类同玩家事件做一对一匹配。距离 ≤0.5 秒给满分，随后线性降到两秒的零。设 $`C`$ 为匹配信用之和，$`n_A,n_E`$ 分别为输出声明与真实事件数，则 $`P=C/n_A,\ R=C/n_E`$，调和均值在分母正时可化为 $`F_1=2C/(n_A+n_E)`$。这条式子说明删去一条没匹配的声明也会提高 F1。测试还需避免不写具体玩家却匹配单人事件，论文报告两组使用修过的相同匹配器。

```math
r_{\rm gain}(A)=F_1(A,E)-\frac13\bigl[
  \overline F_1(A^{\rm time},E)+\overline F_1(A,E^{\rm other})
   +F_1(A^{\rm swap},E)\bigr].
```

$`A`$ 为当前声明，$`E`$ 为真实事件。$`A^{\rm time}`$ 将各声明时间随机重抽 8 次，$`E^{\rm other}`$ 来自同场景布局其他游戏，最多四段，$`A^{\rm swap}`$ 交换两玩家。上划线是多次平均，每片段固定反事实随机数，避免同片段候选遇到不同扣分环境。对照得 $`r_{\rm plain}=F_1(A,E)`$。手算真值 0.60、三种反事实 0.20、0.30、0.10，最终奖励 0.40。若真实信用不变而删去一条只在反事实中碰巧命中的声明，奖励也能升高。这条机制在设计时就应单列检查。

**训练和对齐协议。** Qwen2.5-VL-3B LoRA rank 16、alpha 32。合成游戏来自五种布局，脚本代理的移动和停顿按人类训练划分的统计。在 5,400 个合成视频一轮 SFT，675 步，学习率 $`10^{-4}`$。从每个种子的同一 SFT 起点分别用两种奖励做 GRPO，100 步，每步两个片段各八答案，学习率 $`2\times10^{-5}`$、KL .02、最多 400 新词元。单次可装入一张 24 GB GPU，未披露型号和墙钟。结果汇总五个训练种子，在 36 场真实人类游戏的 120 片段、合成留出和人类 pilot 评估。三种等长剪法在每同片段同种子两轨迹上用相同数量 $`k=\min(n_1,n_2)`$，随机取、按类别稳定性选、按其他种子一致性选。三种均不使用本片段真值。

```text
从游戏日志构造 SFT 声明 → 为每个训练种子保存共享 SFT 起点
随机改时间、换日志、换玩家 → 分别按 F1 与反事实扣分做同预算 GRPO
汇报原长 F1、精确率、召回率、Swap 和声明数
每片段拉齐声明数并重打分 → 同时报游戏 bootstrap 与配对种子检验
```

![原长输出的 Overcooked 结果](assets/audit-main.png)

图源为原文表 1。人类测试上 plain/gain 分别 F1 0.567/0.561、精确率 0.668/0.690、召回 0.518/0.494、Swap 0.251/0.213，平均声明 10.1/9.1。Swap 本来就是被扣的一项。不同任务输出数量变化会同时改动可命中机会与分母。[原论文第 3 页](https://arxiv.org/pdf/2612.19131v1#page=3)

![按声明数匹配前后的种子与指标](assets/audit-matched.png)

图源为原文图 1 和表 2。图中每点一训练种子，横向分原输出和三种等长剪法，纵轴是处理组减对照的 Swap F1。人类测试 −0.038 在匹配后为 −0.020、−0.019、−0.016；整体相对差缩小 47% 至 72%。同一实验的 gain 指标在人类测试按游戏取 bootstrap 为 [+0.007,+0.032]，按五种子配对 $`p\approx0.14`$。两种区间回答不同问题，五种子也不足以判定小效应等于零。[原论文第 4 页](https://arxiv.org/pdf/2612.19131v1#page=4)

![只允许一个时间区间时的迁移评估](assets/audit-transfer.png)

图源为原文表 3。Charades-STA 用 $`\mathrm{IoU}`$ 或 $`\mathrm{IoU}-\max(\mathrm{IoU}_{\rm other\,video},\mathrm{IoU}_{\rm other\,action})`$。IoU 为预测区间与真值交集长除以并集长。两组从同 SFT 出发各三种子，100 步。R1@0.5 是唯一预测达到 0.5 IoU 的比例，plain 0.622，gain 0.601，配对种子 $`p=0.31`$。最后一列所有帧置空，两种强化学习均高于 SFT。该任务天然只有一个输出，无从删声明，仍应检查文本先验和时间位置偏差。复现可以先写一个匹配器测试，用同玩家、交换玩家、全部空帧和相同数量声明检验相同起点与评估协议。论文只有两任务，剩余的视觉依赖差异需要更强外部检验。[原论文第 5 页](https://arxiv.org/pdf/2612.19131v1#page=5)

## 按问题选精读

| 想解决的问题 | 对应精读 |
| --- | --- |
| 怎样减少视觉蒸馏反复生成的训练成本 | [R³-OPD](#paper-r3) |
| 怎样用视觉反事实提取空间关系监督 | [PSCD](#paper-pscd) |
| 怎样把隐藏状态训练成局部奖励 | [SPIRO](#paper-spiro) |
| 怎样训练代理主动翻找跨视频证据 | [Evi-Seeker](#paper-seek) |
| 怎样审计奖励收益是否来自缩短输出 | [奖励审计](#paper-audit) |

## 入门资料

- 手算正向 KL 让教师抬高替代词的概率，再看 on-policy 前缀怎样取得。[PyTorch 蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [On-Policy Distillation 原论文](https://arxiv.org/abs/2306.13649)
- 从证据裁图与组优势入门，理解视觉干预和策略更新的不同角色。[Qwen3-VL 官方仓库](https://github.com/QwenLM/Qwen3-VL) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 用一次冻结特征给物体存在概率做校准，再计算代理的工具动作和回答损失。[scikit-learn 概率校准](https://scikit-learn.org/stable/modules/calibration.html) · [TRL SFT 文档](https://huggingface.co/docs/trl/sft_trainer)
- 将测试片段的抽样变化和训练种子的变化分别估计，再读两种区间。[SciPy 配对 t 检验](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) · [SciPy bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

[来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-16/manifest.json) · [原图来源与文件核验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-16/assets/SOURCES.md)
