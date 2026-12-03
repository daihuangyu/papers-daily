# OPD 与 OPSD 论文精读｜2026-12-03

## 先读这五篇

**1. OPSE｜自己出题、自己写提示。** 现成题库未必能指出模型此刻最容易漏掉的解题思路。作者让模型同时出题和写提示，只给教师看提示。先用有提示和无提示的多次作答做投票，考察提示能否让同一个热门答案更稳定，再把更能改变中途思路的提示奖励给出题模型。真正训练学生前，还会筛掉开头就让师生思路严重分道的题。做完一轮，进步后的学生可以再当出题人。[读精读](#paper-opse)

**2. SSA｜答对时，给学生的原解法留余地。** 强老师可能嫌弃学生某一步的措辞或路径，即使那条路径最终做对了。SSA 先用答案验证器找出学生已做对的作答，再定位老师比学生更不看好的词。分歧越大，就越明显地减弱老师对这个词的压制。学生答错的作答和老师本来就支持的词，仍照常学习。[读精读](#paper-ssa)

**3. AdaOPD｜挑适合学生的历史，再判断当前动作教到哪。** 工具智能体每次从零跑环境很贵，用教师的历史可以省掉前几轮，却容易让学生练到自己难以到达的场景。作者先提高学生也可能走到的记录的抽中概率。学生从抽中的记录继续写一个动作，作者再根据它已写的部分是否仍像教师能理解的路线，调整后续监督力度。这样每条训练样本只要生成当前动作。[读精读](#paper-ada)

**4. ANCHOR｜把工具手册压缩成能即插即用的缓存。** 长手册会占上下文。作者先把一小段原文汇成一个缓存槽，用这些槽练习还原手册。接着让带压缩缓存的学生真的生成调用，让读完整手册的同一模型逐词打分，同时用标准工具调用纠偏。第二阶段还会继续练少量手册还原，避免学会调用以后把参数名和操作步骤忘掉。[读精读](#paper-anchor)

**5. 未核验题解｜错题解还能指导学生吗。** 作者为相同的数学题配上强模型的正确和错误解法，比较两种用法。一种直接要求学生原样模仿，另一种只把解法给老师当参考，让学生自己写、老师在同一段草稿上给词级建议。然后再换成另一份正确解法、改掉最后答案或拿来别题解法，看建议究竟变在哪些位置。[读精读](#paper-verified)

检索时间窗为北京时间 2026-11-03 至 2026-12-03 09:15。arXiv 官方查询返回 168 条记录，77 条命中既有历史。另核对分类公告和原文，选择五篇 OPD / OPSD 是主要研究问题的未收录论文。下文区分首次公开公告与 v1 提交时间；算例和推导均明确标注。

<a name="paper-opse"></a>
## 1. OPSE｜零外部题库的在线自蒸馏

**来源。** [Zero-Data On-Policy Self-Evolution of Large Language Models](https://arxiv.org/abs/2612.00577) 在 12 月 2 日列入 cs.AI 新投稿。v1 提交于 11 月 30 日 23:58 UTC，北京时间 12 月 1 日 07:58。[v1 PDF](https://arxiv.org/pdf/2612.00577v1) · [作者代码](https://github.com/GasolSun36/OPSE)

### 问题与方法

OPSD 需要只给教师看的有用信息。OPSE 让同一轮的起点模型扮演出题人、教师和学生。出题器写自足问题以及不直接给答案的提示；教师冻结在轮初，通过不同提示得到两套分布；学生只看题并更新。作者用答案投票来筛掉改变现有共识的提示，避免仅靠两分布差异奖励任意扰动。蒸馏前则偏好提示和学生在开头仍相容的样本。

![原文 OPSE Figure 2](assets/opse-fig2.png)

**原文 Figure 2（第 2 页）。** 上排是出题者训练、建库筛选、学生蒸馏和跨轮更新。左下两路分别是无提示、有提示投票和在学生轨迹上比较两套预测；右下重复比较同一段前缀，区分训练前的样本排序和训练时的逐词损失。该图是流程，不表示实验成绩。[原图](https://arxiv.org/pdf/2612.00577v1#page=2)

### 奖励、选题与损失

设 $`x`$ 是问题，$`c`$ 是提示，$`y_{\lt t}`$ 是学生前缀。$`p_t^S,p_t^T`$ 分别为轮初冻结模型在无提示、有提示两种条件下的预测，其中 $`T`$ 看到提示。记 $`U_t=\mathrm{Top}_m(p_t^S)\cup\mathrm{Top}_m(p_t^T)`$，$`m=16`$，$`\tilde p(v)=p(v)/\sum_{u\in U_t}p(u)`$。论文先测速差，再对作答求平均。

```math
\begin{aligned}
\delta_t&=\sum_{v\in U_t}\tilde p_t^T(v)\log\frac{\tilde p_t^T(v)}{\tilde p_t^S(v)},&
\bar\delta_n&=\frac1n\sum_{t=1}^{n}\delta_t,\\
D(x,c)&=\frac1{|Y|}\sum_{y\in Y}\bar\delta_{|y|}(x,c;y),&
D_L(x,c)&=\frac1{|E|}\sum_{z\in E}\bar\delta_{|z|}(x,c;z).
\end{aligned}
```

$`v,u`$ 是词表元素。分子是教师给该词的份额，分母是学生份额；按教师概率加权。$`Y`$ 取最先完成且至少 10 token 的至多四条学生完整作答。$`E`$ 是至多四条截到 512 token、保留至少两词的学生前缀。出题阶段希望 $`D`$ 大；从固定题库挑训练样本时按 $`D_L`$ 升序取约 20%。最小化固定数量样本分数的总和可直接排序，因为用任一较小分替换较大分会降低总和。

给两种提示各采 $`k=10`$ 条。$`c_S(a),c_T(a)`$ 是按符号等价归并后答案 $`a`$ 的计数，$`n_S,n_T`$ 是完成数，$`\hat a_S,\hat a_T`$ 是众数，可低于半数。$`s_j=c_j(\hat a_j)/n_j`$ 为对应占比；教师平票优先无提示侧票数更高的答案。$`g_s=\mathbf1[c_S(\hat a_S)\ge2]\mathbf1[s_T>s_S]`$ 要求至少两份共识且占比上升；$`g_a=\mathbf1[c_S(\hat a_T)=c_S(\hat a_S)\ge1]`$ 要求不换众数，允许并列。

```math
R=v_{\rm ok}\,g_{\rm fin}\,g_s\,g_a\,D\,
 \max(0,1-\lambda\,\mathrm{share})\,(1-\mathrm{nov}).
```

$`v_{\rm ok}`$ 检查生成完成、题和提示格式、长度及不直接报答案，$`g_{\rm fin}=\mathbf1[\min(n_S,n_T)\ge 0.8k]`$ 限制截断。$`\mathrm{share}`$ 是当前评分组内同语义簇的比例，$`\mathrm{nov}`$ 是最近 256 道有效题里嵌入余弦超过门槛的比例，$`\lambda=1`$。归一化奖励 $`A_i=(R_i-\mathrm{mean}(R))/(\mathrm{std}(R)+\epsilon_A)`$ 在同组内得到。出题器用 GRPO 最大化 $`\mathbb E[\min(\rho A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A)-\beta\hat d+\alpha H]`$。$`\rho`$ 是出题器新旧策略对同一生成 token 的概率比，$`\epsilon=0.2`$，$`\hat d`$ 是对轮初策略的低方差 KL 估计，$`\beta=0.02`$，$`H`$ 为预测熵，$`\alpha=0.01`$。取最小值限制正优势时过度抬概率、负优势时过度压概率。

学生损失另用教师 top-100 和一个尾桶。$`K_t`$ 是 top-100，$`q^T,q^S`$ 在该集合上保留原概率，桶 $`\perp`$ 收集集合外的全部质量。$`\theta`$ 是学生当前参数，仅学生接收梯度。

```math
\begin{aligned}
\ell_t(\theta)&=\sum_{b\in K_t\cup\{\perp\}}
\min\!\left(0.05,\ q^T_t(b)\log\frac{q^T_t(b)}{q^S_{\theta,t}(b)}\right),\\
L_{\rm OPSD}&=\mathbb E_{(x,c),\,y\sim\pi_\theta(\cdot\mid x)}
  \left[\frac1{|y|}\sum_t\ell_t(\theta)\right].
\end{aligned}
```

固定教师时，未裁剪 KL 等于软交叉熵加教师熵的负值；因此对学生 logit 的梯度为 $`q^S-q^T`$（桶分布这一层）。分项裁剪只截大正项，保留负项，和可能小于零。正文写有截断到 2 的逐词重要性权，作者仓库说明报告运行缺 rollout log-prob，实际未让权重进入损失。仓库还记录出题奖励实际用逐词 $`\delta_t\omega_t`$（$`\omega_t`$ 是落在学生 top-16 上的教师原始概率质量），前缀筛选仍只用 $`\delta_t`$；复现时需同时保存论文公式和代码行为。[作者实现差异](https://github.com/GasolSun36/OPSE/blob/23bc6a279ccbfc9b086e7bcf583b1cc722d92c2e/docs/DEVIATIONS.md)

**本文算例。** 无提示侧 4/10 选 12，有提示侧 7/10 选 12，两个共识门都开。如果正负都完成、$`D=0.20`$、同簇占 $`2/8`$、历史近似占 $`0.10`$，奖励为 $`0.20(0.75)(0.90)=0.135`$。若提示使 7/10 转去选非学生众数 18，则共识保持门关闭，奖励为零。即便奖励大，题库筛选仍可能因前 512 词分歧过大淘汰此题。

### 实现、数据和成本

```text
从当前 checkpoint 初始化出题器、学生和冻结教师
训练出题器 30 步：采题和提示、两路投票、计算共识奖励和 GRPO
采约 4.8 万组，规则过滤、嵌入近重复和 Jaccard 去重，留约 8000 组
按四条短前缀的 KL 升序选约 1600 组
批次内学生独立生成 8 条，教师在同一前缀读提示打分
对学生做 200 步 OPSD；用 AMC23 选轮末起点；推理只给题
```

论文使用 Qwen3-4B-Instruct-2507、OLMo-3-7B-Instruct 和 Ministral-3-8B-Instruct-2512。题和提示均由模型写，Qwen3-Embedding-4B 做去重与多样性。题库用余弦 0.95、词集 Jaccard 0.7，并剔除证明、多问和不自足文本。合成训练每步 8 组各 8 次，学生 AdamW 学习率 $`10^{-6}`$，最多 16384 回复 token。Figure 9 的算力对齐点估算 Qwen 4B 共 $`11.9\times10^{18}`$ FLOPs，其中约 31% 用于造题和筛选。生成和评分按每词 $`2P`$、训练按 $`6P`$ 估算，$`P`$ 为参数数。这是计算量估算；整轮实测 GPU 小时未给出完整拆账。

### 实验、消融和复现边界

![原文 OPSE Table 1](assets/opse-table1.png)

**原文 Table 1（第 6 页）。** Qwen 4B 四集均值 55.7→59.0，G-Zero 56.0、R-Zero 55.3，DeepMath OPSD 55.6；另外两基座从 48.6→50.1 和 +2.2 点。三随机种子分别用 16 次作答算均值，AMC23 参与选 checkpoint，另外三套才是独立测试。OLMo 的 HMMT25 有 G-Zero 更高的反例。[原表](https://arxiv.org/pdf/2612.00577v1#page=6)

![原文 OPSE Figure 5](assets/opse-fig5.png)

**原文 Figure 5（第 7 页）。** 左列读样本位于哪个 KL 百分位，右列读 AMC23 所选 checkpoint 的四集均分。全长低 KL 59.6、全长高 KL 57.9，随机 56.7，短前缀低 KL 59.0，各组均取题库的 20%。Qwen 4B 教师提示消融与奖励门消融见同页 Figure 4、Table 2；例如去增强门均值 58.2，对完整 59.0。三轮后同基座 62.6，未证明可无限迭代。[原图与消融](https://arxiv.org/pdf/2612.00577v1#page=7) · [跨轮结果](https://arxiv.org/pdf/2612.00577v1#page=6)

多数答案会共同答错，且有效性门无法证明题目唯一解。公开仓库核对到五阶段脚本、奖励、筛选与 teacher packing，主要覆盖 Qwen 4B 单轮，未包含所有消融、其他基座和多轮一键复现。研究性复现应冻结数据与选题种子，记录输出格式导致的失败率、实际生效的 IS 权和每轮题库质量。[作者复现说明](https://github.com/GasolSun36/OPSE/tree/23bc6a279ccbfc9b086e7bcf583b1cc722d92c2e/docs)

<a name="paper-ssa"></a>
## 2. SSA｜防止老师压低学生已经会用的解法

**来源。** [Student Decisions Also Matter in On-Policy Distillation](https://arxiv.org/abs/2612.01081) 在 12 月 2 日列入 cs.AI 新投稿。v1 提交于 12 月 1 日 06:25 UTC。论文公开算法与配置，未核实到作者专用实现。[v1 PDF](https://arxiv.org/pdf/2612.01081v1)

### 从反向 KL 到选择性锚定

固定教师 $`\pi_T`$，学生 $`\pi_\theta`$ 读题 $`x`$，自行采样 $`y`$，各位置共同条件 $`c_t=(x,y_{\lt t})`$。普通 OPD 在停梯度固定的采样前缀上最小化 $`\mathbb E\sum_t \mathrm{KL}(\pi_\theta\Vert\pi_T)`$。反向 KL 展开为 $`\sum_v p(v)(\log p(v)-\log q(v))`$，$`p,q`$ 为学生和教师分布。对 $`p`$ 的参数求导时 $`\sum_v p(v)\nabla\log p(v)=\nabla 1=0`$，于是可用实际采出的 $`y_t`$ 对数比作稠密奖励。这是固定前缀下的梯度；不需要把离散前缀采样图做反传。

![原文 SSA Figure 2](assets/ssa-fig2.png)

**原文 Figure 2（第 3 页）。** 从左到右依次是答对门、对所采 token 的师生概率比较，以及负更新变小。颜色和柱子表示机制。蓝柱用的是当前学生的认可程度，不是初始学生的参考分布。[原图](https://arxiv.org/pdf/2612.01081v1#page=3)

```math
\begin{aligned}
\delta_t&=\log\pi_\theta(y_t\mid c_t)-\log\pi_T(y_t\mid c_t),
& r_t&=-\delta_t,\\
C(y)&=\{t:R(y)>0,\ \delta_t>0\},
& \beta_t&=\frac{\delta_t}{\delta_t+\tau}\quad(t\in C),\\
\tilde r_t&=r_t+\mathbf1[t\in C(y)]\beta_t\delta_t,
& L_{\rm SSA}&=-\mathbb E_{x,y}\sum_t\mathrm{sg}(\tilde r_t)\log\pi_\theta(y_t\mid c_t).
\end{aligned}
```

$`R(y)\in\{0,1\}`$ 是答案验证器回报，只决定是否保护整条作答。$`C`$ 是答对且教师更不喜欢的索引集，$`\tau>0`$ 控制保护强度，$`\mathrm{sg}`$ 表示停止奖励梯度。代入得保护段的奖励 $`-\tau\delta_t/(\delta_t+\tau)`$，绝对值严格小于 $`\tau`$。$`\delta_t`$ 很小则近似 $`-\delta_t`$；很大时趋于 $`-\tau`$。其对冲突的导数为 $`-\tau^2/(\delta_t+\tau)^2`$，越冲突越饱和。作者基础训练先用规则奖励 GRPO 加强教师，学生阶段通过负对数比和答对门使用规则结果。

**本文算例。** 初始两种写法的学生概率 0.6 和 0.4。教师把第一种写法给到 0.06；学生采了它且答案对。原奖励 $`\log(0.06/0.6)\approx-2.303`$。设 $`\tau=0.5`$，保护后 $`-0.5(2.303)/(2.303+0.5)\approx-0.411`$。答错时同一词仍为约 −2.303。另一个情况是教师给已采词 0.8，学生给 0.6；奖励约 +0.288，答对时也完整保留。

### 如何训练

```text
取训练题，学生采样一条回复，答案验证器给二值结果
冻结教师逐词评分，缓存同一批学生所采 token 的 log-prob
仅当答对且学生 log-prob 更大时，将负奖励平滑压到阈值内
停止奖励梯度，乘学生的可微 log-prob 并反向传播
测试按任务直接采样学生，无教师、训练门或锚定计算
```

主数据 DAPO-Math-17K 约 1.7 万竞赛题，复现实验另取 DeepMath Level 6。Qwen3-1.7B 学生对 4B/8B/32B RL 教师；固定 8B-RL 时另比 4B、8B 学生。附录 Table 6 都为 4×H200、bf16、3 epoch、每小批 256 prompts、AdamW 学习率 $`10^{-6}`$、回复上限 8192。教师强化每题 8 条，学生每题 1 条；训练关闭 think mode，评测 12 抽、温度 1、top-p 1、生成上限 32768。原文未披露各跑次用时或合计 GPU 小时。

### 核心实验和消融

![原文 SSA Figure 3](assets/ssa-fig3.png)

**原文 Figure 3（第 7 页）。** 横轴为教师规模、固定 1.7B 学生，按 avg@12 和 modal@12 分开读；前者平均十二次是否答对，后者用最高频答案判断。给第 $`i`$ 题前后分数 $`s_i^0,s_i`$，$`S_+=\{i:s_i^0>0\}`$，$`S_-=\{i:s_i^0=0\}`$。下降率为 $`|S_+|^{-1}\sum_{i\in S_+}\max(0,s_i^0-s_i)`$；获得率为 $`|S_-|^{-1}\sum_{i\in S_-}\max(0,s_i-s_i^0)`$。下降越低、获得越高越好。与 OPD、ExOPD、Uni-OPD、OPDVR 比较时先看同一教师组，不能把测试重采样后单题翻转直接归因为能力改变。[原图](https://arxiv.org/pdf/2612.01081v1#page=7)

![原文 SSA Tables 2–3](assets/ssa-tables23.png)

**原文 Tables 2–3（第 6 页）。** 同一 8B-RL 老师，8B 学生 SSA 58.4/65.7，普通 OPD 42.6/50.6，ExOPD 43.0/51.6；4B 学生增幅较小。消融在相同 DAPO 配置比较，8B→8B 去掉答对门到 44.3/53.7，固定强度到 56.6/65.8，后一项 modal 略高于完整方法。另查 Table 1 的 4B→1.7B，均值 33.1/41.6 对普通 OPD 27.6/40.4。[原图](https://arxiv.org/pdf/2612.01081v1#page=6) · [跨尺度原表](https://arxiv.org/pdf/2612.01081v1#page=5)

数学答案能验证，最终正确也可能包含偶然抵消的错步骤。Figure 6 可见风险词也包含纯文体差异。迁移前应单独观察答对率、分词器/模板、增长长度、保护比例和每题退化，尤其是同架构增益很大这一结果需要多次、同预算复现。[原文局限](https://arxiv.org/pdf/2612.01081v1#page=15)

<a name="paper-ada"></a>
## 3. AdaOPD｜历史来自教师，当前动作来自学生

**来源。** [AdaOPD: Multi-Turn Adaptive On-Policy Distillation of LLM Agents with Prefix Replay](https://arxiv.org/abs/2612.00078) 在 12 月 2 日列入 cs.LG 新投稿。v1 提交于 11 月 30 日 09:21 UTC。作者沿用已公开 ReOPD 数据和 checkpoint；未核实到本方法专用实现。[v1 PDF](https://arxiv.org/pdf/2612.00078v1) · [ReOPD 原代码、模型和回放池](https://github.com/BaohaoLiao/ReOPD) · [基础 Slime 框架](https://github.com/THUDM/slime)

### 状态分布与两种校正

智能体做一轮工具动作前，看到历史 $`h`$；生成该动作第 $`j`$ 个 token 时，还看到本轮已写前缀 $`u`$。任务是 $`x`$，交互轮记为 $`t`$。$`d_\pi^t(h\mid x)`$ 为策略走到该历史的概率，$`p_\pi^{\lt j}(u\mid x,h)=\prod_{k=1}^{j-1}\pi(u_k\mid x,h,u_{\lt k})`$ 是自回归前缀概率。全学生运行分布 $`P_S=d_Sp_S`$，全教师 $`P_T=d_Tp_T`$，回放 $`Q=d_Tp_S`$。历史可能偏离学生，学生当前动作也可能偏离教师。两者应单独处理。

![原文 AdaOPD Figure 1](assets/ada-fig1.png)

**原文 Figure 1（第 4 页）。** 上半冻结历史评分快照，比较已记录的教师动作在学生和教师下的概率，转为抽样权重。下半抽一条历史，当前学生只生成当前动作，教师沿该前缀打分，token 系数只看此前的词。环境观察保留在上下文，学生训练时不执行当前工具调用。[原图](https://arxiv.org/pdf/2612.00078v1#page=4)

```math
\begin{aligned}
\rho^*&=\arg\min_{\rho}
  \{\eta\gamma\,\mathrm{KL}(\rho\Vert P_S)
   +\eta(1-\gamma)\,\mathrm{KL}(\rho\Vert P_T)
   +(1-\eta)\,\mathrm{KL}(\rho\Vert Q)\},\\
\rho^*&=P_S^{\eta\gamma} P_T^{\eta(1-\gamma)} Q^{1-\eta}/Z,\\
\rho^*/Q&=a(h)b(h,u)/Z,\\
a(h)&=(d_S/d_T)^{\alpha_h},&
b(h,u)&=(p_T/p_S)^{\alpha_t}.
\end{aligned}
```

$`\rho`$ 是安排教学的状态分布，$`\eta`$ 控制离开回放多少，$`\gamma`$ 分配学生可达和教师兼容两种偏好，$`\alpha_h=\eta\gamma,\ \alpha_t=\eta(1-\gamma)`$，$`Z`$ 归一化。把三个 KL 展开，它们的 $`\sum\rho\log\rho`$ 系数相加等于 1；用约束 $`\sum\rho=1`$ 求导后，$`\log\rho`$ 等于三个对数密度的加权和加常数。取指数再除以 $`Q`$ 就分解为两个方向相反的比。共享环境概率和起点条件时，观察的概率在历史比里消掉，仍是策略打分的条件。

### 实际权重和反向 KL

$`i`$ 指第 $`i`$ 条回放记录。$`L_i^{\rm out}`$ 是在此前已记录教师动作上，对 $`\log(\pi_H/\pi_T)`$ 求和，$`\pi_H`$ 是历史评分快照。$`L_{i,j}^{\rm in}`$ 是对当前学生实际生成的前 $`j-1`$ 词求 $`\log(\pi_S/\pi_T)`$ 之和，$`\pi_S`$ 是本步动作快照。先累计原对数比，只在转成权重时裁剪到 $`[-c,c]`$，禁止把上一步裁剪值带入新累加。

```math
\begin{aligned}
\bar a_i&=\exp\{\mathrm{clip}(\alpha_hL_i^{\rm out},-c_a,c_a)\},&
q_a(i)&=\bar a_i/\sum_m\bar a_m,\\
\bar b_{i,j}&=\exp\{\mathrm{clip}(-\alpha_tL_{i,j}^{\rm in},-c_b,c_b)\},&
\hat\ell_\theta(s,y)&=\mathrm{sg}\!\left[\log\frac{\pi_S(y\mid s)}{\pi_T(y\mid s)}\right]
 \frac{\pi_\theta(y\mid s)}{\mathrm{sg}[\pi_S(y\mid s)]},\\
\widehat L&=\frac1B\sum_{(i,Y)\in\mathcal B}\frac1{|Y|}
 \sum_j\mathrm{sg}(\bar b_{i,j})\,\hat\ell_\theta(s_{i,j},Y_j).
\end{aligned}
```

$`\mathrm{clip}`$ 限制极端权，$`q_a`$ 为池内有放回抽样概率，$`\mathcal B`$ 是 $`B`$ 条记录与新动作的多重集，$`Y`$ 是当前动作，$`s_{i,j}=(x_i,h_i,Y_{\lt j})`$。$`\mathrm{sg}`$ 只让学生的 $`\pi_\theta`$ 得到梯度。$`\pi_\theta=\pi_S`$ 时，采样代理的梯度是 $`\log(\pi_S/\pi_T)\nabla\log\pi_\theta`$，其期望等于固定状态反向 KL 梯度，因常数项的 score 期望为零。按 $`q_a`$ 抽样的期望已含 $`\bar a_i`$，不能再次乘。按每动作词数平均，使总监督强度仍可随 $`\bar b`$ 变化；论文不估每位置投影的 $`Z`$。学生阶段没有外部环境回报，采样版稠密负代价等价于 $`\log(\pi_T/\pi_S)`$。

**本文算例。** 两条教师历史的学生/教师概率比分别为 0.25 和 1。演示取 $`\alpha_h=\alpha_t=0.5`$ 且不触发裁剪，两权为 0.5 和 1，所以抽样概率 1/3 和 2/3。当前动作首词师生比为 0.25（教师/学生），首词仍权重 1；到第二词才把权重降为 0.5。若下一个词教师/学生比为 4，累计前缀比回到 1，对第三词的权回到 1。

### 训练配置与代价

```text
从教师轨迹展开每个可回放轮次，缓存教师历史 log-prob
用初始学生重评分一次每个历史，构造有放回抽样表
每次刷新当前动作快照，从抽中的历史生成一条学生动作
冻结教师评分，先算当前前缀权、再追加当前词的对数比
对动作平均反向 KL 代理后更新一次，部署时学生正常交互
```

论文沿用 ReOPD 的工具数学任务：ReTool 风格冷启，6.4K DAPO 提示，教师 GRPO 轨迹按 $`\kappa^{t-1}`$ 保留轮次（$`\kappa=0.6`$），共 54,706 条。教师 Qwen3-30B-A3B-Instruct、学生 Qwen3-8B；同一初始化、硬件和种子比均匀 ReOPD。120 次更新，每次 256 条、每条一动作、最多 8192 生成词、16384 上下文、Adam 学习率 $`10^{-6}`$。$`\eta=0.005,\gamma=0.5,c_a=c_b=3`$，主实验历史快照只在开始评分一次。教师池跨多个 GRPO checkpoint，使用最终教师作分母是兼容性估计，不是精确的行为概率比。

### 实测与边界

![原文 AdaOPD Table 1](assets/ada-table1.png)

**原文 Table 1（第 9 页）。** 100 步六基准均值 AdaOPD 58.7，ReOPD 57.4，引用的全在线 OPD 56.5。AIME24 44.2 对 40.8，AMC23 82.2 低于 83.4。全文平均达到生成上限的比例 10.2% 对 15.2%，不能仅凭相关性断言精度来自去截断。[原表](https://arxiv.org/pdf/2612.00078v1#page=9)

![原文 AdaOPD Figure 2](assets/ada-fig2.png)

**原文 Figure 2（第 10 页）。** 左侧读 rollout 时间，估计的全在线 OPD 为借另一对模型的历史比例换算，所谓 75% 是其估计比较；实测 AdaOPD/ReOPD 为 163/161 秒每步，不含一次性池评分的 1226+638 秒。中央 1024 验证题、每题 4 抽；右侧把更新和池评分计入 GPU 小时，排除评估、存档。8 卡下 80 步 49.9 GPU 小时、60.3 验证分，对 ReOPD 100 步峰值 59.8、60.7 GPU 小时。[原图](https://arxiv.org/pdf/2612.00078v1#page=10)

论文未提供拆开两种权重的独立主结果。有效样本诊断显示首轮历史在池中占 50%、抽样概率占 70%，末十分位 token 均权从首十分位 0.74 降至 0.12，缩小覆盖是实际代价。想归因应补同种子四臂实验：均匀、仅历史、仅 token、双权。环境变化、不同 tokenizer 和同类外任务的适用性仍待核查。

<a name="paper-anchor"></a>
## 4. ANCHOR｜给程序性技能蒸馏加一项重建约束

**来源。** [Anchor: Amortized KV-Cache Compaction for Procedural Skills](https://arxiv.org/abs/2612.02283) 在 12 月 2 日列入 cs.AI 新投稿。v1 提交于 12 月 1 日 17:35 UTC，北京时间 12 月 2 日 01:35。作者的 DomainBench 数据清单可访问，训练代码未核实到。[v1 PDF](https://arxiv.org/pdf/2612.02283v1) · [作者数据](https://huggingface.co/datasets/phoeniwwx/DomainBench)

### 结构与训练目标

一份程序性技能文档希望模型记得工具签名、必要参数和调用顺序。对未见手册，提前逐份优化 KV 的代价大。作者训练一个压缩器，保留冻结 LLM，并把完整手册支路当教师、压缩缓存支路当学生。OPD 训调用，轻量重建保持技能内容可在压缩缓存中读出。

![原文 ANCHOR Figure 1](assets/anchor-fig1.png)

**原文 Figure 1（第 2 页）。** 左侧先把普通 token 编码成逐层隐状态，再把槽投影成逐层 KV；训练第一阶段重建原文，第二阶段并行执行 OPD、答案监督和重建。右上用散点比较重建和工具调用两指标，右下为评审分数，对照全文、无手册和四个压缩基线。正式预算、基线和消融读 Table 2 及 Figure 5。[原图](https://arxiv.org/pdf/2612.02283v1#page=2)

设 $`c`$ 为长 $`L_c`$ 的文档，$`r`$ 为压缩比，$`m=\lceil L_c/r\rceil`$ 为有效槽数（实现有上限）。每个槽 $`j`$ 的窗口 $`W_j`$ 用自适应池化边界。$`h_t^\ell\in\mathbb R^d`$ 为冻结骨干第 $`\ell`$ 层第 $`t`$ 词的 $`d`$ 维隐藏向量。层数 $`n`$。$`s_\psi(h^0)=W_\psi h^0+b_\psi`$ 输出 $`n`$ 个分数，$`[s_\psi(h_t^0)]_\ell`$ 用初层特征给第 $`\ell`$ 层选权。对同一窗、同一层先取 softmax，再求加权均值。

```math
\begin{aligned}
w_{jt}^{\ell}&=\frac{\exp([s_\psi(h_t^0)]_\ell)}
                 {\sum_{u\in W_j}\exp([s_\psi(h_u^0)]_\ell)},\\
p_j^\ell&=\sum_{t\in W_j}w_{jt}^{\ell}h_t^\ell,&
\tilde p_j^\ell&=p_j^\ell+W_\ell p_j^\ell+b_\ell,\\
Z_\phi(c)&=\{(K_\phi^\ell(c),V_\phi^\ell(c))\}_{\ell=0}^{n-1}.
\end{aligned}
```

$`W_\ell,b_\ell`$ 是逐层仿射头，$`\phi`$ 是压缩器参数合集。$`Z_\phi(c)`$ 的 K/V 来自冻结骨干对每层 $`\tilde p`$ 的归一化和 K/V 投影，槽无自身位置编码。评分和发射头零初始化，故同窗口分母是相同的指数之和，一开始 $`w=1/|W_j|`$、$`\tilde p=p`$。不同长度的手册可产生不同槽数，窗边界在不整除时可能共享 token。

**本文算例。** 8 词以 4 倍压缩变 2 槽。第一窗四个标量隐状态 0、2、4、6，评分为 $`0,0,0,\log 3`$，则权重 $`(1,1,1,3)/6`$，池化值 4，均匀时为 3。此示例只演示汇聚，不对应实测概率。

### 损失、训练和推理

第一阶段用加权交叉熵 $`L_{\rm KP}=\mathbb E_c[\mathrm{CE}(c\mid Z_\phi(c))]`$ 重建全文。第二阶段给同一任务 $`q`$，学生生成 $`\tilde y`$，教师读完整 $`c`$ 和同一前缀 $`\tilde y_{\lt t}`$。令 $`P_t=p_\theta(\cdot\mid c,q,\tilde y_{\lt t})`$、$`Q_t=p_\theta(\cdot\mid Z_\phi(c),q,\tilde y_{\lt t})`$，$`\theta`$ 是共同冻结骨干，$`T`$ 为生成长度。$`y^\ast`$ 为金标调用，$`v`$ 是词表 token。

```math
\begin{aligned}
L_{\rm KD}&=\mathbb E\left[T^{-1}\sum_t\sum_v P_t(v)
             \log\frac{P_t(v)}{Q_t(v)}\right],\\
L_{\rm gold}&=\mathbb E[\mathrm{CE}(y^\ast\mid Z_\phi(c),q)],\\
L_{\rm anchor}&=\mathbb E_{c\,{\rm in\,stage\,2}}[\mathrm{CE}(c\mid Z_\phi(c))],\\
L_2&=L_{\rm KD}+\lambda L_{\rm gold}+\mu L_{\rm anchor}.
\end{aligned}
```

前向 KL 匹配教师的完整分布，只给压缩分支的评分反传，不通过离散的学生动作。$`\lambda=1,\mu=0.2`$。$`\mathrm{CE}`$ 对已知目标词求负 log-prob，工具名、参数键以系数 3 加权。在固定教师分布下，$`\sum_vP_t(v)\log P_t(v)`$ 是常数，因此 $`L_{\rm KD}`$ 对学生 logit 梯度方向由 $`Q_t-P_t`$ 决定，再链式传到 $`\phi`$。其余两项分别教确切调用和还原正文；没有 RL 回报。

**本文算例。** 一个 token 的教师分布为 $`(0.8,0.2)`$，压缩分支 $`(0.4,0.6)`$，KL 约 0.335；若示例 gold CE 0.90、重建 CE 1.50，则 $`L_2=0.335+0.90+0.2(1.50)=1.535`$。重建只占 0.30，却持续提供工具参数随训练遗忘时的梯度。

```text
冻结骨干，编码技能并按长度发射 KV
第一阶段：用真实文档词重建全文，只更新发射器
第二阶段：学生用短 KV 作答，教师读原文沿同轨迹评分
另做真值调用和文档重建两次 teacher forcing，合并三项 loss
推理时新手册仅发射一次，随后在该 KV 前缀处理请求
```

数据包括 SuperNaturalInstructions、Unnatural Instructions、从 xLAM 工具族构造的程序性技能等四路，合计 61K 余唯一手册及 640,833 问答。Gemma-4-31B-it 出工具、任务和调用，Qwen3.6-35B-A3B 复核，确定性规则查 schema、必选参数与交叉调用引用，隔离测试工具族。DomainBench 有 100 份手册、716 任务（436 单调用、280 多调用），三评审多数表决再人工审计。

骨干 Qwen3-4B-Instruct-2507 和 Gemma-4-E4B-it，发射头在 Qwen 上约 236M 参数。Gemma 只向拥有 KV 的全注意力层注入。共 7200 步，8×H200，AdamW $`3\times10^{-4}`$、batch 32、bf16。训练 GPU 小时未完整给出。另一个单 H200 推理剖面上，Qwen 平均构建 138 ms 对完整 89 ms，常驻每手册 KV 102.6 对 422.1 MiB，另增 0.88 GiB 发射器；不同于每技能再训练 487 秒的 Cartridges。[训练与剖面原文](https://arxiv.org/pdf/2612.02283v1#page=19) · [效率原表](https://arxiv.org/pdf/2612.02283v1#page=28)

### 实验、消融与外推

![原文 ANCHOR Table 2](assets/anchor-table2.png)

**原文 Table 2（第 7 页）。** 先读无手册下限和全文上限，再看 4 倍左右的结果。回收率 $`\max(0,(s-b)/|f-b|)\times100\%`$，其中 $`s,b,f`$ 是方法、无手册和全文的分数。Qwen 的 Call-F1 0.497 对 Cartridges 0.344、全文 0.763，Gemma 0.487 对 SKIM 0.311、全文 0.825。Attention Matching、Cartridges、STILL 和 SKIM 的预算口径见表，固定 768 槽的对照只能近似同压缩比。SWE-Skills 低于无手册起点，SOP-Bench 较小分母会放大回收率。[原表](https://arxiv.org/pdf/2612.02283v1#page=7)

![原文 ANCHOR Figure 5](assets/anchor-fig5.png)

**原文 Figure 5（第 9 页）。** 同一阶段一 checkpoint 暖起。左纵轴是重建识别符匹配，右读依次收紧的 Tool、Schema 和 Call-F1；重建约束在 Call 约 0.49、参数 L2 约 0.30、无约束约 0.23。另一项 Table 5 消融在其训练子设置内对比去 gold、去 KL 和权重扫描。Call-F1 本身不查顺序，论文另在 76 个有依赖的任务中逐轮执行，ANCHOR 0.301、全文 0.437。复现优先用同一工具族切分和长度预算，分别报告只给 schema、一次缓存构建及重复查询场景。数据文件清单已经核实；权重或完整训练实现尚未定位。[原图](https://arxiv.org/pdf/2612.02283v1#page=9) · [损失消融](https://arxiv.org/pdf/2612.02283v1#page=10)

<a name="paper-verified"></a>
## 5. 未核验特权信息｜错答案怎样改变老师的信号

**来源。** [On-Policy Self-Distillation Does Not Require Verified Privileged Information](https://arxiv.org/abs/2611.35936) 的 cs.CL 公告为 11 月 30 日，v1 提交于 11 月 26 日 11:26 UTC。论文直接研究 OPSD 信号是否依赖题解正确性，包含纯文本受控实验；图文数学结果用于检验同一机制。未核实到作者训练实现。[v1 PDF](https://arxiv.org/pdf/2611.35936v1)

### 问题、配对控制和目标

在强模型对同一训练题至少能给出一份正确和一份错误解法时，分别以正确和错误解为特权输入做 OPSD，并用相同解做 SFT 对照。再比较初始模型自身轨迹，区分题目选择和专家来源。该设计能检验“解对同一题的候选轨迹以错答案结尾时，教师给出的信息还有没有用”。作者未画独立架构图，模型双分支见 §2 原式，核心实验见后面原表。

$`x`$ 是题，$`c`$ 是候选解，$`y\sim\pi_\theta(\cdot\mid x)`$ 是学生自己写的答案。$`p_t=\pi_\theta(\cdot\mid x,y_{\lt t})`$、$`q_t=\pi_{\bar\theta}(\cdot\mid x,c,y_{\lt t})`$。$`\bar\theta`$ 是当前参数的停梯度分支，而非另一个大模型。给 $`c`$ 的专家和做逐词预测的教师是不同角色。$`t`$ 遍历回复 token，$`z_t`$ 是学生 logit 向量，$`c_j`$ 是候选解的第 $`j`$ 词。

```math
\begin{aligned}
L_{\rm OPSD}&=\mathbb E_{x,c,y}\left[
           \frac{1}{|y|}\sum_t\mathrm{KL}(q_t\Vert p_t)\right],\\
L_{\rm SFT}&=-\log\pi_\theta(c\mid x)
            =-\sum_j\log\pi_\theta(c_j\mid x,c_{\lt j}),\\
\nabla_{z_t}\mathrm{KL}(q_t\Vert p_t)&=p_t-q_t.
\end{aligned}
```

最后一行是未裁剪、单位温度的推导：$`\log p_t(v)=z_t(v)-\log\sum_j e^{z_t(j)}`$，代入负交叉熵后一项导数为 $`p_t`$，前一项为 $`-q_t`$。作者的探针用更新方向 $`g_t=q_t-p_t`$；给正确上下文和另一条件 $`c'`$，比较 $`(g_t^{\rm right})^\top g_t^{c'}/(\|g_t^{\rm right}\|\|g_t^{c'}\|)`$。分子是向量点积，分母消掉尺度；原表按更新大小加权，同时报告均 KL。与已换答案、第二条正确解和错题题解比较，能分离绝大多数位置的相似信号及答案附近的特异差异。温度及逐项裁剪应用到训练时，简单差值只是目标差探针；不能把它视为裁剪训练每个参数的实际梯度。无 GRPO 标量奖励，答案验证用于配对和评估。

**本文算例。** 开头两种词的学生分布为 $`(0.5,0.5)`$，参考正确/错误轨迹的教师分别给 $`(0.8,0.2)`$ 和 $`(0.7,0.3)`$。更新 $`(0.3,-0.3)`$ 与 $`(0.2,-0.2)`$ 余弦为 1。最后两种答案词，若教师分布换成 $`(0.9,0.1)`$ 和 $`(0.1,0.9)`$，当学生同为 $`(0.5,0.5)`$ 时余弦为 −1。100 个位置中 99 个前者、1 个后者时，等权均值仍是 0.98。真实论文使用加权、抽样与截断，这个算例只展示不同比例如何改变读数。

### 数据、实现与成本

```text
给同一道题生成三条专家解和一条初始学生解
判定最终答案，选同时有正确与错误专家解的题
每个条件从同一基座和同题开始，切换 c 的来源和正确性
OPSD：学生采样自己的 y，提示 c 仅出现在停梯度教师打分
SFT：同一候选 c 作为固定模仿目标
推理不给候选 c；在相同评测设置重新采样
```

纯文本用 DeepScaleR、Qwen3-4B，另一组用 MathInstruct、Qwen3-VL-4B-Instruct 且冻结视觉编码器。候选轨迹和最后答案判别采用 Qwen3.6-35B-A3B，专家每题三条、基座一条，温度 0.7、top-p 0.8、top-k 20、最多 8192 新词。每臂同题、1 epoch、LoRA r=64、alpha 128、dropout 0.1、节点 8×A100、每卡 batch 8、FSDP2 bf16。纯文本学生生成不显式 think，教师提示开启；学习率 $`5\times10^{-6}`$、KL 温度 1.1、逐项上裁 0.05、1024 回复上限、每两步同步适配器。另一组学习率 $`5\times10^{-5}`$，温度 1 且不裁 KL。论文未报告所有配对样本量、时长或 GPU 小时的完整表。

### 原表、信号分析与局限

![原文未核验题解 Table 1](assets/verified-table1.png)

**原文 Table 1（第 3 页）。** 先读 Base 的绝对分，其余训练行是相对于 Base 的百分点。纯文本 61.10 起点，正确和错误专家上下文 OPSD 都 +1.95；SFT 分别 −5.65 和 +0.56，不能概括成所有设定下 SFT 的错解一定更差。另一组正确/错误 OPSD 为 +3.69/+2.98，SFT +2.06/+0.93。Table 2 用重采的 Base 比较，同题专家能解而 Base 初次未解的分桶，OPSD +11.8/+11.1，对 SFT +5.3/+2.1。文本用 avg@12，图文用 avg@3，摘要中的“类似”指这些设定下结果。[原表](https://arxiv.org/pdf/2611.35936v1#page=3)

![原文未核验题解 Table 3](assets/verified-table3.png)

**原文 Table 3（第 4 页）。** 横向读全词、完成回复最后 10% 和可定位答案跨度三个子集。纯文本全词余弦是正确对错误 0.86、正确对第二正确 0.89、错题对照 0.63。只交换正确解的最终答案，全词 0.99、答案跨度 0.93。图文组全词交换答案 0.98、答案跨度 0.88。共 500 道有至少两条正确和一条错误参考的题作探针；在部分回复没有到答案时，答案 token 的比例和截断会改变总体信号。只报告余弦无法证明不会复制错误。[原表](https://arxiv.org/pdf/2611.35936v1#page=4)

最重要的外推限制是题目先用参考答案判别再入组，错误轨迹常是强专家可解题上的近失。完全无标签、专家从没做对、系统性偏差或错误出现在第一步的设置均需补实验。复现应固定题目配对、温度、裁剪、模板和截断，分别报成功完成和提前截断的比率。[附录与局限](https://arxiv.org/pdf/2611.35936v1#page=5)

## 补充阅读

- 从学生自己采样、教师沿前缀评分的两条路径读起。[Thinking Machines Lab 的 OPD 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)
- 先理解概率分布和对数损失，再看 PPO 式裁剪及组内优势。[PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [TRL GRPO 指南](https://huggingface.co/docs/trl/grpo_trainer)
- 补充分布偏移与缓存基础。[GKD 原论文](https://arxiv.org/abs/2306.13649) · [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734) · [Transformers KV 缓存说明](https://huggingface.co/docs/transformers/en/kv_cache)
- 本期核实到 OPSE 作者仓库和 ANCHOR 作者公开评测数据；未定位到其余入选论文专门的作者博客。[OPSE 项目说明](https://github.com/GasolSun36/OPSE) · [DomainBench](https://huggingface.co/datasets/phoeniwwx/DomainBench)
