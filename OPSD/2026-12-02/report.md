# OPD 与 OPSD 论文精读｜2026-12-02

## 先读这五篇

**1. Fork Preference Distillation。** 普通蒸馏常告诉学生刚选的词不合适，却没有告诉它该换成哪个。作者用一个强教师和一个较弱的对照模型找出它们下一词不同的地方，再教学生在这两个候选里按教师给出的相对偏好选择。学生仍在自己生成的答案上训练，其他位置继续用原来的蒸馏方法。[跳到精读](#paper-fpd)

**2. LookAheadOPD。** 智能体和教师说法不同，有时只是走了两条同样有效的路。作者只在两者真的会执行不同动作时检查，并让教师从同一个环境状态往前试几步。学生走不动而教师能推进时，多学教师一点；学生已有进展时，保留这条可行路线。[跳到精读](#paper-look)

**3. Teacher Reversal Alignment。** 教师已经看到题解，可能比独立做题的学生更早结束推理。作者先比较直接模仿与裁剪，再试着让学生适度偏离有题解的教师。这样可让学生花更多步骤求解，但推得太强会写满长度上限，来不及交答案。[跳到精读](#paper-tra)

**4. Proximity over Strength。** 单独解题最强的模型，未必最懂学生写到一半的思路。作者固定同一个学生与训练配方，只换老师。一位老师是学生自己练过强化学习后的版本，另几位独立解题更强。再用相同考题观察学生分数、推理长度和教师是否能接上学生的前缀。[跳到精读](#paper-prox)

**5. FrontierSD。** 长任务常是前几步已经会做，后面某一步才卡住。系统先挑出智能体最拿不准的候选动作，再看它在这一处反复尝试时是否倾向另一种动作。从后续记录中提炼一条可执行规则，在规则还能改变预测的几步内教学；整段任务结果仍参加强化学习。[跳到精读](#paper-front)

覆盖北京时间 11 月 2 日至 12 月 2 日 09:15。五篇均出现在 arXiv 12 月 1 日的新投稿公告中。下文另列各自的 v1 提交日期。选题逐一核对原文和仓库历史别名。[cs.AI 公告入口](https://arxiv.org/list/cs.AI/new) · [cs.LG 公告入口](https://arxiv.org/list/cs.LG/new)数值玩具例和公式延伸单独标注。代码链接仅反映本次可访问状态。

<a name="paper-fpd"></a>
## 1. FPD｜在决策分叉处直接比较备选 token

**原文** [Fork Preference Distillation](https://arxiv.org/abs/2611.39843)，arXiv v1 提交于 2026-11-29 16:35 UTC，北京时间 11 月 30 日。[v1 PDF](https://arxiv.org/pdf/2611.39843v1)。原文附教师与对照模型的公开权重来源和配方，未核实作者独立训练实现。

### 问题、方法与核心公式

普通 sampled-token OPD 在学生自己生成的前缀 $`s_t=(x,y_{\lt t})`$ 上读取强教师 $`p^+`$ 的概率。若学生低概率采到正确候选，许多更新只会降低当步错误词。FPD 冻结一个有相同词表的对照模型 $`p^-`$，在强教师与对照模型的首选词不同时，直接监督两词的相对概率。其余仍由普通 OPD 分配全词表质量。

![原文 FPD Figure 1 决策分叉与监督流程](assets/fpd-fig1.png)

**原文 Figure 1（PDF 第 2 页）。** 左侧是学生轨迹上两位教师的 top-1 分歧，中间是论文例题的文字分叉，右侧是一条覆盖全部采样词的损失与只在分叉处应用的二选一损失。文字分叉用于说明机制，实测见后图。[原图](https://arxiv.org/pdf/2611.39843v1#page=2)

令 $`\bar\theta`$ 为采样学生版本，$`p=p_\theta(\cdot\mid s)`$ 为更新中的学生，$`z_v`$ 是其词 $`v`$ 的 logit。采样系数 $`A_t=\log p^+(y_t\mid s_t)-\log p_{\bar\theta}(y_t\mid s_t)`$ 在反向时固定。固定访问前缀并从完整学生分布取样时，$`\mathbb E[-A_t]=K`$，其中 $`K=\mathrm{KL}(p\Vert p^+)`$。对 softmax 的 Jacobian $`\partial p_i/\partial z_j=p_i(\mathbf1[i=j]-p_j)`$ 求和，得到精确反向 KL 的下降方向 $`p(v)(\log[p^+(v)/p(v)]+K)`$。若 $`p(v)=\epsilon`$ 很小，量级是 $`\epsilon\log(1/\epsilon)`$。按 a、b 和其余拆成两组展开 KL，组内的二元 KL 前乘 $`p(a)+p(b)`$，解释稀有分叉为何弱。

在同一个前缀，$`a,b`$ 是强教师与对照模型的 top-1，$`a\ne b`$ 为分叉。$`M=z_a-z_b`$ 是学生两词 logit 差，$`\sigma`$ 为 sigmoid。$`u`$ 是学生二选一概率，$`q`$ 是强教师二选一概率，对照只负责提供 $`b`$。

```math
\begin{aligned}
u&=\sigma(M)=\frac{p(a)}{p(a)+p(b)},&
q&=\frac{p^+(a)}{p^+(a)+p^+(b)},\\
\ell_f&=-q\log u-(1-q)\log(1-u),&
\frac{\partial\ell_f}{\partial M}&=u-q,\\
L_{\rm FPD}&=\frac{1}{N}\sum_{(i,t)\in\mathcal R}\ell_{{\rm base},it}\\
&\quad+\frac{\lambda}{\max(1,F)}
          \sum_{(i,t)\in\mathcal F}\ell_{f,it}.
\end{aligned}
```

$`\mathcal R,\mathcal F`$ 为有效位置和分叉位置集合，$`N=|\mathcal R|,F=|\mathcal F|`$，$`\lambda`$ 控制二选一权。$`\ell_{\rm base}`$ 实作用采样/截断的 OPD 代理，不等同理论上的精确 KL。二项交叉熵可写成目标分布的常数熵加 Bernoulli KL，所以在精确固定前缀、自由 logit、全支持条件下，联合损失相对教师最优值的差为 $`K+\lambda\mathrm{KL}_{\rm Bern}(q\Vert u)`$。最优分布仍是强教师。论文对二词持续梯度的逃离时间给出从 $`\Theta(1/(\epsilon\log(1/\epsilon)))`$ 到 $`\mathrm O(\log(1/\epsilon)/\lambda)`$ 的界，不能当作真实训练步数预报。

**本文算例。** 学生给 $`a,b`$ 的概率 0.001、0.009，教师给 0.4、0.1，学生抽中第三词。普通梯度受候选合计 0.01 的质量约束；二选一中 $`u=0.1,q=0.8`$，下降方向在两候选 logit 上是 +0.7 与 −0.7，未乘 0.01。达到 $`u=0.8`$ 后辅助项不再改变两者比例。

### 数据、预算和实现

Qwen3-1.7B 学生；单教师为 Qwen3-4B-Math-RL 或 Logics-STEM-8B-RL，分别试 4B base/instruct/冻结学生对照或 8B instruct 对照。DAPO-Math-17k 过滤到 17,183 题，每步 16 题各 1 样本、单教师 80 步、最大回答 23,552 token、Adam 0.0000015、8 张 H100-80GB。多教师用数学、代码、指令三个领域 82,043 题，240 步，按域匹配正教师及低表现他域 foil。样本代理可用重要性比裁剪，单教师扩展的主配置无奖励优势、额外参考 KL 或熵奖励。附录 Table 7 的另一个六卡 80 步计时中，4B 普通 OPD 10.3 GPU 小时，软标签约 11.3–12.5；8B 普通 12.7，常用分叉权约 14.3–15.0。不能把六卡计时当主训练总开销。[原文成本表](https://arxiv.org/pdf/2611.39843v1#page=41)

```text
学生当前版本对题采样，缓存实际 token 与旧 log-prob
冻结强教师和对照模型并行读取同一前缀，取各自首选
所有有效 token 进基础 OPD，首选不同的位置另加入软二选一
两种损失分别归一，更新学生，重采下一轮
推理仅需训练后的学生
```

### 实验、消融和局限

![原文 FPD Table 1 4B 教师主结果](assets/fpd-table1.png)

**原文 Table 1（PDF 第 6 页）。** 七个数学集等权最佳 checkpoint，软标签最佳 61.7 对普通 OPD 59.7、ExOPD 60.5。同 instruct foil 与权重下，软标签 61.4、硬标签 60.1。8B 的 Table 2 为 FPD 55.0、普通 OPD 46.2、AOPD 51.1，最佳步数不同。[4B 原表](https://arxiv.org/pdf/2611.39843v1#page=6) · [8B 原表](https://arxiv.org/pdf/2611.39843v1#page=7)

![原文 FPD Figure 2 训练轨迹与诊断](assets/fpd-fig2.png)

**原文 Figure 2（PDF 第 7 页）。** 横轴是更新步数，前两排读任务成绩和等权均值，底排从左读熵、截断比例、回复长度、8-gram 覆盖。4B 比较同一更新点比只看最佳 checkpoint 更公平，分叉版本维持较高熵。熵与重复的变化是诊断指标。[原图](https://arxiv.org/pdf/2611.39843v1#page=7)

![原文 FPD Table 3 三域蒸馏](assets/fpd-table23.png)

**原文 Table 3（PDF 第 8 页）。** 固定 1:1:1 的 FPD 和普通 MOPD 均值 33.19 与 28.56；自适应 D3 的 FPD 31.98 对 D3 基线 28.78。固定配比 FPD 的 IFBench 25.7 低于普通 MOPD 的 26.7。实验训练种子数量有限，权重、词表和 foil 选择均有影响；两教师 tokenizer 需对齐。复写应记录分叉频率、全分布质量与二选一校准，并控制评估采样预算。[原表](https://arxiv.org/pdf/2611.39843v1#page=8)

<a name="paper-look"></a>
## 2. LookAheadOPD｜在分歧的动作上检查双方能否推进

**原文** [LookAheadOPD: Progress-Guided On-Policy Distillation for Agentic Tasks](https://arxiv.org/abs/2611.38242)，arXiv v1 提交于 2026-11-27 19:59 UTC，北京时间 11 月 28 日。[v1 PDF](https://arxiv.org/pdf/2611.38242v1) · [作者代码](https://github.com/stonehj05/LookAheadOPD)。

### 机制、公式与数值算例

语言上的差异不一定导致环境状态变化。作者先由学生完成一条互动，再问固定教师会不会执行相同动作。若不同，从学生记录复用接下来的五步，同时在同一环境状态另外运行教师五步。终止时用任务成败，未终止时用模型判断进展。教师分支只决定监督强度，训练 token 始终是学生原回复。

![原文 LookAheadOPD Figure 1 方法图](assets/look-fig1.png)

**原文 Figure 1（PDF 第 4 页）。** 从左到右读初始互动、动作分歧、两路短窗口和四格监督权表。比较的是状态与行动进度，一次生成的教师文本不直接成为学生标签。[原图](https://arxiv.org/pdf/2611.38242v1#page=4)

$`h_t`$ 为原始任务与截至第 $`t`$ 轮的历史，$`y_t`$ 是学生回复，$`a_t`$ 是解析出的动作，$`o_{t+1}`$ 为环境观察；$`h_{t+1}=(h_t,y_t,o_{t+1})`$。$`D_t`$ 指师生动作分歧，$`H`$ 是前瞻长度，$`P^S_t,P^T_t\in\{0,1\}`$ 是学生原分支及同状态教师独立分支的进展判定。$`T`$ 是轨迹总轮数，$`j`$ 指回复内 token，$`p_{tj},q_{tj}`$ 是学生/老师在同一学生前缀上的分布。

```math
\begin{aligned}
w_t &=D_t[\alpha P^T_t+(1-\alpha)(1-P^S_t)],\\
\ell_t&=|y_t|^{-1}\sum_j\mathrm{KL}(p_{tj}\Vert q_{tj}),\\
L_{\rm LA}&=\mathbb E_{\tau\sim\pi_\theta}
          [T^{-1}\sum_{t=1}^T w_t\ell_t].
\end{aligned}
```

$`\alpha`$ 是两种进展证据的系数，论文设 0.7。把二值的四种结果代入，老师推进学生停滞，权为 1；两者推进为 0.7；两者停滞为 0.3；只有学生推进为 0；一致动作直接为 0。KL 展开为 $`\sum_v p(v)\log[p(v)/q(v)]`$，大权位置更用力抑制学生在老师所不支持词上的质量。求导时进展评定与前缀固定，故定位门仅缩放既有反向 KL，不反向传播进环境。实际附录使用对数概率差的采样监督与训练代理。

**本文算例。** 四轮中第一轮动作一致，其余三轮权为 1、0.7、0.3。若每轮 KL 都是 0.4，则整条损失为 $`(0+0.4+0.28+0.12)/4=0.20`$。分母保留原来四轮，所以这是同时改变位置和损失总强度。稀有但有益的学生替代路径可避开错误纠正。

### 数据、成本、实现与推理

WebShop / ALFWorld / ScienceWorld 对应训练池 4,096 / 3,553 / 2,294，优化 100 / 200 / 250 步，测试 100 / 134 OOD / 1,308 题，avg@4。教师/学生 Qwen3-30B-A3B→4B、8B→1.7B，另 Gemma4-26B→E2B。AdamW、常数学习率 0.000001，较小组在两个环境用 8 TPU v4，其余组 16。主比较按同硬件和近似墙时，教师额外前瞻提高单步成本。先导试验 H=5 时进展裁判对 Gemini 3.8 Flash 的一致性 86.4%，这是裁判间一致性边界。训练任务成功给终止标签，无单独 critic、参考 KL bonus 或熵奖励。部署只用学生正常执行。

```text
让学生在真实任务的训练环境中跑完整轨迹
逐回合问教师同状态会不会执行相同动作
对分歧回合复用原学生后续窗口，恢复快照跑独立教师窗口
成功/失败已确定时直接记标签，否则评估双方短窗进展
将权重放到学生原回合的 token KL，更新学生
```

### 实验、消融与限制

![原文 LookAheadOPD Table 1 主实验](assets/look-table1.png)

**原文 Table 1（PDF 第 7 页）。** 两模型规模分开读。4B 在 ALFWorld 47.4%，普通 OPD 38.1%、FutureBridge 39.8%；WebShop SR 22.2%，教师 16.0%；ScienceWorld SR 26.2%，教师 20.9%。1.7B 的 ScienceWorld 得分 30.7，未超过 TCOD 38.8，成功率 10.0 也低于 TCOD 11.8。训练规模与老师的适配存在条件性。[原表](https://arxiv.org/pdf/2611.38242v1#page=7)

![原文 LookAheadOPD Figure 2 墙时比较](assets/look-fig2.png)

**原文 Figure 2（PDF 第 7 页）。** 上下数据系列对应不同规模的对照，横轴为相对墙时，按同任务对齐。控制的是墙时，各方法的教师调用数和步数仍可能不同。[原图](https://arxiv.org/pdf/2611.38242v1#page=7)

![原文 LookAheadOPD Table 3 去前瞻消融](assets/look-table3.png)

**原文 Table 3（PDF 第 8 页）。** 固定 4B，仅保留分歧而去掉前瞻，ALFWorld、WebShop、ScienceWorld SR 为 42.0/17.8/20.3%，完整为 47.4/22.2/26.2%。Gemma 测试另见 Table 2，34.0% 高于普通 OPD 26.3%。核对了官方 Trinity 工作流、三套训练任务与评估客户端，代码版本 54f185d90234dc61e483e90a454a67f350319e9b。本次未复跑。复写时校验环境快照恢复、早停标签与动作等价判定。不能精确恢复状态或局部进度会误导的场景，论文尚未给出通用策略。[原表](https://arxiv.org/pdf/2611.38242v1#page=8)

<a name="paper-tra"></a>
## 3. TRA｜把有题解的教师当作调节推理长度的信号

**原文** [Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along](https://arxiv.org/abs/2611.38946)，arXiv v1 提交于 2026-11-28 16:13 UTC，北京时间 11 月 29 日。[v1 PDF](https://arxiv.org/pdf/2611.38946v1) · [作者代码](https://github.com/qiangqiang-he/thinking-switches)。

### 问题、机制与逐符号数学

同一个模型不带题解时写出长推理，教师看了解法后往往认为部分检查或回溯可以省下。作者比较三种训练，一是直接前向 KL，二是裁剪单词贡献的 Clip-OPSD，三是把学生相对教师偏好的词再上调的 TRA。这里说的“推理”指默认非思考模板下实际生成的推导文本，所有实验都关闭显式 thinking mode。

![原文 TRA Figure 2 方法直觉](assets/tra-fig2.png)

**原文 Figure 2（PDF 第 2 页）。** 蓝箭头是向有特权教师对齐，红箭头是相反方向。图提供研究假设，是否真的更长、何时截断，要看实测曲线。[原图](https://arxiv.org/pdf/2611.38946v1#page=2)

$`x,s,y`$ 分别为题目、参考解和学生回复。对同一回复前缀 $`y_{\lt t}`$，$`p_t`$ 是学生不看解法的下一词分布，$`q_t`$ 是冻结的同源教师看 $`s`$ 后的分布。前向 KL 的单词贡献 $`c_v=q_v\log(q_v/p_v)`$。逐词上裁剪等价于在局部只保留未裁词集合 $`U=\{v:c_v\le\epsilon\}`$ 的梯度，$`C`$ 为被裁集合，$`Q_C=\sum_{v\in C}q_v`$。以 $`z_j`$ 为学生 logit，利用 softmax 导数，得到

```math
\begin{aligned}
L_{\rm clip}&=\sum_v\min(c_v,\epsilon),\\
\frac{\partial L_{\rm clip}}{\partial z_j}
  &=(1-Q_C)p_j-q_j\mathbf1[j\in U],\\
r_j^{\rm clip}&=q_j\mathbf1[j\in U]+Q_Cp_j .
\end{aligned}
```

固定裁剪分区，最后一行是总质量为 1 的目标。前向 KL 对固定目标求导为 $`p_j-r_j^{\rm clip}`$，与上一行相同。裁掉的教师概率质量按学生分布再分配，故裁剪损失的局部更新方向可与直接前向 KL 不同。论文这里用很小的 $`\epsilon=10^{-7}`$，结论依赖具体裁剪协议。

TRA 在第 $`t`$ 位置构造反向倾斜的目标，$`v`$ 是词，$`n\ge0`$ 调倾斜，$`Z_t`$ 是归一化；$`\mathrm{sg}`$ 固定目标，$`T`$ 为有效回复长度。

```math
\begin{aligned}
r_t(v)&=\frac{p_t(v)[p_t(v)/q_t(v)]^n}{Z_t},\\
Z_t&=\sum_v p_t(v)[p_t(v)/q_t(v)]^n,\\
L_{\rm TRA}&=\mathbb E_{x,s,y}\frac{1}{T}
       \sum_{t=1}^T\mathrm{KL}(\mathrm{sg}(r_t)\Vert p_t).
\end{aligned}
```

**本文推导及算例。** 对两个词取比值得 $`\log(r_a/r_b)=(1+n)\log(p_a/p_b)-n\log(q_a/q_b)`$。学生给“继续检查”0.6，教师给 0.3，另一个词“结束”为 0.4 与 0.7。$`n=1`$ 时第一项未归一化为 1.2，第二项约 0.229，目标约 0.84；若 $`n=0.1`$，目标只约 0.63。$`n=0`$ 的目标等于当前学生，脱离梯度后这一项梯度为零。数值实现可先在 log 空间算 $`(1+n)\log p-n\log q`$ 再做 softmax；仓库 [ratio_kl.py](https://github.com/qiangqiang-he/thinking-switches/blob/7a9b6dbbfa7f7ad054eecc8423e73881a8ce7ca8/utils/ratio_kl.py) 在学生 top-k 支持上计算，复写应区分有限支持及原文全词表表达。

### 数据、实现与成本

OpenThoughts-114k 的数学题含题目、参考推导、答案。Qwen3-1.7B/4B/8B，固定自教师，LoRA 64、alpha 128、学习率 0.000005、BF16、梯度裁剪 0.1。32 题每题 8 条，100 步，训练至多 8,192 token；AIME24 每题采 16 条，评估 32,768 token。无额外整答奖励直接参与 TRA，公式主要是逐 token 分布损失。作者仓库有启动脚本和算法插件，版本 7a9b6dbbfa7f7ad054eecc8423e73881a8ce7ca8。本次查代码，未复跑训练；论文未给全实验统一 GPU 小时。推理需关注延伸推理带来的 token 和时延。

```text
学生只看题采样，冻结教师看题解并对同前缀打分
对学生与教师的 log-prob 作线性组合并归一，目标停止梯度
在学生有效回复 token 上最小化对目标的前向 KL
每隔固定步评估得分、推理长度和截断率
部署只用学生和当前问题
```

### 图表、消融与范围

![原文 TRA Figures 3 和 4 直接 KL 与裁剪](assets/tra-figs34.png)

**原文 Figures 3–4（PDF 第 4 页）。** 两排分别为直接前向 KL 和裁剪，横轴训练步，列为 KL、长度、Avg@16 和 Pass@16。直接对齐同时缩短推理与降低部分成绩；裁剪版本偏离教师，部分时间窗分数提高。这里没有控制推理预算相等，观察到的提升包含了多用 token 的效应。[原图](https://arxiv.org/pdf/2611.38946v1#page=4)

![原文 TRA Figures 5 和 6 反转强度消融](assets/tra-figs56.png)

**原文 Figures 5–6（PDF 第 6 页）。** $`n=1`$ 顶排在 50–60 步平均回复接近评估长度上限，作者报告约 60 步全截断、Avg@16 为零。$`n=0.1`$ 底排在较弱力度下峰值更高，4B 65.8%、8B 73.3% 是该曲线的峰。原文另外报告无关参考可触发变化，换成只有答案的 1.7B 对照约 16.3%，完整参考同组约 39.6%。[动态原图](https://arxiv.org/pdf/2611.38946v1#page=6) · [答案对照](https://arxiv.org/pdf/2611.38946v1#page=10)

![原文 TRA Tables 4 和 5 七项评测](assets/tra-tables45.png)

**原文 Tables 4–5（PDF 第 11 页）。** 读每个规模最佳 checkpoint 的宏平均和各题型。4B Avg@16 由原始 47.6 到 OPSD 51.7、TRA 74.7；8B 为 49.7、62.2、76.4。这里是跨域选择好的 checkpoint，对大评测做过抽样，区别于前图迭代点。结论限于实验配置，题解是否传递其他知识没有被普遍排除。需对齐 teacher 温度、支持集、测试预算与模型模板，使用同等生成 token 的消融检验收益。[原表](https://arxiv.org/pdf/2611.38946v1#page=11)

<a name="paper-prox"></a>
## 4. Proximity over Strength｜固定学生，交换不同教师

**原文** [Proximity over Strength in On-Policy Distillation: Evidence from Teacher Swaps in Code and Math](https://arxiv.org/abs/2611.38593)，arXiv v1 提交于 2026-11-28 07:13 UTC。[v1 PDF](https://arxiv.org/pdf/2611.38593v1)。§10 明确暂无计划公开自训权重、私有训练/评估代码、任务清单和逐样本结果。外部基座和基准可查。

### 问题、方法与公式

先看教师单独答题和教师能否接住学生的中途文本这两个量。作者把初始学生训练一定步的 RL 后代冻结作“未来自己”，与其他更强教师一起打分同一学生的在线采样。匹配交换实验固定学生、抽题与训练配方，只换冻结评分方。数学另做预注册的教师对比，避免只解释代码个例。论文无算法架构图，以下原图呈现匹配对照的设计和结果。

![原文教师交换 Figure 1 配对实验](assets/prox-fig1.png)

**原文 Figure 1（PDF 第 2 页）。** 左侧代码和右侧数学的成绩量纲各自独立。横向每组是一种教师，点是独立训练 seed，虚线是初始学生，带圆标记为从同一学生起点练出的后代。[原图](https://arxiv.org/pdf/2611.38593v1#page=2)

$`q`$ 是任务，学生生成 $`x_1,\ldots,x_L`$，$`h_t=(q,x_{\lt t})`$ 固定评分前缀。$`p_T^{(\tau)}`$ 为教师概率按温度 $`\tau`$ 的幂变换 $`\propto p_T^{1/\tau}`$，$`d_t`$ 是教师减学生的 log-prob，$`\gamma,\lambda`$ 是未来项折扣与相对权重，$`\beta`$ 是参考约束系数，$`\pi_{\rm ref}`$ 为起始学生。论文主公式为

```math
\begin{aligned}
d_t&=\log p_T^{(\tau)}(x_t\mid h_t)-\log\pi_\theta(x_t\mid h_t),\\
A_t&=d_t+\lambda\sum_{k\ge1}\gamma^k d_{t+k},\\
L&\simeq-\mathbb E\sum_t\mathrm{sg}(A_t)\log\pi_\theta(x_t\mid h_t)
       +\beta L_{\rm refKL}.
\end{aligned}
```

最后一行用未裁剪的策略梯度形式概括，实际以缓存采样 log-prob 的更新代理为准。固定前缀下 $`d_t`$ 的期望是负反向 KL，去掉相同学生 log-prob 可用平均教师 log-prob 等价排序。长期负差若全部进入后续项，会在远离末尾的位置形成较大负值。作者实验把后续项居中、去掉或减量，拆出长度效应。特殊 token 含结束思考标记做掩码，停止概率用单独探针分析。

**本文算例。** 第一个词教师和学生概率分别 0.15、0.30，差约 −0.693。下两词的差为 −0.4、−0.2，若 $`\lambda=0.1,\gamma=0.9`$，则优势约 −0.745。若老师对第一个词为 0.33，差变 +0.095，后续同样扣 0.052，优势仍为正。这里前缀适配与末尾是否过测试是不同信号。

### 数据、训练、预算

初始代码学生 Qwen3.5-9B，未来教师同起点训练 124 步结果 RL，前 40 步合成竞赛题、后 84 步加入 AtCoder Heuristic Contest；其中部分步数有模型裁判排序。远距离对照 Qwen3.8-Flash-Next-FP8 与 Qwen3.8-27B。代码匹配交换 10 步，每步 8 题各 8 样本，LoRA rank 64、约 173M 训练参数，学习率 0.00004，teacher 评分温度 0.8、top-50 log-prob，$`\gamma=0.9999,\lambda=0.01,\beta=0.001`$。匹配时结果奖励权为零。评估 FrontierCS 172 项每题 5 次，Avg@5 是程序得分均值，Best@5 每题取最佳。数学是 R1-Distill-1.5B、同系 DeepScaleR-1.5B 与 R1-Distill-32B，在 AIME、AMC 共 143 题每题 16 次。教师构建约 747M token、估算 1,243 GPU 小时；已存在教师时，十步 OPD 35.3M 学生 token、估算 56.6 GPU 小时，教师前向 36.6M token 已计入估算。[成本表](https://arxiv.org/pdf/2611.38593v1#page=7)

```text
冻结同一个起始学生和样本/训练配置
对每种教师分别运行：学生采样，教师给同一已访前缀的词打分
可累加未来教师分，保存参考 KL，按优势更新学生
每个 seed 用同一测试集，比较均值、最好结果与长度
另做去后续项、居中和预算控制，推理只用蒸馏学生
```

### 实验、消融、局限

![原文教师交换 Table 2 代码主结果](assets/prox-table2.png)

**原文 Table 2（PDF 第 5 页）。** 匹配代码学生 7.10；后代教师的三 seed 为 14.03、13.61、13.00，均值 13.55。Flash 两 seed 为 3.07/3.40，27B 为 3.71/3.65。下方 Flash SFT 后的另组初始化不能与主匹配表直接归因。数学近教师 55.2%，远教师 48.2%，初始 47.4%，近远差 7.0 点，配对区间 [4.9,9.2]。尽管近教师在数学上有效，其学生中位推理变短到 0.57 倍，长度不等同能力。[代码原表](https://arxiv.org/pdf/2611.38593v1#page=5) · [数学原表](https://arxiv.org/pdf/2611.38593v1#page=17)

![原文教师交换 Figure 2 训练过程](assets/prox-fig2.png)

**原文 Figure 2（PDF 第 6 页）。** 同一采样批基点，左侧对数轴读推理长度，右侧读熵。远教师很快导致短答与熵下降；最近教师维持较稳定。关联本身无法区分模板、风格、任务经验和模型血缘。[原图](https://arxiv.org/pdf/2611.38593v1#page=6)

![原文教师交换 Table 7 长度项控制](assets/prox-table7.png)

**原文 Table 7（PDF 第 15 页）。** Flash 去后续项分数 3.15、居中 3.53，原始 3.07，全低于 7.10；27B 去后续项为 4.53，即使中位长度保到 51.5K。两种长度改变仍不能修复。仅两个学生和少量教师家系，不能把近似度直接当跨体系门槛，也不能把从已有教师蒸馏成本和造教师成本混在一起。复写应锁定基准 revision、评分温度和截断注入掩码。[原表](https://arxiv.org/pdf/2611.38593v1#page=15)

<a name="paper-front"></a>
## 5. FrontierSD｜找出当前能力边界，只在规则有效的几步蒸馏

**原文** [Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation](https://arxiv.org/abs/2611.40408)，arXiv v1 提交于 2026-11-30 04:23 UTC。[v1 PDF](https://arxiv.org/pdf/2611.40408v1) · [作者项目](https://namespace-eri.github.io/FrontierSD/) · [作者代码](https://github.com/namespace-ERI/FrontierSD)。

### 机制与用途

稀疏结果奖励会平均影响许多已掌握的动作。FrontierSD 把额外教学放在学生自己最缺支持的一步。先从动作 token 熵最高的五步召回候选，再针对每一步用同模型采八个可能动作，找出原动作支持度显著低于另一动作者。用这一步、后续几步、整局结果和可选的成功参考生成一句条件规则。教师是当前模型的加规则分支，而学生仍用真实历史。在某条规则的影响连续变弱时结束本回合区间。

![原文 FrontierSD Figure 3 递归训练架构](assets/front-fig3.png)

**原文 Figure 3（PDF 第 6 页）。** 上排有三轮更替轨迹，标记表示起始教学位置与短区间。下排 WHERE 定位，WHAT 用复盘写规则，HOW 对比同前缀两分布。全程的结果奖励与局部蒸馏共同更新同一模型。[原图](https://arxiv.org/pdf/2611.40408v1#page=6)

### 定位、损失与推导

$`t`$ 是互动轮，$`k`$ 是轮内 token。$`c_{tk}=(x,h_t,s_t,y_{t,\lt k})`$ 包含任务、实际历史、可见状态和回复前缀。$`\mathcal D_t`$ 是解析出的动作词位置；没有解析动作时回退到非特殊回复 token。$`p_{tk}(v)=\pi_\theta(v\mid c_{tk})`$，$`v`$ 是词。前五的候选集合记为 $`\mathcal C_5`$。在这些位置只采样并解析八个动作，不执行额外环境分支。$`n_t^{\rm orig}`$ 为原动作票数，$`n_t^{\rm alt}`$ 为最多的其他组票数。

```math
\begin{aligned}
H_t&=-|\mathcal D_t|^{-1}\sum_{k\in\mathcal D_t}\sum_v
                  p_{tk}(v)\log p_{tk}(v),\\
\Delta_t&=(n_t^{\rm alt}-n_t^{\rm orig})/8,\\
\mathcal E&=\{t\in\mathcal C_5:\Delta_t>0,\ n_t^{\rm alt}\ge3\},\\
f&=\arg\max_{t\in\mathcal E}(\Delta_t,-t).
\end{aligned}
```

$`f`$ 是本轮估计到的前沿，字典顺序先看票差，再偏向早位置。空集合不给局部蒸馏。该票差度量模型自身偏好，不是干预后的因果成功率。选中后，同一模型基于任务、到此历史和从 $`f`$ 起至多四轮后见资料写规则 $`z`$。令 $`q^z_{tk}`$ 为规则条件下的当前停止梯度分布，用 $`\mathcal J_t`$ 个位置计动作影响。$`\mathrm{JS}(q,p)=[\mathrm{KL}(q\Vert m)+\mathrm{KL}(p\Vert m)]/2`$，$`m=(q+p)/2`$；JS 衡量偏好变化，两边都停止梯度用来算权。$`\bar I_t`$ 是平滑影响，$`b_t`$ 用首三轮中运行最大值并固定，$`\epsilon`$ 为稳定项。

```math
\begin{aligned}
 I_t&=|\mathcal J_t|^{-1}\sum_{k\in\mathcal J_t}\mathrm{JS}(q^z_{tk},p_{tk}),\\
 \bar I_f&=I_f,\qquad
 \bar I_t=(I_t+\bar I_{t-1})/2\quad(t>f),\\
 b_t&=\max_{f\le j\le\min(t,f+2)}\bar I_j,\qquad
 r_t=\min(1,\bar I_t/(b_t+\epsilon)).
\end{aligned}
```

连续两轮 $`r_t\lt0.1`$ 后停止，本轮仍用计算出的权。令 $`w_{it}`$ 为第 $`i`$ 轨迹活跃区间内的 $`r_t`$，区间外零。$`N_{\rm orig}`$ 为批里所有原决策总数，$`L_{\rm PG}`$ 是裁剪策略梯度，$`L_{\rm refKL}`$ 是向初始 SFT 冻结参考的约束，$`\mathcal H`$ 是熵，三个希腊系数衡量各额外项。

```math
\begin{aligned}
L_{\rm OPD}&=N_{\rm orig}^{-1}
 \sum_{i,t}\mathrm{sg}(w_{it})|y_{it}|^{-1}
 \sum_k\mathrm{KL}(q^z_{itk}\Vert p_{itk}),\\
L_{\rm agent}&=L_{\rm PG}+\beta_{\rm KL}L_{\rm refKL}
          -\beta_H\mathcal H+\lambda_{\rm OPD} L_{\rm OPD}.
\end{aligned}
```

给定规则和前缀，前向 KL 对学生的可变项是软交叉熵，对 logit 的梯度为 $`p-q^z`$，故影响权只缩放实际方向。固定全决策分母会在区间较短时降低总蒸馏权重。任务奖励取各环境的回报，再扣除无效动作的惩罚，组优势对同题八条轨迹的全部决策行标准化后复制给回复 token。GRPO、KL 和熵约束仍覆盖所有原决策。

**本文算例。** 某候选八票里原动作 2 票、另一动作 4 票、其余 2 票，得 $`0.25`$，超过另一个 0.125 的位置。若前沿后三步原 JS 为 0.10、0.06、0.02，平滑值为 0.10、0.08、0.05，权为 1、0.8、0.5。之后连续四步 JS 为 0 时，平滑得到 0.025、0.0125、0.00625、0.003125，最后两步低于参考的 10%，在第四步后结束。没有教师接管实际环境。

### 数据、训练成本与可复现性

ALFWorld、WebShop、MiniHack、ScienceWorld；骨干 Qwen3-1.7B 和 4B。GLM-5.3 离线写规则标签，三 epoch 全参 SFT、批 8、学习率 0.000005，仅规则完成词计损。在线每轮 16 个任务、每题 8 条轨迹，150 更新、学习率 0.000001、AdamW、BF16、参考 KL 系数 0.01、熵 0.001、局部 OPD 0.01。定位每轨迹最多新增 40 个短生成、没有同状态环境分叉。联合设置下论文未公开统一训练 GPU 小时或墙时。作者代码查到版本 dd131f4b0e3c184945de3cfaafbb8997e5ae6987 的定位与 SFT/RL 流程入口，未运行训练。部署不供后见或提炼规则。[训练入口](https://github.com/namespace-ERI/FrontierSD/blob/dd131f4b0e3c184945de3cfaafbb8997e5ae6987/training/README.md)

```text
用带规则抽取能力的当前学生，正常运行同题八条互动
筛动作熵最高的候选点，再各重采八个动作，选最大有效票差
读记录中的局部后续和结果，让当前模型写一条教学规则
同一旧轨迹中并行计算有无规则分布，按平滑 JS 定权和停点
局部以前向 KL 学规则，全轨迹保留组相对结果更新
下轮换新轨迹重定位，测试只用已更新的普通学生
```

### 原实验、消融与局限

![原文 FrontierSD Table 1 四环境结果](assets/front-table1.png)

**原文 Table 1（PDF 第 9 页）。** 先按规模和环境读成功率，WebShop 与部分环境另报得分。4B ALFWorld Seen 93.6±1.2%，OCSD 82.8±0.7%；WebShop SR 78.0±1.2 对 73.7±1.6；MiniHack 88.0±4.0 对 81.0±1.8。ScienceWorld 4B 得分 33.4 胜出，SR 45.3 低于 SDAR 46.4。重复评估 seed 用固定 checkpoint，不能当三份独立训练网络。[原表](https://arxiv.org/pdf/2611.40408v1#page=9)

![原文 FrontierSD Table 2 定位与影响消融](assets/front-table2.png)

**原文 Table 2（PDF 第 11 页）。** 固定 1.7B，Seen/Unseen 的 Overall 与主表的 Seen 分母不同。完整 Overall 69.0%，去 OPSD 为 59.5，随机定位 63.5，去影响权 65.8。WebShop 随机定位 SR 52.2、完整 65.8；只在首步定位与完整在 Unseen 都为 65.7。随机及首步对照也改变了提规则时能读的片段，证据不能只归因于位置。[原表](https://arxiv.org/pdf/2611.40408v1#page=11)

![原文 FrontierSD Figures 4 和 5 泛化与过程](assets/front-figs45.png)

**原文 Figures 4–5（PDF 第 12 页）。** 左侧按两规模展示未见任务类别，纵轴从 20% 起，不能把柱高当作绝对比例。右侧 WebShop 过程横轴训练更新，颜色区分 GRPO 与 FrontierSD，实虚线区分模型规模，浅细线原观测、粗线为平滑值。另一个 Figure 6 中七个设置的选中位置整体后移，但任务混合和失败轨迹变化也会影响统计。复写需对照原始规则初始化、动作分组与评测协议，验证重采到的偏好是否真的提升长期成败。[原图](https://arxiv.org/pdf/2611.40408v1#page=12)

## 补充阅读

- **入门。** 从学生自己作答、教师沿答复提供密集信号读起。[Thinking Machines Lab 原作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [Hugging Face TRL 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)
- **公式与实现。** 比较前向/反向 KL、二选一交叉熵和组相对策略更新。[PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer)
- **原始方法与作者资料。** GKD 对比在教师和学生状态上的训练，OPSD 对比同模型的特权与普通分支。本期 FrontierSD 有项目页，LookAheadOPD 和 TRA 有公开代码。未核实到其余论文的独立作者博客。[GKD 原论文](https://arxiv.org/abs/2306.13649) · [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734) · [FrontierSD 项目](https://namespace-eri.github.io/FrontierSD/) · [LookAheadOPD](https://github.com/stonehj05/LookAheadOPD) · [Thinking Switches](https://github.com/qiangqiang-he/thinking-switches)
