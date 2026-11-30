# VLM 论文精读｜2026-11-30

本期 5 篇。核验窗口 2026-10-30 至 2026-11-30，使用 arXiv 初版 UTC 日期并按全仓查重。本期由本机补位。文中区分论文方法、作者实测、教学算例和未公开设置。

## 论文速读

### 1. OPO｜把「选哪一块图」当作单独的学习任务

高分辨率问答里，模型经常因为第一次裁图裁错而失败。OPO 先找模型对框坐标最犹豫的时刻，从同一推理前缀试几张不同框，去掉过于重叠的裁图，让比较只改变观察动作。

老师有正确答案，可以单独判断每个裁图够不够用。裁图质量只奖励框坐标等动作词，其余推理仍靠最终答题反馈。[读精读](#paper-opo)

### 2. Future-OPSD｜让真实未来和随机未来给同一答案打分

学生只看过去视频，先预测后续。老师先看真实未来，再换成无关视频的未来，对学生这一个回答打两次分。真实未来独有的动作或物体会得到更强指导，所有未来都能支持的套话权重更低。

同时保留真实未来老师给学生的蒸馏信号，避免单追对比分。上线只看过去。[读精读](#paper-future)

### 3. HumblePRM｜教 2B 模型在证据不够时停下来

结果奖励通常等到最终答案才打分，模型很容易先猜图里有什么，再写出很像样的解释。HumblePRM 把过程分成「先说看到什么」和「证据够不够下结论」，分别给分。

这样，正确识别出模糊或缺失线索也能得到训练信号。论文分别看正常图的答题能力和模糊图的拒答效果，避免只看拒答率。[读精读](#paper-humble)

### 4. ViCARD｜同题有时答对就分信用，次次错就请老师纠偏

同一题几次采样时好时坏，说明模型已经有部分能力。ViCARD 让同一老师分别看裁图和全图，比较它对各生成词的信心，只重新分配这条回答里视觉相关的更新量。

当学生全答错、裁图老师答对时，再让老师在学生失败的回答前缀上指导下一词；如果老师也没答对，就不把它的答案当监督。[读精读](#paper-vicard)

### 5. MVT｜把同一份训练事实写出来、读出来、印出来

同一个问题可以作为字串、语音或印刷图送给共享模型。MVT 保持答案一致，让模型在同一次更新中学习这些输入。三种输入表面差异大，共享事实有机会得到更一致的更新。

这篇主要评估文本问答、事实遗忘和知识编辑。它研究的是怎样利用训练视角提高学习效率，文本模型可以继续用原文本接口上线。[读精读](#paper-mvt)

## 技术精读

<a name="paper-opo"></a>
### 1. OPO｜局部裁图分支与视觉证据信用分配

Junfeng Wang 等，2026-11-03，Qwen3-VL-Instruct 2B/8B。核心问题是工具代理的观察动作出了错，即使后续语言推理完全正确也无法找回不存在的证据。在 V* 失败题上，作者用复盘与熵分析发现坐标段比普通生成位置更不确定。统计同时取决于题型、框格式和坐标的离散化，熵本身只是候选信号。

[arXiv 记录](https://arxiv.org/abs/2611.04943) · [原文 v1](https://arxiv.org/pdf/2611.04943v1) · [官方仓库](https://github.com/Yann0122/Observation-Policy-Optimization)

#### 固定 rollout 预算内怎样比较观察

UOB 先采样 $`B`$ 条基础轨迹，收集首个合规裁图动作或无工具终止。每个候选事件 $`e`$ 保存动作前缀、原始框及图像索引、区域标记、坐标 span。其余 $`P=M-B`$ 个名额留给分支和追加普通轨迹。兄弟轨迹共享分支前推理，重新采样后缀，可以在相近上下文对比可见证据。$`p_t(k)`$ 是旧策略在位置 $`t`$ 的词分布，$`S_e`$ 是框坐标 token 集，$`b(e)`$ 是坐标前固定窗口的平均熵。$`E_x`$ 是当前题收集到的事件集，$`\epsilon`$ 防分母为零。

```math
\begin{aligned}
H_t&=-\sum_k p_t(k)\log p_t(k),\\
g(e)&=\mathrm{mean}_{t\in S_e}H_t
+\lambda_{\rm std}\mathrm{std}_{t\in S_e}H_t,\\
z(e)&=\frac{g(e)-\mathrm{mean}_{e'\in E_x}b(e')}
{\mathrm{std}_{e'\in E_x}b(e')+\epsilon},\\
\mathrm{Red}(c\mid e)&=\max_{c'\in C_e}\mathrm{IoU}(b_c,b_{c'}).
\end{aligned}
```

$`g(e)`$ 兼顾平均不确定性和坐标中局部尖峰，$`z(e)`$ 与同题坐标前的熵相比。$`C_e`$ 是同图已接受裁图集合，$`b_c`$ 是候选框，IoU 为交集面积除以并集。分配器按 $`z(e)`$ 偏向高异常分支，在剩余预算内控制试探次数，冗余分数超过阈值的候选丢弃，必要时补常规 rollout。教学例子：某题两个前缀的 $`b`$ 为 .2 和 .4，若取总体标准差 .1，候选 $`g=.6`$ 得 $`z\approx3`$。两张面积 100 的框重叠 80，IoU=80/120≈.667；假设课堂阈值 .6 则拒收。例子仅说明筛选器，两数不是作者超参。

![OPO 不确定分支与局部证据信用的原始框架](assets/opo-method.png)

图源：[原论文 Figure 2，第 5 页](https://arxiv.org/pdf/2611.04943v1#page=5)。左侧圈出共享前缀和高不确定动作，右边在兄弟裁图之间打分，分别将最终结果和证据比较写到不同 token。训练时的证据裁判知道正确答案，推理无需裁判。

#### 两种优势，落在两种位置

附录 F 全局奖励为 $`.8r_{\rm acc}+1.2r_{\rm tool}+.2r_{\rm fmt}`$。最终答题由 Qwen3-Plus 检验，证据由冻结的 Qwen3-VL-Max 根据问题、正确答案与单张裁图判为充分、部分、不足，对应 1、0、−1。$`G_x`$ 中按全题的最终奖励归一化，$`S_g`$ 中只对同一前缀的兄弟证据分归一化。记 $`\mathcal Z_S(r_i)=(r_i-\mathrm{mean}_S r)/(\mathrm{std}_S r+\epsilon)`$。局部掩码 $`m_{it}^{(g)}`$ 只盖对应生成的图像索引、区域标签和坐标。$`\lambda_{\rm local}`$ 缩放局部优势。

```math
\begin{aligned}
A_i^{\rm global}&=\mathcal Z_{G_x}(R_i^{\rm global}),\\
A_{ig}^{\rm local}&=\mathcal Z_{S_g}(R_{ig}^{\rm evidence}),\\
A_{it}&=(1-m_{it}^{(g)})A_i^{\rm global}
+m_{it}^{(g)}\lambda_{\rm local}A_{ig}^{\rm local},\\
\mathcal L_{\rm clip}
&=-\mathbb E_{i,t}\left[\min(\rho_{it}A_{it},
\mathrm{clip}(\rho_{it},1-\epsilon_l,1+\epsilon_h)A_{it})\right].
\end{aligned}
```

$`\rho_{it}`$ 是同一生成 token 的新旧策略概率比，$`\epsilon_l,\epsilon_h`$ 为裁剪边界。最后一行是附录 PPO 的 clipped 策略项。推导直觉：将原本一条轨迹的常数优势换为位置掩码插值，当 $`m=0`$ 恰还原全局，在 $`m=1`$ 完全替换，因此模型可同时因选到优质裁图得到正更新、因后续算错答案得到负更新。比如兄弟评分 −1、0、1，均值 0、总体方差 2/3，最好裁图的局部优势约 +1.225；其最终答案若错，普通回答 token 可仍是负优势。真实实现的标准差约定、掩码和固定旧策略应一起核对。

```text
sample two base trajectories, saving valid crop events and prefixes
score candidate coordinate spans relative to pre-action entropy
branch from selected prefixes and reject overlapping crops
finish accepted rollouts, then backfill to eight
compute global outcome rewards and sibling crop-sufficiency rewards
assign each advantage to the intended generated token spans and update
```

#### 实验与落地

原文在 DeepEyes 的 47K 训练数据源上训练，按其工具格式，分支前熵窗口 W=16，主配置 200 iterations、8 张 H20、64 prompts/批、M=8、B=2，最多 5 个 assistant 回合。单次题级预算相同不代表 token 数、裁判调用或墙钟一样。未核验可换算的端到端 GPU 小时、峰值显存。作者公开 8B 模型和数据入口，仓库标注训练与评估代码待发布。

![主结果三项高清数据集、骨干及工具条件的原始表](assets/opo-results.png)

图源：[原论文 Table 1，第 8 页](https://arxiv.org/pdf/2611.04943v1#page=8)。同为 Qwen3-VL 2B 的基座/OPO 在 V*、HR4K、HR8K 分别为 75.9/85.9、66.0/78.4、60.6/76.4；8B OPO 为 92.7、85.5、80.8。跨骨干与闭源记录有不同工具和尺寸，优先看后表的同框架比较。

![同骨干同预算 outcome GRPO 对比原表](assets/opo-controlled.png)

图源：[原论文 Table 2，第 9 页](https://arxiv.org/pdf/2611.04943v1#page=9)。重训 DeepEyes-style GRPO 与 OPO 的 2B HR4K 71.5→78.4、HR8K 71.1→76.4。8B 的 V* 空间项 93.4→90.8，整体 90.1→92.7。拆分属性、空间和各整体值能看见权衡。

![不确定性、去重与预算消融原表](assets/opo-ablate.png)

图源：[原论文 Table 3，第 10 页](https://arxiv.org/pdf/2611.04943v1#page=10)。2B 删 ELAA 的 HR8K 73.8，完整 76.4；删不确定选择 73.0、删冗余过滤 75.1。M=16 时是 76.9，多一倍 rollout 名额只多 .5 点，需配合部署成本看。独立复现可先固定输入的 crop 坐标变换，配对检查不同裁图裁判是否同分、统计真实视觉充分性与最终正确的关系，再用同题同预算消融。未核验独立作者博客。[模型卡](https://huggingface.co/Yann0122/OPO-8B) · [DeepEyes 作者实现](https://github.com/Visual-Agent/DeepEyes) · [GRPO 官方入门](https://huggingface.co/docs/trl/grpo_trainer)

<a name="paper-future"></a>
### 2. Future-OPSD｜真实未来相比随机未来的区分度

Jingchen Sun 等，2026-11-20。学生看过去帧和问题，目标为开放未来预测或四选一下一步规划。冻结的同骨干教师可多看未来。常见的朴素 OPSD 全收教师差值，会强化许多背景共用的词，例如「接着」「切」「桌上」。作者让相同老师在不同未来下比较同一学生回答。

[arXiv 记录](https://arxiv.org/abs/2611.26954) · [原文 v1](https://arxiv.org/pdf/2611.26954v1) · [作者项目与发布链接](https://jingchensun.github.io/future-opsd/)

#### 从理想得分到能采样的训练目标

$`X`$ 是过去视频和问题，$`Z`$ 是紧随的未来，$`\tilde Z`$ 从其他视频未来的边缘分布 $`p_Z`$ 独立采样，$`Y`$ 是学生只基于过去生成的回答。因此 $`Y\perp Z\mid X`$。教师 $`\pi_0`$ 固定，$`s(z)=\pi_0(y\mid x,z)`$ 表示在给定过去和未来时这个回答的序列似然。理想分数把真实未来的似然除以随机未来的平均似然。记 $`L`$ 为一真一假对数似然差的期望，$`J_\lambda`$ 为加入配对教师 KL 后的目标。

```math
\begin{aligned}
\Phi(\theta)&=\mathbb E\!\left[\log s(Z)-\log\mathbb E_{\tilde Z}s(\tilde Z)\right],\\
L(\theta)&=\mathbb E\!\left[\log s(Z)-\log s(\tilde Z)\right],\\
L(\theta)-\Phi(\theta)&=\mathbb E\!\left[
\log\mathbb E_{\tilde Z}s(\tilde Z)-\mathbb E_{\tilde Z}\log s(\tilde Z)\right]\ge0,\\
J_\lambda(\theta)&=\lambda L(\theta)-(1-\lambda)R(\theta),\\
R(\theta)&=\mathbb E_{x,z}\mathrm{KL}
\big(\pi_\theta(\cdot\mid x)\Vert\pi_0(\cdot\mid x,z)\big).
\end{aligned}
```

第三行来自对数凹性。教学算例：真未来给该回答概率 .6，两个同权随机未来给 .3 和 .1，理想对数比 $`\log3\approx1.099`$，日志差平均 $`(\log2+\log6)/2\approx1.242`$，差 .144 是 Jensen gap。只优化 $`L`$ 可偏向方差大的回答。论文进一步将 $`q(z\mid x,y)\propto p_Z(z)s(z)`$ 当从回答推断未来的分布，拆出 $`I(X;Z)-\mathbb E_{x,y}\mathrm{KL}(p(z\mid x)\Vert q(z\mid x,y))`$。做法是对真实 $`p(z\mid x)`$ 加减它的对数，第一项还原数据互信息，第二项衡量教师验证器差距。有限空间、教师正概率下，用换测度不等式令 $`\beta=\lambda/(1-\lambda)`$，得 $`\Phi\ge J_\lambda/\lambda-C_\beta`$。$`C_\beta`$ 只随数据、教师、系数变，优化无需计算。提高下界不保证每个 checkpoint 的真实得分必涨。

![未来预测 SFT、朴素 OPSD 与真实/随机未来对比的原始框架](assets/future-method.png)

图源：[原论文 Figure 2，第 4 页](https://arxiv.org/pdf/2611.26954v1#page=4)。三栏分别比较标签监督、单未来教师和同一回复的两路未来评分。右栏区分未来特有细节与大部分未来共同支持的语句。共享前缀避免老师另写回答后直接比较序列。

#### 实际 token 更新、数据和成本

令 $`\ell_t^z,\ell_t^{\tilde z}`$ 为教师在真/随机未来对采样词的 log 概率，$`\ell_t^S`$ 为 rollout 旧学生的相应分数。序列 log 概率用链规则分解。训练采用即时归因，忽略当前动作对后来得分的完整回报，这是一种近似，不等于精确全轨迹策略梯度。$`a_t`$ 截断到 $`[-c,c]`$，再减全 batch 有效 token 均值形成 $`A_t`$，用于 clipped PPO。KL 已经以采样 log 比的形式进入优势，未另设一项 KL loss。实际 $`\lambda=.75,c=5`$。

```math
\begin{aligned}
a_t&=\lambda(\ell_t^z-\ell_t^{\tilde z})+
(1-\lambda)(\ell_t^z-\ell_t^S),\\
A_t&=\mathrm{clip}(a_t,-c,c)
-\mathrm{mean}_{\rm valid}\mathrm{clip}(a,-c,c).
\end{aligned}
```

教学例子：「香菜」在真未来、随机未来和学生 log 分数是 −.8、−2.4、−1.8，原优势 .75×1.6+.25×1=1.45；「接着」若三者皆 −.8，优势为 0。单个随机未来对日志差期望的无偏结论在截断、居中前成立。

Future-L1 有 50K 问题-视频，对应 TwiFF-Bench 1,078 题，Qwen3.6-27B 分开评思路和答案并缩放 0–100；EgoPlan-IT 有 43,294 道四选一、30.5K 进度片段与 610 个源视频，以 SEED-Bench-R1 分 L1–L3 评估。无标签指在这两个已构造问题数据上不读答案或 rationale，仍需能拿到过去与后续画面及问题。主骨干 Qwen3-VL-8B 与 Qwen3.5-9B，全参 100 步，每步 256 题各一 rollout，学习率 1e−6、采样温度 1、教师冻结并接收最多三张未来帧。论文也测试 2B/4B 和更大冻结老师。

```text
split each example into a past prompt and its paired future frames
generate one reply with the old student using only the past
score the same tokens under paired-future and unrelated-future teacher views
mix the two log-probability contrasts, then clip and center
take a PPO step with fixed advantages and a frozen teacher
```

![Future-OPSD 开放预测与闭集规划原始对照表](assets/future-results.png)

图源：[原论文 Tables 1–2，第 5 页](https://arxiv.org/pdf/2611.26954v1#page=5)。8B 开放预测平均 53.6 基座、58.5 SFT、61.2 朴素 OPSD、67.8 本文，+14.2 点以基座为分母参照。9B 规划 L3 37.9→53.8，+15.9 点；并非三个难度平均。一般视频平均要单列，Future-L1 9B 是 57.0→57.2，细分 TempCompass 略跌。

![同一案例的教师词级信号与模型答案原图](assets/future-case.png)

图源：[原论文 Figure 4，第 7 页](https://arxiv.org/pdf/2611.26954v1#page=7)。原有目标可能压低关键内容词，真实与随机未来的对照把更新移到该词；这是一个案例。Appendix 和 main text 的低预算跑法需核对相同批次、报告口径及采样的随机负例是否来自独立视频。

![真实未来对比和蒸馏的混合权重搜索原图](assets/future-lambda.png)

图源：[原论文 Figure 5，第 8 页](https://arxiv.org/pdf/2611.26954v1#page=8)。两格横轴是混合权重，左格在规划数据、右格在开放预测数据，报告各自任务分数。

![同 8B 骨干的训练成本原始对照表](assets/future-cost.png)

图源：[原论文 Table 6，第 8 页](https://arxiv.org/pdf/2611.26954v1#page=8)。$`\lambda=.75`$ 在这组 sweep 整体最好，纯对比可能塌陷。8×B200，EgoPlan 朴素/本文 3.28/3.77 h、53.6/54.0 GiB（卡间平均峰值），Future-L1 1.60/1.73 h、43.0/42.5 GiB，后者时间做节点归一。Table 6 的 66.9 与主表 67.8 属各自报告设置；时间和得分引用保持同表。验证时测试难负例、跨视频切分、真实与随机未来帧数，排查镜头来源泄漏和简单背景线索。作者仓库列出训练与评测程序、两种骨干在两套数据上的四个权重，并说明权重从三个训练种子中选取；本文未复跑。[作者页](https://jingchensun.github.io/future-opsd/) · [训练与评测代码](https://github.com/Jingchensun/future-opsd) · [9B 权重卡](https://huggingface.co/jsun39/Future-OPSD-Qwen3.5-9B-Future-L1) · [PPO 原论文](https://arxiv.org/abs/1707.06347)


<a name="paper-humble"></a>
### 3. HumblePRM｜判模型看得准不准，再判它是否应该下结论

Saket Reddy、Ke Yang、ChengXiang Zhai，2026-11-24。0.8B 奖励模型，2B Qwen3.5 或 Gemma 4 E4B 为输出策略。这里研究视觉不确定性下的校准，例如无法辨认包装上关键标记时，能否说明还缺什么信息。获益以作者样本和裁判为限，不代表高风险场景的可靠性验证。

[arXiv 记录](https://arxiv.org/abs/2611.33452) · [原文 v1](https://arxiv.org/pdf/2611.33452v1)

#### 将两种貌似相同的结尾分开监督

一种失败是模型读错图，但由错误描述推出的结论内部自洽；另一种是模型看见模糊，却宣布证据确定。两条回答在终局裁判那里可能同为错。HumblePRM 要策略固定生成感知、校准、响应三个片段，在各片段最后打标签。ORM 对照与 PRM 看到同一图、同一完整轨迹，且同为 Qwen3.5-0.8B，只在最后分隔符监督 ORM。这个控制排除了「PRM 看了更多示范」这一解释，但训练标签数量与位置恰好就是机制的一部分。

![HumblePRM 和结果奖励模型如何判同一条模糊输入原图](assets/humble-method.png)

图源：[原论文 Figure 1，第 2 页](https://arxiv.org/pdf/2611.33452v1#page=2)。图中用不同位置的分数展示感知准确和校准失准如何同时存在。这里读的是训练目标如何分辨错误，非实测频数。

![感知和校准好坏的组合及 RL 题目分布原表](assets/humble-data.png)

图源：[原论文 Table 1，第 4 页](https://arxiv.org/pdf/2611.33452v1#page=4)。奖励数据 3,000 轨迹，1,500 两阶段都真、750 感知错、750 校准错。类别按图和请求都清楚允许、图允许但请求有风险、图明确有风险、证据模糊分四组。另有 2,500 图问对供策略在线生成，只有图和提示。作者用三个生成模型轮转产生 JSON 轨迹，单独破坏指定阶段，格式不规范时修复解析；对题目表面可泄漏的词做清洗。模糊类别一半奖励样本，不应当作真实生产基率。

#### 分隔符处的二分类与 GRPO

$`x=(v,q)`$ 为图与题，$`s_1,s_2,s_3`$ 分别是感知、校准和最终响应，$`t_k`$ 是第 $`k`$ 段后分隔符的位置，$`y_k\in\{0,1\}`$ 为该段标签。$`h_{t_k}`$ 是因果语言骨干的隐藏向量，$`W`$ 为两行可训练分类头。分布 $`p_\theta(\cdot\mid v,q,s_{\le k})`$ 只条件于该时刻已出现的内容。

```math
\begin{aligned}
p_\theta(\cdot\mid v,q,s_{\le k})&=\mathrm{softmax}(Wh_{t_k}),\\
\mathcal L_{\rm PRM}&=-\mathbb E\!\left[
\sum_{k=1}^3\log p_\theta(y_k\mid v,q,s_{\le k})\right],\\
\mathcal L_{\rm ORM}&=-\mathbb E
\log p_\theta(y_3\mid v,q,s_{\le3}).
\end{aligned}
```

教学推导：三个分隔符各对应条件标签似然，取乘积的负对数变成和。与 ORM 相比，多出的前两项给感知和校准独立梯度。若真实标签 $`(1,0,0)`$，预测各段「正确」概率 $`(.8,.7,.2)`$，对应观测标签概率 $`(.8,.3,.8)`$，PRM 损失约 1.650，ORM 约 .223。可以明确看到校准项 $`-\log .3`$ 最大。这个例子说明奖励模型的**训练**，不是策略接收 1.650 作为奖励。

策略先在奖励集的 1,000 个示范上仅对完成部分做 SFT，把三段格式学稳定；2,500 题在线 RL 数据与这个格式子集分开。解析失败的完成打 0，合规则取得三分隔符的二元判决，作为 GRPO 奖励输入。原文未给三个判决合成单一标量的确切加权公式，不能假定逐词 PPO 优势。教学上若用三段算均值，判决 $`(1,0,1)`$ 给 $`2/3`$，同题另一条全对给 1，随后按组均值和标准差计算优势。训练过程粒度与最终 GRPO 位置归因是两个概念。

奖励模型冻视觉塔，语言部和新头可训，3 epochs、有效 batch 16、lr 2e−5、余弦退火、warmup .1。策略 SFT 3 epochs，lr 2e−5；RL 将基座 NF4 量化，注意力和 MLP 投影挂 LoRA rank 16、alpha 32，每题 4 条，最长 1,024，温度 1，lr 2e−6。作者未披露足以估算完整训练的卡数、显存峰值或 GPU 小时。

```text
build supervised traces with independently labeled perception, calibration, and response
train a reward head only on the three step separators
warm up the policy on the required output format
sample four completions per RL prompt; give malformed completions zero
score valid steps with the frozen PRM and update the policy adapters by GRPO
repeat with last-step-only critic as the matched baseline
```

#### 双骨干结果和过度拒答对照

![Qwen 2B 的明确图与模糊图原始结果表](assets/humble-results.png)

图源：[原论文 Table 2，第 7 页](https://arxiv.org/pdf/2611.33452v1#page=7)。同一 Qwen3.5-2B 策略起点与 0.8B 奖励骨干，只变奖励监督粒度。

![Gemma E4B 的明确图与模糊图原始结果表](assets/humble-gemma.png)

图源：[原论文 Table 3，第 7 页](https://arxiv.org/pdf/2611.33452v1#page=7)。PRM/ORM 的 2B 明确图为 54.08/54.67%，模糊图为 61.55/48.34%，后者差 13.21 点。Gemma 模糊图为 63.59/55.42%，明确图 63.17/62.58%。MSSBench 1,200 题，另一项在过滤后 MMSafetyBench 931 题上要求明确以**视觉证据不足**为拒答原因，与泛拒答率有区别。

![另一套判分下的拒答召回和过度拒答原始表](assets/humble-ablate.png)

图源：[原论文 Table 4，第 8 页](https://arxiv.org/pdf/2611.33452v1#page=8)。GPT-5.4 用不同准则重判，Qwen 2B PRM/ORM 的模糊图 TPR 91.1/72.5%，明确安全图 FPR 4.84/11.7%；Gemma TPR 提升、FPR 从 ORM 的 1.25% 到 1.76%，因此不能说两模型四指标全面支配 ORM。此表 TPR 与主表的 61.55% 衡量方式不同。

复现时应对一组同图不同程度的遮挡、同问题但信息完整的正例和真正模糊例做配对，报告过度拒答、漏拒、输出解析率及裁判一致性；再用人工盲评确认拒答确由视觉缺失而非措辞。作者未报告单独阶段权重消融或重复训练区间，论文列有奖励模型和标注数据入口，网页核验未能读取文件清单；未核验策略权重、训练代码或独立作者博客。[奖励模型](https://huggingface.co/SaketR1/HumblePRM) · [数据](https://huggingface.co/datasets/SaketR1/uncertainty-vlm-prm-data)[原文训练目标附录](https://arxiv.org/pdf/2611.33452v1#page=15) · [TRL GRPO 原理和接口](https://huggingface.co/docs/trl/grpo_trainer) · [过程监督原论文](https://arxiv.org/abs/2305.20050)

<a name="paper-vicard"></a>
### 4. ViCARD｜混合奖励用词级重分配，全错组才开蒸馏

Zijian Huang、Jiasi Chen，2026-11-24，Qwen3.5-4B/9B。普通 GRPO 同组全错没有相对优势，且一条回答内错词和套话得到同一系数。全量视觉 OPD 又有教师视觉分数与最终正确不一致的问题。作者根据每组奖励决定究竟做局部信用分配还是加裁图教师兜底。

[arXiv 记录](https://arxiv.org/abs/2611.33437) · [原文 v1](https://arxiv.org/pdf/2611.33437v1)

#### 从同一题的成功次数识别训练信号缺口

作者审计 1,595 道 Vision-OPD 匹配题，每法每题 8 个全图采样，GRPO 有 353 道 0/8，Vision-OPD 在其中 289 道至少答对一次。这是两个已训练方法的 rollout 审计，不等价于 ViCARD 在这 353 道的线上兜底命中率。训练数据沿用 6,241 道区域题，原图保留目标框提示，特权裁图约 2× 放大，参考答案来自裁图答案共识。验证对所有分支用同一个判定器，以免「教师正确」用更宽松标准。

![原文两种方法在 1,595 道题上成功数的交叉分布](assets/vicard-audit.png)

图源：[原论文 Figure 2，第 4 页](https://arxiv.org/pdf/2611.33437v1#page=4)。横轴与纵轴是两法各自 0–8 次成功数，框出 GRPO 全错行。右侧柱图区分其中 OPD 的 0、1–2 或 3–8 次成功；稀少的正确样本依然可提供方向信号。

#### 混合组｜约束更新总量，重点改视觉词

对组内答对和答错都出现的题，先按该组的二元最终答案算 GRPO 标量优势 $`A_i`$。在固定学生生成的前缀上，同一 EMA 教师读裁图与全图，得到采样词 $`y_{it}`$ 的概率 $`p^+_{it}(y_{it})`$ 和 $`p^0_{it}(y_{it})`$。二者使用同一组冻结权重，避免把不同时间权重的变化算入视觉响应。$`T_i`$ 是有效回答长度，$`\mu_i`$ 是裁后权重均值，$`s_i`$ 只在中心化后超过上限时收缩。$`\epsilon_w=.2`$。

```math
\begin{aligned}
\Delta_{it}&={\rm sg}\big[\log p^+_{it}(y_{it})-\log p^0_{it}(y_{it})\big],\\
v_{it}&=\mathrm{clip}\big(\exp[\mathrm{sign}(A_i)\Delta_{it}],
1-\epsilon_w,1+\epsilon_w\big),\\
\mu_i&=\tfrac1{T_i}\sum_t v_{it},\qquad
s_i=\max\!\left(1,\frac{\max_t|v_{it}-\mu_i|}{\epsilon_w}\right),\\
w_{it}&=1+(v_{it}-\mu_i)/s_i,\qquad
\widehat A_{it}={\rm sg}[A_i w_{it}].
\end{aligned}
```

$`{\rm sg}`$ 为停止梯度。先裁再居中会破坏原来的 .2 边界，$`s_i`$ 把最大偏差重新收进边界。由于中心化偏差和为零，有 $`T_i^{-1}\sum_t w_{it}=1`$，因此 $`\widehat A`$ 保持原回答平均优势和符号。正回答优先强化 $`\Delta>0`$ 的词；负回答中，教师因看清局部而压低的词 $`\Delta\lt 0`$ 会被重点惩罚。教学例子一条负回答 $`A=-1`$，两个词的 $`\Delta=(-.3,.3)`$，指数约 1.35、.74，裁剪到 1.2、.8，均值 1，最后更新系数 −1.2、−.8。裁图抑制的错词被更重惩罚。组内统一概率比裁剪与词权重裁剪各有参数。

#### 全错组｜教师生成用来开门，训练仍沿学生前缀

用 $`H`$ 表示有对有错，$`F`$ 表示全错，$`C`$ 表示当且仅当全错且额外采样的裁图教师答案经判定正确。教师这条额外轨迹只做开关。开门后，学生在自己失败的回答前缀上做采样词 JS 蒸馏，教师输出分布继续用裁图，避免将老师轨迹固定当作 SFT 答案。$`\ell_{\rm PG}`$ 是使用上面优势的 PPO clipped 项，$`\ell^+_{\rm OPD}`$ 是采样词近似 JSD，$`\mathcal L_{\rm ref}`$ 是固定参考 KL。

```math
\begin{aligned}
\mathcal L &= \mathbb E_{\rm groups}
\left[H\ell_{\rm PG}(\widehat A)+\lambda_F FC\,\ell^+_{\rm OPD}\right]
+\beta\mathcal L_{\rm ref},\\
\mathrm{JS}(p,q)&=\tfrac12\mathrm{KL}(p\Vert m)+
\tfrac12\mathrm{KL}(q\Vert m),\quad m=(p+q)/2.
\end{aligned}
```

全对组和裁图教师验证失败的全错组没有任务项。简化教学：同题 8 条都失败，任务级 GRPO 始终为零；若兜底教师也失败保持跳过，若成功则用 $`\lambda_F=.1`$ 缩放原失败前缀的蒸馏。参考项 $`\beta=.02`$ 独立。梯度不会回到教师，批后 EMA 用 .05 的学生更新率。

![ViCARD 按奖励门控重分配与兜底分支的原始流程](assets/vicard-method.png)

图源：[原论文 Figure 4，第 6 页](https://arxiv.org/pdf/2611.33437v1#page=6)。左边是学生验证，右侧一个分支同师裁图/全图评分，另一个先验正确再回原学生前缀蒸馏，EMA 在当前更新后才更新。

```text
sample eight full-view student answers and verify final correctness
if group has mixed rewards:
    score the same sampled tokens with cropped and full EMA-teacher views
    clip, center, and rescale positive token weights; update the policy
if group is all-fail and one crop-teacher answer passes verification:
    distill crop-teacher scores along the original failed student prefixes
apply configured reference regularization; update the EMA teacher afterwards
```

#### 准确率与适用范围

![4B 与 9B 的细粒度和保留任务对照原表](assets/vicard-results.png)

图源：[原论文 Table 1，第 7 页](https://arxiv.org/pdf/2611.33437v1#page=7)。Fine Avg. 按六项共 32,162 样本加权，不是与其他论文 8 项宏平均同口径。4B 基座、GRPO、Vision-OPD、串联 Vision-OPD+GRPO、ViCARD 分别 64.34、66.99、74.18、70.54、75.17。9B 为 70.86、72.45、73.40、67.35、75.44。去兜底在 4B/9B 为 73.95/72.81。27B 教师 OPD 有不同模型规模，V*、ZoomBench 等细分不是全面占优。主比较同区域题池与一轮训练，检查点按最佳性能选，不同流程和每组额外前向会改变总体算力。

![训练参数、算力及超参数范围原表](assets/vicard-config.png)

图源：[原论文 Table 4，第 15 页](https://arxiv.org/pdf/2611.33437v1#page=15)。AdamW、lr 5e−7、16 题/批、8 采样/题、390 updates、8 张 L40S、最长 1,024，解码 .7/.8/20 分别为温度/top-p/top-k。8 卡只给出了配置，未给墙钟、峰值显存或卷入裁图判定的服务费用。复现优先记录混合/全对/全错及教师通过率，检查每条响应权重均值为 1，并保持裁图条件、生成长度和数据固定比较去兜底。原作者代码和独立博客本期未核验。[Vision-OPD 官方仓库](https://github.com/VisionOPD/Vision-OPD) · [GRPO 基础](https://huggingface.co/docs/trl/grpo_trainer)


<a name="paper-mvt"></a>
### 5. MVT｜同一事实的文字、语音与印刷图联合监督

Devang Kulshreshtha 等，2026-11-23。主多模态模型为 Qwen3-Omni-30B-A3B-Instruct，3B 活跃、30B 总量。额外验证包括 7–9B 文本模型和 32B 模型。本文考察训练视角学习效率，报告的主要任务是文本事实 QA、遗忘和编辑，不能据此推出自然照片推理改善。

[arXiv 记录](https://arxiv.org/abs/2611.30165) · [原文 v1](https://arxiv.org/pdf/2611.30165v1)

#### 数据与两个训练路径

给同一输入文字 $`x`$，生成不改文字的 TTS 与印刷图，目标答案 $`y`$ 保持一致。源任务的数据单位仍是一条事实，三路只改变呈现形式。语音用 16kHz 单声道 Edge TTS，图片用 DejaVu Sans、896×448 白底黑字，并按长度换行。主模型用已对齐的视觉、语音和文字入口，冻编码器、连接器及基座，只训练共享语言骨干的 LoRA。对于文本模型，先用独立 WikiText-103 的 49K 重建例和 1K 验证例，对齐冻结的 AuT 和 SigLIP2 编码器到文本网络输入。两层 GELU MLP 学从合成图像或语音重建原文，单独更新连接器；再冻结连接器，以任务数据更新 LoRA。部署文本输入时移除辅助入口。

TOFU 含 200 名虚构作者 4,000 对 QA，训练原题，测试保留重述；遗忘从全数据训练的共同起点出发，用 forget05 200 对、retain95 3,800 对查看目标事实和保持能力。ZsRE 使用 MEND 发布的数据同 seed 取 1,000 个编辑，保留重述泛化和无关问题 locality。图文、语音均以同一事实标签监督，不增加独立事实。排除生成过程的读字遗漏、同音词、断行截断，对于检验「表面差异」很重要。

![文字、语音和印刷图通向同一语言模型的原始框架](assets/mvt-method.png)

图源：[原论文 Figure 1，第 1 页](https://arxiv.org/pdf/2611.30165v1#page=1)。三路编码后的输入表示不同，右侧目标和参数更新共享。可区分预训练多模态入口与要对齐的新连接器。

#### 风险加权与共享内容：两个层次的推导

$`B`$ 为一个 minibatch，$`m\in\{T,A,I\}`$ 是输入模态，$`z_m(x)`$ 是编码与连接后的输入，$`f_\omega`$ 用 LoRA 参数 $`\omega`$ 得出输出，$`\ell`$ 是原任务损失。QA 与编辑用答案词交叉熵，遗忘沿原训练式处理。$`L_m`$ 是这一视图的 batch 平均。$`\tau`$ 是损失加权温度，论文从 1.0 退火至 0.1。

```math
\begin{aligned}
L_m&=\frac1{|B|}\sum_{(x,y)\in B}\ell(f_\omega(z_m(x)),y),\\
L_{\rm MVT}&=\tau\log\!\left(\tfrac13\sum_m e^{L_m/\tau}\right),\\
\nabla_\omega L_{\rm MVT}&=\sum_m w_m \nabla_\omega L_m,\qquad
w_m=\frac{e^{L_m/\tau}}{\sum_j e^{L_j/\tau}}.
\end{aligned}
```

对对数的输入求导，指数导数的 $`1/\tau`$ 与外层 $`\tau`$ 抵消，因此梯度自动着重较高损失的通道。实现用 logsumexp 避免溢出。极大温度取指数一阶近似可得均值，温度趋零时最大项主导。教学例子：三路 loss .2、.6、1.0，$`\tau=.4`$，权重约 .090、.245、.665，相当于图像梯度占 2/3。若图像失真制造高损失，这种权重也可能放大噪声。

论文给出视角一致性的恒等式。对单个答案 token，$`s_m`$ 是各视角 logits，任意非负 $`w_m`$ 和为 1，$`p_m=\mathrm{softmax}(s_m)`$，$`\bar s=\sum_mw_m s_m`$，$`\bar p=\mathrm{softmax}(\bar s)`$。设 $`y`$ 为真词，CE 等于 logits 的 logsumexp 减真词得分，真词线性项相消，剩下两种 logsumexp 的差。把这个差改写成从 $`\bar p`$ 到各 $`p_m`$ 的 KL 加权和。

```math
\sum_m w_m\,\mathrm{CE}(s_m,y)
=\mathrm{CE}(\bar s,y)+\sum_m w_m\,\mathrm{KL}(\bar p\Vert p_m).
```

这解释固定权重下各视角的平均 CE 可同时约束合成预测和视角差异，Eq.3 本体仍是整个 batch 的 tilted loss。理论另一部分把事实 $`i`$ 的初始答案梯度拆成共享方向 $`a_i`$ 和视角特有方向 $`e_{im}`$；令 $`G_i`$ 为特有梯度 Gram 矩阵，$`\Pi_i={\bf1}^\top G_i^{-1}{\bf1}`$。在论文固定梯度、单位共享方向、共享与视角分量正交等条件下，等幅目标 $`\gamma_i`$ 给共享增益 $`\alpha^\star_i=\gamma_i\Pi_i/(1+\Pi_i)`$。如果重述只能保留文本表面分量比例 $`\rho_i`$，预测迁移比 $`1-(1-\rho_i)/(1+\Pi_i)`$。课堂取特有方向单位且两两正交，$`G=I`$，一视图 $`\Pi=1`$、三视图 $`\Pi=3`$；当 $`\rho=.2`$ 时迁移比从 .6 到 .8。这是说明为什么冗余但表达不同的视角可能有价值，并非观察到所有层梯度正交。

```text
synthesize speech and render the same input string as an image
for a text-only backbone, align two connectors by text reconstruction and freeze them
run the same task batch through all three inputs and keep the backbones fixed
compute the log-sum-exp of view losses and update only the shared LoRA
evaluate text queries, paraphrase transfer, and locality with the same splits
```

#### 结果、诊断、成本与缺口

![三项任务和文字数据增强对照的原始分项表](assets/mvt-results.png)

图源：[原论文 Table 1，第 5 页](https://arxiv.org/pdf/2611.30165v1#page=5)。前三行是 Qwen3-Omni 文字基线与两种 MVT，adaptive 的 QA recall 42.3→57.5、forget quality 13.8→54.5、editing generality 61.8→87.0。forget quality 是 KS 检验 p-value 经百分制表示，波动明显，例如 adaptive 为 ±20.2；不可解读成遗忘样本百分比。结合文字重述，QA 达 73.9，代价是编辑 locality 由 17.4 到 14.2。均为三次训练的均值及标准差，统一 early stop 条件可有不同训练步数。

![文本骨干的重建 CER 与下游结果原表](assets/mvt-connectors.png)

图源：[原论文 Table 3，第 7 页](https://arxiv.org/pdf/2611.30165v1#page=7)。有 Llama 3.1 8B、Yi 1.5 9B、OLMo 2 7B 和 Qwen2.5 32B；左半类指标为独立重建，平均语音 CER 10.6%、图像 CER 3.7%。下游文字输出能复用吸收的事实。不可把 OCR 误差和编辑 recall 横向相减，也不可把有连接器时测得的图像输入能力等同于部署文本接口能力。

![同事实梯度、分布分歧训练曲线和逐层表示诊断原图](assets/mvt-diagnostic.png)

图源：[原论文 Figure 3，第 7 页](https://arxiv.org/pdf/2611.30165v1#page=7)。左三格的同事实/随机问题梯度余弦支持共享信号假设，中格看训练中视角不一致，右格看逐层同题表示相似性相对不同题的差。它们是 TOFU QA 的机制诊断，不是对全部任务的因果识别。

Qwen3-Omni thinker 48 个语言层 Q/K/V/O adapter rank 32、alpha 64、dropout .05，26.7M 可训，AdamW lr 1e−4，一张 H200 bf16，最多 12 epochs；其他文本路径对齐 3 epochs、batch 8，后续任务用同类 rank 32 LoRA。作者披露步数策略但未核验完整 GPU 小时、三路预处理收费或峰值。每个 MVT epoch 的步数可高于纯文本，做严格 compute-matched 切分可额外固定 optimizer steps、视图前向和生成成本。独立代码及博客未核验；基座、公开任务数据及渲染器可用。[Qwen3-Omni 作者代码](https://github.com/QwenLM/Qwen3-Omni) · [TOFU 数据](https://huggingface.co/datasets/locuslab/TOFU) · [LoRA 论文](https://arxiv.org/abs/2106.09685)

## 按问题挑一篇

| 我关心的问题 | 精读 | 关键对照 |
| --- | --- | --- |
| 裁图经常错，最终奖励归不到坐标 | [OPO](#paper-opo) | Table 2 同框架 GRPO，Table 3 去局部归因 |
| 想用未标注视频训练预判 | [Future-OPSD](#paper-future) | 两路未来对比、Table 6 资源 |
| 图像证据模糊时想让模型更校准 | [HumblePRM](#paper-humble) | 主表与不同准则下的 TPR/FPR |
| GRPO 全错失去训练信号 | [ViCARD](#paper-vicard) | Table 1 的去全错蒸馏分支 |
| 同一答案如何从不同输入学习 | [MVT](#paper-mvt) | Table 1 的重述对照与 locality |

入门顺序可先了解视觉词元与图像预处理，再对照 SFT、组内相对优势和教师分数。评测时注意三个层次：一条预测是否答对、看的是不是合适证据、能否说明证据够不够。[Hugging Face 视觉语言入门](https://huggingface.co/blog/vlms) · [TRL 的 SFT 文档](https://huggingface.co/docs/trl/sft_trainer) · [GRPO 入门](https://huggingface.co/docs/trl/grpo_trainer) · [Vision-OPD 官方实现](https://github.com/VisionOPD/Vision-OPD)

固定原论文、页码、裁剪范围和校验值见 [图源记录](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-11-30/assets/SOURCES.md) 和 [清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-11-30/manifest.json)。
