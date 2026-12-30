# VLM 训练与后训练论文精读 · 2026-12-30

## 论文速读

### 1. Duet-OPD｜给小模型的看图与推理步骤分别配老师

小模型解几何题时，既要从图上看出角度，也要在知道角度后做计算。文本老师适合教后半段，但它在需要看图的位置也会自信地猜。作者让学生先自己解题，再把同一份答案分别放到有图和无图条件下检查。对图片敏感的位置交给看得见图的老师，其余位置交给文本老师。没有视觉老师时，用冻结的初始学生守住读图能力。三种 2B–3B 学生都获得了更高的推理均分。[读精读](#paper-duet)

### 2. CodePlot-CoT-R1｜让模型画辅助线，也学会何时收起画笔

模型解空间数学题时可以写绘图代码、运行后看图，再回到推导。作者先用带图和代码的解题示范教会这一步，再对文字推理和绘图代码分别打分并调节更新幅度。这样，答对题不会自动替错误示意图开脱，简单算术也无需为了得分而画图。32B 实验的 Math-VR 答案正确率从 22.1% 升至 26.3%，错误脚本比例从 0.2% 降至 0.1%。[读精读](#paper-codeplot)

### 3. Code2Pref｜用可执行的改动制作有理由的图像偏好

给模型两张图并宣布哪张更好，它可能记住画风，却没学会数花或找文字错误。作者先把要求写成可检查的规则，再用矢量代码只改一个目标错误，或者从多次独立生成中按规则挑一对。通过质检的差异会给奖励模型一个理由标签，模型仍只看图。9B 模型在 MMRB2 文生图子集的整体准确率上达到 69.2%，同骨干零样本为 66.2%。[读精读](#paper-code2pref)

### 4. STaR-VL｜先学认物体，再学记住它何时移动

零散快照能让机器人认出番茄，却很难还原它的移动路线。作者先训单帧定位，再让模型读结构化事件记录学习维护记忆，最后把记录换成带时间标记的图片。三步各训练一个小适配器，奖励随任务改变。同一个 3B 骨干在 SpaMEM 主测试集的视觉综合分从 21.85 到 47.60。事件顺序仍依赖取帧和时间标签。[读精读](#paper-star)

### 5. DualCon-VG｜让多数预测先投票，再检查它们有没有看对

没有标注框时，模型可以为同一句描述猜多个位置，但多数候选也可能一致指错。作者给每个框算两种分数：和其他框有多一致，抹掉框内细节会让原描述变得多难预测。综合分最高的候选用作临时标注，再训练模型。在 256 条无标注适配样本下，3B 模型的 GroundingSuite 整体准确率从 69.0% 到 73.0%。[读精读](#paper-dualcon)

## 技术精读

本期窗口为 2026-11-30 至 2026-12-30，按北京时间记录 arXiv v1 提交日期。五篇均核查原文和历史索引。32B 的 CodePlot-CoT-R1 作为工具调用对照，其余主实验覆盖 2B–9B。原论文数值、本文算例和复现建议分别标注。实际执行环境为 macOS 本机补位，沿用已授权的 SSH。

<a name="paper-duet"></a>

### 1. Duet-OPD · 按一份学生答案内的 token 分配教师

2026-12-26 首发。关注小型 VLM 蒸馏的读者可先读第 3 节架构，第 4 节看纯文本教师怎样影响感知准确率。作者仓库公开了 duet、configs 和 evaluation 目录，本文未运行其训练实验。[原文 v1](https://arxiv.org/pdf/2612.42664v1) · [官方代码](https://github.com/WenxuanZhu1103/Duet-OPD) · [PyTorch KLDivLoss 入门](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html)

#### 1.1 从图上抄到的事实应该由谁监督

普通离线蒸馏让学生模仿事先写好的答案。这里的 on-policy 表示先从正在训练的学生采样，再让教师在学生真的走到的前缀处提供分布。图中读到 30 度是一次视觉判断，后面反复写 30 度是引用前文。若让不看图的教师统一监督，错误出现在事实进入序列的第一步，后续计算再好也会沿着错误前提走下去。

![Duet-OPD 路由图](assets/duet-method.png)

图源为 [Duet-OPD v1 Figure 2，PDF 第 3 页](https://arxiv.org/pdf/2612.42664v1#page=3)。从左向右读，同一学生轨迹做有图和去图前向，图中橙色表示响应内图像敏感度最高的 20%，蓝色走文本老师。有图老师与冻结初始学生是两种实验条件。

#### 1.2 JSD 为什么能把两类位置分开

设 $`x=(I,q)`$ 表示图片和问题，$`y_{\lt t}`$ 是已经生成的前缀。把同一前缀固定，分别从评分模型拿到完整词表分布 $`p_t(v)=\pi_s(v\mid I,q,y_{\lt t})`$ 与 $`q_t(v)=\pi_s(v\mid \widetilde I,q,y_{\lt t})`$。$`v`$ 为任一词表 token，$`\widetilde I`$ 默认是移除图片；$`\pi_s`$ 在双教师模式是当前学生，单教师模式是冻结初始学生。令 $`m_t=(p_t+q_t)/2`$，论文式 2 可展开为

```math
s_t=\tfrac12D_{\mathrm{KL}}(p_t\Vert m_t)+\tfrac12D_{\mathrm{KL}}(q_t\Vert m_t)
```

这里 $`D_{\mathrm{KL}}(a\Vert b)=\sum_v a(v)\log(a(v)/b(v))`$。两路预测一样时，每项概率比为 1，敏感度归零。用中点代替直接拿有图分布除以去图分布，交换输入不会改分数。由于 $`m_t(v)\ge p_t(v)/2`$ 且也至少是 $`q_t(v)/2`$，用自然对数时两项都至多为 $`\log 2`$。按本响应的分数排序，取前 20% 得到 $`V`$，余下为 $`R`$。这个规则测量条件分布变化，有图高分并不能保证视觉事实正确。

**数值算例，本文演示。** 假设某位置只能输出“30”和“60”，有图概率为 $`(0.9,0.1)`$，去图为 $`(0.5,0.5)`$。中点是 $`(0.7,0.3)`$。两项 KL 约为 0.116 和 0.087，JSD 约 0.102 nats。如果后续一步在两条件下均为 $`(0.9,0.1)`$，JSD 为零。第一次写角度和重复使用角度因此可以被路由到不同教师。

#### 1.3 从词表反向 KL 到分组损失

学生分布是 $`P_t(v)=\pi_\theta(v\mid I,q,y_{\lt t})`$，教师分布是 $`T_t(v)=\pi_T(v\mid x_T,y_{\lt t})`$。文本教师的 $`x_T=q`$，视觉教师或初始学生取 $`x_T=(I,q)`$。论文式 1、3、4 可写为

```math
\begin{aligned}
D_t(T)&=\sum_v P_t(v)\log\frac{P_t(v)}{T_t(v)},\\
\mathcal L&=\frac{\lambda}{|V|}\sum_{t\in V}D_t(T_V)
 +\frac{1-\lambda}{|R|}\sum_{t\in R}D_t(T_R).
\end{aligned}
```

$`T_V`$ 是视觉教师或冻结学生，$`T_R`$ 是文本教师，$`\lambda=0.5`$。反向 KL 可写成学生分布下 $`\log P_t-\log T_t`$ 的期望，学生在教师认为不太可能的 token 上堆概率会付出损失。固定采样前缀和路由时，教师不更新。两组先各自平均，使视觉位置占 20% 时每个视觉 token 的系数约是其他位置的四倍，推得 $`(0.5/0.2)/(0.5/0.8)=4`$。论文用相同加权却只有视觉教师的 VA-OPD，来检查仅重加权是否能解释提升。

```text
for each batch of image-question pairs:
    sample four responses from the current student for each question
    on each response prefix, compute visual and image-removed scores
    mark the response-relative top 20 percent by JSD
    apply visual teacher or frozen visual student to marked positions
    apply text-only teacher to other positions
    average each token group, combine the reverse KL, update student
```

#### 1.4 数据、结果和单教师能守住什么

训练问题采用 H-OPD 发布的多模态推理数据。每步 16 题、每题 4 轨迹、上限 4096 新 token，训练 300 步。AdamW 峰值学习率 $`3\times10^{-6}`$，10 步 warmup 后走余弦调度。学生分别为 Qwen2.5-VL-3B、Qwen3-VL-2B、InternVL3.5-2B，视觉教师相应为 7B、4B、4B。文本教师是 Qwen3-4B-Instruct-2507。作者在 Qwen3-VL 单 H200 条件报告 101 秒/训练步，LEGO-OPD 134 秒/步。表述只覆盖该配置下的比较。

![Duet-OPD 双教师结果](assets/duet-main.png)

图源为 [Duet-OPD v1 Table 2，PDF 第 5 页](https://arxiv.org/pdf/2612.42664v1#page=5)。按三个学生区段横读最右 Reas.、Perc.、All 列，同组比较底座、H-OPD、LEGO-OPD 与 Duet。与最强基线 LEGO-OPD 比，三个 All 分别为 46.7、50.5、52.6，高 2.1、0.6、2.0 个百分点。Qwen3-VL-2B 的 Reas. 从 35.7 升至 39.1、Perc. 从 63.7 到 64.1。All 汇总时 CHAIR 幻觉率按 100 减去原值计，原 CHAIR 列则越低越好。

![Duet-OPD 教师和图像扰动消融](assets/duet-ablation.png)

图源为 [Duet-OPD v1 Tables 4–5，PDF 第 7 页](https://arxiv.org/pdf/2612.42664v1#page=7)。同一学生与评估协议下，VL-OPD 和 VA-OPD 的 Reas. 是 36.1 与 37.0，Duet 为 39.1；Perc. 分别为 64.1、63.8、64.1。去图改成缩至 10% 分辨率时，All 从 50.5 到 50.0。这些消融只以 Qwen3-VL-2B 作为底座。单教师表 3 报告三种学生的 Reas. 31.8、39.1、41.2，感知均分距原底座都在 1 点内。纯文本 Vanilla OPD 的感知则明显退化。

**复现与边界。** 可先记录图像消融前后的词表分布、每类 token 的有效个数、教师各自 top-k 及平均 KL，再做 20% 路由。保持新旧响应采样与裁剪评测参数一致，特别是 BLINK 的贪婪解码和其他多样本评测的差异。固定比例会让极短、纯文本可解或视觉证据密集的样本也强制分组。共享输出词表以及视觉老师在细节上比学生更可靠，都是迁移到别的家族前要实测的条件。当前曲线为同一论文的受控比较，尚无独立训练复核。

<a name="paper-codeplot"></a>

### 2. CodePlot-CoT-R1 · 让绘图和推理领取各自的奖励

2026-12-29 北京时间首发，arXiv UTC 提交日为 12-28。主实验是 32B 全参数训练，对小模型有参考价值的是工具观察掩码、代码级别奖励与分轨 KL。未核验到独立的作者训练代码仓库。[原文 v1](https://arxiv.org/pdf/2612.45386v1) · [Matplotlib pyplot 入门](https://matplotlib.org/stable/tutorials/pyplot.html) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)

#### 2.1 模型的解题轨迹为什么会包含一张自己画的图

输入既可以是纯文本题也可以带图。模型输出文字推理，当生成专用边界内的 Python 绘图块时，执行器渲染并把图插回上下文。模型看到补出的几何点、极值或函数交点，再决定是否追加一次绘图和如何作答。训练时观察图是环境返回，生成文字和代码才是可获得梯度的模型动作。作者先训 MatplotCode 把现有图转换成绘图代码，再用它构造可执行的中间图示范。

![D-GRPO 按动作分配奖励](assets/codeplot-method.png)

图源为 [CodePlot-CoT-R1 v1 Figure 7，PDF 第 8 页](https://arxiv.org/pdf/2612.45386v1#page=8)。左侧多条轨迹共享一题，中间把推理和代码分两路评分，右侧配 80/20 的目标权重和不同强度的 KL。图中环境图像进入上下文，不作为被优化 token。

#### 2.2 奖励分流与加权推导

设 $`r_{\mathrm{ac}}`$ 为整题正确的二值奖励，$`r_{\mathrm{ps}}`$ 为归一化过程得分，$`\bar r_{\mathrm{fig}}`$ 为渲染图评分平均。每张非空图按数学条件一致、图形无严重裁切、标签可读三项二值取均值，空图或失败拿不到相应图像奖励。论文式 5–6 是

```math
\begin{aligned}
R_{\mathrm{reas}}&=\alpha_{\mathrm{ac}}r_{\mathrm{ac}}+(1-\alpha_{\mathrm{ac}})r_{\mathrm{ps}},\\
R_{\mathrm{code}}&=(1-\alpha_{\mathrm{fig}})R_{\mathrm{reas}}+
 \alpha_{\mathrm{fig}}\bar r_{\mathrm{fig}} .
\end{aligned}
```

两个系数为 0.8 与 0.3。失算但画图正确的轨迹可能在代码分支仍获部分奖励。两路奖励分别在同一题的 $`G`$ 条采样中进行标准化，代码统计只用实际调用绘图的轨迹。设 $`c`$ 表示分支，$`\mu_c,\sigma_c`$ 为组内均值、标准差。方差下限防止低离散度把小差距放大。$`f_{i,c}`$ 是轨迹 $`i`$ 上该类 token 占比，$`w_c`$ 是 0.8 或 0.2，$`w_{\max}=3`$。

```math
\begin{aligned}
\widehat A_{i,c}&=\frac{R_{i,c}-\mu_c}{\max(\sigma_c,\sigma_{\min})},\\
\widetilde A_{i,t}&=\min(w_{\max},w_c/f_{i,c})\,\widehat A_{i,c},
 \qquad t\in T_{i,c}.
\end{aligned}
```

若不触发权重上限，对一条混合轨迹求和可得到 $`f_{i,c}|T_i|\,(w_c/f_{i,c})=|T_i|w_c`$，于是冗长的代码不会仅凭 token 多占据大部分优势项。纯文字轨迹直接用原推理优势。$`T_{i,c}`$ 是该类生成 token 位置集合，$`T_i`$ 是这条轨迹全部生成 token，$`N_T=\sum_i|T_i|`$。

```math
\begin{aligned}
\rho_{i,t}&=\frac{\pi_\theta(y_{i,t}\mid c_{i,t})}
                 {\pi_{\mathrm{old}}(y_{i,t}\mid c_{i,t})},\\
C_{i,t}(A)&=\min(\rho_{i,t}A,\,
    \mathrm{clip}(\rho_{i,t},1-\epsilon_l,1+\epsilon_h)A),\\
J&=\mathbb E\!\left[\frac1{N_T}\sum_i\sum_{t\in T_i}
   \{C_{i,t}(\widetilde A_{i,t})-\beta(t)D_{i,t}\}\right].
\end{aligned}
```

$`c_{i,t}`$ 是题面、此前生成文字和已渲染观察。$`\pi_\theta`$ 为当前策略，$`\pi_{\mathrm{old}}`$ 为采样策略。$`C_{i,t}`$ 取原比例和截断比例两者较保守的一项，降低一次更新过大的影响。$`D_{i,t}`$ 是到冻结 SFT 策略的逐 token KL 项，代码与推理使用 $`\beta_{\mathrm{code}}=0.03`$ 和 $`\beta_{\mathrm{reas}}=0.0002`$，训练最小化 $`-J`$。

**数值算例，本文演示。** 某轨迹最终答案错，过程得 0.5，图像得 1，推理奖励 0.1，代码奖励 0.37。若文字占 40%、代码占 60%，对应乘数为 2 和约 0.333，未触顶时加权 token 贡献比例对应 0.8 与 0.2。设代码组均值为 0.30、标准差 0.05，取论文的 $`\sigma_{\min}=0.25`$ 后代码优势为 0.28，避免按 0.05 除得到 1.4。

```text
use image-to-code training to get a MatplotCode starting checkpoint
SFT on text, plotting actions and returned visual observations
for each problem, sample trajectories with a bounded plot budget
evaluate answers, process rubrics and nonblank diagram quality
normalize rewards by branch and broadcast only to matched action tokens
maximize clipped objective with the branch-specific reference penalty
```

#### 2.3 训练规模和效果该如何读

Math-VR 有 89,075 道独立题，其中训练 86,575、测试 2,500。中英文成对整理，同一道题的两种语言不能当成两道独立题。ImgCode-8.6M 的干净几何和函数图子集用于 MatplotCode，GPT-4.1 参与候选图的质量选择。底座为 Qwen2.5-VL-32B-Instruct。作者报告 SFT 两阶段各约 36 小时、64 张 H800，对应两阶段约 4608 H800 GPU 小时的本文估算。RL 从 SFT 学生起步，12,035 道题，40% 纯文本、60% 多模态，组大小 8、1000 步、每题最多 2 次图像观察和 6144 新 token。峰值学习率 $`2\times10^{-6}`$。论文给出 RL 设置，未给出可与 SFT 时长等口径直接相加的 RL 用时。

![CodePlot-CoT-R1 原论文主表](assets/codeplot-main.png)

图源为 [CodePlot-CoT-R1 v1 Table III，PDF 第 11 页](https://arxiv.org/pdf/2612.45386v1#page=11)。阅读 Overall 的过程分 PS 与答案正确率 AC，32B 原底座 33.7/10.0，SFT 为 47.0/22.1，D-GRPO 后为 50.8/26.3。分子集看，最终文本 AC 36.4%、图文 AC 19.6%，工具尚未抹平图文题难度差。顶端模型组是闭源或 100B 以上，表中的 thinking 标记与模型规模不同，方法增益主要看同 32B 底座相邻三行。

![D-GRPO 消融](assets/codeplot-ablation.png)

图源为 [CodePlot-CoT-R1 v1 Table VI，PDF 第 11 页](https://arxiv.org/pdf/2612.45386v1#page=11)。同训练池下，Uniform GRPO 的 AC 为 18.9%、脚本失败率 4.0%，完整方法为 26.3% 和 0.1%。取消重加权后 AC 为 24.1%，取消分轨 KL 时失败率回升至 1.2%，去掉图奖励 AC 为 23.8%。Table VII 显示 GSM8K 作图率 76.3% 到 47.0%，准确率 81.3% 到 91.0%，反映工具选择变化而非单纯增加调用。

**复现与边界。** 先在极小图形集合对齐作图分隔符、回传图掩码、空图和执行超时统计。用独立样本审核奖励 VLM 对出图和答案的判断，分开记录脚本通过率、每题调用次数与按题类的 AC。主实验仍是 32B 及多卡训练，较小模型能否同时达到可执行代码率和视觉推理质量需要单测。视觉评分规则关注图形条件、边界和标签，不保证辅助图真能提高证明质量。


<a name="paper-code2pref"></a>

### 3. Code2Pref · 把偏好差异写成可执行约束

2026-12-29 北京时间首发。任务是教 VLM 比较两张生成图，并让该判官指导扩散模型的对齐。作者项目页可以访问，未核验到独立训练仓库。[原文 v1](https://arxiv.org/pdf/2612.45136v1) · [作者项目页](https://tyxiong23.github.io/code2pref/) · [MDN SVG 入门](https://developer.mozilla.org/en-US/docs/Web/SVG/Tutorials/SVG_from_scratch) · [verl 文档](https://verl.readthedocs.io/en/latest/)

#### 3.1 用程序控制“这对图到底差在哪”

假设指令为“花瓶上方有三朵红花”。普通偏好数据的两张图可能同时改变物体、布局和美术风格，模型很难确定差别来源。作者先把要求转成能执行的断言，例如花有三朵、颜色是红色、位于瓶口上方，再用同一个初始 SVG 改其中一项，渲染出正负图。也可以分别生成多个 SVG 后按通过规则数选择赢家和输家。数据保存差异，判官训时输入只有两张图和文字指令。

![Code2Pref 构造、训练与使用](assets/code2pref-method.png)

图源为 [Code2Pref v1 Figure 2，PDF 第 3 页](https://arxiv.org/pdf/2612.45136v1#page=3)。从上面三列看 Plan、Generate 和 Verify，下面看自然化、偏好数据和奖励训练。Edit 的受控差异和 Resample 的独立候选在 Verify 时采用不同逻辑，最终都转换为相同输入格式。

#### 3.2 约束、渲染和 GRPO 奖励为什么要分开

以 $`x`$ 为提示词，$`C(x)`$ 是约束集合，$`z`$ 为 SVG 程序，$`\mathcal R(z)`$ 为确定性渲染。谓词 $`V(z,c)\in\{0,1\}`$ 对约束 $`c`$ 返回真假，解耦了可检查的结构与像素表现。对于 Resample，作者以约束计数选极值并记录差异：

```math
\begin{aligned}
s(z)&=\sum_{c\in C(x)} V(z,c),\\
\Delta C&=\{c\in C(x):V(z_A,c)\ne V(z_B,c)\}.
\end{aligned}
```

$`z_A,z_B`$ 分别是两份代码，$`\Delta C`$ 为判断不一致之处；独立生成取最高与最低得分，同分样本丢弃，额外由 VLM 防止整体偏好和程序排序严重冲突。Edit 每题计划一到三处变更，检查实际像素改动范围和修改是否生效，失败可带反馈重试最多三轮。可选自然化用同一编辑指令 $`u`$ 和同一随机种子 $`\xi`$ 得到 $`\widetilde I_k=\mathcal N(\mathcal R(z_k);u,\xi)`$，$`k`$ 为 A 或 B；再查改变是否被编辑模型抹掉。共享随机性减少画风差异，但不保证两图只有目标不同。

令 $`o`$ 为判官生成的解释和裁决，$`y`$ 为数据记录的优胜者，$`S`$ 为核对解释的评分器。原文总体奖励为

```math
\begin{aligned}
r_{\mathrm{verdict}}(o,y)&=\mathbf 1[\mathrm{parse}(o)=y],\\
r_{\mathrm{aux}}(o,\Delta C)&=\mathbf 1[S(o,\Delta C,y)=\mathrm{correct}],\\
r(o)&=r_{\mathrm{verdict}}(o,y)+\alpha r_{\mathrm{aux}}(o,\Delta C).
\end{aligned}
```

$`\mathbf 1`$ 表示条件成立得 1，$`\alpha=0.2`$ 控制理由信用。裁决和理由分别比较是为了区分猜对左右与观察到差异。解释评分使用训练奖励模型对应的 LLM 骨干。对同一对图采样 $`G=5`$ 次，优势 $`A_i=(r_i-\bar r)/\mathrm{std}(r)`$ 分别减均值、除组标准差，组内每条回复的所有生成 token 共用该优势。GRPO 使用当前与采样策略逐 token 概率比裁剪，另加 $`\beta=0.01`$ 的参考模型 KL；最小化负目标。裁剪机制见上一节，代码和差异元数据都没有交给判官做输入，$`\Delta C`$ 仅用于奖励评分。

**数值算例，本文演示。** 若 A 满足三条、B 只少一朵花，比较理由应落在数量差。五次作答的奖励为 $`(1.2,1,0,1,0)`$，总体均值 0.64，按总体标准差约 0.528，第一条优势约 1.06，其中只猜对的 1 分答案优势约 0.68。区分理由的奖励让正确归因比相同裁决拿到更强的学习信号。

```text
sample an HPDv3 prompt and optionally reuse one image as SVG reference
compile count, relation, appearance and text constraints
generate a controlled edit pair or rank independent SVG candidates
render and verify both pixels and checked predicates
optionally naturalize an edit pair symmetrically and recheck it
sample judge responses and optimize verdict plus difference-aware reward
```

#### 3.3 结果、训练花费和可迁移的信号

作者从 HPDv3 随机取 10,000 条提示并保留单张参考图，抛弃原始人类偏好标签。构造由 GPT-5.6-sol 驱动，可选自然化模型为 Qwen-Image-Edit-2511。奖励模型用 Qwen3-VL-8B-Instruct 与 Qwen3.5-9B，两者都以 verl 训练 200 步，全局 batch 256，最大生成长度 4096，温度 1.0，学习率 $`10^{-6}`$。按每个批次中的图对数量乘步数和五条轨迹，可估计有 256,000 个 rollout 槽位，实际 token 数、去重样本量与 GPU 时数无法由此推出。论文没有提供足以核算完整数据构建和奖励训练开销的 GPU 时数。

![Code2Pref 偏好对判断主结果](assets/code2pref-main.png)

图源为 [Code2Pref v1 Table 1，PDF 第 6 页](https://arxiv.org/pdf/2612.45136v1#page=6)。每对图交换左右各评一次以降低位置偏差。看 MMRB2 Overall，8B 的底座 60.5，Edit 63.7，Resample 64.6；9B 底座 66.2，Edit 69.2，Resample 68.2。9B HPDv3 人类偏好训练在 HPDv3 自身测试更强，跨数据分布的比较要保留各列。下游 Table 2 的 GenEval 总分是 SD3.5-Medium 未调整 67.7，用未微调 9B 判官训练 74.4，用 Code2Pref-9B Edit 训练 78.6。GenEval2 的 GM 列在 Resample 为 22.4，Edit 为 21.9，不同 benchmark 侧重点不同。

![Code2Pref 消融表](assets/code2pref-ablation.png)

图源为 [Code2Pref v1 Table 3，PDF 第 9 页](https://arxiv.org/pdf/2612.45136v1#page=9)。8B 按同一构造模式往下读组件消融。Edit 平均 71.8，去源码控制降到 69.1；Resample 从 73.3 降到 70.3。两组去辅助奖励均少 0.6 点。Edit 去 Verify 少 1.4 点，表示可执行规则之后仍需要质检。

**复现与边界。** 一个低成本起点是只实现数目、空间关系和颜色三个谓词，构造 100 对审核样例，测幅度相近的结构错误能否引起一致裁决。分开追踪 SVG 可渲染率、计划修改执行通过率、自然化后差异保存率和双向图序一致率。艺术偏好、真实光照和复杂细节难用当前谓词表示。作者用通用偏好基准和文生图组件指标，不能替代专门面向真实拍摄图的偏好检查。

<a name="paper-star"></a>

### 4. STaR-VL · 分阶段学习感知、符号记忆和图像历史

2026-12-28 首发。按 arXiv v1 的实验设置阅读。检索未核验到专用公开训练仓库。文章包含适配器组合、对照预算、分任务奖励与完整附表。[原文 v1](https://arxiv.org/pdf/2612.44164v1) · [LoRA 文档](https://huggingface.co/docs/peft/main/conceptual_guides/lora) · [PyTorch GRU 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)

#### 4.1 为什么把“认出来”和“记下变化”分开训

同一个房间里，番茄可能从餐台被移到床上，再进冰箱。终止时的图片可能只能告诉模型最终位置，不能补出中途事件。作者将任务拆为 P、M、V 三阶段。P 训练单帧物体识别、定位和深度，扩展到计数等感知目标。M 用结构化场景变更练习有状态记忆。V 继承已学习能力，用少量带时间标签的 RGB 帧做相同结构的问答。三阶段各自先 SFT 再 RL，LoRA 插入语言模型的注意力与前馈投影。

![STaR-VL 各阶段如何组合](assets/star-method.png)

图源为 [STaR-VL v1 Figure 1，PDF 第 2 页](https://arxiv.org/pdf/2612.44164v1#page=2)。从 P 单帧、M 符号轨迹读到 V 图片历史。图中 M 有循环记忆模块 RMM，V 的主模型接收抽样 RGB 帧与时间标签，不能将符号事件日志输入视为视觉模型推理的条件。

#### 4.2 用状态更新压缩符号历史

在观察时间 $`t`$，第 $`i`$ 个 token 向量为 $`x_{t,i}\in\mathbb R^d`$。池化向量 $`q`$ 是学出来的，$`d`$ 为嵌入维度，$`\mathrm{LN}`$ 为层归一化，$`h_t`$ 是循环状态。论文第 3.2 节写成

```math
\begin{aligned}
a_{t,i}&=\mathrm{softmax}_i(q^\top x_{t,i}/\sqrt d),\\
u_t&=\mathrm{LN}\!\left(\sum_i a_{t,i}x_{t,i}\right),\\
h_t&=\mathrm{GRU}(u_t,h_{t-1}),\\
m_{t,k}&=W_k\,\phi(h_t+\tau_t)+b_k,\qquad k=1,\ldots,K .
\end{aligned}
```

$`a_{t,i}`$ 汇总同一次观察之内的 token，前后时刻之间只传 $`h_t`$。$`u_t`$ 是当前事件摘要，$`\tau_t`$ 是时间嵌入，$`\phi`$ 是共享非线性映射，$`W_k,b_k`$ 为每个记忆槽的读出映射。主级联用 $`K=64`$，单适配器对照用 $`K=4`$。记忆槽作为文本解码前缀，混合模式另拼接显式历史文本。把过去压到固定长度时，容量无需随帧数增长，但过期信息可能覆盖仍有价值的物体轨迹。

#### 4.3 三种优势估计对应三种训练问题

列表和字典用集合 F1，定位用 IoU，路径用一减归一化编辑距离，计数精确匹配，深度用截到零的相对误差补数。对于 QA-dict，论文主要奖励物体清单 F1，SFT 才监督完整字段。令 $`R^{(j)}`$ 是阶段 $`j`$ 的任务奖励，$`\mu_R,\sigma_R`$ 是同题组统计量，$`\bar R_{\tau(t)}`$ 为当前任务的移动平均，$`\tau(t)`$ 表示第 $`t`$ 次样本的任务类型。附录式 10–12 分别是

```math
\begin{aligned}
A_k^{(P)}&=(R_k^{(P)}-\mu_R)/(\sigma_R+\epsilon),\\
A_t^{(M)}&=\mathrm{clip}(R_t^{(M)}-0.5,-0.3,0.5),\\
A_t^{(V)}&=R_t^{(V)}-\bar R_{\tau(t)},\\
\bar R_j&\gets\alpha_{\mathrm{EMA}}\bar R_j+(1-\alpha_{\mathrm{EMA}})R_t^{(V)} .
\end{aligned}
```

第一式比较同题采样，第二式把早期失误的负梯度截小，第三式跟踪同一任务近期难度。对于 M/V，令 $`\ell_i=\log\pi_\theta(\hat y_i\mid\mathrm{context})`$，$`\ell_i^{\mathrm{ref}}`$ 是冻结参考在同前缀的对数概率，$`N`$ 是纳入该项的 token 数目，从式 2–4 可概括两部分

```math
\mathcal L=-A\,\mathrm{mean}_{i\in T}\ell_i+
  \lambda_{\mathrm{ref}}\,\frac{1}{N}\sum_i(\ell_i-\ell_i^{\mathrm{ref}})^2 .
```

$`T`$ 是策略项里的 token 位置，M 只用前 30 个答案 token，V 用全部生成答案；$`\lambda_{\mathrm{ref}}`$ 为锚定系数。P 使用论文给出的 KL 估计，不适用这条平方替代式。平方项惩罚对参考的双向偏离，与固定参考一致便为零；它并非对全部词表求精确 KL。

**数值算例，本文演示。** 真值物体为番茄、蛋、杯子，预测为番茄和杯子，精确率 1、召回率 2/3，F1 是 0.8。M 阶段优势为 $`0.8-0.5=0.3`$。若 V 的该任务近期均值 0.65，同一奖励产生 0.15 的优势。若改为清单全对而时间端点全错，论文 QA-dict 奖励仍可能为 1，这解释了为什么看高训练回报还需要单独验事件顺序。

```text
train perceptual LoRA on frame QA, then improve it with same-prompt rollouts
learn symbolic LoRA and recurrent pooling on structured observations
merge the inherited adapters and attach a new visual LoRA
sample ordered RGB frames with time tags and fit typed structured outputs
reinforce per-task rewards against the visual EMA and frozen reference
evaluate object recall, relations, changes and tracking separately
```

#### 4.4 核心结果、输入敏感性和预算边界

SpaMEM 训练集 10 栋房屋、5,648 张 RGB 快照、6,011 条查询。Set 1 是 5 栋未参与训练的房屋，2,576 张快照、2,742 条查询。主要 V 分支中 3B 输入 3 帧、7B 输入 2 帧。附录的固定容量对照用 rank-16 适配器与 4 个记忆槽，给出每任务 1,000 步 SFT、500 步 RL 和相同更新预算，不能据此估算主级联的总 GPU 小时。

![STaR-VL 主任务评估](assets/star-main.png)

图源为 [STaR-VL v1 Table 4，PDF 第 6 页](https://arxiv.org/pdf/2612.44164v1#page=6)。上半表是视觉历史 V-score，下半是符号历史 M-score，计算均基于各自输入。3B 底座视觉 21.85，SFT-only pmv 为 37.0，完整级联 47.60。相同骨干的 Joint r16 和 Joint r48 分别为 38.50 和 40.80。另一个固定容量 staged/Full 奖励对照三种子均值 50.28，标准差 0.35，其奖励、记忆槽和适配器结构与主级联不同。

![STaR-VL 适配器消融](assets/star-ablation.png)

图源为 [STaR-VL v1 Figure 4，PDF 第 9 页](https://arxiv.org/pdf/2612.44164v1#page=9)。左侧是 Recall、Track、Detect 与 Accumulate 四组的均值，与主表十任务 V-score 列的聚合口径不同。右侧逐组看，完整 PMV 为 53.6，MV 为 46.9，PV 为 46.3，V 为 41.4。Table 6 中，时间标签乱序后 V-score 47.60 降至 34.40，去掉后 32.30，而物体召回 SOR-M 从 98.50 只降至 96.20。用更多帧也有帮助，3B 从 3 到 16 帧时 47.60 到 52.40。

**复现与边界。** 用按房屋分割的事件数据，检查阶段间适配器合并是否正确，将 SFT-only、pooled adapter 与 staged adapter 用同一采样预算比较。至少做标签乱序、去除时间标签和增加帧数的对照。稀疏采样对短暂发生又撤销的事件存在信息缺失，即使训练很好也未必可恢复。奖励清单遗漏的轨迹与起止时间是单独的失效维度，对真实长视频、跨房屋和不同场景移动要分别核验。

<a name="paper-dualcon"></a>

### 5. DualCon-VG · 在无框标签的测试分布上做定位适配

2026-12-28 首发。作者原文注明将公开代码和数据，所列版本的 GitHub API 目前返回 404。原文第 3 节给候选框选择和优化，表 11 给实测开销。[原文 v1](https://arxiv.org/pdf/2612.44342v1) · [原文指定仓库](https://github.com/deng-ai-lab/DualCon-VG) · [Torchvision box IoU 文档](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)

#### 5.1 把“找框”反过来做一次“读框”

给定图和“黄线旁边的小石块”，模型反复生成位置框。只做投票会把大多数预测聚集的位置当对，哪怕那处是另一块石头。于是作者反过来将每个候选框画在图上，询问框内内容，并比较真实像素与框内按 RGB 通道均值填充后的两种图。若原描述里的“小石块”只有在原始图里容易读出来，该候选得到额外支持。选出伪标签后，再用定位奖励训练策略。

![DualCon-VG 空间和语义验证路径](assets/dualcon-method.png)

图源为 [DualCon-VG v1 Figure 2，PDF 第 6 页](https://arxiv.org/pdf/2612.44342v1#page=6)。第一行读取采样的框与 IoU，第二行还有同一语言目标的两次前向，右端综合评分选择伪框并回到 GRPO。两条评分路径都以策略自己生成的框为候选，能重排已有结果。

#### 5.2 从软投票到遮挡前后的条件概率

设 $`b_i`$ 为第 $`i`$ 次采样的候选框，$`G`$ 为组大小，IoU 是交集面积除以并集面积。论文式 5 的空间分数是

```math
s_i^{\mathrm{spa}}=\frac1{G-1}\sum_{j\ne i}\mathrm{IoU}(b_i,b_j).
```

这是不含自己的平均相似度。把重叠换成仅有 0 或 1 的相同框判定时，它退化为“同地点出现几次”的票数比例。连续坐标下两个边界稍有差别的框仍能互相支持。

设 $`\tau_t`$ 是原指令第 $`t`$ 个 token，$`\psi`$ 是从框反推描述的固定提示，$`\widetilde I_i`$ 为原图加标框，$`\widetilde I_i^{\prime}`$ 保留标框但均值填充框内。保持此前的原指令前缀相同，做 teacher forcing 得到 $`p_{i,t}`$ 与 $`p_{i,t}^{\prime}`$。式 8–13 依次比较两路概率、压缩极端值、按置信度降权、聚合：

```math
\begin{aligned}
d_{i,t}&=\log p_{i,t}-\log p_{i,t}^{\prime},\\
u_{i,t}&=\tanh(d_{i,t}/2)
  =\frac{p_{i,t}-p_{i,t}^{\prime}}{p_{i,t}+p_{i,t}^{\prime}},\\
\ell_{i,t}&=\log(p_{i,t}+p_{i,t}^{\prime}),\qquad
  \gamma_i=Q_{\rho}(\{\ell_{i,t}\}_{t=1}^T),\\
s_i^{\mathrm{sem}}&=\frac1T\sum_{t=1}^T
  \sigma(\ell_{i,t}-\gamma_i)\,u_{i,t}.
\end{aligned}
```

其中 $`Q_\rho`$ 为候选内部的置信度分位数，$`\rho=0.25`$，$`\sigma`$ 是 sigmoid，$`T`$ 是指令长度。恒等式来自 $`\tanh(d/2)=(e^d-1)/(e^d+1)`$ 和 $`e^d=p/p^{\prime}`$。两概率都极小时相对差仍可能很大，故乘上置信度权重。最后仍除以 $`T`$ 而非权重总和，这会整体压低低置信候选的贡献。代码实现可用 log-softmax 与 logsumexp 避免极小概率直接相除，候选参考前向按相同前缀批处理。

#### 5.3 伪标签如何进入奖励

论文式 15–17 等权相加，令 $`g`$ 为分最高的框编号，$`\hat b`$ 为该框。普通定位用 IoU 作为各样本的奖励，GUI 则延用 GUI-G1 的任务奖励，其最终评价看预测框的中心在不在真实框里。

```math
g=\arg\max_i(s_i^{\mathrm{spa}}+s_i^{\mathrm{sem}}),\qquad
\hat b=b_g,\qquad r_i=\mathrm{IoU}(b_i,\hat b).
```

再从一组 $`r_i`$ 减组均值、除组内标准差建立优势，乘采样策略之比的裁剪项，用到参考模型的 KL 约束，实现见原文式 2–3。$`G`$ 条轨迹共享同一个伪标签，一次选择错误会把整组朝错方向推。仅做 DualCon 的变体只选框、不更新模型，完整 DualCon-VG 用自标注继续训练。

**数值算例，本文演示。** A 的空间分 0.50，B 为 0.40。若各自的单 token 原图/填充概率为 A 的 0.54/0.50 与 B 的 0.60/0.20，$`u_A\approx0.038`$、$`u_B=0.50`$。单 token 时分位数等于该 token 的置信度，权重各为 0.5，综合分约为 A 的 0.519 与 B 的 0.65，便重排为 B。若 $`\mathrm{IoU}(A,B)=0.25`$，选 B 后两条的奖励分别是 0.25 与 1.0。示例说明语义证据可以赢过较弱的共识差距。

```text
sample a group of candidate boxes for each unlabeled image and instruction
compute mean IoU against all other boxes
for each candidate, run the same inverse prompt on original and masked visuals
compute confidence-gated instruction support from teacher-forced likelihoods
select the candidate with the highest sum as the shared pseudo target
score original rollouts and run the GRPO update
```

#### 5.4 实验是无标注适配，评测仍需要分清数据分布

基于 VLM-R1 框架和 Qwen2.5-VL-3B-Instruct。普通定位从每个测试分布抽取 256 条无标注样例，GUI 沿用 GUI-RCPO 的数据设置。每题采 16 条，温度 1.0，默认 3 轮、全局 batch 8、学习率 $`10^{-6}`$、KL 系数 0.04。4 张 A100 80 GB 加 DeepSpeed。相同训练设置下，相对有标签 GRPO，单步 17.54 到 21.74 秒，单卡峰值 42.70 到 46.56 GiB。候选对比约需每框两次 teacher-forced 评分，这笔成本在适配时支付，完成后可用更新后的模型做常规解码。

![DualCon-VG GroundingSuite 主结果](assets/dualcon-main.png)

图源为 [DualCon-VG v1 Table 4，PDF 第 11 页](https://arxiv.org/pdf/2612.44342v1#page=11)。与基础 3B 同行逐列比较，All 69.0% 到 73.0%，Multi 从 62.2% 到 78.3%，Part 31.9% 到 30.8%。Gemini-1.5-Pro 的 All 74.3%，不能说完整方法超出该比较基线。ScreenSpot-v2 在 Table 5 为 80.11% 到 86.79%，高于同表 GUI-RCPO 1.65 个百分点。GUI 的中心命中和通用任务的 IoU 大于 0.5 是不同指标。

![DualCon-VG 空间和语义分数消融](assets/dualcon-ablation.png)

图源为 [DualCon-VG v1 Table 12，PDF 第 16 页](https://arxiv.org/pdf/2612.44342v1#page=16)。看 SSv2，语义单路 81.76%，空间单路 86.40%，双路 86.79%。SSPro 两个单路为 24.48% 和 28.08%，双路 31.18%。RefCOCO+ 空间单路 83.4%，语义单路 83.7%，双路 83.9%。联合优势随任务而异。论文还比较了样本数，固定优化步数与固定 epoch 两种实验的最优样本量不同。

**复现与边界。** 先在严格独立的小标注验证集测候选 oracle 和伪标签 IoU。候选覆盖率低时应先改生成，不应从训练分数中反推存在正确框。另保留强共识但语义错误、遮挡内容后依然能猜到描述的困难例。论文采用测试分布的无标签适配设置，针对部署场景应记录适配样例与最终评测样例的交集策略。作者仓库暂不可取，成本、细粒度 prompt 与 GUI reward 组合的复现仍需依原文实现。

## 按问题选精读

视觉蒸馏 [Duet-OPD](#paper-duet) · 绘图工具 [CodePlot-CoT-R1](#paper-codeplot) · 偏好数据 [Code2Pref](#paper-code2pref)

时空记忆 [STaR-VL](#paper-star) · 无标注定位 [DualCon-VG](#paper-dualcon)

论文链接、版本与图表裁取来源见 [来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-30/manifest.json) 和 [图表索引](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-30/assets/SOURCES.md)。
