# 2026-12-04 VLM 后训练论文精读

## 论文速读

### 1. SP-ViSD｜让学生自己决定遮住哪里、何时揭开

只有原图和问题时，老师很难指出该看哪里。SP-ViSD 先让小模型自己做题，用答题时的注意力和「把整图遮住后，这个词受多大影响」一起找证据。再把最重要的一批图块遮掉，比较原图和遮挡图下的预测，重点教那些确实需要看图才能预测的候选词。

训练初期整图都遮住，随后优先揭开比较不重要的地方。遮挡仍能引起足够强的预测变化，就再揭一点。变化弱了，就回遮一些。四种 2B、4B 学生均优于各自起点。[读方法与实验](#paper-spvisd)

### 2. CP-MOPD｜数理老师和细节老师，按词轮流教

一位老师擅长理解科学图和几何关系，另一位擅长识别图中文字和小物件。作者分别训练两位专家，再让学生用原图自己作答。专家会看见文字化的图像线索或放大的局部。每到一个位置，就检查两位老师打算怎样纠正学生，以及这种纠正是不是自己擅长的。

两位老师的纠正方向一致时，由更擅长的那位教这一步。意见冲突或两人的建议都偏离自己专长时，就略过。这样一份答案里可以换老师，两位老师训练完就退场。[读方法与实验](#paper-cpmopd)

### 3. Δ-OPD｜搜索了一轮，离答出问题更近了吗

做看图查资料的题时，小模型容易换着说法反复搜。作者让学生先完整跑一遍，事后检查每轮工具结果有没有明显改变它对参考答案的把握。有变化就沿用常规蒸馏。没变化、而且还缺信息时，让老师给学生原先没考虑过的下一步选择。

如果学生最后确实答对了，而且更早一轮已比最终答题前还更有把握，作者就撤掉那轮低收益搜索的训练信号。最终回答仍跟老师学。4B 模型在 OmniGAIA 上答对更多，也更少耗尽交互预算。[读方法与实验](#paper-progress)

### 4. VEP-RL｜比较答对和答错时都看了哪里

注意力热力图能显示模型盯着什么，却未必能判断它是在读证据，还是被画面带偏。VEP-RL 对同一道题多抽几份答案，按答对答错分组，统计两组常看的区域，再扣掉共同关注，找出更能区分成功和失败的地方。

训练时，作者用两组模式调节整份答案的奖惩力度。再替换最有区别的视觉特征，找出受影响最大的推理词，把更多更新分给它们。题目没有足够多的对错答案时，恢复普通训练。[读方法与实验](#paper-vep)

### 5. GeoSCORE｜坐标差一点和框错目标，应该扣多少分

生成坐标的模型通常照标准字符串训练。框偏 2 像素和偏 200 像素都可能只是写错一个数字。同一批框换个先后顺序，也可能被当成错。GeoSCORE 让模型先生成几个完整答案，解码成框、点或骨架，再按空间关系评分。

它同时看每个预测离正确位置有多远，以及几个预测彼此有多不同，从而训练整个预测分布。示例答案仍用于教指令和格式。最明显的收益出现在要求框贴得很准的评测里。[读方法与实验](#paper-geo)

## 技术精读

选题窗口为 2026-11-04 至 2026-12-04（北京时间归档，首次公开按 arXiv v1 提交历史）。收录 5 篇训练论文，学生为 2B–9B。文中「本文推导」和「教学算例」用于解释机制。实测注明对照条件，页码为原 PDF 的物理页。

<a name="paper-spvisd"></a>

### 1. SP-ViSD：学生驱动的视觉遮挡课程与自蒸馏

2026-12-02 v1。模型为 Qwen3-VL-Instruct 2B/4B 与 Qwen3.5 2B/4B。方法见原文 第 4 节、附录 B–E。[论文页面](https://arxiv.org/abs/2612.03875) · [固定原文](https://arxiv.org/pdf/2612.03875v1)

#### 问题与总体流程

Vision-OPD 给自教师看标注区域的放大图，学生只看原图。缺少标注框时，另一条路线对比原图和全灰图，但全灰一次移除了目标证据、背景和布局。SP-ViSD 用当前学生自己的输出构造负视图，尽量保留背景。负视图用于定义自教师的目标，学生采样和部署一直读原图。

![SP-ViSD 原文方法图](assets/sp-method.png)

图 1-1（原 Figure 3，p.4）。从左到右是注意力与敏感度、每条回答的遮挡图、跨步控制器、对比目标和损失权重。控制器调下一步比例，底部梯度更新学生。图中数值为示意。[原图](https://arxiv.org/pdf/2612.03875v1#page=4)

#### 遮哪里、遮多少、如何蒸馏

设 $`I`$ 为原图，$`I^0`$ 为全灰图，$`x`$ 为问题，$`y_t`$ 是当前学生回答的第 $`t`$ 个词元，$`L`$ 是答案长。$`\bar A_{t,j}`$ 是选定层中对第 $`j`$ 个图像词元的平均注意力。令 $`p_t^J`$ 表示同一前缀下用图 $`J`$ 的预测分布。先量回答词元对视觉的敏感度，再综合它们看过的图块。令 $`N`$ 为图像词元数，$`I^{-\tau}`$ 把排名最高的 $`\lceil\tau N\rceil`$ 个图块换成灰色。

```math
\begin{aligned}
g_t &= \left|\log p_t^I(y_t)-\log p_t^{I^0}(y_t)\right|,\qquad
\beta_t=\frac{g_t}{\sum_{k=1}^L g_k},\\
\sigma_j &= \sum_{t=1}^L\beta_t\bar A_{t,j},\qquad
d_t(v)=\log p_t^I(v)-\log p_t^{I^{-\tau}}(v),\\
q_t(v) &= \frac{p_t^I(v)\exp(\alpha d_t(v))}
{\sum_u p_t^I(u)\exp(\alpha d_t(u))},\qquad
D_{\mathrm{KL}}(q_t\Vert p_t^I)\le 0.1 .
\end{aligned}
```

$`v,u`$ 是候选词元。构造目标的概率与权重停梯度。$`\alpha`$ 从 1 起，碰到 KL 上限时缩到可行值。遮挡使某候选掉得越多，$`d_t(v)`$ 越高，目标中它的对数优势越大。$`\beta_t`$ 是回答位置权重，$`\sigma_j`$ 是图像位置权重。实现用原图 top-100 加一个尾桶，使概率总和为 1。

**本文推导。** 写 $`p=p_t^I`$、$`q_\alpha=p\exp(\alpha d)/Z_\alpha`$，则 $`\log(q_\alpha/p)=\alpha d-\log Z_\alpha`$。代入 KL 得 $`\alpha E_{q_\alpha}d-\log Z_\alpha`$，求导得到 $`\alpha\mathrm{Var}_{q_\alpha}(d)`$。在 $`\alpha\ge0`$ 时单调，因而可以二分。作者把全遮挡对数差拆成 $`\log p^I-\log p^{-\tau}`$ 加 $`\log p^{-\tau}-\log p^0`$。小扰动下、KL 预算相同时，全图对比沿证据方向的有效投影受两个对比向量在 $`p`$ 下的相关性影响。

控制器的 $`\xi_s(y)`$ 是「局部遮挡与原图的逐位 JS 均值」除以「全遮挡与原图的 JS 均值加小常数」。每步取 batch 中位数，再做 EMA，$`\bar\xi_s=0.8\bar\xi_{s-1}+0.2\,\mathrm{median}_y\,\xi_s(y)`$。26 步暖启动后开始反馈，目标 0.85，容差 0.03。离开目标带后对 $`\tau`$ 加 $`0.25(0.85-\bar\xi_s)`$，单步截断于 ±0.025，总比例夹在 [0.325,1]。降低 $`\tau`$ 是揭开蒙版内排名较低的部分。

![SP-ViSD 控制器曲线](assets/sp-control.png)

图 1-2（原 Figure 4，p.5）。横轴为更新步，蓝线是遮挡比例，橙线是平滑后的效果比例，棕带为容差。这条 Qwen3.5-4B 轨迹中，蓝线在橙线高于目标带时下降，带内停住。模型分布和遮挡同时变化，各问题的反馈值可以不同。[原图](https://arxiv.org/pdf/2612.03875v1#page=5)

令 $`p_v`$ 为原图分布的固定副本，$`r_v=\log q_t(v)-\log p_{\theta,t}(v)`$ 为目标与可更新学生的对数概率差。令 $`m_v=(r_v-E_p r)^2`$，用停梯度的 $`m_v`$ 算候选权重。$`\bar m=E_p m`$，$`b=\rho D_{\mathrm{KL}}(q_t\Vert p)`$ 是预算。逐位的 C(SD)² 优化为

```math
\begin{aligned}
w_v &= p_v[1+\kappa(m_v-\bar m)],\\
\kappa &= \min\left(\sqrt{\frac{2b}{\mathrm{Var}_{p}(m)}},\,\frac{1}{\bar m}\right),\\
\ell_t &= \frac14\sum_{u,v}w_u p_v(r_u-r_v)^2 .
\end{aligned}
```

**本文推导。** 线性增量的均值为零，所以 $`\sum_v w_v=1`$。二阶预算项为 $`\tfrac12 E_p[(w/p-1)^2]=\tfrac12\kappa^2\mathrm{Var}_p(m)`$。第二项上限保护非负。若 $`w=p`$，独立抽两次的平方差期望是方差的两倍，损失变成 $`\tfrac12\mathrm{Var}_p(r)`$。固定权重且在当前学生处，$`\partial r_v/\partial z_k=-\mathbf1[v=k]+p_k`$ 给出梯度 $`-p_k(r_k-E_p r)`$，与 reverse KL 相同。预算重加权改变这个局部梯度。

**教学算例。** 原图下「蓝」概率 0.6，遮掉物体后 0.3。另一个候选「绿」从 0.4 升至 0.7。假设只有这两个候选，$`d_{\mathrm{blue}}=\log2`$、$`d_{\mathrm{green}}=\log(4/7)`$。$`\alpha=1`$ 时目标未归一化为 $`(1.2,0.2286)`$，归一化后约 $`(0.84,0.16)`$。相对原图的 KL 约 0.136，实际会降低 $`\alpha`$。若平滑效果为 0.91，本步从 0.80 减去 $`0.25(0.91-0.85)=0.015`$，遮挡比例为 0.785。

#### 训练实现、主结果与复现

```text
y = sample(student, original_image, question)
p_full, attention = score_same_response(original_image, y)
p_gray = score_same_response(all_gray, y)
mask = rank_regions(attention, sampled_token_logprob_change)
p_partial = score_same_response(erase_top_regions(mask, tau), y)
target = contrastive_distribution(p_full, p_partial, kl_cap=0.1)
optimize_csd_squared(target, detached_candidate_weights)
update_tau_from_smoothed_batch_median()
```

Vision-OPD6K 提供 6,241 个细粒度单图问题。本方法训练忽略 ROI 和参考答案。每步 96 条提示，每题 1 条轨迹，共 80 步。verl/vLLM、FSDP BF16、AdamW、余弦日程、峰值学习率 $`2\times10^{-7}`$、提示/回复上限 8,192/1,024。Qwen3.5-2B 所读层为 12/16/20，编号从 1 开始。使用 H100/A100。论文未给卡数、训练时长、显存峰值或金额。附录明确两次额外前向与注意力提取。附录 E.1 把 rollout 写成 greedy 同时标温度 1.0，复现需核对实际解码设置。

![SP-ViSD 响应注意力与遮挡干预](assets/sp-probe.png)

图 1-3（原 Figure 2，p.3）。左图横轴为保留的高分图像面积，纵轴为目标框面积覆盖率。Qwen3.5-4B 在 V* 用 10% 面积覆盖 86.8% 目标框，在 ZoomBench 为 56.9%。中图用 Qwen3-VL-4B 测预测分布变动占全遮挡效果的比例。基座遮高注意力的 10% 达 60%，随机 10% 为 8%，遮最低注意力的 65% 为 18%。右边案例中车的颜色结论会随关键遮挡改变。[原图](https://arxiv.org/pdf/2612.03875v1#page=3)

![SP-ViSD 四个骨干结果](assets/sp-results.png)

图 1-4（原 Table 1，p.7）。十项准确率取宏平均。Qwen3-VL-2B 从 56.91 到 59.14，4B 从 66.25 到 70.03。Qwen3.5-2B 从 63.46 到 69.54，4B 从 71.55 到 76.44。相比固定全遮挡的 VCSD，三个模型平均更高，Qwen3.5-2B 为 69.54 对 69.61。评测用贪心解码，最多 8,192 token，规则匹配无法处理时由 GPT-OSS-120B 判分。[原表](https://arxiv.org/pdf/2612.03875v1#page=7)

![SP-ViSD 课程和损失消融](assets/sp-ablate.png)

图 1-5（原 Tables 2–4，p.8）。左表固定 C(SD)²，只换遮哪里和比例日程。随机 73.68、全遮挡 73.89、最佳固定比例 74.81、反馈 74.86。右上固定反馈课程，最佳 KL 为 74.06，C(SD)² 为 74.86。右下预算 $`\rho=0.5/1/2`$ 的五项平均为 74.89/74.86/74.30。反馈比最佳手调比例高 0.05 个百分点，尚缺多随机种子方差来判断这个小差异。[原表](https://arxiv.org/pdf/2612.03875v1#page=8)

**复现边界。** 灰块可能引入分布变化，注意力也会反映学生偏差。先验证 patch 对齐、零敏感度、零方差与尾桶。作者另在 ViRL39K 验证，长视频和多图仍待测。未核验公开实现或权重。[Vision-OPD 原文](https://arxiv.org/abs/2605.18740) · [自蒸馏入门](https://huggingface.co/docs/trl/en/distillation_trainer) · [Qwen3.5 作者博客](https://qwen.ai/blog?id=qwen3.5)

<a name="paper-cpmopd"></a>

### 2. CP-MOPD：从同一个基座训练两位视觉专家

2026-12-01 v1。Qwen3-VL-4B/8B-Instruct 的专家与学生同规模，分别进行实验。机制见 第 3 节、图 1，训练设置见 第 7 节。[论文页面](https://arxiv.org/abs/2612.01698) · [固定原文](https://arxiv.org/pdf/2612.01698v1)

#### 专家训练和视觉信息

作者把问题分成视觉 STEM 和细粒度感知两类，分别从同一基座用 GRPO 训练专家，之后把两位专家和共享基座冻结。学生仍从基座起步。STEM 从 ViRL39K 随机抽 6,000 条，由更强 VLM 通过 API 从原图和问题提取 Visual Cue，例如箭头方向、相对位置、物体属性。提示要求排除正确答案和推理过程。细节侧用 Vision-OPD 的约 6,000 条带 ROI 的图文问答，把局部放大作为 Visual Pixel。两种特权信息均试图保留原图可恢复的线索。训练时对同一题，两位教师和共享基座看相同特权输入，学生只看原图。学生实际走过的答案前缀在四者之间对齐。

![CP-MOPD 原文训练架构图](assets/cp-method.png)

图 2-1（原 Figure 1，p.2）。上排右侧是两条独立 GRPO 路径，上排中间分别生产文本线索和放大图。底排从四组概率计算方向，经过教师选择、共识筛选，再对剩余位置做 JSD。左上是训练后不同任务类的对比，正文表 1 给出精确值。[原图](https://arxiv.org/pdf/2612.01698v1#page=2)

#### 两道门如何决定一次更新

设 $`s_t`$ 是学生读原图时，对当前位置候选词的 log-prob 向量。$`t_{i,t}`$ 是第 $`i`$ 位专家、$`b_t`$ 是同源冻结基座对特权输入的向量。三者都在相同的学生前缀上打分。候选集由学生 full-softmax 的 top-16 决定，抽列后保留原对数概率。

```math
\begin{aligned}
e_{i,t}&=t_{i,t}-b_t,\qquad d_{i,t}=t_{i,t}-s_t,\\
\alpha_{i,t}&=\cos(e_{i,t},d_{i,t}),\qquad
\beta_t=\cos(d_{1,t},d_{2,t}),\\
m_t&=\mathbf1[\max_i\alpha_{i,t}>0]\,\mathbf1[\beta_t>0],
\qquad i_t^\star=\arg\max_i\alpha_{i,t}.
\end{aligned}
```

$`e_{i,t}`$ 表示专家经训练后相对同输入基座如何偏移，$`d_{i,t}`$ 是专家想对学生做的纠正。$`\alpha`$ 大于零意味着二者夹角小于 90 度，$`\beta`$ 检查两位专家纠正是否互相抵消。$`m_t=0`$ 直接跳过位置。两位专家有同分时用题目的领域标签决定。如果两个专家都说「加大相同概率」，也要检查其中至少一人的方向与其专业化训练产生的变化一致。实作还要约定零范数和极小范数的处理。

目标由选中专家单独提供。损失支持与路由支持不同，使用学生 top-100 加剩余概率作尾桶。令 $`S_t,T_t`$ 是这个支持上重新分桶后的学生与被选老师的分布，$`U_t=(S_t+T_t)/2`$。

```math
\begin{aligned}
\mathrm{JS}(S_t,T_t)
 &=\tfrac12 D_{\mathrm{KL}}(S_t\Vert U_t)
   +\tfrac12 D_{\mathrm{KL}}(T_t\Vert U_t),\\
\mathcal L &=\frac{\sum_t m_t\,\mathrm{JS}(S_t,T_t)}
{\max(1,\sum_t m_t)} .
\end{aligned}
```

**本文推导。** 尾桶的概率为 $`1-\sum_{v\in K}p(v)`$，对应「落在候选集外」这个事件。两边都用同一套事件分割，才可合法比较。尾桶保留集外总质量，丢掉了集外词的相对结构。对固定 $`T`$ 和 $`S_v>0`$，把 JSD 展成 $`\tfrac12\sum S_v\log S_v+\tfrac12\sum T_v\log T_v-\sum U_v\log U_v`$，得到 $`\partial\mathrm{JS}/\partial S_v=\tfrac12\log(S_v/U_v)`$。实际反传还经过分桶和学生 softmax。在只更新学生时将离散掩码和路由当常量。若全行都被过滤，分母由 1 保护。

**教学算例。** 把一个位置简化为两个候选方向坐标。专家 1 的 $`e_1=(1,0)`$、$`d_1=(0.6,0.2)`$，余弦约 0.95。专家 2 的 $`e_2=(0,1)`$、$`d_2=(0.4,0.2)`$，余弦约 0.45。两位纠正的点积 0.28，归一化后约 0.99，保留该位置并选专家 1。如果把 $`d_2`$ 改成 $`(-0.6,0.1)`$，共识余弦约 −0.88，取消该位的损失。用二维只为容易手算，实际用 16 维并可能随位置切换。

#### 复现配置与结果

```text
stem_teacher = grpo(base, stem_examples)
detail_teacher = grpo(base, detail_examples)
for original, privilege, domain in mixed_pool:
    path = student_rollout(original)
    student_scores = score(student, original, path)
    base_scores, expert_scores = score_frozen_models(original, privilege, path)
    chosen, keep = compare_logprob_directions(student_scores, base_scores, expert_scores)
    distill_js(student_scores, expert_scores, chosen, keep, tail_bucket=True)
```

第 7 节的专家奖励 $`R=0.9C+0.1F`$，$`C`$ 为答对指示量，$`F`$ 为按要求用框标最终答案的格式指示量。无须额外 reward model 蒸馏学生。训练/actor mini-batch 96，每题 8 条、提示/回复长度上限 8,192/4,096。各阶段共用表中训练设置，包括 60 步、AdamW、学习率 $`2\times10^{-6}`$、10 步暖启动、weight decay 0.01。专家 GRPO clipping 上下为 0.2/0.3、PPO epoch 1。论文未披露卡型、卡数、wall time、API 单价或端到端卡时。两次专家训练加蒸馏时的三个冻结模型打分也是成本。评估用 VLMEvalKit，温度 0，Qwen3.5-27B 作 judge，关闭 thinking。

![CP-MOPD 主结果](assets/cp-results.png)

图 2-2（原 Table 1，p.6）。三大列分别为 STEM 五项、细粒度三项、通用视觉四项，比较各组 Avg。4B 基座为 51.52/56.61/64.62，CP-MOPD 为 61.02/63.62/69.97。8B 则为 56.05/60.29/68.50 → 64.03/64.20/72.96。4B 三类分别超过最佳其他后训练方法 1.77/0.70/0.91 点。不同方法共享对应的 Qwen 基座。Open-MOPD 与 MOPD-Router 用相同数据，但 Vision-OPD 使用自己的原始数据，外部发布模型的训练预算也不同。[原表](https://arxiv.org/pdf/2612.01698v1#page=6)

![CP-MOPD 训练中筛掉的位置比例](assets/cp-gate.png)

图 2-3（原 Figure 2，p.7）。横轴为训练步，纵轴为筛除的词元比例。橙线为总筛除，蓝虚线为专业方向筛掉的部分，两线之间的绿区体现加入专家一致性后额外筛掉多少。总量后期约 60%–65%。原附录 Figure 4 显示在保留位置上，跨领域当教师的比例可到约 40%–50%。两张图的分母不同。[原图](https://arxiv.org/pdf/2612.01698v1#page=7) · [跨域选择](https://arxiv.org/pdf/2612.01698v1#page=14)

![CP-MOPD 共识门消融](assets/cp-ablate.png)

图 2-4（原 Table 2，p.8）。分别去掉选择、去掉筛选、只去掉一种共识约束，观察三类任务。4B 完整方法为 61.02/63.62/69.97，去掉专家间一致性 $`\beta`$ 后为 60.18/62.85/69.85。两位老师同时犯同一种错时也能高共识。少数真正擅长的专家在擅长的局部与另一人不一致也会被挡住。[原表](https://arxiv.org/pdf/2612.01698v1#page=8)

**复现边界。** 优先复核 Visual Cue 是否包含答案近义表达，并报告训练分域数量、版本、保留率和各专家胜出率。用共享基座读同一特权上下文才能较好分离专家训练和提示改变。当前没有公开 CP-MOPD 实现或权重可核验。论文给出了提示模板，未核验生成 API 的可复现版本或该方法作者博客。[GRPO 原始论文](https://arxiv.org/abs/2402.03300) · [GRPO Trainer 入门](https://huggingface.co/docs/trl/en/grpo_trainer) · [Qwen3-VL 官方代码](https://github.com/QwenLM/Qwen3-VL)

<a name="paper-progress"></a>

### 3. Δ-OPD：视觉深度搜索的逐轮进度蒸馏

2026-11-30 v1。Qwen3.8-27B 教 Qwen3.5-4B/2B，训练与评估关闭 thinking。详见 第 3 节、附录 A–C。[论文页面](https://arxiv.org/abs/2611.40952) · [固定原文](https://arxiv.org/pdf/2611.40952v1)

#### 学生何时已经搜够

搜索 agent 的上下文同时包含原任务的图像、视频或音频，之前的回答和每个工具结果。教师在某一轮倾向继续搜很合理，学生却可能已经拿到线索仍不停。纯 SFT 有时学到老师较早停，但学生答不出。标准 OPD 允许先行动再向老师学，缓解太早下结论，却可能学到继续互动的惯性。

![多模态搜索缩短与拉长行为诊断](assets/progress-diagnostic.png)

图 3-1（原 Figure 1，p.3）。同一 OmniGAIA 诊断的三个面板分别量零工具调用时的准确率、零调用比例和达到至少 40 次调用的长轨迹比例。27B/4B/SFT/OPD 是教师、学生、教师轨迹 SFT、普通 OPD。注意图 (c) 两种填充代表不同分母。正文报 OPD 的全体长轨迹占 15.3%，条件在答错轨迹内的比例是 26.0%。后面的预算耗尽指标另有定义。[原图](https://arxiv.org/pdf/2611.40952v1#page=3)

![进度蒸馏框架](assets/progress-method.png)

图 3-2（原 Figure 2，p.4）。左侧在学生的原始轨迹上横跨相邻状态量进度，右上分三类，右下分别走 reverse KL、forward KL 或零损失。最终回答继续做 reverse KL。评估时学生照常采样并调用工具，无须评分参考答案。[原图](https://arxiv.org/pdf/2611.40952v1#page=4)

#### 答案准备度与 KL 梯度

$`h_t`$ 是第 $`t`$ 个助手回合开始的真实历史。从标准答案 $`y^\star`$ 取 $`m`$ 个词元，用产出轨迹的旧学生停梯度打分。$`\oplus`$ 表示拼接。$`V_t`$ 越接近 0，模型越支持标准答案。$`z_t=1`$ 是低进展。$`\mathrm{Repeat}_t`$ 对标准化参数和工具名做精确比较。

```math
\begin{aligned}
V_t&=\frac1m\sum_{i=1}^m\log\bar\pi_\theta
(y_i^\star\mid h_t\oplus\text{answer tag},y_{\lt i}^\star),\\
\Delta_t&=V_{t+1}-V_t,\\
z_t&=\mathbf1[(|\Delta_t|\le0.05)\ \mathrm{or}\ \mathrm{Repeat}_t],\\
r_t&=\mathbf1[\mathrm{verified\ correct}]\,
       \mathbf1[V_t>V_T] .
\end{aligned}
```

$`T`$ 指末轮。衡量使用绝对变化，因为证据可能推翻错误假设，也可能造成真实倒退。和老师局部意见不同、动作数多，均不是该变量的定义。正确完成轨迹用最终答题前自己的 $`V_T`$ 作参照，失败轨迹各轮 $`r_t=0`$。低进展且 $`r_t=1`$ 时跳过延续的蒸馏，没有生成一条「应停」标签。$`p,q`$ 分别为教师与学生在相同学生前缀的 next-token 分布。

```math
\begin{aligned}
\ell_{t,i}&=\begin{cases}
D_{\mathrm{KL}}(q\Vert p),&t=T\ \mathrm{or}\ z_t=0,\\
D_{\mathrm{KL}}(p\Vert q),&t\lt T,\ z_t=1,\ r_t=0,\\
0,&t\lt T,\ z_t=1,\ r_t=1,
\end{cases}\\
\mathcal L_\xi&=\frac1{T+1}\sum_{t=0}^T\frac1{|M_t|}
                       \sum_{i\in M_t}\ell_{t,i}.
\end{aligned}
```

$`M_t`$ 仅含有效助手词元，工具输出进上下文，屏蔽梯度。零损失轮仍计入分母。理想 full-vocab 反向传播可从 $`\partial\log q_i/\partial s_k=\mathbf1[i=k]-q_k`$ 推导，其中 $`s_k`$ 是学生 logit。forward KL 的学生部分是以 $`p`$ 加权的交叉熵，直接得到 $`q_k-p_k`$。reverse KL 还需对权重 $`q_i`$ 求导，最终为 $`q_k(\log(q_k/p_k)-D_{\mathrm{KL}}(q\Vert p))`$。当老师看好一个学生几乎不会做的动作时，reverse KL 指向它的梯度会乘小 $`q_k`$。forward KL 提醒力度更大。

**教学算例。** 三轮后的准备度依次为 −1.80、−1.10、−1.08、−1.15，且最后经验证答对。第一轮变化 0.70，走 reverse KL。第二轮变化 0.02，且起始 −1.10 高于末轮 −1.15，零蒸馏。第三轮变化 −0.07，虽然下降仍满足显著变化，走 reverse KL。若最后答错，第二轮改走 forward KL。再取一个词 $`q_k=0.01,p_k=0.30`$，forward KL 梯度 −0.29。简化为另一词补足概率，reverse KL 约 −0.037，二者都推高该词，而且幅度相差很大。

#### 数据、实现及能否复现

```text
turns = rollout_student_with_tools(query, inputs)
readiness = [score_gold_without_grad(h) for h in visited_histories(turns)]
correct = verify_terminal_answer(turns)
for turn in valid_assistant_turns(turns):
    route = choose_loss_by_progress(turn, readiness, correct)
    turn_loss = average_over_assistant_tokens(route)
update(mean_over_turns_including_zero_loss_then_over_batch)
```

训练来自 OmniGAIA 2,156 条任务和参考答案。OPD 各组用学生现场走环境，SFT 取同任务上答对的教师轨迹。verl、100 步、batch 64、每题一条、温度 1.0、常数学习率 $`10^{-6}`$、top-64。forward KL 截老师 top-64，保留 full-softmax 概率且不在截断域重新归一化。reverse KL 截学生 top-64，对候选梯度权重在支持内归一化，log-ratio 仍用全词表；是 policy-gradient surrogate。因此 full-vocab 推导用于直觉，不能直接当这两个稀疏 loss 的数值。末轮未成功验证、轨迹截断和上下文超预算的处理应另做测试。正文没有详列各类边界的数值回退规则。

未披露硬件、训练时长、工具 API 单价与 readiness 打分开销。对每个历史额外打分会占前向算力。作者说代码在补充材料；核验 v1 源压缩包，只有论文 TeX、文献和图表，未找到可运行实现。模型与任务数据可从官方入口查，具体环境快照、检索缓存或该方法作者博客未核验。[阅读训练附录](https://arxiv.org/pdf/2611.40952v1#page=14) · [arXiv v1 源包](https://arxiv.org/src/2611.40952v1) · [verl 文档](https://verl.readthedocs.io/en/latest/)

![Δ-OPD 三个基准的对照](assets/progress-results.png)

图 3-3（原 Table 2，p.8）。每个模型/基准独立跑四次，每次每题一条，报告准确率均值。4B 的 OmniGAIA、VideoDR、VisualSimpleQA 从普通 OPD 的 40.8/44.8/66.6 升到 45.4/51.8/69.2。三项宏平均 55.5，比最强其他对照 TCOD 的 52.4 高 3.1 点。2B 平均 38.9 对普通 OPD 的 37.7，但 VideoDR 为 33.3，低于 SOD 的 35.8。27B 只当教师参考行。评估提示、解码、工具、交互预算对齐，第三方过往结果不作受控对照。[原表](https://arxiv.org/pdf/2611.40952v1#page=8)

![Δ-OPD 路由消融和工具回合计数](assets/progress-ablate.png)

图 3-4（原 Tables 3–4，p.9）。表 3 把 forward KL 改零后平均 52.8，随机打乱 forward KL 轮但保留每条原比例时为 52.1，移除准备度掩码为 54.2，完整 55.5。表 4 对同一组 358 题、每策略一条存档轨迹、最多 50 轮，统计工具回合。第 5 轮之后的低进展回合从 3,517 降为 2,213，全部工具回合从 5,340 降为 4,145。两列都是回合数。独立的预算耗尽率从 15.3% 到 9.8%，按该文定义为终答之前用完交互预算的 episode 比例。该数字不是工具费用。[原表](https://arxiv.org/pdf/2611.40952v1#page=9)

**复现边界。** 准备度用一个参考字符串作探针。别名、提前见过的描述或命中错误但高概率的证据会污染它。附录 C 的 28,952 个调用回合中，准备度变化预测最终失败的 AUROC 为 0.65，局部 KL 为 0.47。0.65 只支持概率相关性。先用固定工具快照测路由阈值 0.025/0.05/0.1，分开监控高准备度真可答率、字段截断和搜索失败。[OPD 基础论文](https://arxiv.org/abs/2306.13649) · [蒸馏入门](https://huggingface.co/docs/trl/en/distillation_trainer) · [MMSearch-R1 论文](https://arxiv.org/abs/2506.20670)

<a name="paper-vep"></a>

### 4. VEP-RL：用成功与失败的视觉原型改进 GRPO

2026-11-30 v1。训练 Qwen2.5-VL-7B-Instruct、Qwen3-VL-8B-Instruct、Qwen3.5-9B。公式见 第 2–4 节，训练见附录 B，先导实验见附录 C。[论文页面](https://arxiv.org/abs/2611.40402) · [固定原文](https://arxiv.org/pdf/2611.40402v1)

#### 从答案追回视觉证据

GRPO 把一条回答的组内奖励化为 advantage，每个生成词元都用同一优势。VEP-RL 用最终答案的对错先分组，再找模型用了什么图像信息。它无需 ROI 和过程标签，仍需要可验证的答案。

![VEP-RL 原文架构](assets/vep-method.png)

图 4-1（原 Figure 5，p.6）。A 先从最终答案注意到的推理文字往回追入图像。B 按对错平均注意力向量，得到成功与失败原型。C 左边按整条轨迹相对两个原型的相似度调整总奖惩，右边干预图像并重算同一前缀的词概率，为局部推理词分配更新。图中示例用猫狗方位题。[原图](https://arxiv.org/pdf/2611.40402v1#page=6)

令 $`Q`$ 是图文问题，$`r`$ 是一条回答。$`I_Q`$、$`T_r`$、$`A_r`$ 分别是视觉、终答前推理、终答位置。$`H_r(a,t)`$ 是产生位置 $`a`$ 时对 $`t`$ 的注意力，在选定层与各头取均值。$`w_{r,t}`$ 表示最终答案多依赖推理位置 $`t`$，$`v_{r,j}`$ 是综合网络里被终答强调的推理，得出的视觉归因。

```math
\begin{aligned}
w_{r,t}
  &=\frac{\sum_{a\in A_r}H_r(a,t)}
  {\sum_{u\in T_r}\sum_{a\in A_r}H_r(a,u)},\\
v_{r,j}
  &=\frac{\sum_{t\in T_r}w_{r,t}H_r(t,j)}
  {\sum_{k\in I_Q}\sum_{t\in T_r}w_{r,t}H_r(t,k)},\\
\mu_Q^\pm&=\frac1{|R_Q^\pm|}\sum_{r\in R_Q^\pm}v_r,\qquad
D_Q^\pm=\mu_Q^\pm-\mu_Q^\mp,\\
s_r&=\cos(v_r,\mu_Q^+)-\cos(v_r,\mu_Q^-).
\end{aligned}
```

归一化分母只在相应位置集合内取和，所以高注意力只是相对分配。$`R_Q^\pm`$ 是对错轨迹集合。对比原型 $`D_Q^\pm`$ 是有符号向量，两方向互为相反数。$`s_r`$ 是单条回答的相对相似度，不能把它直接当答对的概率。实验中的三种基座读 13/19/24、17/24/31、16/20/28 层，编号从 1 开始。Qwen3.5 取距离指定深度近的 full-attention 层。

训练只在同题组至少两对两错时启用。先用奖励 $`R_i`$ 算普通组优势 $`A_i=(R_i-\mathrm{mean}_j R_j)/\mathrm{std}_j R_j`$。$`\hat s_i`$ 是 $`s_i`$ 在同结果子组的标准化值，$`b_i`$ 对答对/答错分别取 $`+1/-1`$。接着用 $`D_Q^+`$ 或 $`D_Q^-`$ 排序图像词元，替换排名首 10% 的隐藏状态为同图均值。保持原输出与前缀，算 $`\delta_{i,t}=\log p_{\mathrm{old}}(y_{i,t})-\log\tilde p_{\mathrm{old}}(y_{i,t})`$。从所有回复位置 $`U_i`$ 里挑至多 5% 且 $`\delta_{i,t}>0`$ 作 $`K_i`$。训练时终答位置也可入选，先导实验 Figure 4 排除了它们。

```math
\begin{aligned}
A_i^{\mathrm{traj}}&=A_i[1+0.1b_i\,\mathrm{clip}(\hat s_i,-1,1)],\\
A_{i,t}^{\mathrm{VEP}}&=A_i^{\mathrm{traj}}\!
              \left[1+0.1\left(\mathbf1[t\in K_i]-\frac{|K_i|}{|U_i|}\right)\right],\\
\mathcal J(\theta)&=E\left[\frac1G\sum_{i=1}^{G}
 \frac1{|r_i|}\sum_t\left(
 \min\big(\rho_{i,t}A_{i,t}^{\mathrm{VEP}},
          \mathrm{clip}(\rho_{i,t},0.8,1.2)A_{i,t}^{\mathrm{VEP}}\big)
 -10^{-4}D^{i,t}_{\mathrm{KL}}\right)\right].
\end{aligned}
```

$`G`$ 是组内轨迹数，$`\rho_{i,t}`$ 为新旧学生在同前缀下的采样词概率比，$`D^{i,t}_{\mathrm{KL}}`$ 是对冻结参考策略的正则。$`\min`$ 与 clipping 抑制幅度过大的策略改变。训练最小化 $`-\mathcal J`$。奖励仍为 0.9 正确性加 0.1 格式，MathRuler 取最终方框内容并验证。原型计算、干预排名和优势停梯度。

**本文推导与算例。** 选中位置指示量在一条轨迹的均值就是 $`|K_i|/|U_i|`$，减掉这个分数后，所有位置乘子的均值恰为 1。若一条答对的轨迹原优势 +1、$`\hat s_i=0.5`$，轨迹调整后为 1.05；若 20 词里只选 1 个，选中词乘 1.095，变 1.14975，其余乘 0.995，变 1.04475，均值仍是 1.05。答错且更像失败原型，负优势幅度会更大，关键错误词也一并加重惩罚。clipping 和 KL 会令实际参数梯度不满足简单的总量守恒，守恒发生在优势分配本身。

再举一个两块图的例子。成功原型 $`(0.75,0.25)`$、失败原型 $`(0.30,0.70)`$，正差为 $`(0.45,-0.45)`$。对答对轨迹干预第 1 块。如果原来「左」的概率是 0.60、干预后 0.20，则 $`\delta=\log3\approx1.10`$。若连接词从 0.80 到 0.78，则只约 0.025。前者优先成为候选关键回复位置。干预量的是固定前缀下的概率依赖。

#### 实现、成本、实验与可复现性

```text
paths, rewards = sample_and_verify(question, n=8)
A = group_relative_advantage(rewards)
if eligible_outcomes(paths, min_correct=2, min_incorrect=2):
    visual_vectors = trace_answer_to_reasoning_to_image(paths)
    success, failure = means_by_outcome(visual_vectors)
    A = reweight_trajectory(A, visual_vectors, success, failure)
    A = allocate_to_tokens_using_image_state_interventions(A, paths)
maximize_clipped_grpo(A)
```

ViRL-39K，2 epoch，全参数含视觉塔，AdamW 学习率 $`10^{-6}`$，BF16，温度和 top-p 均 1，每题 8 rollout，rollout batch 256，actor 全局 batch 128，输入/输出上限均 4,096。使用单节点 8 张 NVIDIA A800 80GB。VEP-RL 三基座分别 60.2/78.6/89.2 小时，普通 GRPO 为 58.3/75.8/86.1 小时。按卡数乘挂钟时间，分别约为 481.6/628.8/713.6 GPU 小时，增加 3.26%/3.69%/3.60%，使用 VEP 的组占 27.8%/20.6%/17.9%。VPPO 的开销来自另一文的 9.7% 估计，表中的 VPPO 时间没有在这批同硬件训练里实测。实际显存峰值和租价未披露。Qwen3-VL 要同步在每个 DeepStack 视觉流替换状态。

![VEP 图像词元干预结果](assets/vep-intervention.png)

图 4-2（原 Figure 3，p.4）。横轴为替换 10% 视觉隐藏状态后准确率下降的百分点，纵向是选择器，圆/方/三角代表三个骨干。按成功对比原型选中时，三骨干分别跌 28.45/20.61/20.15 点，同图随机词、TAM、Saliency-R1 为对照，均用了相同替换和重采样。图中负值表示干预后准确率变高。先导实验的独立 rollout 分类，比只用成功原型的 0.6624，双原型平均 AUROC 为 0.7127。[原图](https://arxiv.org/pdf/2611.40402v1#page=4) · [独立轨迹探针](https://arxiv.org/pdf/2611.40402v1#page=3)

![VEP-RL 十四项主实验](assets/vep-results.png)

图 4-3（原 Table 1，p.7）。看最右的 14 项宏平均。同一基座内对各自最强基线，7B 为 66.51→68.95，8B 为 76.41→78.34，9B 为 84.64→87.88。7B 与 8B 最强外部方法分别为 VGPO、VPPO，9B 为 DAPO。作者明确自跑的 GRPO/DAPO 与 VEP-RL 的主要配方，外部方法的数据、模型训练轨迹及预算并非全等。9B 在表中若干指标仍非最高。[原表](https://arxiv.org/pdf/2611.40402v1#page=7)

![VEP-RL 视觉归因及奖励消融](assets/vep-ablate.png)

图 4-4（原 Table 2，p.8）。9B 的视觉推理/视觉感知两类平均分别为 86.90/89.65。只用轨迹级指导为 85.52/88.63，只用 token 级为 85.18/88.14。留一法排除轨迹对自己原型的贡献仍达 86.31/89.26。两个层次有互补证据，也能看到用自身样本汇总的差距大小。[原表](https://arxiv.org/pdf/2611.40402v1#page=8)

**复现边界。** 极难或极易的问题很少同时出现至少两对两错。正误标签也会受最终答案侥幸猜中影响。验证应从日志里分别统计适用组比例、输出长度和两种基准的误差，用独立轨迹、留一法和随机同面积干预做对照。论文给出 GitHub 链接，但文件接口与公开 contents 均未返回可读代码，尚不能确认可运行脚本或权重。暂无核验的该方法作者博客。[论文列出的代码入口](https://github.com/Mr-Loevan/VEP-RL) · [TRL 的 GRPO 实现说明](https://huggingface.co/docs/trl/en/grpo_trainer) · [OpenAI Spinning Up 策略梯度教程](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

<a name="paper-geo"></a>

### 5. GeoSCORE：用结构分布取代坐标字符串的几何评分

2026-12-01 v1。基座 Qwen3-VL 4B/8B。公式见 第 3 节，实验见第 4 节，推导及解码见附录 A–C。[论文页面](https://arxiv.org/abs/2612.02022) · [固定原文](https://arxiv.org/pdf/2612.02022v1) · [作者项目图解](https://uark-cviu.github.io/projects/GeoSCORE/)

#### 从序列概率到框与点的概率

视觉定位的模型可以生成一串对应坐标的词元。普通交叉熵 $`-\log \pi_\theta(s^\star\mid x)`$ 优化选定的标注串。分给标注串的概率相同，剩余概率分给偏 10 像素或偏 90 像素的预测都是相同 loss。若预测框完全一致，光换输出各对象的顺序也会影响标注串概率。GeoSCORE 把模型字符输出解码后评分。令 $`s`$ 为完整序列，$`g`$ 为确定性解码器，$`Y=g(s)`$ 为几何结构，$`x`$ 为图文指令。

```math
P_\theta(y\mid x)=\sum_{s:g(s)=y}\pi_\theta(s\mid x) .
```

在同一 $`g`$ 下，数个序列表示的框如果一样，它们的概率进同一个结构格子。约束解码只允许语法前缀扩展，终止时须可产出合法结构。原文的保证有前提：在有限预算内，每次保留可完成的合法扩展，且结束必须合法。只在完成后丢弃坏样本会改变实际采样分布。CE 对照也使用约束解码。

![GeoSCORE 原文训练和推理结构图](assets/geo-method.png)

图 5-1（原 Figure 2，p.5）。训练路径把几个独立 on-policy 回答都转为结构，用参考之间的距离关系做核计算，再经序列对数概率把梯度送回模型。推理路径保留一次按任务格式输出及解码。右栏着色的矩阵是核计算示意，没有实验分值。 [原图](https://arxiv.org/pdf/2612.02022v1#page=5)

#### 定义评分、展开核、估计梯度

设 $`a_1,\ldots,a_K`$ 是几何参考结构，$`\nu_i>0`$ 为和为 1 的参考权重，$`d(a_i,y)`$ 是目标任务的几何损失，$`y^\star=g(s^\star)`$ 为标注。每个 $`y`$ 变成参考损失向量 $`\phi_d(y)=(\sqrt{\nu_i}d(a_i,y))_{i=1}^K`$。$`\mu_P`$ 是当前结构分布 $`P`$ 的向量均值。

```math
\begin{aligned}
L_d(P,y^\star)&=\|\mu_P-\phi_d(y^\star)\|^2,\qquad
\mu_P=E_{Y\sim P}\phi_d(Y),\\
k_d(y,z)&=\langle\phi_d(y),\phi_d(z)\rangle
       =E_{A\sim\nu}d(A,y)d(A,z),\\
L_d(P,y^\star)&=E_{Y,Y'}k_d(Y,Y')-2E_Y k_d(Y,y^\star)
                      +k_d(y^\star,y^\star).
\end{aligned}
```

$`Y,Y'`$ 为同题独立抽出的完整预测。对每条样本也可以固定参考 $`A`$，先算期望距离与真实距离之差，再平方并对 $`A`$ 平均。**本文推导。** 若真实条件分布为 $`Q`$，补上并减去 $`\mu_Q`$，展开平方，交叉项期望为零，因为 $`E_Q[\phi_d(Y)-\mu_Q]=0`$。所以用 $`P`$ 与用 $`Q`$ 评分的差恰为 $`\|\mu_P-\mu_Q\|^2`$。零差意味着参考任务损失的期望轮廓相同。若不同分布在所有参考上的均值碰巧一样，评分也相同，不能无条件声称识别出完整真分布。

另一构造用固定对应关系的坐标向量 $`c(y)`$。欧氏距离 $`d(y,z)=\|c(y)-c(z)\|_2`$ 可等价由某 Hilbert 特征的平方距离表示。把 $`E\,d(Y,Y')`$ 展开并用独立性，得到

```math
L_d(P,y^\star)=E\,d(Y,y^\star)-\tfrac12 E\,d(Y,Y') .
```

**手算为何减去预测之间的差。** 若标注点 0，80% 输出 0、20% 输出右边 3，$`E d(Y,0)=0.6`$。两个独立预测不同的概率为 $`2(0.8)(0.2)=0.32`$，平均彼此距离 0.96，得分 $`0.6-0.48=0.12`$。误差从 3 涨到 9 且概率相同，得分涨为 0.36。CE 仍为 $`-\log0.8\approx0.223`$。一般两点分布的误判概率 $`\eta`$ 下，差距项抵消了 $`\eta(1-\eta)d`$，剩 $`\eta^2 d`$。这项由分布均值评分推导得出，不能随意增大去奖励无意义的多样性。任意任务距离能否使用这个简式，要看是否拥有相容的距离嵌入。

**离散解码怎么反传。** 因为采样的离散串与解码器无法直接求导，使用 score-function identity，$`\nabla_\theta E_{S\sim\pi}f(g(S))=E[f(g(S))\,\nabla_\theta\log\pi(S)]`$。核互相比较有两个独立样本位置，交换变量后两项相同，所以系数为 2。固定每回合内的参考、采样支持与解码器。令 $`M\ge2`$，每条样本 $`S_i`$ 只拿其余 $`M-1`$ 条作无自配对平均。

```math
\begin{aligned}
\alpha_i&=\frac1{M-1}\sum_{j\ne i}k_d(Y_i,Y_j)-k_d(Y_i,y^\star),\\
\widehat G&=\frac2M\sum_i\alpha_i\nabla_\theta\log\pi_\theta(S_i\mid x),\\
L_{\mathrm{train}}&=\frac2M\sum_i\mathrm{sg}(\alpha_i)\log\pi_\theta(S_i\mid x)
                   -\lambda\log\pi_\theta(s^\star\mid x).
\end{aligned}
```

$`\mathrm{sg}`$ 表示停止梯度，序列 log-prob 含 EOS。在参数无关的合法支持与独立 on-policy 采样下，估计期望等于目标梯度。混入旧模型样本、让核看见策略筛选过的参考，或遗漏 EOS，都需要重新论证。$`L_{\mathrm{train}}`$ 的第一个标量是梯度替代，报告真实分数时应用前面的核式。正 $`\alpha_i`$ 在最小化时压低该采样串的概率，负的倾向提高。SFT 保留标注串的格式信号，因此严格的序列表示等价性属于几何部分。

#### 数据、算力、评测及实现

```text
samples = sample_independently_with_grammar(model, prompt, M=4)
structures = [decode(s) for s in samples]
references = sample_valid_structures_independently(R=16)
kernel = geometric_profile_kernel(structures, target, references)
coefficients = pair_average_minus_target(kernel, exclude_diagonal=True)
loss = likelihood_ratio_surrogate(samples, coefficients) + sft_loss(gold_string)
```

相应训练划分用于训练。框看 COCO、RefCOCOg、HumanRef、VisDrone，点看相应目标遮罩，关键点看 COCO Keypoints、AP-10K。坐标量化分辨率 1,000，AdamW 学习率 $`2\times10^{-5}`$，batch 128，训练 2 epoch，每题独立采 4 条，核 profile 用 16 个参考，SFT 权重 1。硬件为 8 张 NVIDIA A100，训练时长、显存峰值、总体 card-hours 和训练成本未披露。关键点的 OKS 对尺度和各关节容差敏感，框的 IoU 是预测与真值的交并比，结果均为对应阈值下匹配后得到的 F1。点 F1 验证是否点中对应实例遮罩。

![GeoSCORE 框定位主结果](assets/geo-results.png)

图 5-2（原 Table 1，p.6）。每组展示较松的 IoU 0.50、严格的 0.95、跨阈值的 Mean F1。8B 在 COCO 平均 60.4 对原 8B 45.7，严格 0.95 列为 27.6 对 LocateAnything-3B 的 19.3。8B 的 RefCOCOg val/test、HumanRef、VisDrone 平均分别 83.3/83.4、83.8、41.8。外部基线各自的训练条件有差异。点实验中 8B 在 HumanRef 为 83.7，Rex-Omni 为 83.8。AP-10K 的 OKS 0.95，4B/8B 为 8.9/9.9，Rex-Omni 3.0。COCO Keypoints 的 4B 在 OKS 0.50 低于 Rex-Omni。 [原表](https://arxiv.org/pdf/2612.02022v1#page=6) · [关键点结果](https://arxiv.org/pdf/2612.02022v1#page=7)

![GeoSCORE 同一 4B 训练消融](assets/geo-ablate.png)

图 5-3（原 Table 3，p.7）。消融固定 Qwen3-VL-4B。RefCOCOg val/test 的 Mean F1，SFT 为 74.1/74.5，只用目标距离加 SFT 为 76.3/76.3；加入配对修正为 81.1/79.4；换参考轮廓为 82.2/82.7。后一种在 IoU 0.95 达 48.5/48.3，SFT 单独是 33.7/35.3。表 6 的同权重下，M=2/4/8 的 Mean F1 分别为 75.1/77.1、82.2/82.7、82.6/83.1，增加到 8 条只有少量收益。 [原表](https://arxiv.org/pdf/2612.02022v1#page=7) · [采样预算消融](https://arxiv.org/pdf/2612.02022v1#page=8)

![GeoSCORE 框定性图](assets/geo-example.png)

图 5-4（原 Figure 3，p.8）。绿为真值，黄为 Qwen3-VL-4B 基座，青为 GeoSCORE。第一列基座指向镜中的人，目标其实是右侧真实动作；斑马列可对比相似实例归属。定性个例解释失效方式，分数依据同页前文的整集评测。 [原图](https://arxiv.org/pdf/2612.02022v1#page=8)

**复现边界。** 单框坐标固定对应时的欧氏距离最容易检查。多对象、遮挡和可见关键点不全时，几何关联及有效结构定义影响结果。用两套顺序序列解出同一结构打分为零，并用短词表枚举验证 Monte Carlo 梯度均值是有效的单元检查。精度提升受量化与注释噪声约束，采样至少两条也提高成本。项目页公开了流程图和结果，未核验可执行训练代码或权重。[作者项目页](https://uark-cviu.github.io/projects/GeoSCORE/) · [COCO 官方评估代码](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [原始能量评分论文](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

## 按手头数据选择精读

| 你手头有什么 | 从哪篇读起 | 最值得核对的量 |
| --- | --- | --- |
| 只有图文问题，想减少细节误读 | [SP-ViSD](#paper-spvisd) | 局部遮挡保留全遮挡效果的比例，随机遮挡对照 |
| 有两套能力不同的训练数据和教师 | [CP-MOPD](#paper-cpmopd) | 门控保留率，领域专长与通用视觉表现 |
| 能跑多轮搜索或感知工具且有终答 | [Δ-OPD](#paper-progress) | 不同轮次的准备度、成功率、预算耗尽率 |
| 能对同题抽样多条，并验证对错 | [VEP-RL](#paper-vep) | 干预相对随机的效果，混合对错组比例 |
| 有合法坐标格式和真实目标标注 | [GeoSCORE](#paper-geo) | 严格定位阈值的 F1，配对采样成本 |

SP-ViSD 的「遮挡」用于做自教师目标。VEP-RL 的「干预」用于找 GRPO 应重点更新的词。CP-MOPD 以词元为单位换教师，Δ-OPD 以整轮工具互动为单位换 KL，两者都有路由但依赖的监督不同。GeoSCORE 的配对来自同题的独立坐标采样，主要用于一致地优化几何分布。

入门顺序可以从组内奖励与下一词分布开始，再学工具历史和目标结构。[图文模型入门](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro) · [GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer) · [蒸馏训练文档](https://huggingface.co/docs/trl/en/distillation_trainer) · [OpenAI Spinning Up 教程](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

本次由本机 macOS 补位任务执行并使用已有 SSH 授权作为发布路径。云端日程仍待环境绑定核验。检索、原图页码、代码核验与去重记录见清单。
