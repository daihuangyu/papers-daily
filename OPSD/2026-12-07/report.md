# OPD 与 OPSD 论文精读｜2026-12-07

## 先读这五篇

**1. Cross-Source OPD。** 同一个老师，拿数学题、代码题还是聊天提示教学生，究竟会教出哪些不同习惯？作者先把起点、老师和训练方法固定，再分别训练三组。三种题都能帮学生做一些别的任务，但接受干扰信息、遵守格式和回答长度的变化并不一样。学生和老师差距越大，相关领域的题越有优势。

作者又把几组模型的参数改动拆成共同部分和各自特有的部分，试着只留下想要的行为。他们还暂时关掉几个容易照抄错误数字的注意力头，发现抄错显著减少，数学题却没因此答得更准。[读精读](#paper-cross)

**2. VAI-1.3。** 给大模型补越南语知识的同时，还要训练它推理和用工具。学生自己做题，强教师沿回答逐词点评，环境再独立判断任务是否完成。这样，学生用和老师不同的方式解题，也能得到结果正确的反馈。若只在某一轮发错工具调用格式，处罚落在那一轮，其他正常步骤仍可学习。[读精读](#paper-vai)

**3. PrefixOPD。** 图片生成和图片编辑虽然都从噪声逐步得到成品，却未必该在同一时刻由老师纠正。作者发现，指定修改方向的编辑任务很早就会走上不同路线；而在他们使用的去噪步长安排下，生成任务后段的纠正更能改变结果。于是编辑早点问老师，没用的后半段不再跑完，生成仍在后段问。编辑老师的建议还会沿它与参考模型的差异适度加强。[读精读](#paper-prefix)

**4. DexOPD。** 多个老师各擅长图像构图、写字或美感，单靠固定老师可能用不到学生后来学会的东西。作者保留原来的专家指导，再把当前学生和较早的学生比较，顺着它近期变好的方向多试几次。所有尝试从同一份噪声出发，用任务评分判断哪些变化值得鼓励，把综合出的方向作为额外训练目标。[读精读](#paper-dex)

**5. InstructTTS-OPD。** 合成声音既要照指令说话，也要读对字、听着自然。作者先各练一位专家，按样本来源选择负责指令或清晰度的老师，再给每条录音加自然度建议。如果自然度建议会冲淡要求的哭腔或方言，先去掉它与主指令冲突的那部分，再让学生学剩下的调整。[读精读](#paper-tts)

检索窗为北京时间 2026-11-07 至 2026-12-07 09:15。本期五篇均为窗口内首次公开的作品，阅读版本均为 v1。首发以可核实的 arXiv 公告或索引记录为准，与 PDF 标注的提交日期分别记录。图像生成与语音文章只分析学生轨迹上的策略蒸馏。

<a name="paper-cross"></a>
## 1. Cross-Source OPD｜来源改变学生行为，也改变知识迁移

**原文与代码。** [What Does Cross-Source On-Policy Distillation Transfer?](https://arxiv.org/abs/2612.06556)，12 月 3 日 21:35 UTC 提交，12 月 7 日 arXiv OAI 索引入库。未核实作者发布了专用训练与注意力干预代码；附录披露评测、数据和训练设置。[v1 原文](https://arxiv.org/pdf/2612.06556v1) · [官方 OAI 记录](https://export.arxiv.org/oai2?verb=GetRecord&identifier=oai%3AarXiv.org%3A2612.06556&metadataPrefix=arXiv)

### 相同师生，替换提示池

**原文事实。** 先用无关通用提示以及教师答案做一轮 SFT，得到同一冷启动学生。然后对数学、代码、聊天分别做 OPD。每种来源同时包含题池和相应 system instruction，不能据此把差异全归因给题目文本。评估区分答题准确、用不用被插进题里的无关数字、是否照抄前一道错误计算、格式合规与长度。师生在训练时使用完全相同的学生前缀。

![原文 Cross-Source Figure 2](assets/cross-fig2.png)

**原文 Figure 2（第 3 页）。** 从左到右是预训练学生、共享 SFT 起点、分开的三份 OPD、评估。三路各有自己的学生模型，图中的固定教师同时给三路打分。右侧比较分数、行为、参数与注意力头。[原图](https://arxiv.org/pdf/2612.06556v1#page=3)

```math
\begin{aligned}
q_t^{(k)}(v)&=\frac{q_t(v)\mathbf 1[v\in S_t]}{\sum_{w\in S_t}q_t(w)}, \\
\mathcal L_s(\theta)&=\mathbb E_{x\sim D_s,\ y\sim\pi_\theta(\cdot\mid x)}
 \sum_t D_{\mathrm{KL}}(q_t^{(k)}\Vert p_{\theta,t}).
\end{aligned}
```

$`s`$ 为来源，$`D_s`$ 在题池均匀采样，$`x`$ 是带系统指令的题，$`y`$ 是学生生成。$`t`$ 是词位置。$`q_t,p_{\theta,t}`$ 分别是教师、学生在 $`(x,y_{\lt t})`$ 的分布，$`S_t`$ 保留教师 top-$`k`$，本实验 $`k=20`$。$`v,w`$ 为词表里的候选词，$`\mathbf1`$ 标示是否保留。只对教师概率重归一，学生仍用全词表。训练按批内回答词平均，无外部标量任务奖励。

**本文推演。** 固定该前缀，KL 的教师熵对学生是常数，梯度即交叉熵梯度 $`p_{\theta,t}(v)-q_t^{(k)}(v)`$。如果教师原来给 A、B、其他词概率 0.6、0.3、0.1，保留 A、B 后目标为 2/3、1/3、0。学生若给 0.4、0.4、0.2，三个 logits 的梯度约是 −0.267、+0.067、+0.2。距离诊断与训练有区别：在固定冷启动回答上，把师生都在教师 top-20 内归一，再算差距 $`G(\theta)`$，报告弥合比例 $`1-G(\theta_s)/G(\theta_0)`$。它不能当作准确率。

```math
\begin{aligned}
\Delta\theta_s&=\theta_s-\theta_0, &
\bar\Delta&=\tfrac13\sum_s\Delta\theta_s, &
\delta_s&=\Delta\theta_s-\bar\Delta, \\
d_s(b)&=m_b(\theta_s)-m_b(\theta_0), &
\widehat d(b)&=\sum_s c_s d_s(b).
\end{aligned}
```

$`\theta_0`$ 为共享起点，$`\theta_s`$ 为某路训练后的权重，$`\bar\Delta`$ 是共同均值向量，$`\delta_s`$ 是来源残差。指标 $`b`$ 的得分函数为 $`m_b`$，$`d_s`$ 是单来源实际改变量，$`c_s`$ 是合并权重，$`\widehat d`$ 是参数相加时的线性预测。本文推演：若 $`m_b`$ 可在起点附近线性化，则 $`m_b(\theta_0+\sum_s c_s\Delta\theta_s)-m_b(\theta_0)`$ 一阶约等于预测和。基准准确这类离散指标不保证满足局部线性，必须对照实际跑分。三域均分变化 +5、+2、+3 时，均值向量只预测 +3.33 点。

### 训练、对照与机制证据

```text
为每个模型家族用同一教师答案做一次冷启动 SFT
对数学、代码和聊天各自采提示，学生用当前参数生成
同一前缀比较教师 top-20 和全词表学生分布，更新学生
对每路评同一批题和行为扰动；另测固定前缀的教师差距
导出各路参数增量，做均值、残差和组合的直接评估
对最会复制错误数的头做均值替换，检查错误继承与数学表现
```

**原文配方。** Qwen3-1.7B-Base 对 Qwen3-8B、Gemma-3-4B-pt 对 Gemma-3-12B-it。冷启动从 No Robots 选 8,190 非代码单轮题，过滤后分别保留 6,385 与 4,734 教师回答。三路提示分别为 MATH 1–3 级 1,000 题、MBPP 974、WildChat 1,000。每路两个种子、300 步、每步 24 题，AdamW 学习率 $`10^{-6}`$，轨迹上限 16,384。相同步数不等于相同词量，例如 Qwen 首种子数学、代码、聊天分别监督约 670、450、1,220 万词。GPU 时长与卡时未披露。[附录 A–B](https://arxiv.org/pdf/2612.06556v1#page=11)

![原文 Cross-Source Table 2](assets/cross-table2.png)

**原文 Table 2（第 6 页）。** 两个家族都以各自 Cold 起点为基线，来源列是百分点变化。Qwen MATH500 的数学/代码/聊天为 +5.2/+1.8/+3.1，Gemma 为 +23.2/+9.6/+7.2。Qwen 数学提示的干扰错误伤害下降 3.1 点，但提及无关数字上升 51.2 点，两个指标描述的是不同现象。星号为相对起点超过 1.96 个配对题级标准误。[原表](https://arxiv.org/pdf/2612.06556v1#page=6)

![原文 Cross-Source Figure 3](assets/cross-fig3.png)

**原文 Figure 3（第 6 页）。** 横轴为题难度，左右分别是 Qwen 与 Gemma，对照冷启动和教师。Qwen 1–3 级数学/代码/聊天差异小，4–5 级数学提示相对代码与聊天领先 6.6、4.6 点。Gemma 初始差距更大，数学来源优势更广。不能把这种关系解释成任意困难题都适合作训练；附录记录在太难题池中的重复循环。[原图](https://arxiv.org/pdf/2612.06556v1#page=6)

![原文 Cross-Source Figure 6](assets/cross-fig6.png)

**原文 Figure 6（第 8 页）。** 横轴为参数组合的线性预测、纵轴为实测，同一指标离对角线越远越不满足线性。Qwen 数学与代码增量相加后 JSON 合规实测 +9.7 点，线性预测 −26.0。均值与残差能近似分解一些行为，但这组反例说明不能按单路分数直接加总。[原图](https://arxiv.org/pdf/2612.06556v1#page=8)

![原文 Cross-Source Figure 7](assets/cross-fig7.png)

**原文 Figure 7（第 8 页）。** 横轴为累计替换的复制头个数，纵轴是固定合成算术前缀上预测错误词的概率。冷启动替换三个头从 54% 到 5%，普通 MATH500 答题率却仅变 −0.8±1.0 点；数学路仍比未替换冷启动高 4.6 点。干预只覆盖这组头与探针，不能排除其他途径。复现要固定提示模板、评估解析规则，报告监督词量和重复率，再比较来源；不能只看三域平均分。[原图和 Table 3](https://arxiv.org/pdf/2612.06556v1#page=8)

<a name="paper-vai"></a>
## 2. VAI-1.3｜组合教师逐词优势和环境整条轨迹的得分

**原文与代码。** [VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training](https://arxiv.org/abs/2612.05507)，12 月 3 日 11:28 UTC 提交，12 月 4 日 arXiv cs.CL 公告。本节只精读 \4.3 的教师–环境 OPD。原文提供通用训练栈链接，未核实本模型 OPD 的完整实现、数据和最终权重是否按本文配方公开。[v1 原文](https://arxiv.org/pdf/2612.05507v1) · [作者使用的 NeMo RL](https://github.com/NVIDIA-NeMo/RL) · [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym)

### 整体结果与局部动作分别给信号

**原文事实。** 从已有越南语适配、两段 SFT 和 RLVR 的学生出发，每题由更新前的学生生成多条轨迹。强教师与学生共享 tokenizer，在同一串词上比较概率。可验证环境判断整条轨迹是否成功；开放问题用训练过的评分模型和参照答案。两种优势先相加再剪裁，内部格式错误只罚出错轮的生成词。用户要求的格式没满足由环境任务奖励衡量，与内部协议处罚分开。

![原文 VAI-1.3 Figure 2](assets/vai-fig2.png)

**原文 Figure 2（第 4 页）。** 顺读持续预训练、两阶段 SFT、RLVR、联合 OPD，右端为最终学生。论文后续还描述预测头恢复与量化，部署数据不能单独证明教师信号的效果。[原图](https://arxiv.org/pdf/2612.05507v1#page=4)

```math
\begin{aligned}
\widehat A_i^{\mathrm{env}}&=\frac{r_i-\bar r}{s_r},\quad r_i=R_{\mathrm{env}}(\tau_i), \\
\widehat A_{i,t}^{\mathrm{OPD}}&=\log\pi_T(\tau_{i,t}\mid h_{i,t})
 -\log\pi_{\mathrm{old}}(\tau_{i,t}\mid h_{i,t}), \\
\widehat A_{i,t}&=\mathrm{clip}(w_e\widehat A_i^{\mathrm{env}}+w_o\widehat A_{i,t}^{\mathrm{OPD}},-M,M), \\
A_{i,t}&=\begin{cases}
\min(\widehat A_{i,t}+w_f,w_f), & \text{internal format invalid}, \\
\widehat A_{i,t}, & \text{otherwise}.
\end{cases}
\end{aligned}
```

$`i`$ 为同一题的第 $`i`$ 条轨迹 $`\tau_i`$，$`t`$ 为其中词位，$`h_{i,t}`$ 为问题与前缀。$`R_{\mathrm{env}}`$ 给完整轨迹打分，$`\bar r,s_r`$ 是同题 $`G`$ 条轨迹的奖励均值与总体标准差，同分组的环境优势置 0。$`\pi_T`$ 是冻结教师，$`\pi_{\mathrm{old}}`$ 是实际采样的学生。$`w_e=0.8,w_o=1,M=20,w_f=-1.5`$ 分别为环境权重、教师权重、联合裁剪幅度和无效轮处罚。对二者共用的词位将环境优势广播。OPD 阶段未重新添加 RLVR 的重复 5-gram 奖励 shaping。

```math
\begin{aligned}
\rho_{i,t}(\theta)&=\frac{\pi_\theta(\tau_{i,t}\mid h_{i,t})}
 {\pi_{\mathrm{old}}(\tau_{i,t}\mid h_{i,t})}, \\
J(\theta)&=\mathbb E_{i,t}\min\big(\rho_{i,t} A_{i,t},
 \mathrm{clip}(\rho_{i,t},1-\epsilon_l,1+\epsilon_h)A_{i,t}\big).
\end{aligned}
```

$`\theta`$ 为要更新的学生参数，$`\rho_{i,t}`$ 比较新旧学生，$`\epsilon_l=0.20,\epsilon_h=0.28`$ 为低侧和高侧阈值，训练最大化 $`J`$，或最小化其负数。组内标准化后的残差和为零。若一个残差为 $`b`$，其他 $`G-1`$ 项的平方和至少为 $`b^2/(G-1)`$，由此标准分不超过 $`\sqrt{G-1}`$；教师项是两对数之差，无相同理论界。固定前缀下，按学生分布求 $`(\log\pi_T-\log\pi_{\mathrm{old}})\nabla\log\pi_{\mathrm{old}}`$ 的期望给出负反向 KL 的梯度；联合裁剪后的 PPO 是另一个实际更新规则。

**本文算例。** 同题四个结果为 1、0、0、0，胜者的环境优势约 1.732。某位置教师给学生所采词 0.1、旧学生给 0.2，教师项约 −0.693。合起来为 $`0.8(1.732)-0.693\simeq0.693`$，正常轮仍鼓励。若正好该轮内部格式无效，改成 $`\min(0.693-1.5,-1.5)=-1.5`$，其他轮保持其优势。

### 实现、算力与阶段对照

```text
冻结当前学生快照，同一题采四条工具或文本轨迹
环境对终局评分，按题组归一；强教师沿同词序列给 log 概率
把终局优势铺到词位，与教师的相对 log 概率加权相加和裁剪
标记内部协议出错的轮，改写该轮的优势
新旧学生概率比进入非对称 PPO；迭代后只部署学生
```

![原文 VAI-1.3 Table 3](assets/vai-table3.png)

**原文 Table 3（第 25 页）。** OPD 题量按五类环境分。交互 harness 占 30.67%，指令与结构化任务 28.79%，推理 25.76%，RLHF 13.16%，工具互动 1.62%。harness 允许中间工具失败，结束后对最终回答评分。RLHF 类由 Qwen3-Nemotron-235B-A22B-GenRM-2603 相对参考答案判断。表中是数据比例，不能当成各路线计算量。[原表](https://arxiv.org/pdf/2612.05507v1#page=25)

**原文配方。** 120B 总参数、12B 活跃学生，550B/55B 活跃的 Nemotron 3 Ultra 教师。OPD 每步 128 题、512 条轨迹，学习率等其余主要设置沿用 RLVR，后者报告 Adam $`3\times10^{-6}`$、64K 训练上下文、13 台 DGX B200 节点分生成和优化。OPD 独立墙钟、总卡时和训练题数量未见。教师与学生模板差两个换行，作者先用学生模板做兼容性试验，再以学生格式持续蒸馏。复现要测同题不同分奖励，以及重复或错位 token 导致的教师概率偏移。[训练详情](https://arxiv.org/pdf/2612.05507v1#page=28)

![原文 VAI-1.3 Table 5](assets/vai-table5.png)

**原文 Table 5（第 31 页）。** 同架构的 SFT、RLVR 和联合 OPD 三行可追踪阶段变化。AIME-25 为 80.00→86.67→93.33，GPQA Diamond 为 76.26→72.73→80.30，LiveCodeBench-v6 为 55.38→51.80→50.59，外部 GPT-OSS 该项 62.46。读表要逐项看，不把某项最佳泛化到所有领域。[原表](https://arxiv.org/pdf/2612.05507v1#page=31)

![原文 VAI-1.3 Table 6](assets/vai-table6.png)

**原文 Table 6（第 32 页）。** RLVR 到联合 OPD，LongBench-V2 58.99→66.85，Tau2 Airline 62→78，外部 Nemotron 3 Super 是 61.24 与 50。报告未给同起点、同数据、同生成预算的「仅加教师」和「仅加环境」两臂；阶段增量同时含数据与目标变化，不能单独识别这两项的因果贡献。越南语数据和某些任务所用评分规则未完整发布。[原表](https://arxiv.org/pdf/2612.05507v1#page=32)

<a name="paper-prefix"></a>
## 3. PrefixOPD｜编辑早问、生成晚问，切掉无用的去噪后缀

**原文与代码。** [Rethinking On-Policy Distillation in Diffusion Models: Phenomenology and Insights](https://arxiv.org/abs/2611.39838)，11 月 29 日 16:31 UTC 提交，12 月 1 日 arXiv 公告。作者发布训练代码、配置、模型与数据；在固定提交核对了路径规划、路由查询和冻结目标实现，未重跑训练。[v1 原文](https://arxiv.org/pdf/2611.39838v1) · [作者项目](https://worldbench.github.io/Rethinking-OPD-DM/) · [固定代码](https://github.com/worldbench/Rethinking-OPD-DM/tree/dc654432b9f71da6798baac919f51a05356f9595)

### 选择学生轨迹上的监督位置

**原文事实。** 给定文字和可选源图、参考图，当前扩散学生按求解器去噪；只在已访问的状态上询问路由专家。论文先比较不同 OPD 在等时间、等条件暴露下的表现，再做冻结轨迹上的逐步换老师干预和真实学生训练。固定轨迹上早期教师常能改变编辑方向，按特定步长安排更新参数时低噪位置对生成更有效。PrefixOPD 因此按任务选步，只生成到最后一个需监督的状态，编辑目标沿老师和初始化的差异外推。

![原文 PrefixOPD Figure 2](assets/prefix-fig2.png)

**原文 Figure 2（第 3 页）。** 左侧是专家选择，中间是学生去噪轨迹和在同状态询问教师，右侧按生成与编辑分别走晚、早监督，编辑沿虚线移除用不到的后缀。外推固化成监督目标，推理没有额外教师。[原图](https://arxiv.org/pdf/2611.39838v1#page=3)

```math
\begin{aligned}
z_\sigma&=(1-\sigma)z_{\mathrm{clean}}+\sigma\varepsilon, &
\rho_k&=k/K, \\
\sigma_k&=\frac{s(1-\rho_k)}{1+(s-1)(1-\rho_k)}, &
\Delta\sigma_k&=\sigma_{k+1}-\sigma_k, \\
\widetilde u_{r,k}&=u_{r,k}+\alpha_r(u_{r,k}-b_{r,k}), \\
\mathcal L_{\mathrm{vel}}&=\mathbb E\left[
 \frac{1}{|I_r|}\sum_{k\in I_r}
 \frac{\|v_\theta(\mathrm{sg}(z_k),\sigma_k,x)-\mathrm{sg}(\widetilde u_{r,k})\|^2}{D}
 \right].
\end{aligned}
```

$`\sigma`$ 是噪声量，$`z_{\mathrm{clean}},\varepsilon`$ 分别为干净隐变量与标准高斯噪声，$`k,K`$ 是步索引和总步数，$`\rho_k`$ 是去噪进度，$`s`$ 是偏移系数，$`\Delta\sigma_k`$ 是带符号的求解器间隔。$`x`$ 为生成条件，$`r`$ 为路由，$`I_r`$ 是查询步集合；$`u_{r,k},b_{r,k},v_\theta`$ 是同状态的冻结教师、冻结参考、学生速度，$`D`$ 为隐变量元素数，$`\mathrm{sg}`$ 表示固定不求梯度。$`\alpha_r=0`$ 对应直接教师，编辑用 0.25。对比方法 DanceOPD 也回归速度但为稀疏查询，DiffusionOPD 在更多状态匹配转移均值，Flow-OPD 用随机转移、剪裁比率和初模锚定。最终 PrefixOPD 不把端点奖励直接反传；奖励用于训练或筛选专家，评估另有评分器。

**本文推演。** Euler 一步 $`z_{k+1}=z_k+\Delta\sigma_k v_k`$，将学生速度换成教师时，状态变化等于 $`\Delta\sigma_k(u_k-v_k)`$。早期误差 3、步长绝对值 0.01，位移差 0.03；晚期误差 1、步长 0.06，位移差 0.06。即便早期速度误差更大，晚期也可能更影响实际更新。若编辑老师、参考和学生在某维为 2、1、1.7，则外推目标是 2.25、该维 MSE 是 $`(2.25-1.7)^2=0.3025`$。在同噪声、同快照且求解器因果时，未来步不会改变已经缓存的查询状态，梯度只从目标附近当次前向产生。若要用最后成品奖励选查询或反传完整轨迹，截断等价条件失效。

### 动态、成本与边界

```text
按提示类型分配冻结专家，并给编辑指定初始化参考
固定当前学生，按路线推到最后一个需监督的噪声状态
编辑取高噪起始后的第 1 步，生成取低噪阶段
在同一状态算教师、参考和学生速度；编辑用外推目标
将缓存状态和目标停梯度，只更新学生 LoRA
推理按约定完整求解，不改变部署时的生成步数
```

**原文配方。** SD3.5-Medium（2.5B）与 Z-Image（6B）主干，rank-32 LoRA。TI 取每路 3,000 条条件、188 步；TIM 加多图组合，到 282 步。主实验训练轨迹 10 步且 CFG 1.0，SD3.5-M 的标准评估 40 步且 CFG 4.5。专家训练数据按路使用 Fine-T2I、TextGround4M 及编辑、组合图像池，等条件实验共享数据流。TI 计算报告为 8 张 H100 80GB 上同步计算的活跃 GPU 小时，不能换算成完整模型训练成本。[训练细节](https://arxiv.org/pdf/2611.39838v1#page=13) · [SD3.5 官方说明](https://stability.ai/news-updates/introducing-stable-diffusion-3-5/) · [Z-Image 模型卡](https://huggingface.co/Tongyi-MAI/Z-Image)

![原文 PrefixOPD Figure 4](assets/prefix-fig4.png)

**原文 Figure 4（第 7 页）。** 左侧逐列是 13 条评估路由，排名 1 最好。低噪监督在固定对称设置领先 10 路，减弱求解器后段步长后优势消失。右侧比较低噪对各替代日程在生成与编辑均值的相对提升。真实训练的效果和冻结状态换一小步的效果是两个实验。[原图](https://arxiv.org/pdf/2611.39838v1#page=7)

![原文 PrefixOPD Figure 7](assets/prefix-fig7.png)

**原文 Figure 7（第 10 页）。** 左图扫描目标外推强度，确定性 DanceOPD/DiffusionOPD 和带剪裁 Flow-OPD 的响应不同。中间两图分别是时机消融与质量–活跃算力，早编辑贡献主要提升。SD3.5-M 的编辑仅保留 1 次轨迹前向和 1 次有梯度前向，原来总共 11 次，节约 81.8% 的编辑学生前向；端到端节约用 GPU 小时衡量。[原图](https://arxiv.org/pdf/2611.39838v1#page=10)

![原文 PrefixOPD Table 3](assets/prefix-table3.png)

**原文 Table 3（第 11 页）。** SD3.5-M TI 的 3 路编辑诊断由 DanceOPD 的 1.811（15.5 GPU 小时）到 PrefixOPD 的 2.091（8.6），等计算量 DiffusionOPD 为 1.781。Z-Image TI 对应 3.623（17.8）、4.052（9.9），第二模型也受益。3 路诊断与 8 路编辑平均是不同集合，后者相对增益为 9.3%。按条件数配平，较密集方法可能赢更多路；按墙钟配平，排序会反转。复现先固定求解器和噪声偏置，分别报告算力和条件数，并核对盲评一致性；无偏置日程下优选时段可能反转。[原表](https://arxiv.org/pdf/2611.39838v1#page=11) · [适用边界消融](https://arxiv.org/pdf/2611.39838v1#page=20)

<a name="paper-dex"></a>
## 4. DexOPD｜教师外推与学生历史外推各做一件事

**原文与代码。** [DexOPD: Dual-Extrapolation On-Policy Distillation for Diffusion Models](https://arxiv.org/abs/2611.31969)，11 月 24 日 05:19 UTC 提交，11 月 25 日公告。作者公开训练入口、损失实现和三类提示文件；核对代码里的同噪声协方差、缓存目标与损失门控，未重跑训练。[v1 原文](https://arxiv.org/pdf/2611.31969v1) · [公告存档](https://mlsanity.com/paper/2611.31969/) · [固定代码](https://github.com/SJTU-DENG-Lab/DexOPD/tree/7b82092fb4cbd18df81b1ca901000af48a3eee69)

### 从速度外推到奖励方向

**原文事实。** 固定的构图、文字和美感专家先给统一学生一个参照。其速度沿相对基座的差异外推，在学生正常去噪走到的状态上监督。第二个分支用学生自身和它的历史均值模型比较，用同一随机起点试几种外推强度。把图片解码后由任务评分器打分，得分与端点变化一起成为新的纠正方向。两支的最终监督都在学生正常路径上的一步转移。

![原文 DexOPD Figure 3](assets/dex-fig3.png)

**原文 Figure 3（第 5 页）。** 左上从固定专家/基座得到代理速度，左下从当前/历史学生得到多个同噪声端点与奖励。右侧两条目标更新一份学生，轮末刷新历史平均。外推候选用来造标签，部署只需普通单路径生成。[原图](https://arxiv.org/pdf/2611.31969v1#page=5)

```math
\begin{aligned}
S_j(x,v)&=x+\Delta\sigma_j v,\quad \Delta\sigma_j=\sigma_{j+1}-\sigma_j\lt0, \\
v_{q}^{\mathrm{teach}}&=v_{T_q}+\lambda(v_{T_q}-v_B), \\
H_{r+1}&=\tau H_r+(1-\tau)\theta_{r+1},\quad H_0=\theta_0, \\
v_r^{(g)}&=v_{\theta_r}+g(v_{\theta_r}-v_{H_r}),\quad
x^{(g)}_{j+1}=S_j(x_j^{(g)},v_r^{(g)}(x_j^{(g)},\sigma_j,c)).
\end{aligned}
```

$`x,v,j,\sigma_j`$ 是隐状态、速度、步号和噪声，$`S_j`$ 为 Euler。固定条件 $`c`$ 表提示，$`q`$ 表任务，$`T_q,B`$ 是专家和基座。$`\lambda`$ 控制教师方向强度，0 为直接模仿。$`r`$ 是收集轮，$`\theta_r`$ 是当轮冻结采样学生，$`H_r`$ 为历史参数，$`\tau`$ 为 EMA 衰减，$`g`$ 为学生外推强度；$`g=0`$ 重用正常轨迹。全部候选从同一份高斯噪声开始，便于将差异归因于速度选择。线性流匹配的参考速度是 $`\varepsilon-x_{\mathrm{clean}}`$，来自对插值状态关于噪声量求导；采样沿减小噪声的方向。

```math
\begin{aligned}
r_k&=R_q(D(z^{(k)}),c), &
C&=\tfrac1K\sum_{k=0}^{K-1}(z^{(k)}-\bar z)(r_k-\bar r), \\
s_C&=\sqrt{\mathrm{mean}(C^2)}, &
a&=\mathbf 1[\max_k r_k\ne\min_k r_k]\mathbf1[s_C\gt\epsilon_C], \\
G&=\begin{cases}C/s_C,&a=1,\\0,&a=0.\end{cases}
\end{aligned}
```

$`z^{(k)}`$ 为第 $`k`$ 个端点，$`K`$ 为候选个数，$`D`$ 为 VAE 解码器，$`R_q`$ 为任务评分器，$`r_k`$ 是评分，$`\bar z,\bar r`$ 是候选平均。$`C`$ 为端点与评分协方差向量，$`s_C`$ 为跨隐变量元素的 RMS，$`a`$ 为组内有差异且协方差非零的指示，$`\epsilon_C=10^{-8}`$ 防止小分母，$`G`$ 是归一化方向。展开均值可把 $`C`$ 写成 $`K^{-2}\sum_{k\lt\ell}(z^{(k)}-z^{(\ell)})(r_k-r_\ell)`$，这里的 $`k,\ell`$ 是候选索引。好坏样本共同决定方向，不需要评分器可微。

```math
\begin{aligned}
\mu_{\theta,j}&=S_j(x_j,v_\theta), &
\mu_{T,j}&=\mathrm{sg}(S_j(x_j,v_q^{\mathrm{teach}})), \\
\mu_{A,j}&=\mathrm{sg}(S_j(x_j,v_{\mathrm{old},j}-G)), \\
\mathcal L&=\mathbb E\left[
 \tfrac12\mathrm{MSE}(\mu_{\theta,j},\mu_{T,j})+
 \beta \sigma_j a\,\mathrm{MSE}(\mu_{\theta,j},\mu_{A,j})\right].
\end{aligned}
```

$`\mu_{\theta,j},\mu_{T,j},\mu_{A,j}`$ 分别为学生下一状态预测、冻结教师目标、冻结辅助目标；$`v_{\mathrm{old},j}`$ 是缓存的旧学生速度，$`\beta`$ 是辅助权重。$`\mathrm{MSE}`$ 在隐变量维度取平均。$`\Delta\sigma_j`$ 为负，所以减去 $`G`$ 实际使下一状态向正 $`G`$ 走。代码对非活动组的辅助项置零，外层均值仍包含这些组。固定两个目标时对预测求导，最优点是权重 $`1/2`$ 与 $`\beta\sigma_j a`$ 下的加权均值。

**本文算例。** 两个端点为 1、3，评分 0、2。协方差为 1，一维 $`G=1`$。从状态 1 取 $`\Delta\sigma=-0.2`$，旧速 0.7，辅助速度为 −0.3，下一状态 1.06。专家速度 0.8、基座 0.6、外推系数 1.2 时教师目标为 $`1-0.2(1.04)=0.792`$。若 $`\sigma_j=0.5,\beta=1.8`$，两项系数为 0.5 和 0.9，最优下一状态约 0.964。评分同分则只回归教师。

### 配方、预算与曲线

```text
冻结本轮学生与 EMA 历史，按三种任务均匀抽提示
从同一噪声用学生正常去噪，存九个需监督状态
在这些状态请求任务专家和基座，缓存外推教师目标
重用正常端点，另用当前与历史差产生三个端点
任务评分后算协方差，在正常路径上造辅助一步目标
打乱缓存做两次优化，再更新 EMA；部署只加载学生
```

**原文配方。** SD3.5-Medium 2.5B，rank-32 LoRA，冻结主干、编码器、VAE 和三位专家。提示来自 GenEval、OCR、Pick-a-Pic 训练划分，512×512。每轮 144 条原生样本，分两个批各 72；10 步 Euler、监督前九步，500 轮共 1,000 更新。默认 $`\lambda=1.2,\beta=1.8,\tau=0.995`$，四种 $`g`$ 为 0、0.05、0.25、0.5。奖励用构图评分、OCR 和 Aesthetic，度量另报 PickScore、CLIPScore 等。8 张 H20 的默认配方 68.18 秒/步，DiffusionOPD 25.76，批 24 的缩小版 25.59；报告作者实测单步墙钟，不能用等更新步当等算力。[训练配方](https://arxiv.org/pdf/2611.31969v1#page=15) · [算力对照](https://arxiv.org/pdf/2611.31969v1#page=23)

![原文 DexOPD Table 1](assets/dex-table1.png)

**原文 Table 1（第 8 页）。** 1,000 步下请区分 GenEval 的分类准确率与稠密 Reward。DexOPD 的 Reward/OCR/Aesthetic 为 0.9736/0.9515/6.4875，DreOPD 为 0.9622/0.9354/6.2182。Dex 的位置子项、PickScore、CLIP 或 HPS 等并非每项领先。直接优化的 Aesthetic 上升也需要未参与训练的指标验证。[原表](https://arxiv.org/pdf/2611.31969v1#page=8)

![原文 DexOPD Figure 4](assets/dex-fig4.png)

**原文 Figure 4（第 9 页）。** 横轴是更新步；阅读同色曲线在 DexOPD、DiffusionNFT 与 DiffusionART 三个面板的形态。GenEval 和 OCR 用左轴，Aesthetic 用右轴。统一学生的提升更稳定，这仍是固定更新数条件。[原图](https://arxiv.org/pdf/2611.31969v1#page=9)

![原文 DexOPD Table 2](assets/dex-table2.png)

**原文 Table 2（第 9 页）。** 去教师外推后构图奖励 0.9515，去学生辅助 0.9669；用固定基座替代历史模型，Aesthetic 从 6.4875 到 6.2548。作者报告辅助在构图、OCR、美感组分别活跃 9.50%、26.44%、99.80%。复现时核对同噪声与评分缓存、EMA 更新的轮次、不同任务的活动率，以及批量变化后的样本预算。结论主要来自单一主干的文生图实验，未建立对视频、编辑或不同人类偏好分布的普适性。[原表](https://arxiv.org/pdf/2611.31969v1#page=9)

<a name="paper-tts"></a>
## 5. InstructTTS-OPD｜分流主教师，把冲突的音质方向投影掉

**原文与代码。** [InstructTTS-OPD: On-Policy Distillation for Multi-Objective Instruction-Following TTS](https://arxiv.org/abs/2611.33937)，11 月 25 日 07:56 UTC 提交，11 月 26 日公告。作者公开听音演示和超参，未核实完整训练代码、权重与训练录音开放。[v1 原文](https://arxiv.org/pdf/2611.33937v1) · [作者演示](https://cucl-2.github.io/InstructTTS-OPD/) · [公告存档](https://mlsanity.com/paper/2611.33937/)

### 先训练专家，再融合方向

**原文事实。** DiTAR 每次从文字和已生成音频摘要产生下一帧条件，局部流匹配解码器在帧内去噪，聚合编码器将新音频反馈给自回归语言模型。基于同一监督底座，用组相对策略优化分别练指令遵循、文字清晰和自然度三个教师。清晰度教师用普通话识别器评分，训练集排除方言指令，否则把方言读成普通话反而得高分。学生自己尝试出声，每条轨迹按题域匹配指令或清晰度主教师，每条还匹配自然度辅助教师。

![原文 InstructTTS-OPD Figure 1](assets/tts-fig1.png)

**原文 Figure 1（第 3 页）。** 左侧学生走自己的音频隐变量轨迹，三位教师在这些状态上提供速度建议，中间融合，右侧部署单一学生 DiTAR。主教师是路由选取的，音质教师是跨路辅助。[原图](https://arxiv.org/pdf/2611.33937v1#page=3)

```math
\begin{aligned}
x_t&=(1-t)x_0+t x_1,\quad u_t=x_1-x_0, \\
x'&=\mu_\theta(x_t,t)+\sqrt{\nu_t}\epsilon,\quad \epsilon\sim\mathcal N(0,I), \\
\log\pi_\theta(x'\mid x_t)&=-\frac{\|x'-\mu_\theta(x_t,t)\|^2}{2\nu_t}+C_t, \\
D_{\mathrm{KL}}(\pi_S\Vert\pi_T)&=\frac{\|\mu_S-\mu_T\|^2}{2\nu_t}.
\end{aligned}
```

$`x_0,x_1`$ 分别是噪声和数据隐变量，$`t`$ 是从噪声走向数据的时刻，$`u_t`$ 为插值路径的导数。$`x'`$ 是采样的下一状态，$`\mu_\theta`$ 为学生模型确定性转移均值，$`\epsilon`$ 为标准高斯向量，$`I`$ 是单位阵；$`\nu_t`$ 统一记单步实际方差。原文式 (1) 把步长折入加噪尺度，式 (4) 以 $`\sigma_t^2\Delta t`$ 显式写步长，复现时应以实际 sampler 的方差核对这两个写法。$`C_t`$ 与模型均值无关。$`\pi_S,\pi_T`$ 表示学生、教师共享方差的高斯转移，$`\mu_S,\mu_T`$ 为均值。对学生下一状态取对数密度差期望，交叉项的噪声均值为零，留下两均值距离。这个条件式梯度不需抽一个 GRPO 优势；整个训练因题和轨迹采样仍有随机性。

```math
\begin{aligned}
A_i &=\frac{r_i-\bar r}{s_r}, &
\mathcal L_{\mathrm{GRPO}}&=-\mathbb E[A_i\log\pi_\theta]+\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}}), \\
d_P&=\mu_{d(i)}-\mu_S, &
d_U&=\mu_{\mathrm{MOS}}-\mu_S, \\
d_U^{\mathrm{keep}}&=d_U-\frac{\min(\langle d_U,d_P\rangle,0)}{\|d_P\|^2}d_P, \\
\mathcal L_{\mathrm{fuse}}&=\|\mu_S-\mathrm{sg}(\mu_S+d_P+\lambda_{\mathrm{MOS}}d_U^{\mathrm{keep}})\|^2.
\end{aligned}
```

前一行是论文给训练专家的目标简式。$`r_i`$ 是同一提示第 $`i`$ 条录音的本领域奖励，$`\bar r,s_r`$ 是组均值和标准差，$`\pi_{\mathrm{ref}}`$ 为冻结语音基座，$`\beta=0.01`$ 约束偏离。指令奖励为蒸馏的二元评判器三票取多数，清晰度为 $`1-\min(\mathrm{CER},1)`$，自然度用 DNSMOS OVRL 的 1–5 分。$`d(i)`$ 是录音的域主教师，$`\mu_{\mathrm{MOS}}`$ 是音质教师一步均值。$`d_P,d_U`$ 是从学生均值指向两个教师的向量，$`\langle\cdot,\cdot\rangle`$ 为内积，$`\lambda_{\mathrm{MOS}}`$ 为音质权重，$`\mathrm{sg}`$ 停止目标梯度。无投影对照直接加两项 MSE，各自与主教师、音质教师距离。

**本文推演与算例。** 若 $`d_P=(1,0),d_U=(-2,1)`$，去掉冲突后 $`d_U^{\mathrm{keep}}=(0,1)`$；音质权重 0.3 时，普通相加的移动为 (0.4,0.3)，投影融合为 (1,0.3)。这是每帧在输出空间与主向量不相反，不能推出经参数共享更新后的真实指标必不退化。实现若 $`\|d_P\|^2`$ 接近 0，需要显式处理零分母；论文公式只写非零形式。

### 原文配方、分析与复现

```text
从相同监督语音底座出发，分别练指令、清晰度、自然度教师
生成音频帧时在局部十步中的三步加随机噪声
学生沿当前策略采音频；按训练子集指定当条的主教师
在同一帧和状态查询主教师、自然度教师的一步均值
移除音质建议对主向量的反向分量，固定融合目标做均方误差
部署只保留学生，自回归逐帧生成并由声码器解码
```

**原文配方。** 约 0.7B 总参数，0.5B Qwen、193M 局部解码器、48M 聚合器，声码器冻结。两个主域分别 30,000 条；主评测是 InstructTTSEval 的 zh DSD 1,000 条，另看六子集。四节点各八卡、350 步，学习率 $`2\times10^{-6}`$，专家每提示 32 轨迹、融合 16 条，融合不调用奖励服务。帧内 5 个隐变量，10 步求解中取连续三步随机，CFG 2.0，默认音质权重 0.3。GPU 型号、墙钟、总卡时与推理实时率未见。[附录配方](https://arxiv.org/pdf/2611.33937v1#page=14)

![原文 InstructTTS-OPD Table 3](assets/tts-table3.png)

**原文 Table 3（第 7 页）。** 主集上标量多奖励 GRPO 的指令跟随/字错率/自然度为 77.0/2.34/3.25，融合为 81.1/2.25/3.28，无冲突投影为 79.4/2.29/3.31。表中 CER 与 CERq3 都是越低越好；Avg 仅汇总归一化的三个主要度量，没纳入替代识别器和 UTMOS。单一专长教师仍可能在本轴最好。普通话识别器对方言的偏差也解释了为何人声参考不应被 CER 一项定义。[原表](https://arxiv.org/pdf/2611.33937v1#page=7)

![原文 InstructTTS-OPD Figure 5](assets/tts-fig5.png)

**原文 Figure 5（第 9 页）。** 左图横轴字错率、纵轴指令跟随，调整两类训练题比例。右图横轴 DNSMOS、纵轴指令跟随，比较相同音质权重下有无投影的空心、实心点。权重 2.0、匹配第 200 步时，附录指令分为 62.0 对 72.6；投影缓和取舍，但仍低于投影权重 0.3 的 78.3。[原图](https://arxiv.org/pdf/2611.33937v1#page=9) · [权重原表](https://arxiv.org/pdf/2611.33937v1#page=15)

![原文 InstructTTS-OPD Figure 6](assets/tts-fig6.png)

**原文 Figure 6（第 15 页）。** 横轴训练步，纵轴是 Qwen-Omni 代理的指令分，比较按域路由与全老师加权共蒸馏，同教师、同数据和预算。路由在图中持续领先，说明增益不能都算给投影。复现需分别固定识别器、判定语言、路由和检查点选择，加入盲听与未优化评分。训练局限在相近风格中文指令，跨风格和跨语言尚有明显差距。[原图](https://arxiv.org/pdf/2611.33937v1#page=15)

## 补充阅读

- 入门可对照固定教师样本微调和沿学生前缀给概率的在线蒸馏。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer) · [GKD 原论文](https://openreview.net/forum?id=3zKtaqxLhW)
- 推导可从 KL、组相对优势、剪裁更新读起。[PyTorch KL 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 连续策略先读流匹配，再对照工程中的去噪步长和作者的实现。[Flow Matching 原论文](https://arxiv.org/abs/2210.02747) · [Diffusers 调度器文档](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete) · [PrefixOPD 作者项目](https://worldbench.github.io/Rethinking-OPD-DM/)
