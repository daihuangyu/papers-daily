# CCF-A/B 论文日报 2026-12-14 | 长程智能体的规划、检索与记忆

## 快速导读

**1. AgentFlow · 在实际工具反馈中学习规划。** 工具返回空结果或无效计算时，照着示范走的规划器可能反复犯同一错误。AgentFlow 先让规划器选子目标和工具，再由执行器取结果、核验器判断证据是否够用，并把有效结果和失败信息记入共享状态，最后由生成器回答。训练时让同一个问题跑出多条完整路线，用最终对错比较路线，只更新规划器。[查看精读](#user-content-paper-flow)

**2. MC-Search · 查图查文时，找对每一步。** 多轮搜索偶尔会猜中答案，却漏掉本该找到的图片或文字证据。论文先从维基百科合成不同结构的图文搜索题，删掉用不上、也引不出下一跳的证据，再对照标准路线检查模型查到了哪几项。作者把核验后的过程写成示范对话，让模型学习何时查图、何时查文，以及如何从结果继续提问。[查看精读](#user-content-paper-mc)

**3. Visual Planning · 用连续画面走迷宫。** 把图上的位置转成文字会丢掉空间关系。论文先用随机动作的前后画面训练模型，让它学会画出环境变化。之后让它为同一局面生成多个下一帧，用规则辨别撞墙、原地徘徊和接近目标，并用这些结果训练模型。推理时连续生成画面，逐步得到路线。[查看精读](#user-content-paper-visual)

**4. AgentFold · 搜索途中决定怎样收起旧记录。** 浏览几十步后，完整日志会越来越长，一次性摘要又容易丢线索。模型保留最近一轮的原始结果，同时在发出下一次查询前决定如何折叠历史。仍可能有用的单步保留细节，已经查完的多步合并为一条结论。训练示范由强模型生成，再筛掉格式错误和工具异常过多的轨迹。[查看精读](#user-content-paper-fold)

**5. UMA · 先维护账本，再回答未知的问题。** 长对话中反复更新同一个事实，只搜回一两段原话往往做不出累计计算。UMA 边读边更新可查询的记忆，等问题出现再结合记忆和原文作答。训练时把同一批问题拿去问不同版本的记忆，用这些问答的表现反过来评价写入，并分开比较写记忆和答题的得分。[查看精读](#user-content-paper-uma)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [In-the-Flow Agentic System Optimization for Effective Planning and Tool Use](#user-content-paper-flow) | A · Oral | 2025-10-07（arXiv v1） | 102 |
| [MC-Search: Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains](#user-content-paper-mc) | A · Oral | 2026-03-01（arXiv v1） | 20 |
| [Visual Planning: Let's Think Only with Images](#user-content-paper-visual) | A · Oral | 2025-05-16（arXiv v1） | 117 |
| [AgentFold: Long-Horizon Web Agents with Proactive Context Folding](#user-content-paper-fold) | A · Poster | 2025-10-28（arXiv v1） | 157 |
| [Learning to Remember: End-to-End Training of Memory Agents for Long-Context Reasoning](#user-content-paper-uma) | B · Poster | 2026-02-13（arXiv v1） | 15 |

本期为 4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。ICLR 等级见 CCF 第七版目录物理第 57 页，EMNLP 见第 58 页。ICLR 逐篇对照主会论文集与官方展示名单，EMNLP 对照 ACL Anthology 主会论文集与正式日程。引用是北京时间 2026-12-14 的 OpenAlex 索引快照。各论文的公开时长与话题不同，引用量仅作选题排序参考。图表为正式 PDF 原图裁切。文中手算和成本换算属于本文推演，所有结果均来自作者报告，未执行训练或基准复现。

[CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral 日程](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster 日程](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

<a name="paper-flow"></a>
<a name="user-content-paper-flow"></a>

## 1. AgentFlow：在执行循环里优化规划器

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/52c4a736cd63b3c7bf52011a1f66f3f6-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10009932) · [作者代码](https://github.com/lupantech/AgentFlow) · [作者项目](https://agentflow.stanford.edu/)

### 小白直觉与问题定义

查资料再计算，第一步找到的内容会决定第二步怎么问。传统离线模仿能教会模型写出一条看起来合理的路线，但模型上线时会遇到训练轨迹里没有的失败。作者让规划器在和实际工具、核验器配合时收集轨迹，训练阶段就能遇到这种状态变化。

四个角色分别负责规划、执行、核验和生成。给定问题 $`q`$ 和工具集 $`K`$，第 $`t`$ 轮读记忆 $`M_t`$，规划器生成动作 $`a_t`$（子目标、工具和相关上下文），执行器返回结果 $`e_t`$，核验器产生是否可以结束的标志 $`v_t`$。继续时把结果、轮次和错误信号写入 $`M_{t+1}`$。流程到预算 $`T`$ 或核验通过时，由生成器给出回答 $`o`$。论文式（2）按时间展开每轮的条件概率，再乘生成器概率，所学参数只出现在规划器项。

![AgentFlow 系统](assets/flow-fig2.png)

图 1-1（原 Fig. 2，正式 PDF 物理第 3 页）。从左读共享记忆和模块循环，右图把一轮展开为子目标、工具选取与结果核验。图中可训练模块是规划器，另外三个模块在主设置中冻结。

### 奖励、目标与手算

对同一题采样 $`G`$ 条轨迹。第 $`i`$ 条的末答奖励 $`r_i`$ 由 GPT-4o 按语义、数值或选项是否对应真值给 0/1，再把同一个优势广播到该路线的各轮。把原文式（5）到（7）中的符号合并写为

```math
A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)},\qquad
\rho_{itj}=\frac{\pi_\theta(a_{itj}\mid s_{it},a_{it,{\lt}j})}
{\pi_{\mathrm{old}}(a_{itj}\mid s_{it},a_{it,{\lt}j})}.
```

```math
\begin{aligned} J &= \mathbb E\biggl[\frac1G\sum_{i=1}^G\frac1{T_i}\sum_{t=1}^{T_i}
\frac1{|a_{it}|}\sum_j \\ &\quad\min\{\rho_{itj}A_i,\ \mathrm{clip}(\rho_{itj},1-\epsilon,1+\epsilon)A_i\}
-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})\biggr]. \end{aligned}
```

$`s_{it}=(q,K,M_{it})`$ 是该轮输入，$`a_{itj}`$ 是规划动作的第 $`j`$ 个 token，分母是采样时旧策略概率。$`T_i`$ 是路线轮数，$`|a_{it}|`$ 是动作长度。按词、轮、路线分层平均，限制长回复单靠长度增加权重。$`\epsilon`$ 限制重要性比变化，$`\beta`$ 决定固定参考策略惩罚。目标来自最大化最终回报，将条件在采样状态的 token 概率用旧策略作分母，随后裁剪代理项。组内减均值、除标准差提供相对信号。全组同分时式（7）字面分母为零，实现需定义保护或跳过。可变长度加权、裁剪和 KL 使实际优化成为代理目标。附录 B 的改进论证依赖其假设。

**手算。** 四条路线奖励为 1、0、1、0，均值和总体标准差都为 0.5，优势为 1、−1、1、−1。成功路线上一词旧概率 0.20、新概率 0.26，比率 1.30。若裁剪半径 0.20，忽略 KL 时该词贡献取两项较小值 1.20。失败路线也可能包含有用动作，最终奖励会连带惩罚它，这就是粗粒度信用分配的限制。

![Flow-GRPO 训练过程](assets/flow-fig4.png)

图 1-2（原 Fig. 4，物理第 5 页）。同一问题产生多条由工具结果改变状态的轨迹，末答评分后回到组内计算。浅色模块代表冻结组件，比较时应看规划器动作的概率。

### 数据、实现与实验

训练混合 Search-R1 和 DeepMath 问答，使用 Qwen2.5-7B-Instruct 实例化四模块，只更新规划器。正式设置为批量 32、每题 8 条轨迹、学习率 $`10^{-6}`$、$`\beta=0.001`$，训练最多 3 轮且规划器输出至多 2,048 token，评估放宽至 10 轮。对应实现见仓库的 `train/rollout.py`、`train/config.yaml`、`agentflow/reward.py` 和 planner 模块，配置随代码版本变化时以论文附录 C 为准。

```text
对同一问题采样多条路线：
    规划子目标 → 获取当前工具结果 → 核验并更新记忆
    结束时生成回答并评分
在同题路线间标准化末答分数，用裁剪目标更新规划器
评估时执行同样的模块循环，采用评估轮次预算
```

![AgentFlow 搜索及 GAIA 对照](assets/flow-table1.png)

图 1-3（原 Table 1，物理第 7 页）。对照底部的冻结 AgentFlow 和 Flow-GRPO 行。四项搜索平均 47.2 → 57.3，GAIA 文字子集 17.2 → 33.1。采用同一 7B 指令骨干的 AutoGen 对应为 42.4 与 6.3。作者对部分搜索和计算基线统一工具。

系统消融冻结其余三模块，六项平均为冻结 38.5、替换 GPT-4o 规划器 44.3、离线模仿规划器 19.5、Flow-GRPO 55.7。该 SFT 结果针对作者使用的示范和训练设置。三次试验平均能减弱采样随机性，搜索索引、外部工具可用性与 GPT-4o 评分仍影响复现。作者披露 8 张 A100，未找到可核实的整轮总更新步数、峰值显存、总训练耗时或账单。训练 GPU-hours 与工具费用据此无法计算。

<a name="paper-mc"></a>
<a name="user-content-paper-mc"></a>

## 2. MC-Search：监督多轮检索的每一跳

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0d46e6f166d05ce51bad7fa42ad9cdd5-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10010224) · [作者代码](https://github.com/YennNing/MC-Search) · [项目与数据](https://mc-search-project.github.io/)

### 问题、数据与流程

假设要确认一幅画的收藏地点与入藏年份。第一跳找图认作品，第二跳查博物馆名称，第三跳找藏品记录。命中最后一个词可能只是记住了训练里的答案。作者把证据也作为可检查对象。每跳记录子问题、图片或文本检索、证据与中间答案。五种结构分别是图起始、文起始、并行图文、多图汇合和纯文本。

用维基百科图文簇及 Gemini-2.5-Flash 生成约 2.1 万个候选。HAVE 先用 Qwen2.5-VL-7B 过滤冗余严重的题，再由 Gemini-2.5-Pro 缩减跳数、核实并抽取答案实体，最后重新检查冗余与替代证据。正式基准 3,333 题，平均 3.79 跳，检索库约 39 万图、78 万文档。并行分支允许合理交换顺序，精确命中之外还有按证据相似度进行的二分图对齐。

![MC-Search 构造和求解](assets/mc-fig2.png)

图 2-1（原 Fig. 2，物理第 3 页）。左侧五种拓扑进 HAVE，右侧是模型查询、局部证据、再次规划和最终作答。看底部预测链与标注链的配对，避免把答对等同于每一步都找到证据。

### 公式、手算与训练

论文式（2）和（3）将删除证据的效果和中间实体的导航作用分开。设 $`C`$ 为整条链证据集，$`r_t`$ 为第 $`t`$ 跳证据，$`a_t`$ 为中间答案，$`q_{t+1:T}`$ 为后续子问题。定义

```math
U_t=F_1(C)-F_1(C\setminus\{r_t\}),\qquad
N_t=\mathbf1\{\mathrm{Ent}(a_t)\cap\mathrm{Ent}(q_{t+1:T})\ne\varnothing\}.
```

删除单条证据前后用同一问答流程评估，差值是这个流程对它的依赖。$`\mathrm{Ent}`$ 抽取实体，$`\mathbf1`$ 把条件映成 0/1。只有 $`U_t`$ 低于阈值且 $`N_t=0`$ 才判冗余。一条名为「作品 X」的中间答案可能对直接 F1 贡献仅 0.01，但能引出「作品 X 在哪里收藏」，仍被保留。最终链有 $`T`$ 跳，预测链有 $`\hat T`$ 跳，$`H`$ 是去重后的精确证据命中数。

```math
\mathrm{HPS}=\frac{H}{T},\qquad
\mathrm{RD}=|T-\hat T|,\qquad
\Delta F_1=F_{1,\mathrm{retrieval}}-F_{1,\mathrm{no\ retrieval}}.
```

**手算。** 标注 4 跳，预测 5 跳且找回 3 个不同标注证据，则 HPS=0.75、RD=1。若有检索 F1=0.60、无检索为 0.35，差值为 0.25。RD=0 也可能四跳全错，因而需要和 HPS 及最终答题指标一起读。Golden F1 是提供标准链和标准检索的参照，仍会随作答者和题型变化。

训练将验证后的链加上 Gemini-2.5-Flash 生成的证据解释，组织成助手查询和证据回填的对话，用 LLaMA-Factory 做 SFT。按教师强制的常见记法，令 $`y_j`$ 为目标助手 token，$`h_j`$ 为其已知前缀，则训练项可写作 $`-\sum_j\log p_\theta(y_j\mid h_j)`$，这里是根据训练流程整理的通用交叉熵表达。论文没有为此方法定义 RL 奖励。仓库的 `src/qwenvl/mc_search_agent.py`、检索模块和 judge 脚本可检查模型如何查询和打分，论文附录 I 给出训练超参。

```text
训练：构造图文链 → 检查删证据与导航 → 转成带回填证据的对话 → SFT
评估：提子问题 → 选文本或图片 → 读 top-1 → 决定继续或回答
记录实际找回的证据和轨迹长度，并对照标注链计算指标
```

![MC-Search 五类主结果](assets/mc-table3.png)

图 2-2（原 Table 3，物理第 7 页）。模型共享检索器、提示与查询轮次上限，局部库每跳只取 top-1。图起始 Qwen2.5-VL-7B 的 F1 26.30 → 45.70、HPS 16.51 → 33.59、RD 4.04 → 0.70。纯文本链里 InternVL 的 F1 上升而 HPS 下降，说明指标可能分离。

![SEARCH-ALIGN 的误差分解](assets/mc-fig7.png)

图 2-3（原 Fig. 7，物理第 25 页）。同一 InternVL3.5-8B 前后，有模态错配的样本占比 65.75% → 34.72%，遗漏步骤 86.15% → 73.66%。各类允许重叠，比例不应相加。标签来自外部模型判读。

InternVL3.5-8B 学习率 $`10^{-5}`$、1 epoch，Qwen2.5-VL-7B-Instruct 为 $`10^{-4}`$、2 epochs。二者皆使用 4 张 80GB A100、AdamW、每设备批量 1、梯度累积 8 和余弦调度。80GB 是显卡容量。总更新步数、实测峰值、墙钟时间、GPU-hours、API 与训练账单未找到。人工和不同模型裁判的一致性见附录 F、G。受控本地证据与编排过的链能隔离搜索错误，外部开放网页可能有多条同样有效的路线，评估尤其需要重新核对。


<a name="paper-visual"></a>
<a name="user-content-paper-visual"></a>

## 3. Visual Planning：用下一帧表达下一步

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3de60dc2ff7ac8866e805bbf457e2291-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006696) · [作者代码与示例](https://github.com/yix8/VisualPlanning)

### 从状态图到动作

迷宫和冰湖可以用一串画面表达路径。图中人物必须遵守环境规则。先描述布局再规划文字动作可能丢失局部几何关系。作者以 LVM-7B 直接读场景与帧序列，生成视觉 token，再解码出画面。每帧编码为 256 个视觉 token。阶段一用随机交互学习合法状态变化，轨迹含绕路、后退等动作，以覆盖阶段二探索所需的候选。阶段二为同一情境采样多个下一帧，用规则判断是否穿墙、消失等，并用广度优先搜索算离目标的距离。MiniBehavior 要先捡打印机、再放到桌上，状态还要追踪物体变化。合成数据按环境和网格规模产生最优路径与随机动作，见附录 E.1。

![视觉规划的两帧评分](assets/visual-fig2.png)

图 3-1（原 Fig. 2，物理第 4 页）。从左侧输入读到右侧候选帧。先看解释器是否得到合法动作，再看候选属于前进、有效但未前进还是非法。图中的策略更新使用这些候选的相对奖励。

### 奖励、手算与实现

设 $`v_i`$ 为当前帧，$`\hat v`$ 为候选，$`a=D(v_i,\hat v)`$ 为从两帧解析出的动作，$`\mathcal A`$ 是合法动作集合，$`P`$ 输出距离目标的最少步数。原式（4）的三个指示项可写成

```math
r(v_i,\hat v)=
\begin{cases}
1,&a\in\mathcal A,\ P(\hat v)\lt P(v_i),\\
0,&a\in\mathcal A,\ P(\hat v)\ge P(v_i),\\
-5,&a\notin\mathcal A.
\end{cases}
```

同一前缀有 $`G`$ 张候选，以 $`A_k=(r_k-\bar r)/\sigma_r`$ 将第 $`k`$ 个候选的奖励减去组均值、除以组标准差。$`\rho_k`$ 为新策略和行为策略对候选序列条件概率之比，GRPO 最大化该比率乘优势与裁剪比率乘优势之较小者，同时减去 $`\beta D_{\mathrm{KL}}`$。阶段一按照随机交互中的下一帧 token 做常规负对数似然，阶段二增加目标导向的比较信号。

**手算。** 当前距离终点 3 步，三帧分别合法走到距目标 2 步的位置、合法走到仍离目标 3 步的位置、穿墙。奖励 1、0、−5 的均值 −4/3、总体标准差 2.62，优势约 0.89、0.51、−1.40。绕路也可能获得正优势，因为其奖励高于当前组平均。测试看 EM 和 PR，前者要求全路径对应任一最短合法解，后者计算沿最佳匹配最优解连续命中的前缀比例。最短路径 4 步，前 2 步正确后走错，则 PR=0.5、EM=0。指标比较解析动作，不按像素判等。

```text
阶段一：随机走合法动作 → 采集相邻帧 → 训练视觉预测
阶段二：从同一局面生成一组帧 → 解析动作和距离 → 组内强化学习
评估：连续生成画面并转成动作，在可行最优解集合中对齐
```

![视觉和文本规划对照](assets/visual-table1.png)

图 3-2（原 Table 1，物理第 6 页）。同一 LVM-7B 上，VPFT 和 VPRL 平均 EM 为 56.1% 与 80.6%，PR 为 65.2% 与 84.9%。Qwen2.5-VL-Instruct-7B 文字 SFT 平均 EM 53.6%。跨模型对照也受预训练和输出表示差异影响。

![冰湖网格难度比较](assets/visual-fig5.png)

图 3-3（原 Fig. 5，物理第 9 页）。冰湖从 3×3 到 6×6，VPRL 的 EM 由 97.6% 到 82.4%，Gemini 2.5 Pro 由 98.0% 到 38.8%。柱形按该图分组，扩大网格的额外评估见附录 F。

作者采用 8 张 A100。附录表 5 的 VPRL 两阶段各 10 epoch，学习率 $`1.5\times10^{-4}`$ 和 $`5\times10^{-5}`$，RL 组大小 10。附录表 10 列仅第一阶段时的弱规划表现。代码锚点为 `train_sft.py`、`train_rl_frozen.py`、`CustomGRPO.py` 与视觉评估器。全文未找到总更新步数、总训练时间、峰值显存、GPU-hours 和金额。可复现性受视觉编码器和规则解析影响。合成网格结果尚无法回答遮挡、3D 物理和机器人动作规划时是否同样受益。

<a name="paper-fold"></a>
<a name="user-content-paper-fold"></a>

## 4. AgentFold：选择性折叠搜索历史

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa948624dfde013671e72c1a7ca4aebc-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10010254) · [论文所链接的作者仓库](https://github.com/Alibaba-NLP/DeepResearch) · [作者模型](https://modelscope.cn/models/iic/AgentFold-30B-A3B-Preview)

### 记什么与什么时候压缩

搜索者会保留刚查到的候选，在确认一整个查找分支完毕后才收成结论。AgentFold 类似，上一轮的完整说明、动作、观察暂存，更早历史按连续区间存摘要。模型每轮同时给出折叠指令和下一次工具调用或最终答案。若仍需保留细节，就只总结上一轮。若已解决一个子任务，从某个旧摘要起点到上一轮都合并成一块。第 1 轮没有可折叠历史。

![AgentFold 工作区](assets/fold-fig2.png)

图 4-1（原 Fig. 2，物理第 4 页）。左侧含过去摘要和最近交互，两条箭头分别展示逐轮压缩与深度合并。多步方案同时替换此前多个摘要，紧邻新查询的结果仍然单独保留一轮。

### 状态、损失与手算

$`Q`$ 是问题，$`\mathcal T`$ 是工具说明，$`S_{t-2}`$ 是截至第 $`t-2`$ 步的摘要块列表，$`I_{t-1}`$ 是最近完整交互。模型基于 $`C_t`$ 产生折叠起点 $`k_t`$、摘要 $`\sigma_t`$、动作说明 $`e_t`$ 与动作 $`a_t`$。$`o_t`$ 是当前动作返回的观察。将原式（1）到（3）的更新步骤展开为

```math
C_t=(Q,\mathcal T,S_{t-2},I_{t-1}),\qquad
S_{t-1}=S_{t-2}^{\mathrm{before}\ k_t}\mathbin{\Vert}[(k_t,t-1,\sigma_t)].
```

```math
C_{t+1}=(Q,\mathcal T,S_{t-1},(e_t,a_t,o_t)).
```

$`\Vert`$ 表示按序拼接。若 $`k_t=t-1`$，转换最近一步。若 $`k_t\lt t-1`$，替换多个已有块与最近一步。**手算。** 原区间为 1–3、4–7，另存第 8 轮原文。第 9 轮决定从 4 折叠，下轮用 1–3、4–8 两个旧摘要，加第 9 轮原文。只折第 8 轮则有三块旧摘要。未改的前缀缓存可复用，实际耗时还取决于服务端预填充和缓存管理。

作者沿用 WebSailor 问题集，Fold-Generator 用 GLM-4.5 和 DeepSeek-V3.1 生成示范，拒绝格式错、工具参数错误或意外终止的路径，降采样少于 10 次工具调用的例子。保留下来的上下文和验证响应做常规 SFT。若 $`R_{tj}^{\star}`$ 是第 $`t`$ 步示范响应的第 $`j`$ 个 token，则目标用负对数似然表示为 $`-\sum_j\log p_\theta(R_{tj}^{\star}\mid C_t,R_{t,1:j-1}^{\star})`$，给正确前缀下的示范 token 更高概率。论文只训练 SFT 版，端到端 RL 属于未来方向。底座 Qwen3-30B-A3B-Instruct-2507 总参数约 30B、每次预测激活约 3B。

```text
用教师执行搜索并记录合法折叠区间、摘要与下一动作
筛除无效轨迹，将上下文、示范响应配对做 SFT
逐轮推理：预测折叠并换掉历史后缀 → 查询新证据或回答
如继续查询，原样留下本轮观察给下一轮
```

![AgentFold 主结果](assets/fold-table1.png)

图 4-2（原 Table 1，物理第 7 页）。BrowseComp 36.2、中文 47.3、WideSearch-en Item-F1 62.1、GAIA 文字子集 67.0。DeepSeek-V3.1 对应有结果的 BrowseComp 30.0、中文 49.2、GAIA 63.1。部分对照来自公开报告或榜单，工具和预算存在差异。

![AgentFold 长轨迹的上下文](assets/fold-fig3.png)

图 4-3（原 Fig. 3，物理第 8 页）。BrowseComp 随机取 200 条轨迹，蓝线为继续运行的样本的平均 token 数或块数，灰柱为存活计数。token 均值约从 3.5k 到 7k，追加式 ReAct 的参考块数随轮次线性增长。样本构成因提前结束而改变。

主实验最多 100 次工具调用，超过即终止。预算实验与案例解释了折叠何时可能有用，缺少同骨干、同轨迹、等预算的完整组件消融仍会限制因果判断。压错较早信息后可能只能重新检索。已读论文链接的仓库说明、通用推理实现和 ModelScope 模型卡，未找到约定版完整 Fold-Generator 与训练流水线。训练步数、硬件、显存峰值、时长、GPU-hours 与费用未披露。上下文 token 数可帮助读资源趋势，无法直接换算推理成本。


<a name="paper-uma"></a>
<a name="user-content-paper-uma"></a>

## 5. UMA：边读边整理可复用记忆

[ACL Anthology 正式论文](https://aclanthology.org/2026.emnlp-main.1299/) · [EMNLP 正式日程](https://2026.emnlp.org/program/) · [作者代码](https://github.com/ictnlp/unified-memory-agent) · [Generalist 权重](https://huggingface.co/ICTNLP/UMA-4B)

### 双层记忆和数据

流水账累计金额经常没有写在任何原句中。面对很多未来问题，UMA 在看不到问题的情况下先维护结构化记忆。同一个 Qwen3-4B-Instruct-2507 策略负责两个阶段。第一阶段逐块读长输入，用 Add、Update、Delete 等操作保持摘要与记忆库。第二阶段把建好的记忆交给多个问答，支持从记忆库与未压缩原始文本检索证据。

Ledger-QA 先合成带日期的消费情境，再由 Gemini 3 Pro 联合生成对话和结构化记录，程序据记录生成八类问题的答案。训练集和测试集种子分离。Generalist 用改造 HotpotQA 和过滤过的 Mem-α 训练，其中移除了 Mem-α 的 HotpotQA 和 LongMemEval。Specialist 另用 Ledger-QA。测评分别看动态累积、测试时学习和准确找回事实。

![UMA 的记忆与答题阶段](assets/uma-fig2.png)

图 5-1（原 Fig. 2，物理第 3 页）。左边随长上下文逐块更新，右边多个问题共享最终记忆。答题可以查询结构化库和原文，左侧的记忆构建发生在问题进入之前。

### 分层 GRPO、手算与实现

上下文有 $`N`$ 块，为其采样 $`G`$ 条记忆路线，所有路线共用 $`M`$ 个训练问题。$`r^{\mathrm{ans}}_{ij}`$ 是第 $`i`$ 条路线第 $`j`$ 题的答题奖励，$`u^{\mathrm{qa}}_{ij}`$ 是其问答工具反馈，$`u^{\mathrm{mem}}_{ik}`$ 是第 $`k`$ 个记忆会话的工具反馈。由式（3）和（4）得到

```math
R^{\mathrm{qa}}_{ij}=\lambda u^{\mathrm{qa}}_{ij}+r^{\mathrm{ans}}_{ij},\qquad
R^{\mathrm{mem}}_{ik}=\lambda u^{\mathrm{mem}}_{ik}+\frac1M\sum_{j=1}^M r^{\mathrm{ans}}_{ij}.
```

$`\lambda=0.5`$ 是工具合法反馈的权重。记忆阶段还未知下游题目，把同一记忆路线的所有题平均结果分给每个写入会话，再加它各自的工具反馈。式（5）与（6）使用 $`A=(R-\bar R)/(\sigma+\epsilon_{\mathrm{std}})`$，$`\epsilon_{\mathrm{std}}=10^{-6}`$ 保护分母。写入从 $`GN`$ 个写入会话一起估计均值和标准差。答题以每题 $`G`$ 个会话为组，只在同题中比较。式（7）到（9）对每个会话的动作取裁剪目标平均，再用 $`GN+GM`$ 归一。以当前策略除以采样策略的概率作重要性比，以对冻结参考的 KL 控制漂移。

**手算。** 两条路线各答两题，结果分别是「对、错」和「错、错」。后续均分为 0.5 和 0。若每条只有一个记忆会话，工具有效率为 1 和 0.5，则写入奖励为 1.0 和 0.25，标准化后约为 1、−1。若第二道题的两条路线答题分和工具分完全一样，该题组优势为 0。分组保留哪条路线更会记的信号，但不能定位哪一次较早的写入造成了正确回答。

![UMA 分层采样与评分](assets/uma-fig3.png)

图 5-2（原 Fig. 3，物理第 4 页）。先生成多条完整记忆路线，再用相同问题测每个版本。右侧按题分 QA 池，另建写入池。图下部箭头是答题结果回传，工具反馈仍留在原会话。

```text
采样多个记忆路线，逐块调用记忆工具
让每份最终记忆分别回答同一组问题
写入会话收路线下游均分和本地工具反馈
在写入池及每题的答题池内标准化，再联合更新策略
部署可预先构建记忆，随后对未知问题复用
```

### 对照、时间和复现

![Ledger-QA 长程对照](assets/uma-fig4.png)

图 5-3（原 Fig. 4，物理第 8 页）。横轴是对话会话数，纵轴为裁判分。500 会话处 Specialist 25.00、按题维护的 MemAgent 11.54、RAG 5.77。逐题重读和预先建立复用状态的访问协议有区别。

16k 会话预算的 13 项 TTL 与 AR 平均 75.86，Mem-α 为 63.02。去掉第一阶段、去掉原文检索、改全局分组、改两阶段训练的平均为 62.61、57.74、69.96、64.65。Ledger-QA 无专门训练的 Generalist 得 Judge 38.18、EM 34.39，适配后的 Specialist 为 53.02、49.39。独立算术控制几乎不变，支持增益主要来自状态维护与访问。单个 528k-token ConvoMem 上十题用八张 A800，UMA 107.32 秒，RAG 58.01 秒，逐题 MemAgent 4,753.26 秒。该对比反映所选样本和协议。

两模型均为 4B，用 32 张 H200、组大小 16、AdamW $`10^{-6}`$、KL 系数 0.001。通用版 2 epoch、约 2 天，专用版 6 epoch、约半天。**本文推演**，若全程均占 32 卡，约为 1,536 与 384 GPU-hours。未找到完整优化步数、实际 GPU-hour 账单、实测峰值显存、训练费用。vLLM 的显存利用率 0.5 是配置。已静态检查 `agents/verl_agent.py`、提示模板和评估入口。早期记忆错误可能在多个问题中传播，合成账本只覆盖部分真实更新模式。

## 基础阅读与核验记录

- 同题多条轨迹的相对分数与裁剪目标可参照 DeepSeekMath 的 GRPO 章节。[GRPO 原论文](https://arxiv.org/abs/2402.03300)
- 检索库、证据片段与生成的基础流程可参照课程。[检索基础](https://huggingface.co/learn/llm-course/chapter5/6)
- 手算冰湖的最短剩余步数可用广度优先搜索逐层填距离。[BFS 教程](https://cp-algorithms.com/graph/breadth-first-search.html)
- 正式图源、页码、裁框、实验条件与代码版本见当日报告证据目录。[证据目录](https://github.com/daihuangyu/papers-daily/tree/main/CCF_Papers/2026-12-14/assets)
