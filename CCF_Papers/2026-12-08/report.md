# CCF-A/B 论文日报 2026-12-08｜多轮智能体训练与工具评测

## 快速导读

**1. 智能体怎样学会把一件事做完？** 如果一开始就让模型在环境里尝试很多步，它常常只是把错误重复得更久。作者先把模型、环境和训练拆成可替换的模块，让模型在较短的任务回合中学会根据反馈行动，再逐阶段放宽回合上限，让它练习更长的探索和纠错。[查看精读](#paper-gym)

**2. 不同来源的工具调用记录怎样合起来训练？** 网页、代码和应用的数据长得不一样，同一数据往往要为每种模型运行框架重写。作者将日志统一成一串动作与观察，再为每种运行框架写一个转换器，生成训练对话并检查格式，最后让模型在不同来源混合的样本上练习。[查看精读](#paper-adp)

**3. 当环境自己在变化，怎样公平评测？** 静态题中模型想多久通常没有影响，但面对会过期的通知、截止时间和他人回复，慢一步就可能失败。作者搭建随时间变化的模拟应用，让人写下任务和必要的状态变化，再将模型的实际操作与要求核对，对比它应对时间、干扰和协作的表现。[查看精读](#paper-gaia)

**4. 怎样判断当前哪一步更值得做？** 网页任务往往有多条走法，只看最后成败很难知道哪一步走错了。作者把同一页面上的两种候选动作配对，先让教师示范如何从用户目标提炼判断原则，再用可核验的胜负标签训练裁判。执行时裁判比较候选，让执行策略采用更有希望的一步。[查看精读](#paper-arb)

**5. 工具太多、部分工具失灵，该怎么检验重新规划？** 一次给齐工具清单会省掉最难的发现过程。作者从零售信息的输入输出关系建工具库和可核验的多步任务，让模型边找工具边调用。实验还用错误或误导性结果替换部分工具并保留可行路线，观察模型能否绕开故障完成任务。[查看精读](#paper-plan)

## 篇目与核验

本期 5 篇均为 2026 年正式主会论文，4 篇 A、1 篇 B，3 篇 Oral、2 篇 Poster。ICLR 同篇兼有海报时以明确的 Oral 场次计一次。首发列匹配论文的 arXiv v1，采用 UTC；Gaia2 的早期平台稿另记。引用为北京时间 2026-12-08 的 OpenAlex 匹配记录。方法与数值依据正式 PDF，例子与伪代码为本文说明，未运行训练或模型评估。[CCF 官方第七版目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 2026 日程](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 2026 日程](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 首发 | 引用 |
| --- | --- | --- | ---: |
| [AgentGym-RL: An Open-Source Framework to Train LLM Agents for Long-Horizon Decision Making via Multi-Turn RL](#paper-gym) | A · Oral | 2025-09-10 | 129 |
| [Agent Data Protocol: Unifying Datasets for Diverse, Effective Fine-tuning of LLM Agents](#paper-adp) | A · Oral | 2025-10-28 | 24 |
| [Gaia2: Benchmarking LLM Agents on Dynamic and Asynchronous Environments](#paper-gaia) | A · Oral | 2026-02-12 | 80 |
| [WebArbiter: A Generative Reasoning Process Reward Model for Web Agents](#paper-arb) | A · Poster | 2026-01-29 | 12 |
| [PlanBench-XL: Evaluating Long-Horizon Planning of LLM Tool-Use Agents in Large-Scale Tool Ecosystems](#paper-plan) | B · Poster | 2026-06-21 | 18 |

<a name="paper-gym"></a>

## 1. AgentGym-RL: An Open-Source Framework to Train LLM Agents for Long-Horizon Decision Making via Multi-Turn RL

ICLR 2026 主会 Oral，CCF-A。arXiv:2509.08755 的题名为《AgentGym-RL: Training LLM Agents for Long-Horizon Decision Making through Multi-Turn Reinforcement Learning》。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1571ce1ff735be4551db50887043726e-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10008786) · [项目](https://agentgym-rl.github.io/) · [固定代码](https://github.com/WooooDyy/AgentGym-RL/tree/82402a99c62a293735a3f412fb8ac9a600673bc0)

### 把「出题、行动、判分、更新」拆开

多轮交互要让模型观察、行动、接收新结果，再继续计划。在网店查商品与在文本游戏制物虽然步骤不同，都可以通过环境服务的重置、观察、执行等接口接入同一训练器。每个 rollout 是完整的一次尝试，环境可以并行跑多个实例。智能体把当前可见信息与过去对话交给策略，训练器收集轨迹和结果分，再用 GRPO、PPO、RLOO 或 REINFORCE++ 更新。论文主要实验从 Qwen2.5 指令模型开始做在线 RL，无需先对这些目标任务的专家轨迹做 SFT。从预训练指令模型出发与随机初始化有不同含义。

![AgentGym-RL 正式图 2](assets/gym-fig2.png)

图 2，ICLR 正式 PDF 物理第 3 页。左侧策略根据轨迹生成动作与思考，中间客户端通过环境服务交换观察，右侧是各任务场景，底部显示终局回报返回训练器。只在仿真或作者任务集协议内比较，多环境接口仍需定义有效动作和给分规则。

### 为什么终局回报能更新前面的动作

原文式 (1) 给轨迹级策略梯度。用 $`u`$ 表示任务指令，$`h_t`$ 表示到第 $`t`$ 轮可见历史，其中含过去动作、环境返回的观察和指令。$`a_t`$ 是策略选择的动作（含模型生成文本），$`\tau`$ 为整个 rollout，$`K`$ 是这次交互的动作轮数，$`\theta`$ 是策略参数，$`r(\tau)`$ 是环境给的归一化终局分。隐藏状态由环境转移，给定轨迹时其概率因子不直接含 $`\theta`$。把期望写成轨迹概率加权求和，再用 $`\nabla_\theta p=p\nabla_\theta\log p`$；轨迹概率中策略部分是逐轮相乘，取对数变成求和。这里用可见历史书写部分可观测情形。观测来自环境，用来作条件，策略损失只对模型生成位置计权。

```math
\begin{aligned}
J(\theta)&=\mathbb E_{\tau\sim\pi_\theta}[r(\tau)],\\
\nabla_\theta J(\theta)&=\mathbb E_{\tau\sim\pi_\theta}
\left[r(\tau)\sum_{t=1}^{K}\nabla_\theta\log\pi_\theta(a_t\mid h_t)\right].
\end{aligned}
```

GRPO 实现把同一任务采样的多条轨迹比较，将各自回报减组均值，再按标准差缩放。设 $`G`$ 是轨迹数，$`r_i`$ 是第 $`i`$ 条的终局分，$`\bar r`$ 和 $`s_r`$ 是组均值、标准差，$`\epsilon`$ 防止除零。本文手算用总体标准差：四条回报 (1, 0, 0, 1) 的均值、标准差都是 0.5，忽略 $`\epsilon`$ 后两条成功轨迹权重约 +1，两条失败约 −1。单条成功轨迹里的每一步会共享结果信号，奖励无法辨认其中某步是碰巧正确还是关键动作。

```math
\bar r=\frac1G\sum_{i=1}^{G}r_i,\qquad
A_i=\frac{r_i-\bar r}{s_r+\epsilon}.
```

### ScalingInter-RL 的课程与资源

在早期只允许几轮工具交互，将空耗在无效重复上的生成省下来。按预设优化步数逐步增加允许的最大轮数，后期再练难而长的轨迹。训练回合的上限和推理预算分开设置。主文 Deep Search 表 3 的 [5,8,10] 基准行把阶段频率写为 100，附录 E.2 则具体记载在第 200、300 步升到 8、10；读者重做某条曲线时要先对齐所用脚本或日志。Deep Search 采用来自 NQ、TriviaQA、PopQA 等七套问答集的交互检索设定，附录 E.2 报告 GRPO、学习率 1e-6、KL 系数 1e-3、温度 1.0、每题 8 条轨迹，测试最多 10 轮；固定策略训练最多 5 轮。WebArena 采用选出的 372 条训练和 50 条测试查询，排除修改网站状态的 Content & Config 类，课程是 8→12→15，每阶段 80 步，每题 4 次采样。其余环境的任务和评分各异，不能横向把环境分当统一能力量尺。

```text
for update, questions in training_batches:
    cap = interaction_limit_for_stage(update)
    group = []
    for question in questions:
        group.append(sample_rollouts(policy, env, question, cap))
    batch = score_and_pack(group, mask_environment_outputs=True)
    advantage = group_relative_advantage(batch.final_rewards)
    update_policy(batch, advantage, reference_policy)
evaluate_with_fixed_environment_and_turn_budget(policy)
```

![AgentGym-RL 正式图 4](assets/gym-fig4.png)

图 4，ICLR 正式 PDF 物理第 5 页。Deep Search 横轴为优化步数；左边看训练回报、右边看实际交互轮数。蓝线起步即固定 10 轮，训练中回报下跌，绿色固定 5 轮较稳，红色分阶段放宽后达到更高回报。右边读的是发生的轮数，和最大允许轮数不同。

![AgentGym-RL 正式表 1](assets/gym-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。Deep Search 的七项和总体列分开看。7B AgentGym-RL 总体 34.0，ScalingInter-7B 为 38.3，原 Qwen2.5-7B-Instruct 为 18.8；这里 o3 为 49.5。Bamboogle 上课程版为 24.0、固定 7B 为 26.0，增益没有覆盖每个子任务。外部 API 基线与本文模型的预训练、推理成本不相同。

**实现与局限。** 静态查看了 veRL 的 PPO 入口、配置、Ray 训练器与组回报优势代码。实现还需要外部环境包、任务集版本和按环境定义的动作模板。原文附录 E 给出 A100 与昇腾 910B，图 8 报告 Deep Search 的累计时间、步数、轮数曲线；未找到与各训练变体逐跑对应的卡数、峰值显存、精确 GPU-hours 或费用。作者消融的 [5,10,15] 为 39.1，与 [5,8,10] 的 38.3 接近但交互预算不同；表 4 里 PPO 和 REINFORCE++ 也收益。课程的作用和推理时多给几轮产生的收益要分别核对，尤其要记录无效重复和实际轮数。

<a name="paper-adp"></a>

## 2. Agent Data Protocol: Unifying Datasets for Diverse, Effective Fine-tuning of LLM Agents

ICLR 2026 主会 Oral，CCF-A。首发 arXiv:2510.24702。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e79c09f39aca8507f527daad3601b3aa-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10006994) · [项目](https://www.agentdataprotocol.com/) · [固定代码](https://github.com/neulab/agent-data-protocol/tree/040a279b46b2388ae42b43449f8645b9781c7bf7) · [作者数据合集](https://huggingface.co/datasets/neulab/agent-data-collection)

### 先定轨迹语义，再做训练文本

同一件事的日志可能是网页按钮、结构化函数、代码片段或聊天文本。原文的 Trajectory 包含 id、动作/观察序列和数据源等 details 字段。动作分 API、代码、消息；API 有函数名与参数，代码有语言和内容，可各带说明；观察可以是文字（含用户或环境来源），也可包含 HTML、无障碍树、URL、视窗和可选图片。统一层用于保留这些信息，不要求不同运行框架的工具名称和调用方式相同。先按来源解析到协议，再按 OpenHands、SWE-Agent 或 AgentLab 的动作空间输出对话样本。质量检查包括有无与工具调用配对的观察、工具结构合法性、对话能否结束，以及是否有英语思考字段；论文对后者的阈值示例为 80%。

![Agent Data Protocol 正式图 1](assets/adp-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。看左列原始轨迹怎样变成中间的 Action 与 Observation，再看右边怎样映射成几个不同框架的 SFT 输入。底部是原始交互到标准对象的例子。它显示表示和转换路径，不是同一权重在三个框架直接通用的实验。

### 接口数、采样率和训练目标

设 $`D`$ 个数据集、$`A`$ 种运行框架。若每一对单写适配器，需要 $`DA`$ 条路径；以协议为中心时，来源和目的各写一次，理想化共 $`D+A`$ 条。比如 13 个数据集、3 个框架是 39 对与 16 个入口。这个推导把接口当等价计数，实际改动体量还受数据清洗、与环境能力不匹配以及原始工具特例影响。作者 §6.3 用转换代码行数作为工程成本代理，也没有等同实际工时。

采样中 $`n_d`$ 是数据集 $`d`$ 的原始轨迹数，$`w_d`$ 是该数据的倍率，向上取整后得到每轮抽样数 $`m_d`$。作者下采样无放回，上采样有放回，合并后洗牌。实际数据集中 Code-Feedback 权重 0.1、SWE-Gym 的 OpenHands 样本 3、Orca AgentInstruct 0.001。按轨迹加权可改变有效的词元比例，不能把二者混为同一个训练预算。用通用 SFT 的损失口径解释，$`x_t`$ 是对话第 $`t`$ 个词元，$`x_{\lt t}`$ 是此前文本，$`p_\theta`$ 为模型概率，$`M_t`$ 在需要监督的位置为 1，在上下文位置为 0。优化是提高要模型续写的动作与回答的条件概率，无额外环境奖励。具体掩码随训练模板。

```math
m_d=\lceil w_dn_d\rceil,\qquad
\mathcal L_{\rm SFT}=
-\frac{\sum_t M_t\log p_\theta(x_t\mid x_{\lt t})}{\sum_t M_t}.
```

本文手算：若小数据 20 条、倍率 2，抽 40 条允许重复；大数据 900 条、倍率 0.1，抽 90 条互异记录。混合后约 31% 的轨迹来自小数据，训练词元比例还要乘各自平均长度。若受监督位置概率是 0.5 与 0.25，单例平均损失约 1.040 nats，另一条环境观察就算概率很低也不作为策略动作监督。

```text
for dataset in sources:
    records = load_raw(dataset)
    canonical = validate(map_trajectory(records))
    pool.extend(weighted_sample(canonical, dataset.weight))
for harness in target_harnesses:
    dialogs = format_for_harness(shuffle(pool), harness)
    train_or_adapt_lm(check_quality(dialogs), objective="sft")
    run_matching_benchmark_with_same_harness()
```

### 多领域训练提升能归因到哪里

论文整理 13 个既有主要数据集（AgentTuning 表内含多个子集），合计逾 1.3M 原始实例，正式训练组合有重采样。用 LLaMA-Factory，主要基座为 Qwen2.5-Coder-Instruct 约 7B、14B、32B，也报告 Qwen3-8B 等补充控制。固定代码已经采用 raw→ATIF→标准轨迹→SFT 的转换；静态核对了 WebShop 源转换、AgentLab 和 SWE-Agent 目标格式。持久转换层和当年训练配方不能直接由最新 README 互相代替。论文未找到可逐项核实的训练 GPU、更新步数、运行时间、峰值显存、GPU-hours 或成本。

![Agent Data Protocol 正式表 6](assets/adp-table6.png)

图 表 6，ICLR 正式 PDF 物理第 9 页。固定模型与运行框架的多数据混合对任务专用数据对比，阅读同一任务组内的行。Qwen2.5-7B-Instruct 的 WebArena 从 Go-Browse 单训 16.0% 到 ADP 20.1%；Qwen3-8B 的 AgentBench OS 从 21.5% 到 25.7%。不同任务间得分使用各自判定。

![Agent Data Protocol 正式表 10](assets/adp-table10.png)

图 表 10，ICLR 正式 PDF 物理第 20 页。OpenHands 与 Qwen3-8B 固定，两个模型都用约 30K 个训练样本；上采样 SWE-smith 为 11.0%，ADP 为 16.6%。这是等样本数控制；重复比例、词元数和数据多样性皆可能改变。

**复现边界。** 7B Coder + SWE-Agent 在 SWE-Bench Verified 表 3 中从基座 0.4% 到 ADP 20.2%，与同表引用的 SWE-smith 15.2% 比较时须检查各来源评测约定。协议让混合训练更易操作，表 10 支持语料多样性的价值，但没有消融到每一种 Action 字段或单独验证转换协议本身提升模型。新增域仍需处理工具映射、授权和缺项。先用小样本核对消息次序、动作与工具响应的配对，再核对采样和固定的推理运行框架。


<a name="paper-gaia"></a>

## 3. Gaia2: Benchmarking LLM Agents on Dynamic and Asynchronous Environments

ICLR 2026 主会 Oral，CCF-A。独立论文 arXiv:2602.11964 首发于 2026-02-12；同一团队在更宽的平台稿 ARE 中已于 2025-09-21 公开介绍 Gaia2。两记录在范围、题名和引文索引上分开，清单记录二者重叠。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c26a67e0470774df98c12480ec5d2d7b-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10011092) · [ARE 早期文稿](https://arxiv.org/abs/2509.17158v1) · [固定代码](https://github.com/facebookresearch/meta-agents-research-environments/tree/a9fd2edccb4bc7e22fbf45c8482a5fef30a2a5a4) · [作者文档](https://facebookresearch.github.io/meta-agents-research-environments/) · [作者博客](https://huggingface.co/blog/gaia2)

### 让环境随时间发生自己的事

传统静态基准把工具调用当成请求与响应，模型慢慢想也能拿到相同世界状态。Gaia2 的 ARE 以事件队列和时钟推进，通知、库存变化等可在模型思考期间发生。一个 scenario 包含初始状态、事件、要完成的任务及验证条件。应用可被包装成工具；通知策略决定消息何时、以何种粒度呈现给 agent。主实验使用固定 ReAct 容器，模型每步观察后生成工具调用或回复；工具和世界事件的写入都记日志。A2A 分组把部分应用的直接接口封装进按需调用的 app-agent，主代理需沟通目标并利用对方反馈。

![Gaia2 正式图 2](assets/gaia-fig2.png)

图 2，ICLR 正式 PDF 物理第 3 页。上方场景指定初始状态、事件和验证条件；中间事件队列与循环按时驱动应用；左边用户和智能体分别获得工具与通知线索。按箭头把应用状态更新与智能体发出操作区分开。该图为仿真拓扑。

原文 §4 报告 10 个 Mobile 模拟世界、800 个独特的人工任务，核心能力为执行、检索、消歧、适应与时间。将干扰和 A2A 环境变体计入后共 1,120 个任务实例，仍以 800 个独特任务为基础。有 160 个场景的精简版本用于更便宜的比较。标注工作人员绘制写动作与环境事件的有向无环图，各任务经独立验证、结构检查和难度校准。图里的边表示因果先后关系，并不要求所有操作固定在同一个全序里。

### 核验规则、时窗和可手算指标

判分先忽略只读步骤，对写工具名和计数做匹配，再按拓扑次序找可对应操作。硬字段（例如对象 ID）精确匹配，自由文本按带规则的 LLM 判分，同时核查先后、完成度和相对时间。本文将规则写成下列时窗。$`t_i`$ 是匹配后动作 $`i`$ 的执行时间，$`t_p`$ 是其父动作时间，$`\delta_i`$ 是标注的相对延迟，$`\epsilon_i`$ 是允许的误差。比较 $`t_i-t_p`$ 与延迟，差的绝对值不超过容差才算通过。不同任务有不同条件。收到消息于第 10 秒，要求 20±2 秒后回应，故第 30 秒满足，第 34 秒即使回复内容正确也失败。

```math
\left|(t_i-t_p)-\delta_i\right|\le\epsilon_i .
```

预算曲线以 $`B`$ 表示每个场景的美元上限，$`c_{ij}`$ 是任务 $`i`$ 第 $`j`$ 次运行的估计费用，$`y_{ij}`$ 为写动作核验通过的指示值，$`N`$ 为题数，$`R`$ 为每题重复次数。用经验均值表示图 1 的联合事件，可按分组再取平均。逐次相乘意味着只有答成且在预算内才计成功，分母含超额尝试。若三个场景结果为 1、1、0，对应 0.02、0.18、0.01 美元，阈值 0.05 下是 1/3；不按预算判断时是 2/3。把已完成轨迹的费用事后与阈值比较，区别于在模型运行中硬截断花费。

```math
\widehat P(B)=\frac1{NR}\sum_{i=1}^{N}\sum_{j=1}^{R}
 y_{ij}\,\mathbf 1\{c_{ij}\lt B\}.
```

```text
scenario = load_initial_world_event_dag_and_oracle()
while simulation_not_done():
    advance_due_events()
    observation = observe_notifications_and_available_tools()
    action = model_choose_action(observation, history)
    log_result_and_simulated_timestamp(action)
writes = select_state_changing_actions(agent_log)
score = verify_counts_dependencies_arguments_and_time(writes, oracle)
```

### 比较的关键是时间与验证器

作者对既有模型做评测，没有训练这些参赛模型。默认支架为上下文至少 128K、生成上限 16K token/轮，通常温度 0.5，重复 3 次。最多 200 步，也会因上下文满、判分完成或超时终止；GPT-5 例外使用附录所述的温度与 top-p 为 1，部分模型有单独的停止串、推理预算或服务误差。用模拟生成时间缓解负载波动。验证器柔性字段使用 Llama-3.3-70B-Instruct，温度 0。450 条人工核验轨迹中 ARE Verifier 一致性、精确率和召回为 0.98、0.99、0.95；仅由上下文 LLM 直接全局判定的对照是 0.72、0.53、0.83。该结果只衡量与这批人工标签的一致性。

![Gaia2 正式表 2](assets/gaia-table2.png)

图 表 2，ICLR 正式 PDF 物理第 7 页。整体列平均各能力 split。GPT-5 high 总体 42.1，检索 79.6、时间 0.0；Claude-4-Sonnet Thinking 总体 37.8、时间 8.5；Kimi-K2 正式表为总体 20.1。按同一列对比；总体强不意味着实时任务也强。

![Gaia2 正式图 8](assets/gaia-fig8.png)

图 8，ICLR 正式 PDF 物理第 9 页。左侧比较同一模型在默认时间模式与忽略生成时间的 instant 模式的 Time 通过率，右侧把 GPT 系列在执行与时间任务上的取舍放在同图。环境时间和服务响应速度都可能贡献差异。作者还比较 A2A 协作占比，轻量模型可改善，而 Sonnet 未看到相同的单位开销收益。

**成本与可复现性。** §5 用当时价格估算 API 费用，图 6 比较模型每场景费用和完成时间，举例称同等整体分附近 Claude 4 Sonnet 约为 GPT-5 low 的 3 倍费用但更快。价格取自 2025-09-10 查询，不能用于当前计费。模型硬件、显存和 GPU-hours 没有逐模型同口径披露，参赛模型训练步数不适用。固定 ARE 源码可查环境时钟、scenario runner、加载和验证场景；复现需锁定任务数据、通知策略、模型 API 版本和推理设置。写工具名严格匹配可能拒绝等效的另一种送达方式，模拟应用与真实业务间也有差距。

<a name="paper-arb"></a>

## 4. WebArbiter: A Generative Reasoning Process Reward Model for Web Agents

ICLR 2026 主会 Poster，CCF-A。论文集与官方议程为上题，正式 PDF 封面与 arXiv:2601.21872 使用《WebArbiter: A Principle-Guided Reasoning Process Reward Model for Web Agents》。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c8bd227b32b458970d3ab01a2c372055-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10008486) · [固定代码](https://github.com/YaoZ720/WebArbiterCode/tree/764ec2670750c50388bac56efb1a3989fd5c1b54)

### 给单步的判断依据和胜负都留痕

奖励模型往往给动作一个分数，或检查它是否像一份预写流程。在网页购物任务里，两条不同导航路径都可能到同一个产品，评分应看用户目标、当前网页状态和已有行动。WebArbiter 把评分变成生成：给同一状态下的两个候选动作和各自理由，模型先提出与目标有关的原则，再用页面证据作比较，最后给出哪一个更好。输入包括任务、当前无障碍树、历史动作和历史理由。原则是随任务生成的说明，可供检视；训练的正确性依赖标签和最终裁决。

![WebArbiter 正式图 2](assets/arb-fig2.png)

图 2，ICLR 正式 PDF 物理第 4 页。上方输入为同状态的两个动作候选，中下方 Stage 1 学教师理由、Stage 2 按裁决对错给奖励，右列是推理时用状态归纳原则、生成说明和判胜。逐块读可区分动作策略与评分模型。

### 从教师文字到可核验的强化学习

从 Mind2Web 的 WEBPRM Collection 选约 30K 个正负动作对，正样本来自专家示范，负动作来自被拒轨迹。约 10K 对由 o3 生成带准则与裁决的解释作蒸馏；余下约 20K 用作 RL。令 $`x_i`$ 表示第 $`i`$ 项上下文与两个候选，$`j_{i,l}^\star`$ 是教师解释第 $`l`$ 个词元，$`j_{i,\lt l}^\star`$ 是此前的解释。$`K`$ 为蒸馏样本数，$`L_i`$ 为解释长度，$`\pi_\theta`$ 是评分器的生成策略。逐词元条件概率连乘变为负对数相加。第二阶段 $`\hat y`$ 为生成的胜负，$`y`$ 为标签；$`\pi_{\rm ref}`$ 固定为蒸馏后的参考模型，$`\beta`$ 控制 KL。注意论文 Eq. (5) 按样本均值表述，实际训练框架的词元平均实现需查版本。

```math
\begin{aligned}
\mathcal L_{\rm SFT}&=-\frac1K\sum_{i=1}^{K}\sum_{l=1}^{L_i}
 \log\pi_\theta(j^\star_{i,l}\mid x_i,j^\star_{i,\lt l}),\\
R(x,\hat y)&=2\mathbf 1\{\hat y=y\}-1,\\
J_{\rm RL}&=\mathbb E[R(x,\hat y)]
 -\beta D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref}) .
\end{aligned}
```

若某对候选被采样 4 次，结果 3 次正确，平均奖励是 (1+1+1−1)/4=0.5。若 KL 为 0.2、系数 0.001，目标近似 0.4998。GRPO 实际用组内相对优势和裁剪更新，奖励不因生成的解释变得更长或更顺畅而加分。正确标签未覆盖另一个等效动作时，好的解释也可能被扣分。

### 多候选如何评分

在 WEBPRMBENCH 有 1,150 个评测项，含 Mind2Web 的三个划分及 WebArena、AssistantBench、WorkArena。成对准确率统计正动作胜过一项干扰的频率。文中 BoN 要正动作逐一赢过 4 个负候选，等于四个胜负指示值连乘再平均。某题判对 3/4，成对看是 75%，该题 BoN 为 0。执行侧的 WebArena-Lite 每步由 GPT-4o 或 GPT-4o-mini 出 5 个候选，利用淘汰赛做选择；这与离线正动作必须击败所有干扰的判分口径相关，实际选择还受配对顺序、候选覆盖和评分非传递性影响。

```text
sft_pairs, rl_pairs = split_preference_pairs()
teacher_text = annotate(rationale_and_verdict, sft_pairs)
judge = distill_with_language_model_loss(teacher_text)
reference = freeze_copy(judge)
judge = grpo(judge, rl_pairs, verdict_reward, reference)
while scripted_task_has_more_steps():
    candidates = policy.sample_one_step_choices(count=5)
    choice = knockout_pairs(judge, candidates, current_context())
    env.step(choice)
```

![WebArbiter 正式表 2](assets/arb-table2.png)

图 表 2，ICLR 正式 PDF 物理第 7 页。各任务分别列 Pairwise 与 BoN。7B 平均 BoN 74.60，GPT-5 65.50，WebShepherd-8B 43.28；WebArena 子列中 GPT-5 为 71.64，超过 WebArbiter 68.66。Appendix G 另有 Qwen3-8B 基座平均 76.66，不与主表的 7B 混报。表 3 中不写原则的蒸馏加 RL 为 55.16，冷启 RL 加原则为 58.75，说明主结果的增益来自配方组合。

![WebArbiter 正式表 5](assets/arb-table5.png)

图 表 5，ICLR 正式 PDF 物理第 10 页。固定策略模型分组读 WebArena-Lite 的成功率和对无搜索参考的差值。GPT-4o 组 WebArbiter-7B 平均 47.01，星号引用来的无轨迹搜索基线为 31.90，WebShepherd-8B 为 40.65；GPT-4o-mini 组为 40.52 对 23.48。搜索额外消耗候选生成和评分预算；个别子域未领先。

**资源与边界。** 作者报告 8 张 A100 80GB。Qwen2.5 3B/7B 蒸馏 LoRA rank 128、学习率 8e-4、5 epoch、序列上限 8,192、预热 0.1 后余弦退火。RL 7B 学习率 7e-6、3B 为 9e-6，批 512/小批 128，组大小 7、温度 1、KL 1e-3、裁剪 0.2、vLLM 张量并行 4，设置显存利用率 0.4 属于配置。正文和附录未找到各跑的实测峰值显存、完整优化步数、墙钟、GPU-hours 或教师 API 开销。固定代码核查了裁决文本解析、评估、打分入口和 LoRA 配置；代码与论文超参对照后再用于重现。不能从解释的可读性证明其因果正确，失败案例仍有页面元素识别错误与过于保守的动作选择。


<a name="paper-plan"></a>

## 5. PlanBench-XL: Evaluating Long-Horizon Planning of LLM Tool-Use Agents in Large-Scale Tool Ecosystems

EMNLP 2026 正式主会 Poster，CCF-B，arXiv:2606.22388。日程条目 1043-MAIN，Session 2 / Poster Session A，Board 196。[ACL Anthology](https://aclanthology.org/2026.emnlp-main.385/) · [官方程序](https://2026.emnlp.org/program/) · [作者项目](https://planbench-xl.github.io/) · [固定代码](https://github.com/JiayuJeff/PlanBench-XL/tree/a24bfd5f1a6ad7ad3c5d5204525272c6488225ac)

### 把找工具本身也放进测验

以零售任务为例，模型收到订单信息，可能得先查退货申请才可核对退款状态。直接把正确的工具清单送进提示词会隐藏寻找中间信息的难度。PlanBench-XL 让模型起手看不到任何工具，只能在每一轮选择搜索、调用已发现的工具、或交最后答案。检索有三种请求形态：已有输入能做什么、哪些工具能产出某个目标、同时限定输入和输出。前两种对应顺着证据探索与从目标倒推。返回有噪声，已发现工具才可执行。有的路线受阻后，模型要调整中间目标而非重复尝试同一调用。

![PlanBench-XL 正式图 1](assets/plan-fig1.png)

图 1，EMNLP 正式 PDF 物理第 3 页。上半从 datatype、工具搭建、后端实例到问题与正确路径；下半从检索到执行、交卷，并在右下展示故障替换。顺左到右看任务怎样生成，再看检索何时暴露工具。图是作者零售仿真的流程示例。

团队先用生成模型提出 56 类零售信息类型中的候选及有类型签名的工具，由过滤模型去掉模糊、重复或不合理候选。后端生成完整的实体属性记录，在调用时按已知输入匹配记录，取出其输出值。非显然的值让模型必须查询。任务定义初始类型与目标类型，先在类型图上用程序找至少一条合法路径、丢弃不可解任务，再实例化具体记录、生成自然语言问题和参考答案，保留最短解至少 5 次工具调用的任务。发布覆盖 327 个任务、1,665 个工具；作者对工具文档和数据类型做了抽样人工检查，不能将仿真库的错误率视为真实公司 API 的故障率。

### 状态转移与答案为何要有来源

设 $`D_t`$ 为到第 $`t`$ 轮已取得可信值的信息类型集合，$`U_t`$ 为已发现工具，初始工具集合为空。对工具 $`a`$ 令 $`I(a)`$ 为输入类型、$`O(a)`$ 为输出类型。本文用可达性简式表达作者的数据构建。首行还要求调用有效且返回可信，只有实际匹配到记录并拿到可信值才加入输出。令 $`Y_i`$ 为第 $`i`$ 题目标类型，$`\hat o_i`$ 和 $`o_i^\star`$ 为提交和标准答案；$`\mathrm{match}`$ 是论文用的规范化包含匹配。正确指标 $`c_i`$ 要求答案匹配且真实到达目标类型，$`n`$ 为题数。一个凭常识猜中字符串但未执行到目标类型的回合不应计为成功。

```math
\begin{aligned}
D_{t+1}&=D_t\cup O(a),\quad
   a\in U_t,\ I(a)\subseteq D_t,\\
c_i&=\mathbf 1\{\mathrm{match}(\hat o_i,o_i^\star)
   \ \land\ Y_i\subseteq D_{{\rm final},i}\},\\
\mathrm{Acc}&=\frac1n\sum_{i=1}^{n}c_i.
\end{aligned}
```

作者用已执行可信类型的集合与所有正确路径上的类型集合求交，统计相关执行占比 EGT Precision；跳过零执行的题。Mean EDT 用搜索结果可见的、以及实际执行得到的新增类型衡量探索广度。无效调用比率计协议错误，不可信输入拒绝比率计下游拿噪声工具返回值当参数的次数，二者以调用总数为分母。本文手算：已知订单号，真实顺路拿到退货 ID 和退款状态，又多查了门店位置，可信执行三种新类型有两种在正确路径集合，精确率是 2/3；若仅检索到第四种类型，其信息计入探索广度，却不计入成功执行的分母。取回候选与拿到可信值是两件事。

```text
tools, database = build_typed_retail_world()
for query in filter_by_shortest_solvable_path(dataset):
    allowed = set()
    evidence = initial_evidence(query)
    variants = replace_some_tools_keep_one_valid_path(tools, query)
    for turn in range(100):
        action = model.choose(retrieval_or_call_or_answer())
        if is_search(action):
            allowed.update(retrieve(variants, action, limit=30))
        elif is_tool_call(action):
            evidence = update_if_trusted(allowed, evidence, action)
        else:
            record_grounded_answer(action, evidence, query)
            break
```

### 干预如何定位策略脆弱性

默认只混入噪声；阻断条件把合法路径的一部分候选换为显式报错、静默给出错误值或语义相近而功能不同的工具。利用路径枚举检查始终保留可行解，各模型在同一变体下遇到相同阻断。seed 为 42，最多 100 轮、单次检索至多 30 条，主实验温度 0、生成上限 8,192 词元。论文检验模型推理，没有另训策略、损失或训练奖励。当前代码可审阅运行轮次、分层检索、阻断替换和评估聚合。若要重算应锁定数据、检索配置、后端以及模型快照，区分调用返回无效、工具未发现、以及走错后交卷猜中三个现象。

![PlanBench-XL 正式表 3](assets/plan-table3.png)

图 表 3，EMNLP 正式 PDF 物理第 7 页。默认有检索噪声但不启用阻断。正式主表中 Gemini-3.1-Pro 98.17%、DeepSeek-V4-Flash 63.08%、GPT-5.4 51.90%、Llama-3.3-70B-Instruct 18.96%。Llama 与 GPT-5.4 的 Mean EDT 为 19.20、20.65，探索广度接近，交卷通过率差很大。模型页的 API 版本差异与开放权重规模也需保留。

![PlanBench-XL 正式图 2](assets/plan-fig2.png)

图 2，EMNLP 正式 PDF 物理第 8 页。左边固定只留一条可行路径，看四种阻断类别；单一干预中静默失败更差。右边逐级缩小可行路径，包含只余一路的最严档。若对照同一颜色，阻断越强，任务通常越难。正文针对只留最长有效路径的细粒度设置中，GPT-5.4 降到略高于 10%，摘要给出最严条件的 11.36%。注意这个值与图 2 各类别的均值是不同条件。

![PlanBench-XL 正式图 3](assets/plan-fig3.png)

图 3，EMNLP 正式 PDF 物理第 8 页。横轴为交出错误答案后系统最多追加的继续探索提示数，虚线为不阻断，实线为阻断。主要提升很早趋缓，与默认条件仍有差距。这一干预会利用已知判分告知智能体本轮不正确，不能当成部署时可自动获得的反馈。

**成本与边界。** 模型包括 Qwen3-8B/14B/32B、Llama 3.3 70B 及多种 API；闭源参数规模及推理算力没有等量对齐。论文报平均交互步数等资源代理，未找到全模型同口径的卡型、峰值显存、推理墙钟、总 GPU-hours 或实际 API 开支。开放发布针对零售领域，合成工具签名可严格匹配类型，多工具界面真实延迟和权限变化仍需另外验证。开放版本便于定向检查失败的错误类别，不能直接推出一般工具平台上的成功率。

## 基础材料

- 入门先看模型如何交替生成动作和接收观察。[ReAct](https://arxiv.org/abs/2210.03629) · [Gymnasium 环境接口](https://gymnasium.farama.org/api/env/)
- 想理解终局分怎样传播到前面的动作，可读策略梯度和部分可观测决策过程的背景。[《Reinforcement Learning: An Introduction》](http://incompleteideas.net/book/the-book-2nd.html)
- 想区分网页操作评测的轨迹、状态和成功条件，可对照原始网页模拟器。[WebArena](https://webarena.dev/)

本期正式来源、原 PDF 物理页和图像坐标，以及全文核验结果均随报告保存。[图源与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-08/assets/SOURCES.md) · [制品检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-08/assets/QA.md)
