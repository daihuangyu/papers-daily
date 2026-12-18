# CCF-A/B 论文日报 2026-12-18 | 界面智能体的跨平台训练与可靠评估

## 快速导读

**1. ScaleCUA 要让同一个智能体在不同界面上工作。** 作者把电脑、手机和网页的截图、控件和动作整理成共同格式。自动探索负责多看界面，人工演示负责给出真正有目标的操作，再把两类数据分解成理解、定位和完整任务，训练同一模型按需输出位置或下一步动作。[查看精读](#user-content-paper-scale)

**2. SimuHome 要测智能体能否在未来的正确时刻完成家务流程。** 作者搭了一个可以快进的家居模拟器，按时间片更新设备状态和室内条件。每个测试先设定家庭初态和目标，再写出用户请求。能用状态核验的任务由模拟器检查；需要向用户解释原因的任务由独立裁判打分。[查看精读](#user-content-paper-home)

**3. OpenApps 要测界面一变，成功率会不会跟着变。** 作者为六个模拟应用做出多种外观和内容版本。每次重置应用，给同一个智能体相同任务，反复执行，再从应用记录核对结果。把同一版本内的波动和跨版本的波动并排看，就能发现平时看不到的不稳定性。[查看精读](#user-content-paper-apps)

**4. PC Agent-E 想用少量人类录屏教会模型更多做法。** 作者沿着人工演示的每一步补写动作理由，再请更强的模型对同一张截图提出多种合理的下一步。人类真实路径保留，候选只作为额外训练样本。这样能并行生成数据，评估则让训练后的模型重新操作真实界面。[查看精读](#user-content-paper-pc)

**5. GUI-PRA 想让评审员先查证据，再决定该点哪一步。** 作者先从成功和失败记录中提炼可复用的检查原则。测试时每个候选动作都要找相关原则，再用框选、放大或定位工具查看证据，最后由独立评审员给分，智能体执行评分最高的候选。[查看精读](#user-content-paper-pra)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [ScaleCUA: Scaling Open-Source Computer Use Agents with Cross-Platform Data](#user-content-paper-scale) | A · Oral | 2025-09-18（arXiv v1） | 87 |
| [SimuHome: A Temporal- and Environment-Aware Benchmark for Smart Home LLM Agents](#user-content-paper-home) | A · Oral | 2025-09-29（arXiv v1） | 25 |
| [OpenApps: Simulating Environment Variations to Measure UI Agent Reliability](#user-content-paper-apps) | A · Oral | 2025-11-25（arXiv v1） | 13 |
| [Efficient Agent Training for Computer Use](#user-content-paper-pc) | A · Poster | 2025-05-20（arXiv v1） | 23 |
| [GUI-PRA: Process Reward Agents for GUI Tasks](#user-content-paper-pra) | B · Poster | 2025-09-27（arXiv v1） | 17 |

本期均为 2026 年正式主会论文。4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。ICLR 的配套海报与 Oral 归为同一篇。引用取北京时间 2026-12-18 的 OpenAlex 快照，不同公开时长和任务领域的数字只作辅助判断。代码仅做静态阅读；手算和有注明的换算由本期推演。

[CCF 第七版正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 官方日程](https://2026.emnlp.org/program/)


<a name="paper-scale"></a>
<a name="user-content-paper-scale"></a>

## 1. ScaleCUA 将跨平台数据组织成可共同训练的动作

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/666c1861d709bd84e20b6e0e02a2c223-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006584) · [作者代码](https://github.com/OpenGVLab/ScaleCUA) · [数据集](https://huggingface.co/datasets/OpenGVLab/ScaleCUA-Data) · [模型集合](https://huggingface.co/collections/OpenGVLab/scalecua-68c912cf56f7ff4c8e034003)

### 截图背后的控件、动作和任务分开标注

手机点按和桌面点击可能有相同意图，却有不同的屏幕布局与操作接口。论文的采集管线将环境和记录前端解耦，在 Windows、macOS、Linux、Android、iOS 和 Web 采截图与结构元数据。自动支路用规则与探索覆盖更多页面，经启发式去重；人工支路采真实有目标的演示，并抽查自动轨迹，论文报告采集和标注后各抽查 20%。再把低层 OCR、布局理解、界面控件框与多步任务作为不同监督。约 200 万原始截图得到 471k 理解样本、17.1M 位置标注、19k 条轨迹，轨迹平均约 9 步。计数口径不同，一张截图可产生多条标注。

对视觉智能体，$`q`$ 是指令，$`o_t`$ 是当前截图，$`h_t`$ 是先前操作的文字历史，$`a_t`$ 是动作。用条件分布表示论文式 (1)，并以普通监督学习的负对数形式说明模型如何从样本学习：

```math
\begin{aligned}
a_t &\sim \pi_\theta(\cdot\mid q,o_t,h_t),\\
o_{t+1}&\sim E(\cdot\mid o_t,a_t),\\
L_{\mathrm{SFT}}&=-\sum_{t\in\mathcal S}\log\pi_\theta(a_t^{*}\mid q,o_t,h_t).
\end{aligned}
```

$`\pi_\theta`$ 是由参数 $`\theta`$ 控制的模型，$`E`$ 代表环境（实际还含未观察的状态），$`\mathcal S`$ 是有动作目标的样本，$`a_t^*`$ 为示范动作。代码的文本目标还可含动作说明、推理或位置。展开动作 token 的联合概率便得到逐 token 的交叉熵。论文训练无 RL 更新。**手算。** 目标位置在 (800,450)，屏幕 1600×900，归一化到 0–1 是 (0.5,0.5)。若换到 1920×1080 的同相对位置，绝对坐标是 (960,540)。这说明直接使用像素坐标既能细定位，也需要明确截图缩放和执行坐标的映射。

![ScaleCUA 双支路数据构造](assets/scale-fig2.png)

图 1-1（原 Fig. 2，物理第 4 页）。从左到右看原始截图和元数据如何与自动导航、人工演示合并，再产出理解、定位和任务完成样本。

![ScaleCUA 三种推理方式](assets/scale-fig3.png)

图 1-2（原 Fig. 3，物理第 6 页）。定位只输出点、框或坐标动作；直接动作只给执行步骤；带理由模式先输出解释再给动作。比较时要分开计响应长度和成功率。

```text
收集跨平台的截图、动作和界面元数据，并按任务类型标注
把通用多模态数据与界面样本混合，监督微调
推理按定位、直接动作或带理由的方式解码
执行后读取新截图，再更新文字历史
```

### 数据、算力和可比评估

基座为 Qwen2.5-VL。3B 和 7B 用 128 张 A100，32B 用 128 张 H200。单卡小批量／累积分别为 4／1、2／2、2／2；若均为数据并行，三种配置的名义全局批量都约为 512，是本文按卡数估算。学习率 0.00001，最大 40,960 token。三档通用数据比例分别 25%、50%、75%，规模和配方并未完全隔离。未找到统一的总训练步数、实测峰值显存、总卡时或实际费用。作者仓库提供训练目录和 OSWorld 推理入口。

![跨平台在线评估按步骤预算分列](assets/scale-table3.png)

图 1-3（原 Table 3，物理第 8 页）。WebArena-Lite-v2 的 15／50 步预算下，32B 原生模式为 44.2%／47.4%，UI-TARS-72B-DPO 为 23.4%／21.4%。同一张表 GPT-4o 规划配 ScaleCUA-7B 定位在 AndroidWorld 为 48.3%，是组合系统结果。iOS 出现在训练数据中，主表没有 iOS 在线分数。

![数据增强、坐标和训练分辨率消融](assets/scale-table4.png)

图 1-4（原 Table 4，物理第 10 页）。分别看四个实验的小表。增强使 ScreenSpot-Pro 从 37.8% 到 41.3%，2K 训练让该指标从 42.3% 到 45.5%，但 AndroidWorld 从 23.3% 到 13.4%。位置命中不自动转化为执行进步。

对跨平台部署，应分开比较原生动作、外部规划协作和跨域数据混合。界面解析可能来自训练时可用的结构元数据，论文推理则用截图。作者指出文本历史是扁平的，长程错误恢复仍弱。


<a name="paper-home"></a>
<a name="user-content-paper-home"></a>

## 2. SimuHome 让智能家居任务有可检验的时间和状态

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/43456e781fac3a034842f0807860474a-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10010053) · [作者代码与数据](https://github.com/holi-lab/SimuHome)

一句「洗完后再亮灯」要求知道洗衣机剩余时间，还要判断设备能否接受控制并在目标时刻核验。静态问答看不到行动后的后果。SimuHome 把房间分成设备和温度、湿度、照度、空气质量四类环境变量。模拟 17 种设备，用 Matter 的设备、属性、命令接口，让智能体通过工具查询和调度。0.1 秒一个 tick，可加速推进；给定相同初态与操作序列，状态更新可复现。

### 环境如何向未来推进

以温度、湿度或 PM10 为例。$`x_n`$ 是第 $`n`$ 个 tick 的变量，$`D_x`$ 是施加影响的设备集合，$`\Delta x_i[n]`$ 是由设备状态决定的单步变化。先加总影响，再让环境朝无设备作用的基线 $`b_x`$ 回归，$`\alpha_x`$ 是回归速率，$`\Delta t`$ 是 tick 长度。

```math
\begin{aligned}
\widetilde x_{n+1}&=x_n+\sum_{i\in D_x}\Delta x_i[n],\\
x_{n+1}&=(1-\alpha_x\Delta t)\widetilde x_{n+1}+\alpha_x\Delta t\,b_x.
\end{aligned}
```

第二行把原文的回归项展开，可见在 $`0\le\alpha_x\Delta t\le1`$ 时是加权平均。湿度和 PM10 还有可行范围限制；照度按当前灯光重新计算。**手算。** 设起始温度 30、两设备单步分别使它降低 0.2 和 0.1，基线 28、单步回归权重 0.05，则先到 29.7，再到 29.615。此处为了便于手算，权重大于原文默认温度设定。

![SimuHome 设备与智能体交互结构](assets/home-fig1.png)

图 2-1（原 Fig. 1，物理第 2 页）。读图时从用户要求到智能体再到房间与设备，区分直接查询的输出和内部模拟的状态。

![SimuHome 结果验证流程](assets/home-fig3.png)

图 2-2（原 Fig. 3，物理第 6 页）。可行的状态改变由模拟器看目标时的状态与必要前置操作；解释型任务由文本裁判检查理由。读取两条路径的评分口径。

```text
随机生成房间与设备初态，构造可行目标或明确矛盾
由模型写自然语言请求，人工核对与结构化目标一致
让智能体观察、调用设备工具并安排时刻
到达目标时间后核对状态和前置操作，或用三次裁判多数票
```

### 评估、训练对照与复现

六类任务各分可行与不可行，每格 50 条，共 600 条。GPT-5 mini 撰写问题草案，两名研究人员校对并报告 Cohen κ 为 0.92。文本评估见三次裁判多数票，与人类的 κ 为 0.826。主表比较 18 个模型设置，均用 ReAct。SFT 对照另采 204 条 GPT-5.1 成功轨迹，每类 17 条，在单张 H200 上用 Adam、学习率 0.00005、批量 1、3 轮训练 Gemma3-4B-it、Qwen3-32B。模仿是监督目标，基准本身没有规定 RL 奖励。附录未给实际训练墙钟、峰值显存或费用。

![SimuHome 各类任务成功率](assets/home-table1.png)

图 2-3（原 Table 1，物理第 7 页）。按 F／IF、模拟器／裁判分读。GPT-5.1 在 QT1 可行任务为 100%，在最复杂的可行 QT4-3 为 56%；GPT-4.1 对应 98% 与 34%。Qwen3-32B 的可行 QT4-3 经 SFT 从 16% 到 12%，说明模仿并未消除排程难点。

表 2 的端到端时延要按相同子任务比，例如可行 QT4-3 的 GPT-4.1 约 29.7 秒、GPT-5.1 112.7 秒。附录带即时失败通知的恢复约 55–67%，前提是已知哪里失败，只能当上界。代码公布的模拟器后来更新并重新生成任务，复现实测需固定版本并核对题集。模拟中的设备关系和简化物理也限制真实部署外推。


<a name="paper-apps"></a>
<a name="user-content-paper-apps"></a>

## 3. OpenApps 用受控变体测量智能体的稳定性

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bffc719468c22f9ba53e73696dd71858-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10008477) · [作者项目](https://facebookresearch.github.io/OpenApps/) · [官方实现](https://github.com/facebookresearch/OpenApps)

### 同一个任务换皮肤，如何判定完成

六个可配置的轻量应用用 YAML 设置状态、内容和外观。同一份任务提示在不同主题或语言下运行，BrowserGym 统一截图、可选 AX 树以及操作接口。评估读底层状态，例如日历事件的数据属性。每次运行从当地副本重新初始化。测试用 15 项刻意较简单的任务、8 种内容或外观变化、7 个模型，超过 10,000 次独立评估。附录另外检验跨应用的组合任务。环境状态轻量不等同于模型调用、浏览器或并发的完整内存。

文章使用目标比对的确定性奖励。$`s_t`$ 是模拟应用的状态，$`s^*`$ 是目标状态，$`\mathbf 1`$ 表条件成立时为 1。设 $`V`$ 为版本，$`R`$ 为一次执行的 reward，下面第二行给出本文对固定版本与跨版本差异的解释：

```math
\begin{aligned}
R_t &= \mathbf 1[s_t=s^*],\\
\mathrm{Var}(R)&=\mathbb E_V[\mathrm{Var}(R\mid V)]
+\mathrm{Var}_V(\mathbb E[R\mid V]).
\end{aligned}
```

将 $`R-\mathbb E[R]`$ 拆成 $`R-\mathbb E[R\mid V]`$ 和 $`\mathbb E[R\mid V]-\mathbb E[R]`$ 后平方取期望，条件均值为零使交叉项消失。第二项就是每版平均表现的差异。论文直接报告固定和混合样本的标准差及其比值，图中另有过滤与跨任务平均，不能用这条恒等式反算作者图的具体数字。

**手算。** 两个版本各占一半，同一任务成功概率分别 0.9、0.1。每版内的 Bernoulli 方差是 0.09，版本均值的方差是 0.16，混合方差 0.25。只报告一个版本的标准差 0.3，会遗漏跨版本变化使总体标准差达到 0.5 的部分。

![OpenApps 观测、动作与程序化评分](assets/apps-fig3.png)

图 3-1（原 Fig. 3，物理第 5 页）。配置决定应用状态和观测。智能体可以看到截图并选用 AX 树，评估端可以读完整内部状态，为实验提供独立目标。

```text
为同一任务选多个外观和内容版本，并固定每个版本的初态
按模型配置给截图或截图加无障碍树，运行多个随机种子
用应用目标状态核对成功，保留各版本与种子的明细
分别报告每版均值、版内离散程度和跨版本结果
```

### 从高均值追到低可靠性

主论文没有重新训练评估模型。开源对照含 UI-TARS-1.5-7B、Kimi-VL-A3B、LLaVA-v1.6-7B，也有 GPT-4o 和 Claude Sonnet 4；各自使用兼容的视觉或视觉加 AX 设置，因此结果不能全归因于模型参数。模拟器宣称单 CPU 可运行且轻量状态内存低于 10MB，未给统一的模型推理 GPU、总卡时、整体墙钟或 API 费用。部署脚本和任务评分可静态核验。

![跨应用版本的成功率区间](assets/apps-fig4.png)

图 3-2（原 Fig. 4，物理第 7 页）。在每版本三种子并排除该智能体全版本均失败的任务后，看最小、中位、最大。Kimi-VL 的范围是 4% 至 63%。这些是经过过滤的各版任务平均，不能当作未过滤 15 项的平均成功率。

![固定版本和混合应用版本的波动](assets/apps-fig5.png)

图 3-3（原 Fig. 5，物理第 8 页）。各模型分别读固定版本内、纳入多版本后两种标准差。某些开源模型的跨版本波动大于固定版本的两倍。图 6 进一步显示不同变体对模型影响不同，例如暗色主题拖累视觉版 UI-TARS。

论文观察到失败运行比成功运行多重复动作，且相同任务不同界面会改变失败位置。状态一致的合成环境有助查因，应用只有六个，任务较短，真实服务的复杂动态与使用分布还须另测。


<a name="paper-pc"></a>
<a name="user-content-paper-pc"></a>

## 4. PC Agent-E 按人类经过的界面扩增单步训练样本

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c909b3fa0b4a87fd0f8d314bcc41a825-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10008530) · [作者代码与模型](https://github.com/GAIR-NLP/PC-Agent-E)

### 树的主干是真实动作，枝叶来自教师建议

一名用户在同一个界面可以走不同的有效步骤。作者先记录人类截图和操作，然后给 Claude 3.7 Sonnet 当前截图、已知动作、指令与此前历史，补写对该动作的解释。第二步在同样的截图和历史条件下采 9 个替代「思考和动作」。原始历史将每个样本定位于可见的真实状态，教师替代动作作为叶节点，论文没有把它们在环境中逐一执行。训练和推理都传当前截图、指令、文本动作历史，过去截图不输入。

令 $`u=(q,o,h)`$ 为指令 $`q`$、截图 $`o`$ 和历史 $`h`$，$`v=(v_1,\ldots,v_m)`$ 是要学习的解释和动作 token。用常见的自回归 SFT 形式写出样本平均目标：

```math
L_{\mathrm{SFT}}=-\frac1N\sum_{j=1}^{N}\sum_{s=1}^{m_j}
  \log \pi_\theta(v_{j,s}\mid u_j,v_{j,\lt s}).
```

$`N`$ 是样本数，$`m_j`$ 是第 $`j`$ 个目标的长度，$`\theta`$ 为学生参数。式子由目标序列概率的链式分解取负对数得到，展示训练信号而非复刻仓库对 token 归约的细节。训练不需要在线成功奖励。**手算。** 两步人类主线每步保留原动作，再追加 9 条候选，共 20 个样本，全部仍对应两个真实截图。若某样本的两个目标 token 条件概率是 0.8、0.5，则序列概率 0.4，负对数约 0.916。

![PC Agent-E 总流程](assets/pc-fig2.png)

图 4-1（原 Fig. 2，物理第 2 页）。顺着人类轨迹、补写解释、扩增动作到训练的四段流程读。每条叶节点使用同一人类主线前缀。

![轨迹树的人类主线与教师分支](assets/pc-fig4.png)

图 4-2（原 Fig. 4，物理第 5 页）。左图是录制，中央添加补写的文字解释，右图红色沿人类轨迹，蓝色是在同一状态下采样的单步候选。

```text
录制并筛选人类演示，去掉与评估任务过近的指令
给每个人类动作补写说明，再对同一真实状态采样替代动作
把每个动作节点转成独立监督样本
推理从新截图和自己实际的操作历史生成下一动作
```

### 数据效率、评估口径和代价

两位标注员一天内取得 312 条轨迹，每条约 3 分钟。过滤使用 13-gram 无重合、3-gram 重叠低于 0.7、余弦相似度低于 0.85 的阈值，最终约 27k 样本。主干 Qwen2.5-VL-72B；公开配置给 2 epoch、bf16、学习率 0.000002、每设备批量 2、累积 2、序列上限 8192、余弦调度、预热占 5%，冻结视觉塔。附录 A 报告全局批量 128、32 张 NVIDIA GPU 约 5 小时，若全程占卡约 160 GPU-hours，为本文换算。具体卡型、峰值显存和费用未披露。数据合成对照报同硬件条件下约 3 小时对在线教师轨迹采集约 900 小时，其 300 倍加速是采集时间口径，且离线枝叶和在线完整轨迹不是完全等价的训练证据。

![WindowsAgentArena-V2 主结果](assets/pc-table3.png)

图 4-3（原 Table 3，物理第 8 页）。141 项 Windows 任务上 PC Agent-E 为 36.0%，底座 14.9%，Claude 3.7 Sonnet 为 32.6%，开启扩展思考为 35.4%。141% 是相对底座的增幅，绝对差为 21.1 个百分点。LibreOffice 仍只有 4.8%。

只用人工主线时为 17.2%；增加分支后为 36.0%。OSWorld 的 30 步口径把可行任务从 4.4% 提至 10.9%，而不可行任务从 86.7% 降至 63.3%，应分开看。训练的历史主要来自人类路径，推理却用自己的历史，若偏离示范，单步候选未提供真实恢复状态。论文附录里把推理预算扩大至 50 步也有回落，结束判断是复现时需要单独统计的变量。


<a name="paper-pra"></a>
<a name="user-content-paper-pra"></a>

## 5. GUI-PRA 让打分模型主动找证据

[正式论文](https://aclanthology.org/2026.emnlp-main.1304/) · [EMNLP 官方日程](https://2026.emnlp.org/program/) · [作者发布的视觉工具](https://github.com/YuanDaoze/GUI-PRA)

### 让评分看功能目标和截图证据

标准过程奖励模型通常一次读截图和候选动作。视觉相似的按钮可能功能不同，关键属性也可能需要放大核对。作者先用 AndroidControl 的成功和失败轨迹抽样，对比容易混淆的中间步骤，由更强 Meta-Judge 提炼准则并聚类去重。上线后检索相关准则，转成当前状态可检查的具体条件。再按缺失证据选择全局界面解析、局部放大或点定位，直到证据足够或达到最多四次路由尝试。动作生成器保持原样，评分独立选择候选。

令 $`\mathcal A_t`$ 为演员在第 $`t`$ 步给出的动作候选集合，$`I`$ 是任务指令，$`C_t`$ 为当前核验条件，$`H_k`$ 为第 $`k`$ 轮查证历史，$`b_k`$ 为查证工具，$`e_k`$ 为工具返回。$`F_{\mathrm{judge}}`$ 根据证据、条件与动作评分：

```math
\begin{aligned}
H_{k+1}&=H_k\cup\{(b_k,e_k)\},\\
a_t&=\arg\max_{a\in\mathcal A_t}F_{\mathrm{judge}}(I,C_t,H_{\mathrm{final}},a).
\end{aligned}
```

每个候选都有各自的核验条件和证据，式子为简写。动作解释也提供给评审员。这里选择最大分的候选，流程不需要优化模型参数。**手算。** 假设初始两个候选的粗略评分是 72、68，放大状态后发现第一个缺少一个必要条件，将其评分调整为 35，第二个证据完整为 88，最终选第二个。具体分数是教学示例，论文由评审协议生成。

![GUI-PRA 离线准则提炼和在线查证](assets/pra-fig2.png)

图 5-1（原 Fig. 2，物理第 3 页）。离线从真假步骤提炼原则，在线针对每位候选找准则和证据。注意工具看到的是可选视图，候选动作仍是由原演员给出的。

```text
从成功和失败的 GUI 日志抽样，提炼并去重检查原则
对每个已有候选：检索原则，明确应该查的状态
根据当前证据选择解析、放大或定位，更新查证历史
评分并执行得分最高的一个候选
```

### 基线、消融和推理预算

实验包括 AndroidWorld、Mobile-MiniWoB++ 在线任务与 OS-Critic Bench 移动子集。对照有无评审、标准被动评审、新的主动评审。模型有 Qwen2.5-VL-7B、Qwen3-VL-8B、InternVL3／3.5-8B，另有 8B 评审带 32B 执行器。原则数据仅取 AndroidControl，线上任务数据独立。方法不训练执行器或评审器，公开仓库可以查多粒度视觉工具，当前检出的版本未见完整在线评测整合。

![GUI-PRA 在线主实验](assets/pra-table1.png)

图 5-2（原 Table 1，物理第 6 页）。Qwen3-VL-8B 在 AndroidWorld 无评审 47.60%、标准评审 49.57%、GUI-PRA 54.74%。Mobile-MiniWoB++ 同一骨干为 59.78%、59.78%、65.22%。AndroidWorld 总收益主要在较易任务，困难项分量 4.31% 到 3.88%。

![GUI-PRA 同任务计算预算对照](assets/pra-fig4.png)

图 5-3（原 Fig. 4，物理第 8 页）。同一 Qwen3-VL-8B，单次带解释的标准评审 49.57%，三次自一致评分 48.28%，完整工具查证 54.74%。这是采样策略对照，实际每步时延仍需另读。

作者报八候选设置的平均延迟从 11.62 秒到 18.32 秒，其中查证增量 6.70 秒，主动工具平均每步 1.17 次。独立候选可并行，计算并未消失。去工具成功率降至 50.00%，去原则降至 51.72%。离线 Qwen3 准确率 63.24% 到 64.30%，F1 69.10% 到 67.90%，在线成功和离线鉴别不可互换。未找到统一的 GPU 型号、峰值显存、GPU-hours 或实际费用。证据工具可能给出错位但格式合法的读数，且候选集没有正确动作时评审没有可选项。

## 背景阅读

- [ReAct](https://arxiv.org/abs/2210.03629) 介绍交替观察、推理和行动的流程。
- [BrowserGym 文档](https://browsergym.readthedocs.io/en/latest/) 介绍网页观测、动作与基准接口。
- [AndroidWorld](https://github.com/google-research/android_world) 介绍可重复的手机任务环境。
- [Matter 标准](https://csa-iot.org/all-solutions/matter/) 提供家居控制接口背景。
- [本期原图、录用、代码与引用清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-18/assets/SOURCES.md)。
