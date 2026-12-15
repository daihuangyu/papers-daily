# 2026-12-15 VLM 后训练论文精读

## 论文速读

### 1. StreamODA

直播画面有时很久不变，有时一眨眼就错过关键动作。作者让模型每看一帧发出两个指令，一个决定下一秒看一帧还是三帧，一个决定现在开口还是继续等。训练数据用标注的证据时段和逐帧变化生成这两个标签，再只把所选帧交给模型。

同样在 16.6% 的时间用高帧率，学习策略得 69.03，随机挑时段为 51.55。[精读](#paper-oda)

### 2. StrataMem

模型看过的长视频塞不进一个窗口。作者让视频边播边切成事件，每段同时保存关键帧、结构化描述和可搜索索引。轻松的问题直接回答，需要回忆时先用描述找事件，证据还不够就打开原画面。

作者先教 8B 模型判断当前能不能答，再用教师的工具操作示范教它搜索。OVO-Bench 从同框架未训练的 53.1 提升到 65.9。[精读](#paper-strata)

### 3. READ

文档微调可能让模型记住某类模板上常见的内容。作者保留版式，只换字段和对应标签，迫使模型学会看字段本身。部署时再减弱适配器权重，遇到高风险答案则请其他读图工具交叉核对，证据不足时留空。

Qwen3.5-4B 的 MIDV 实验中，选择性字段准确率从 57.60% 升到 80.24%，排除巧合后的复述率从 8.90% 降到 1.28%。[精读](#paper-read)

### 4. ViPDA

工业质检里，小划痕很容易在语言模型处理时被淹没。作者先拿待检图和正常图做对照，用少量可训练查询挑出差异。一条路径把差异重新塞进语言模型中间层，另一条直接给选项加上基于视觉的分数。

十个主干在 MMAD 上平均 83.11%，LoRA 为 77.84%。新模块平均只更新约 68 万个参数。[精读](#paper-vipda)

### 5. CEMA

同一种本地生活需求可能出现在不同店和不同标题的笔记里。作者先让模型做六种图文任务，学会联系笔记、地点和服务，再用同一会话的点击与导航教模型把相关内容放得更近。训练时特意加入同城同类的候选，避免只学会区分城市。

2B 模型先完成语义训练时，笔记检索 Recall@10 为 4.79%，再加入行为对齐后到 57.09%。[精读](#paper-cema)

## 技术精读

资料窗口为 2026-11-15 至 2026-12-15（北京时间）。五篇均读 arXiv v1，文中图表页码按 PDF 物理页。手算和等价实现单独说明，论文结果来自作者评估。本日为本机 macOS 补位，使用已有 SSH 授权，云端自动任务仍暂停。经论文和项目搜索，未核实五篇的独立作者博客，末尾列辅助资料。

<a name="paper-oda"></a>

### 1. Adaptive Frame-Rate for Real-Time Streaming Vision-Language Models

2026-12-11 · arXiv:2612.18710 · 主模型 Qwen3-VL-8B-Instruct，另训练 Qwen3.5-4B/2B。论文列了作者代码地址，运行时公开访问返回 404，提交与可下载权重未核实。[论文](https://arxiv.org/abs/2612.18710) · [论文所列代码](https://github.com/axelera-ai/research.stream-oda)

**控制时序。** 对每一个实际看见的帧，助手先写采样控制词元，再写发言控制词元，后者决定有无文本答案。设秒段编号 $`k`$，低速有 1 个观测槽（0 秒），高速有 3 个槽（0、1/3、2/3 秒）。$`t_k`$ 指该秒最后的观测步，只有它的采样选择 $`s_{t_k}`$ 被用来配置下一秒。所有观测步的发言动作均立即生效。高频因此既提供更多画面，也增添答题时点。低频错过的短事件不会自动补看。

![StreamODA 采样时序](assets/oda-method.png)

图源为原文图 1。看高频区域前一秒最后一次输出的 hi，再对齐该区域的三个帧槽。区域里的 sil 只管当下是否回答。末尾 lo 将下一秒降回单帧。[原论文第 2 页](https://arxiv.org/pdf/2612.18710v1#page=2)

**标签生成。** 带证据时段的 QA 在证据秒内设高速，标签往前平移一秒。证据结束后的责任秒内，从满足时间约束的帧里抽一个写 res 和答案。叙述任务先以 3 FPS 让 Qwen3.5-27B 标逐帧对问题相关的变化。任何一帧标 CHANGED，该秒设高速。文本描述与上一次的 MiniLM 句向量余弦低于 0.72 时才再说。数据约 287k 个对话，滤除超过 256 帧或越界样本后 276,278 条，另做约 10k Yes/No 补训练。离线标签构造能看后面的画面，训练输入与部署动作仍只取当时已看到的帧，这两点需要同时满足。

**损失和权重。** $`\mathcal V`$ 为助手目标词元位置，$`p_i`$ 是正确词元 $`y_i`$ 的条件概率。$`\mathcal S`$ 是高速/低速两个采样控制词。两类都有时，$`\alpha_c=N/(2n_c)`$，$`N`$ 是本样本采样目标总数，$`n_c`$ 是类 $`c`$ 的次数，只出现一类时系数 1。

```math
\begin{aligned}
L_{\rm base}&=-\frac{1}{|\mathcal V|}\sum_{i\in\mathcal V}w_i\log p_i,\\
w_i&=\begin{cases}
 \alpha_{y_i}(1-p_i)^2 & y_i\in\mathcal S,\\
 12 & y_i=\mathrm{res},\\
 1 & \text{otherwise in the base rule}.
\end{cases}
\end{aligned}
```

若 10 个采样目标中 2 个高速、8 个低速，高速系数 2.5，低速 0.625；暂不计难度因子时两类总权重均 5。某高速目标 $`p_i=0.4`$ 时 $`w_i=0.9`$，对应约 0.825 的未除位置数损失；当 $`p_i=0.9`$，约 0.0026。8B 把同样本 sil 总权重压到 1，并额外加 $`|J|^{-1}\sum_{j\in J}\mathrm{softplus}(z_{\rm sil,j}-z_{\rm res,j}+2)`$，$`J`$ 是回答开始位置，$`z`$ 为 logits。该项推动 res 的 logit 高于 sil，空 $`J`$ 时取零。3.5 系列 sil 每个权重 1，无附加项，同秒内 res 之前的 sil 不计损失。全流程是监督学习，没有在线奖励。[原论文第 4、10 页](https://arxiv.org/pdf/2612.18710v1#page=10)

```text
离线：时间证据或视觉变化 → 下秒采样标签 → 按标签重建观测对话
训练：冻结视觉塔和 merger → 优化 LM 和词嵌入的加权 SFT
部署：读取实际帧 → 写采样词和发言词 → 必要时生成答案
本秒最后一步确定下秒槽位 → 淘汰最旧对话并在需要时补回问题
```

**训练预算和边界。** 8B 用四张 H200、BF16、ZeRO-3，Fused AdamW，峰值 $`10^{-5}`$、3% warmup、全局 batch 64，一轮 4,317 步，约 119.3 小时，即约 477 GPU 小时，仅按此主训练推算。27B 标注及小模型独立完整成本未核实。上线最多保留 60 轮和 36,000 token，问题出窗后重新放入首个保留轮。训练观测来自离线标签，推理观测来自自身动作，缺少的是错误采样后如何恢复的直接监督。

![基准与采样消融](assets/oda-main.png)

图源为原文表 1–3。8B 在 OVO-Bench 的 RTP/FAR 均值 69.05 对 AURA-8B 的 67.80，StreamingBench 80.8 对 83.2。4B/2B 在 OVO 分别 59.11/53.95。表 3 固定同一 8B 权重和 60 步上下文，学习策略 69.03 对同高速占比随机 51.55，对总是高速 56.29。oracle 75.99 同时得到真值答题时刻、优先帧和部分额外上下文，属于参考上限。两表与消融的协议不同。[原论文第 6 页](https://arxiv.org/pdf/2612.18710v1#page=6)

![同一视频的时间与上下文开销](assets/oda-efficiency.png)

图源为原文图 4，同 20 条 OVO episodes 对比 StreamODA-4B 和 AURA。以问题时刻为参考，横轴是流逝秒数，左图为上下文，右图为单步生成耗时；约 30 秒后少约 40% 输入 token。先看 1/3 FPS 选择落在哪些秒，再查重复计数和短事件。不同规模基座及推理保留策略限制纯采样效应归因。作者未覆盖 Backward Tracing。[原论文第 7 页](https://arxiv.org/pdf/2612.18710v1#page=7)

<a name="paper-strata"></a>

### 2. StrataMem: Heterogeneous Memory Abstractions for Efficient Streaming Video Reasoning

2026-12-11 · arXiv:2612.18304 · 开源权重训练以 Qwen3-VL-8B 为主，GPT-5.5 等是独立免训练评估。附录称公开若干语料和排除清单，未独立核实下载仓库、模型或完整训练代码。[论文](https://arxiv.org/abs/2612.18304)

**何时切事件。** $`x_t`$ 是当前采样帧，$`\phi`$ 是冻结 CLIP ViT-L/14，$`v_t`$ 是归一化帧向量。以相邻帧余弦距离 $`\Delta_t`$ 检查变化，$`Q_p`$ 为量化分位，默认 $`p=0.90,M=64`$，预热 16 帧。

```math
\begin{aligned}
v_t&=\frac{\phi(x_t)}{\|\phi(x_t)\|_2},\qquad
\Delta_t=1-v_t^\top v_{t-1},\\
\tau_t&=\max\{\tau_{\min},Q_p(\{\Delta_{t-M},\ldots,\Delta_{t-1}\})\},\\
a_t &= \begin{cases}
 \mathrm{skip} & \Delta_t\lt \tau_{\rm low},\\
 \mathrm{cut} & \Delta_t\ge\tau_t\ \text{and}\ \Delta_t>\Delta_{t-1},\\
 \mathrm{store} & \text{otherwise}.
\end{cases}
\end{aligned}
```

阈值下限 0.12，近重复下限 0.05，片段限 3–30 秒。过去窗口分位若为 0.18，原距离由 0.15 升至 0.24，就达到触发条件。下一帧 0.22 即使仍高于 0.18，也没有继续上升，走存储路径。原文采用和前一帧的单向比较，部署不用等未来帧。每个闭合事件留边界图与变化最大的若干内部关键帧。当前尚未闭合的段通过短滑窗呈现，防止索引把未来片段泄给当前问题。

![StrataMem 在线记忆构建与读取](assets/strata-method.png)

图源为原文图 3。上方在线切段，闭合后中间分别写关键帧、文本事件和检索嵌入，底部用示例展示先检索后回看真实像素。[原论文第 3 页](https://arxiv.org/pdf/2612.18304v1#page=3)

**三类记忆和工具。** 每段 $`M_i=(V_i,T_i,E_i)`$，$`V_i`$ 存关键帧，$`T_i`$ 存标题、描述、对象状态和事件顺序，$`E_i`$ 是语义向量。每题开始只取当前滑窗和事件目录。第 $`r`$ 轮以当前累计证据 $`C_q^{(r)}`$ 决定动作 $`u_r\sim\pi_\theta(\cdot\mid q,C_q^{(r)},M_{\rm sem})`$。recall 搜文本向量并返回记录（默认 top 5），observe 按事件 ID 打开像素，finish 结束。最多五轮，OVO 实验窗口 5 帧、1 FPS。以「刚才放下的是什么」为例，文本记录可能只说「拿起物品」。先定位事件，再看局部帧，可以避免直接相信不完整的摘要。

**用选择性示范做 SFT。** 记样本 $`h`$ 为图、问题、按时刻截断的记忆以及任何工具回传，$`A(h)`$ 是助手位置，$`y_t`$ 是工具 action 或答案 token。以下是对原文助手位置 SFT 的记号化，训练按有效项标准归一的写法仅为说明。

```math
L_{\rm SFT}=-\mathbb E_h
 \left[\frac{1}{|A(h)|}\sum_{t\in A(h)}
       \log\pi_\theta(y_t\mid h,y_{\lt t})\right].
```

第一阶段按证据相对查询的位置分成当前帧可答、历史可答、未来不可答。第二阶段用前沿教师操作工具，只保留答案判对且符合动作协议的轨迹，做哈希与语义去重，再穿插第一阶段样本。有完整记忆时的直接答案与只有目录时的搜索路径，可在相同问题上教出不同动作。judge 决定轨迹入选，实际训练是模仿已有序列。

```text
每帧更新变化量 → 事件闭合时写像素、结构化记录和向量
阶段 1：按证据时间截断历史 → 平衡三类可答性 → 对答案 SFT
阶段 2：收集教师工具轨迹 → 去重、格式与正确性过滤 → 与 QA replay 混训
推理：看当前帧和目录 → recall → 按需要 observe → finish
```

**参数和数据。** 语料总量 2.1M 段 / 193k 视频，351k QA 和约 59k 轨迹；实际训练阶段一取 128k、另 2k 验证，步 1,000 检查点初始化阶段二。阶段二 57,902 条轨迹加 42k QA replay。统一使用 LoRA rank 64、缩放 128、dropout 0.05，注意力和 MLP 的 174.6M 个可训练参数，视觉塔冻结。阶段一两轮，学习率 $`10^{-4}`$、长度 4,096；阶段二 $`5\times10^{-5}`$、长度 8,192。两阶段全局 batch 128，8 张 A100 40 GB 约 33 小时，共 264 A100 小时。总成本还含教师造数据和每视频的离线记忆生成，不能从训练 GPU 小时直接得出。

![OVO-Bench 主结果与开源模型前后](assets/strata-main.png)

图源为原文表 2。Qwen3-VL-8B 53.0，加未训练框架 53.1，再用 StrataStream 后 65.9。向前数重复动作 REC 一项基座 35.4，而训练版 10.0；压缩事件记忆可能丢单次重复。GPT-5.5 加框架 70.3，是不同模型的免训练管线。[原论文第 5 页](https://arxiv.org/pdf/2612.18304v1#page=5)

![上下文、延迟及工具策略](assets/strata-ablation.png)

图源为原文图 4 与表 6。图里横轴读取 token-equivalent，纵轴为 backward/forward 平均分，延迟另注。阶段一整体 64.3 却 99.8% 直接回答；阶段二为 65.9，43.0% 走工具。分路径正确率还受路由题目组成影响。复现时分别计每视频写入成本、查询延迟、未闭合段的可见性和同帧预算的 baseline。数动作和顺序问题应单列，论文是单次评估，无方差。[原论文第 7 页](https://arxiv.org/pdf/2612.18304v1#page=7)

<a name="paper-read"></a>

### 3. READ: Evidence-Grounded Memorization Mitigation in Vision-Language Models

2026-12-10 · arXiv:2612.17785 · 主实验 Qwen3.5-4B，另有 InternVL3.5、Gemma-3、Molmo2 的 4B 版本及 Qwen3.5 的 0.8B–9B 扩展。专用代码、生成验收日志与权重未独立核实。[论文](https://arxiv.org/abs/2612.17785)

**何为模型看到了。** 同一文档身份可有不同角度、光照和背景，重复样本仍共享字段值。字段不可见时，微调后的模型可能写出见过的训练记录。READ 将输入在概念上分为模板和上下文 $`c`$、当前证据 $`e`$，将标签 $`Y`$ 随证据变换到 $`Y'`$，使同一个版式出现不同答案。DocXPand 在合成端改字段并重生成依赖项，校验位与标签一起更新。MIDV 则是在保留周边拍摄条件的样本上干预字段。本文关注抑制训练值复述，实验为样本数据和模板泛化评估。

![READ 的训练和推理双阶段](assets/read-method.png)

图源为原文图 2。上半保留布局而同步改变像素和标签，下半先给提议，再根据风险决定接受、取证或弃答。图中示意字串是方法图中的合成示例。[原论文第 4 页](https://arxiv.org/pdf/2612.17785v1#page=4)

**反事实 SFT 与权重缩放。** $`W_0`$ 是冻结基座，$`A,B`$ 是低秩矩阵，$`r`$ 是秩，$`\alpha_{\rm LoRA}`$ 是 LoRA 固有尺度。$`\varphi`$ 指该适配器的训练参数，$`\gamma`$ 为反事实样本混合权重，$`D_f,D_{\rm cf}`$ 是事实和采纳的反事实集合。$`\lambda`$ 是部署时额外缩放。用同一段条件负对数似然 $`\ell=-\log p_\varphi(Y\mid x)`$ 写为

```math
\begin{aligned}
L_\gamma&=(1-\gamma)\mathbb E_{D_f}\ell(x,Y)
                  +\gamma\mathbb E_{D_{\rm cf}}\ell(x',Y'),\\
W_{\rm deploy}&=W_0+\lambda\frac{\alpha_{\rm LoRA}}{r}BA .
\end{aligned}
```

同版式 $`c`$ 若两个值均衡，常量预测的最优正确率只有 50%，看证据可以改善。示例，10 条原始字段与 10 条反事实均分，训练必须区分两组图像才能低损失。作者的缩放 $`\lambda=0.25`$ 从验证集选，与训练时 LoRA 的 $`\alpha/r=2`$ 不同，此二者合并才得到部署更新 $`0.5BA`$。缩放的是基座之上的变化量。

**风险与支持计数。** 路由器使用 40 个特征（主要来自来源信心、一致性、格式、工具可用性及字段），LightGBM 多类，深度 4、学习率 0.1、100 棵树。根据可用证据在接受、取证和弃答之间决策，取证时汇总 $`K=5`$ 个来源，$`Z_k`$ 是第 $`k`$ 个读数，$`v`$ 为候选规范值，$`q=2`$。原论文式 8 对每源错误支持概率为 $`a`$、条件独立且 $`q/K>a`$ 时给出 Chernoff 界。

```math
\begin{aligned}
C(v)&=\sum_{k=1}^{K}\mathbf 1[\mathrm{norm}(Z_k)=v],\\
\Pr(C_{\rm wrong}\ge q)
 &\le \exp[-K D_{\rm Bern}(q/K\|a)],\\
D_{\rm Bern}(b\|a)
 &=b\log(b/a)+(1-b)\log((1-b)/(1-a)).
\end{aligned}
```

这里 $`b=q/K`$。推导直觉是对 $`C_{\rm wrong}`$ 的指数矩使用 Markov 不等式，再选择最小的上界。手算 $`K=5,q=2,a=0.1`$，独立二项真实尾部概率 $`1-0.9^5-5(0.1)0.9^4\approx0.0815`$。若五个来源共享同一种错误，可能一起答错，独立假设不成立。证据来源包括另一视角、OCR 和辅助读取模型。低风险题可直接发出，取证题须达支持阈值，证据没有候选时弃答。

```text
构造训练副本：保留模板 → 修改字段证据并重生成对应标注
SFT：事实与反事实混合训练 LoRA → 在验证集选部署缩放
预测：读图提议 → 风险路由
需要证据：查询其他视角或读取器 → 规范值投票 → 纠正、接受或弃答
评估：按模板隔离，报告覆盖率、选择性准确和超额训练值复述
```

**配置和口径。** LoRA rank 16、alpha 32、dropout 0.05，训语言塔注意力和 MLP，视觉、嵌入和输出头冻结。AdamW $`10^{-4}`$、warmup 0.05、微批 1、累积 4、bf16，未披露完整 GPU 小时。MIDV 37 个可用样本身份按 28/4/5 分，训练含 842 个反事实，共 9,242 图；DocXPand 训练 21,094 图，含 1,250 反事实，三种评估版式供身份隔离的验证和测试共享，这些版式未用于微调，验证时已见。验证和测试中为路由保留偶数帧额外图像。准确率在发出字段内做 macro average，覆盖率超过 92%。复述率的分母为符合审计条件的错误且非弃答结果，以训练字段碰撞率作机会校正。不能把指标当作所有请求的泄露概率。[原论文第 6、13 页](https://arxiv.org/pdf/2612.17785v1#page=13)

![四个基座和四种缓解方法对比](assets/read-main.png)

图源为原文表 1–2。Qwen3.5-4B 的 MIDV 从普通 LoRA 的 0.5760 准确 / 0.0890 超额复述，达到 0.8024 / 0.0128；DocXPand 达 0.9227 / 0.0052。SIU、MANU、NPO、VL-Eraser 都由作者适配同协议，复述率还依赖实际训练字段重复度。[原论文第 6 页](https://arxiv.org/pdf/2612.17785v1#page=6)

![反事实和路由拆解](assets/read-ablation.png)

图源为原文表 3。MIDV 单缩放 0.7273/0.0331，加入反事实 0.7459/0.0186，完整方法 0.8024/0.0128。分解了权重幅值、数据与测试时额外证据三种贡献。复现时应同时画准确率、覆盖率和耗时，固定可用第二视角，并把没有第二视角的场景单独测。跨任务的 MLLMU 使用 50 个合成测试身份，无法直接外推到自然文档。[原论文第 7 页](https://arxiv.org/pdf/2612.17785v1#page=7)

<a name="paper-vipda"></a>

### 4. ViPDA: Harness Pre-trained Visual Priors with Dual-Path Adaptation for Improved VLM Industrial Anomaly Detection

2026-12-11 · arXiv:2612.18297 · 十种 7B–12B 基座，后训练平均只增加 0.682M 参数。公开作者仓库地址返回 404，代码和权重内容尚待核验。[论文](https://arxiv.org/abs/2612.18297) · [论文所列代码](https://github.com/guangpintao/ViPDA)

**出发点。** 工件的细小异常可能已在视觉编码器表示中，但在语言解码器的融合和答题表示中逐渐变弱。作者先做线性探针，再让同一视觉先验通过两条路加入答题。图像是待检件和同类正常参考件，任务是选择检测、类型、位置等题的选项。

![视觉差分、前缀与决策残差](assets/vipda-method.png)

图源为原文图 3。上方取查询图和参考图差异，下左将局部异常信息加入选定解码层，下右把异常与选项文本直接匹配。[原论文第 3 页](https://arxiv.org/pdf/2612.18297v1#page=3)

**取差与提纯。** $`F^q=E_v(I_q)`$、$`F^r=E_v(I_r)`$ 是冻结视觉塔的对应 token，尺寸 $`T_v\times d_v`$。差分 $`F^d=F^q-F^r`$ 经 LayerNorm 和 $`W_v^\top`$ 投影到宽度 $`d_q=64`$ 得 $`Z`$。16 条可学习查询在一层 Q-former 对 $`Z`$ 做四头交叉注意，之后 FFN，产出 $`A`$。省略各子层归一化后，单头注意形式如下，$`Q`$ 来自查询，$`K,V`$ 投影自 $`Z`$，$`d_k`$ 为头维度。

```math
\widetilde Q=Q+\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
\qquad A=\mathrm{LN}(\widetilde Q+\mathrm{FFN}(\widetilde Q)).
```

如果一个查询对两处区域的归一化 logits 是 2 和 0，权重约 0.881、0.119。较明显差分会占更大份额，而可学习查询能够优化到有助于选项监督的位置。相机角度变化、工件未对齐也可能变成差分，需要检验。

**两条路如何合成。** VPR 用共享 $`W_p`$ 把 $`A`$ 投到语言隐藏宽度，前置的 16 个保留槽在 0、8、16、24 层前被新前缀替换，其他 token 计算图保留。VRD 对 $`A`$ 均值池化，和候选文本的归一化平均嵌入 $`c_j`$ 分别变成 $`v,k_j`$，共享打分空间宽度 $`d_s=64`$。$`\alpha_v`$ 初始化 0.5，$`W_c`$ 初始化零以让残差从零开始。$`s_j^{\rm VPR}`$ 是接入前缀后的语言选项分数，$`\mathcal I`$ 是未屏蔽的候选，$`j^\star`$ 为正确索引。

```math
\begin{aligned}
v&=W_a\mathrm{LN}_a\left(\frac{1}{N_q}\sum_i A_i\right),
\qquad k_j=W_c\mathrm{LN}_c(c_j),\\
r_j&=\alpha_v\frac{v^\top k_j}{\sqrt{d_s}},\quad
o_j=s_j^{\rm VPR}+r_j,\\
L&=-o_{j^\star}+\log\sum_{j\in\mathcal I}\exp(o_j).
\end{aligned}
```

应用同一个 frozen LM head，VPR 改上下文表示，VRD 改选项末端打分。手算两项语言分数 1.1、1.3，视觉加成 0.35、−0.05 得 1.45、1.25，模型从选第二项变成第一项，第一项概率约 0.550。若第一项正确，交叉熵由约 0.798 降到 0.598。该数例用于阐明决策，不是论文结果。

```text
同类参考和待检图 → 冻结视觉塔 → token 差分 → 16 条异常查询
阶段 1：关闭 VPR，联合训练 VAR 和 VRD，对选项做交叉熵
阶段 2：冻结 VAR、VRD，只更新 VPR 的投影
上线：一遍前缀条件解码 + 视觉残差，仅对合法选项取最高分
```

**数据和预算。** MMAD 和整理成选项题的 AnomalyCoT；seed 42，固定 5% 图像做测试，从其余样本取 10k 问题训练；测试分别 1,844 和 1,119 问。域外试验训练不含 GoodsAD，跨 benchmark 试验复用含 GoodsAD 的 MMAD 域内权重。LoRA rank 12 针对最后四层 Q/K/V，Prompt Tuning 做近似参数匹配。两阶段各一轮，AdamW，两段学习率 $`5\times10^{-4}`$ 和 $`5\times10^{-5}`$，batch 1 累积 4，RTX A6000 48 GiB。墙钟和 GPU 总数未披露。参考图用每图随机种子固定，双路需要相同候选题面和参考预算。

![AnomalyCoT 与 MMAD 十种主干](assets/vipda-main.png)

图源为原文表 1–2。AnomalyCoT 平均 78.19 对 LoRA 71.57、Prompt Tuning 74.82。MMAD 平均 83.11 对 77.84 和 77.43。定位选项准确 79.56 对 LoRA 70.40，并非像素级 IoU。原文表 3 未见 GoodsAD 平均 76.58，比 LoRA 高 4.27 点。[原论文第 5 页](https://arxiv.org/pdf/2612.18297v1#page=5) · [域外实验](https://arxiv.org/pdf/2612.18297v1#page=6)

![残差、前缀、小异常和计算成本](assets/vipda-ablation.png)

图源为原文表 5–6 与图 5。相同 Qwen2.5-VL 跨域，VAR+VPR 82.43、VAR+VRD 82.92、全量 84.06；平均模型推理 0.43 s/题，LoRA-r12 为 0.53，不含图像预处理。图 5 的小异常来自 111 张带掩码样本，读横轴异常面积占比及误差条；其为域内诊断，与跨域表不同。复现须加错配正常参考对照，并固定双图输入时的 resize、视角与题面。[原论文第 7 页](https://arxiv.org/pdf/2612.18297v1#page=7)

<a name="paper-cema"></a>

### 5. CEMA: Cross-Entity Multimodal Alignment for Local-Life Note Retrieval at AMAP

2026-12-11 · arXiv:2612.18101 · Qwen3-VL-Instruct 2B/4B/8B。无可独立核实的专用权重、生产数据和训练仓库。本篇覆盖视觉语言后训练与检索，实验是候选召回和线上频道整体指标。[论文](https://arxiv.org/abs/2612.18101) · [Open Location Code](https://github.com/google/open-location-code)

**先教语义，再教检索排序。** 一个笔记包含照片、文字和位置。POI 包含店名、类目、图和标签。商品或服务也有店内地点、类别、描述及图。第一段 SFT 教六个映射：从笔记找地点信息（A），推断服务（B），从地点归纳笔记主题（C），从服务推断适用的笔记类型（D），遮去结构地理字段后恢复 6 字符 Plus Code 和文内证据（E），同店候选服务之间做细粒度区分（F）。最后一项让模型必须读细节，单靠店名无法分出正确服务。$`x`$ 为序列化实体，$`u`$ 是任务说明，$`y_t`$ 是目标答案词元。优化 $`L_{\rm SFT}=-\mathbb E\sum_t\log p_\theta(y_t\mid x,u,y_{\lt t})`$，只在目标 token 上训练。

![语义、行为与线上召回架构](assets/cema-method.png)

图源为原文图 2。(a) 六任务联合训练，(b) 会话锚点和四个负例在共享空间对齐，(c) 离线建近邻，线上只按 ID 读候选。服务实体在训练间接连通笔记和地点。[原论文第 4 页](https://arxiv.org/pdf/2612.18101v1#page=4)

**第二阶段独立向量与受控负例。** 每个实体由同一编码器独立处理，取最后有效词元状态 $`h_\theta(x)`$，乘共享矩阵 $`W`$ 并单位化得到 512 维 $`z(x)`$，内积就是余弦。每组含锚点笔记 $`a_i`$、行为正例 $`p_i`$、同正例实体类型的四个负例 $`n_{ij}`$。连续看笔记权重 1，随后的商品点击和地点导航权重均 0.5。负例优先两条同城同大类、两条跨地点随机，同时排除锚点或正例关联的地点。时序与行为筛选按训练时的会话规则，同店商品点击窗口为 1 秒至 10 分钟。

```math
\begin{aligned}
z(x)&=\frac{Wh_\theta(x)}{\|Wh_\theta(x)\|_2},
\qquad s(a,b)=z(a)^\top z(b),\\
\ell_i&=-\log
 \frac{\exp(s(a_i,p_i)/\tau)}
 {\exp(s(a_i,p_i)/\tau)+\sum_{j=1}^4\exp(s(a_i,n_{ij})/\tau)},\\
L_{\rm ret}&=\frac1B\sum_{i=1}^B w_i\ell_i .
\end{aligned}
```

$`B`$ 为组数，$`w_i`$ 为行为权重，$`\tau=0.07`$。分母只用指定四负例。等价地，有 $`\ell_i=\log[1+\sum_j\exp((s_{\rm neg,j}-s_{\rm pos})/\tau)]`$。手算正例 0.70，负例 0.63、0.56、0.49、0.42，四个间隔刚好为 $`-\tau,-2\tau,-3\tau,-4\tau`$，损失约 0.452，若为导航组，累加给 batch 的贡献约 0.226。把最近负例改为 0.70 会明显增加损失，迫使模型区分同城同类。正样本是用户行为代理信号，和所有用户的主观相关性有距离。

```text
笔记、地点、服务 → 统一序列化 → 六种生成任务 SFT
构造行为组：锚点 + 后续点击或导航 + 四个同类型结构化负例
初始化独立编码器 → 取最后有效 token → 512 维向量 → 加权 InfoNCE
每天只重编码新增和编辑过的内容 → 离线搜索 top 100 → 保存 ID 邻接表
线上从用户近期触发 ID 读候选 → 地域过滤、去重、合并 → 下游排序
```

**训练与可比性。** 第一阶段约 260k 指令样本，第二阶段来自一天日志的 26.7k 组。作者训练 2B/4B/8B，ms-swift、BF16、batch 32、cosine schedule，四节点共 32 张 H20（论文报 141 GB/张）。未披露完整迭代数、两阶段耗时和推理端实际吞吐。离线在 303 万笔记上精确排序，约 10k 笔记、10k 地点触发，后 8 天点击作标签，最终有正例的有效查询为 9,888 和 9,806。公开基线 GME 用封面图，CEMA 与 Qwen3-VL-Embedding 允许最多两张图，领域监督亦不同。比较域内效果应同时看同模型去阶段消融。

![全库和同城检索对比](assets/cema-main.png)

图源为原文表 II。第一组是全库，第二组同城，R 是召回，N 是带排序折损的 NDCG。2B 全库 note→note R@10 57.09，对原生题答基座 0.40、Qwen3-VL-Embedding-8B 18.93；POI→note 47.07，对后者 27.54。上到 8B 分别 58.40 和 47.89。报告按行为正例评估，不代表同店或同城之外泛化。[原论文第 5 页](https://arxiv.org/pdf/2612.18101v1#page=5)

![两段训练、图像与负采样的贡献](assets/cema-ablation.png)

图源为原文表 III、图 3 和图 4。2B 全库笔记 R@10 依次 0.40→4.79→57.09。移除触发笔记照片掉 5.70 点；同城同类换图掉 2.56 点；四负例全部随机降至 50.94。去掉第一阶段商品任务，在匹配更新数时全库 POI NDCG@10 少 2.69 点。作者在线五天 A/B 控制和处理各 9% 流量，只在处理组加召回渠道，PV CTR / UV CTR / 人均卡点击相对提升 2.94% / 2.25% / 2.51%。这同时评估召回、过滤和原排序的联合行为，观察负例质量、曝光偏差、冷门地点和跨城偏好时应另做分层。[原论文第 6 页](https://arxiv.org/pdf/2612.18101v1#page=6)

## 按问题选精读

| 你想弄清的问题 | 精读 |
| --- | --- |
| 小模型怎样决定何时从视频多取帧 | [StreamODA](#paper-oda) |
| VLM 怎样学会查历史事件并回看像素 | [StrataMem](#paper-strata) |
| 怎样减少文档模型照抄训练字段 | [READ](#paper-read) |
| 怎样让很小的适配器重新利用异常细节 | [ViPDA](#paper-vipda) |
| 怎样把带图片的笔记和地点训练到同一向量空间 | [CEMA](#paper-cema) |

## 入门资料

- 先理解训练时助手词元掩码，再改成有两种控制词的流式对话。[Qwen3-VL 官方仓库](https://github.com/QwenLM/Qwen3-VL) · [TRL 的 SFTTrainer 文档](https://huggingface.co/docs/trl/sft_trainer)
- 比较文本摘要和图像原证据，理解检索如何找到候选段、工具怎样衔接。[OpenAI CLIP 介绍](https://openai.com/index/clip/) · [Sentence Transformers 语义检索教程](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- 从低秩矩阵和小分类树入门，区分更新权重、缩放权重和路由取证。[PEFT LoRA 指南](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) · [LightGBM 官方文档](https://lightgbm.readthedocs.io/en/stable/)
- 用一正四负手算 softmax，再读为什么困难负例决定召回排序。[InfoNCE 原论文](https://arxiv.org/abs/1807.03748) · [FAISS 入门](https://github.com/facebookresearch/faiss/wiki/Getting-started)

[来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-15/manifest.json) · [原图位置与文件校验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-15/assets/SOURCES.md)
