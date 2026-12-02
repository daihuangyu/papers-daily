# VLM 论文精读｜2026-12-02

本期 5 篇，arXiv 窗口 2026-11-02 至 2026-12-02。覆盖 1B–9B 学生的监督微调、蒸馏和工具强化学习。文中标明原文实测和教学算例，使用固定版 PDF。本期由 macOS 本机补位。

## 论文速读

### 1. VGR-Searcher｜让搜图成为推理的中间步骤

有些搜索题认出第一张图就能一路搜文字。作者先从维基百科把图片线索和文字关系接成链，再造必须对照两组图片才能唯一确定答案的题。拿掉一边的图片线索，答案就应重新变得不唯一。

老师遇到无效工具参数时从原位置重试，学生先学完整搜索示范，再用自己搜到的结果继续练。这样可以分别检查搜索题设计和强化学习各带来了什么。[读精读](#paper-vgr)

### 2. PRFT｜老师长答案没写完，仍可回收前半段

大模型有时早就看懂了图，但反复自查，写到截断仍交不出答案。作者在指定位置暂停，复用前缀的计算结果，请老师直接读出选项；正确且足够有把握的前半段会被留下。

学生只学留下来的推理和紧接着收尾的格式。4B 实验里，有一组连训练题数和步数也匹配，仍能少写约一半推理词、答得更准。[读精读](#paper-prft)

### 3. Visual-RFT++｜让不同任务有各自能验证的奖励

判断物种和定位框时，靠类别及框的匹配质量打分。需要工具时，模型可以搜网页，或对图片做裁剪、旋转，再根据结果作答。答案、查询和输出格式各有自己的验证办法。

扩展版把两套训练放到同一个框架里，并比较同样有工具的基线，以及每题采几条回答更划算。[读精读](#paper-rft)

### 4. Seeing Right, Writing Wrong｜教模型最后答题时重新看图

一旦模型写出「左边物体更近」，即使把图片换成右边更近，最后也常照着那句话回答。作者固定推理文字换图，测的是模型到最后有没有再查视觉证据。

他们还做了一个 8B 微调试验：保留模型自己写的解释，只按所展示的图给最终答案标签。只用合成图训练，真实照片对照中也能看到模型重新看图。[读精读](#paper-seeing)

### 5. Aerial Hallucination Detection｜先圈出哪句话不可靠，再只改那一处

小模型同时读航拍图和描述，找出画面支撑不了的词。第二个模型只编辑这些词，其他句子尽量保留。能看图时可以换上实际物体，只读文字时更多是删掉或泛化。

作者比较了 1B 到 8B 的检测器，以及两种编辑输入。要看检测能否找准，也要看改完后有没有把本来正确的信息一并删掉。[读精读](#paper-aerial)

## 技术精读

<a name="paper-vgr"></a>
### 1. VGR-Searcher｜把「看两次」做成训练题的必要条件

Zixian Guo 等，2026-11-26。Qwen3.5-9B 从视觉实体识别器变成持续取证的检索策略。原文指出，以图片为题面和以图片为推理证据差异很大。识别人或物以后能靠文本回答的训练题，对后续图像检查的教学信号有限。[原文 v1](https://arxiv.org/pdf/2611.35691v1) · [日期](https://arxiv.org/abs/2611.35691)

![VGR-Searcher 从维基图谱到 SFT 和 GSPO](assets/vgr-pipeline.png)

图源：[VGR v1，Figure 1，第 4 页](https://arxiv.org/pdf/2611.35691v1#page=4)。沿左上图谱、上方质检、左下教师重试、右下两阶段训练阅读。图中的柱形图是 13 个领域的构成，不是评测分数。

#### 多模态图谱、分支条件和数据过滤

用同一组实体承载两类有向边。文本边来自 Wikipedia 链接与支持段落；图像边从文章图片及图注链接得出，保留支持该关系的原图和页面。原文视觉图有 189 万实体、513 万边，按 Wikidata 类别和入度线索采样。给老师目标图和语义相近的候选图，让它找姿势、物件相对位置等可见差异，题面藏住目标的名字。文本步骤只保留可从支持段读出的关系。链式题上一跳产出的实体是下一跳起点，分支题要求两个线索都必要。两类题都让末步依赖视觉。

令 $`U_b`$ 为分支 $`b`$ 检查过、按规范实体 ID 去重的候选池，$`C_b\subseteq U_b`$ 为符合该分支视觉条件的候选，$`a^\star`$ 为唯一目标。下面第一行要求两边各自不唯一且交集唯一，第二行把左或右的视觉约束拿掉后重新测试。

```math
|C_1|\geq2,\quad |C_2|\geq2,\quad C_1\cap C_2=\{a^\star\}
```

```math
|U_1\cap C_2|\geq2,\qquad |C_1\cap U_2|\geq2
```

教学算例。假设某插画展有候选 A、B、C。线索一看完保留 A、B；线索二保留 A、C；各原始池都是 A、B、C。两条都看，交集 A；拿掉第一条视觉条件，A、C 都说得通；拿掉第二条，A、B 都说得通。若第二条只留下 A，本题会被拒绝。这个必要性结论以作者能检查的候选池为边界。开放网络还可能有未检出的同名实体、镜像图片和替代证据。

![链式和双分支视觉证据实例](assets/vgr-branches.png)

图源：[VGR v1，Figure 2，第 5 页](https://arxiv.org/pdf/2611.35691v1#page=5)。上半部先辨车型、沿文字关系找对手、再看图确认比赛；下半部每条线索都留下三家博物馆，只有共同的一家匹配。用案例看候选是怎样缩小的，作者没有假定检索能穷尽整个网络。

写题后对照证据验证每个视觉条件和文字关系，拒绝名字或释义泄露。另让盲答模型不开工具答完整题，只保留完成且答错的题。教师用 DeepSeek-V4.1-Flash-1017 搜索，从七种工具接收文本和图像。教师答对不代表过程干净：最初 3,609 条正确轨迹中至多 40.1% 有空查询、坏参数、没注册的图片或前文不支持的链接；拦截这些工具动作，从同一上下文最多再试三次后，在正确轨迹中降到 9.8%。评测不开此教师重试机制。[问题验收和专家轨迹](https://arxiv.org/pdf/2611.35691v1#page=6)

#### SFT、组内筛选和 GSPO

SFT 遮掉用户提问与工具环境观测，只学助理的推理、调用和最后回答。等预算消融用 1,984 条混合示范；训练附表显示完整监督调参为 4 epoch、全局 batch 32、峰值学习率 $`10^{-5}`$，128k 序列，训练语言骨干，冻结视觉编码器与投影。RL 使用和 SFT 不相交的 4,196 题。先让 SFT 策略每题跑四次，保留答对一到三次的题，尽量避开组内没有对比信号。RL 正式采八条，32 题一批，训练终点为第 77 次更新。

设 $`R_i\in\{0,1\}`$ 为轨迹 $`i`$ 的最终得分，由 Qwen2.5-32B-Instruct 判答。没答、错答、耗尽上下文得零，基础设施中断不进入统计。$`A_i`$ 为标准化优势。$`\ell_i`$ 是有效生成词数，$`\rho_{it}`$ 是第 $`t`$ 词的新旧概率比，$`s_i`$ 是这些比率的几何平均。下面写的是 GSPO 主目标的标准教学表示，论文报告异步采样还补了 token 级重要性修正。

```math
A_i=\frac{R_i-\bar R}{\sigma_R},\qquad
s_i=\exp\left(\frac{1}{\ell_i}\sum_{t=1}^{\ell_i}\log\rho_{it}\right)
```

```math
J=\frac1G\sum_i\min\bigl(s_i A_i,\mathrm{clip}(s_i,1-\epsilon,1+\epsilon)A_i\bigr)
```

$`G=8`$、$`\epsilon=4\times10^{-4}`$、学习率 $`10^{-6}`$，无 KL 或熵正则。每条轨迹有一个裁剪比率；真实生成序列跨多轮，工具返回、人为总结前缀均不作为策略动作。两词比率为 1.21 和 0.81 时，序列原始乘积 .9801，GSPO 长度归一后 .99，避免只因回答更长就累积得离 1 更远。若八条里四对四错，组均值 .5、总体标准差 .5，优势分别 +1、−1；全对或全错本身没有组内相对信息。[GSPO 原方法](https://arxiv.org/abs/2507.18071) · [训练附表](https://arxiv.org/pdf/2611.35691v1#page=14)

```text
compose graph paths, then test both visual ablations
reject leaked or correctly guessed questions without tools
collect teacher traces, retrying invalid calls from original state
SFT on valid assistant-only tokens
keep RL questions where 1 to 3 out of 4 diagnostic rolls succeed
sample 8 live rollouts per question, reserve final summary tokens
grade final answers and apply a GSPO update
```

#### 实验与复现

![VGR 多模态搜索主表](assets/vgr-results.png)

图源：[VGR v1，Table 2，第 7 页](https://arxiv.org/pdf/2611.35691v1#page=7)。先比较同 9B 同工具环境：10 项平均 48.3→66.2（SFT）→68.9（RL）。三次运行的波动下标可用来衡量稳定性。BrowseComp-V3 50.0→52.0，已发表的专用 MMSearch-OPD-9B 是 37.3，工具环境不同；同工具配置下更大的 Kimi K3.1 Pro 平均 78.5。评测作者用 Qwen3.6-35B-A3B 裁判，和训练裁判区分。

![训练题来源消融](assets/vgr-data.png)

图源：[VGR v1，Table 4，第 8 页](https://arxiv.org/pdf/2611.35691v1#page=8)。同老师、同工具，1,984 条自建混合训练题在 MMSearch-Plus／MM-BrowseComp／BrowseComp-V3 得 52.0／47.5／50.0；两组同训练量公开题最强对应为 47.4／37.1／41.0。VDR-only 845 条是单列的不同预算。

![相同问题用继续 SFT 或 RL](assets/vgr-rl.png)

图源：[VGR v1，Table 5，第 8 页](https://arxiv.org/pdf/2611.35691v1#page=8)。追加同一批 RL 题的教师示范，和在同题上由学生互动优化比较。三项后者均值高约 2.0 至 3.7 点，但工具轨迹长度、实际 token 和优化预算未证明相同。BrowseComp-V3 的 52.0±4.04 尤其不宜只看均值。

![VGR 强化学习奖励和工具轨迹曲线](assets/vgr-rollout.png)

图源：[VGR v1，Figure 3，第 16 页](https://arxiv.org/pdf/2611.35691v1#page=16)。横轴更新 1–77，细线每批、粗线五步平均。RL 上下文上限 262,144，约 10k 预留最终汇总；搜索耗时上限设 7,200 秒。训练题教师原始示范平均 23.4 助理轮、56.8 次工具调用、末次累计 59.9k token。论文附训练超参和并行配置，未给完整 GPU 小时、教师 API 和搜索账单。结果依赖搜索索引的时间截面及哪些图片能访问。作者 PDF 写计划发布完整流水线，本期未核到可下载官方权重或训练代码。复现应记录页面时间和工具错误，并对任务重复采样。[veRL](https://verl.readthedocs.io/en/latest/) · [MS-SWIFT](https://swift.readthedocs.io/en/latest/)

<a name="paper-prft"></a>
### 2. PRFT｜用教师前缀读出回收截断的好推理

Binjie Zhang、Jiahao Tang 等，2026-11-27。主实验用 Qwen3.5-27B 教 Qwen3.5-4B/9B，另统计 9B、35B-A3B、InternVL2-26B 教师。面对密集坐标轴、重合曲线、微小符号，老师可能已读对关键细节，但长时间检查导致没自然结束。普通 RFT 按最后能否自然输出正确选项筛，错过这类轨迹。[原文 v1](https://arxiv.org/pdf/2611.37223v1) · [日期](https://arxiv.org/abs/2611.37223)

![PRFT 的教师生成、前缀读出和监督掩码](assets/prft-pipeline.png)

图源：[PRFT v1，Figure 2，第 3 页](https://arxiv.org/pdf/2611.37223v1#page=3)。左上看生成在前缀和重复尾巴之间怎样分开，右上看冻结老师从缓存分叉读选项，下面实线在边界后归零，同时追加干净的停止与作答文本。

#### 选哪个前缀，给哪些 token 算损失

令 $`x=(I,q)`$ 是图片和问题，$`y`$ 为答案，$`\tau=(u_1,\ldots,u_L)`$ 为教师推理序列，$`k`$ 为保留边界。最多 3,072 token 的 Budget Cut 按预算切；Step Cut 在 $`[256,3072]`$ 选最靠后的段落分界。若边界前自然答完，采用原答案；否则复用缓存，附结束思考和答案前缀提示，从 A/B/C/D 一步贪心读出。先在选项集合上重新归一，选项置信度要求至少 .60。正读出里每题只选最短有效前缀；无正例则丢题。

```math
p_k(a)=\frac{p_T(a\mid x,\tau_{\leq k},c)}{\sum_{a'\in\mathcal A}p_T(a'\mid x,\tau_{\leq k},c)},\qquad
R_{\rm pre}=\mathbf1[\hat y_k=y]
```

$`c`$ 是固定读出提示，$`\mathcal A`$ 是候选选项。第二式以通过置信筛或自然完结为前提。假设 A/B/C/D 在全词表的概率分别 .08、.01、.015、.015，归一后 A 是 .667；若 A 为真就保留。如果 A 改为 .05，其他不变，归一后 .556，没有过门槛；这说明选项置信度和全词表置信度不是同一个量。固定提示可以利用模型已有的答案知识，但一次猜中无法证明前缀每一步都有依据。

对 $`R_{\rm pre}=1`$ 的前缀，$`w_t=1`$ 在 $`t\leq k`$，尾部为零。$`z_y`$ 是停止和答案文本，$`P_\theta`$ 是学生。停止文本是训练目标，读出用的老师概率只做选择，不蒸馏整张词表。实现按有效响应 token 全局平均交叉熵。论文另测按有图/无图教师 log-prob 差给正视觉增益的词加权，平均归一到 1，默认配方仍用均匀权重。

```math
\mathcal L=-R_{\rm pre}\left(\sum_{t=1}^k w_t\log P_\theta(u_t\mid x,u_{\lt t})+
\log P_\theta(z_y\mid x,\tau_{\leq k})\right)
```

由自回归链式分解可见，式子前半是推理的逐词损失，后半按同样方式拆成停止与答案序列的逐词损失；原教师在第 $`k+1`$ 步开始自查的内容被新终止文本替代。这比只遮尾巴而不给停止示范多了收尾的显式梯度。

```text
for each question and teacher rollout:
    k = fixed_budget_or_last_paragraph_boundary()
    answer = natural_answer_if_within_k_else_cached_option_readout()
    accept if verified correct and any forced readout passes confidence
for each question:
    choose the shortest accepted prefix
    train on prefix followed by a clean stop and gold answer
```

#### 对照、节约和边界

![PRFT 4B 和 9B 在 Main 的准确率、完成率、输出长度](assets/prft-results.png)

图源：[PRFT v1，Table 1，第 4 页](https://arxiv.org/pdf/2611.37223v1#page=4)。VERISCIQA Main 1,200 题，通常四个解码种子，以自然结束且可解析的答案计准确率，输出上限 12,000。4B 标准 RFT 68.0%，平均思考 4,441 token。严格同 6,656 行、624 步的 Step Cut 73.7%、2,188。共享候选池但实际 7,621 行、714 步的 Budget Cut 是 74.7%、2,257，训练规模有所增加。9B 行是不同学生尺寸，RFT 70.8→75.5，比较同一行组。DAPO 4B 为 71.5；结果只适用于表中起点和 rollout 预算。教师 27B 自然 72.5、强制读出 81.3，学生超过前一种口径。

![PRFT 在不同推理预算、难度切分与教师上](assets/prft-transfer.png)

图源：[PRFT v1，Figure 3，第 6 页](https://arxiv.org/pdf/2611.37223v1#page=6)。左图在推理预算与准确率坐标中看同长度谁更准，中图比较主、留出和 Hard-Tail，右边两种教师数据池的分母不同。4B Budget Cut 在 MathVista 81.8%、ChartQA 68.6%，外部测试按附表说明为单解码种子，数学图题表现也受题型及评测口径影响。

![PRFT 组件和前缀长度消融](assets/prft-ablate.png)

图源：[PRFT v1，Table 3，第 7 页](https://arxiv.org/pdf/2611.37223v1#page=7)。同样训练行数时只用截断监督为 71.3%，完整匹配版是 73.7%。只学答句的 74.8% 很容易误读成更优，原文按四选项真值类别的准确率极差量到 25.4 点偏差，完整方法在相近配置下约 3.2–6.3 点。预算切得太短也会删掉中间证据。

主教师为 11,702 题各采两条，包含 9,702 个上限 3,328 token 的题和 2,000 个上限 8,192 的题；另有 1,627 Hard-Tail 题的八采样。语言侧 LoRA rank 64、scale 128，batch 32、三轮、学习率 $`10^{-4}`$。附表按 4×H100 80GB 的测时，回收流程在线缓存中额外墙钟中位 0.78%，离线探测却是 0.52 GPU 小时，约为 4.13 GPU 小时教师采样的 12.7%；4B LoRA 为 7.94–10.07 GPU 小时。将少写约半数 token 换算成真实批量加速时，作者实测约 1.14–1.25 倍。开放式输出尚无相同的一步读出验证保证。未核到作者独立训练库；原文附录含完整伪代码与 checkpoint 配方。复现时可先做 A/B/C/D 选项重排和答完率，分开记训练监督词数与推理计时。[附录算法](https://arxiv.org/pdf/2611.37223v1#page=12) · [缓存与测时](https://arxiv.org/pdf/2611.37223v1#page=15) · [PEFT LoRA 基础](https://huggingface.co/docs/peft/en/conceptual_guides/lora) · [蒸馏与在线采样入门](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-rft"></a>
### 3. Visual-RFT++｜同一组优化器，不同粒度的可验证奖励

Ziyu Liu、Zeyi Sun 等，2026-11-23。论文是 ICCV 2025 Visual-RFT 的实质扩展，代理部分和早期 Visual-ARFT 有研究沿革。本期看扩展稿的统一奖励、同工具控制与敏感性评估。分类、检测和 Agent 的模型与任务配方应分别看；「统一」指训练方法复用。感知任务用 Qwen2-VL-2B/7B，Agent 主表是 Qwen2.5-VL-3B/7B。[扩展稿 v1](https://arxiv.org/pdf/2611.30193v1) · [日期](https://arxiv.org/abs/2611.30193) · [感知前作](https://arxiv.org/abs/2503.01785) · [代理前作](https://arxiv.org/abs/2505.14246)

![Visual-RFT++ 感知分类和框定位](assets/rft-perception.png)

图源：[Visual-RFT++ v1，Figure 3，第 4 页](https://arxiv.org/pdf/2611.30193v1#page=4)。观察一个问题的多条采样输出。上路车辆框答案给 IoU，下路花类名称给正确性，框输出和类别输出用不同验证。参考模型旁的 KL 是约束，工具环境属于下一张图。

#### 检测和分类奖励

检测模型产生带置信度的框。按从高到低的置信度排序，与真值框匹配。交并比 $`\mathrm{IoU}(B,G)=|B\cap G|/|B\cup G|`$，低于门槛 $`\tau=.5`$ 的匹配归零。$`u_i`$ 是第 $`i`$ 个预测框有效 IoU，$`c_i\in[0,1]`$ 是自报置信度，$`n`$ 是输出框数。置信项对命中鼓励高置信，对失败鼓励低置信。

```math
R_{\rm det}=R_{\rm format}+\frac{\sum_{i=1}^{n}u_i}{n}+\frac{\sum_{i=1}^{n}r_i}{n},\qquad
r_i=\begin{cases}c_i&u_i>0\\1-c_i&u_i=0.\end{cases}
```

教学算例：两个框的有效 IoU 是 .7、0，置信为 .9、.2，格式合规给 1，检测总奖励为 $`1+.35+(.9+.8)/2=2.20`$。如果第二个框也报 .9，检测奖励降到 1.85。框数为零、重复匹配和未覆盖真值的逻辑对分数影响很大，复现需固定匹配及空列表规则。原式对预测框求均值，召回依靠匹配和数据，不能把它视为直接最大化评测 mAP。分类是 $`R_{\rm cls}=R_{\rm format}+\mathbf1[\hat c=c^\star]`$，$`\hat c,c^\star`$ 为预测和真值类别。格式检查推理与答案可解析。

#### 工具调用分轮，奖励只打给当前一步

![Visual-RFT++ 搜索和图像处理代理流程](assets/rft-agent.png)

图源：[Visual-RFT++ v1，Figure 4，第 6 页](https://arxiv.org/pdf/2611.30193v1#page=6)。上路是搜索拿文本结果，下路是执行图像修复或裁剪。两路的观察都反馈到后续提示。中间按轮划开，各轮末端单独接受训练。

第 $`t`$ 轮的前缀 $`h_t`$ 含原问题、已发动作、环境输出。完整 $`T`$ 轮互动拆成 $`T`$ 个训练前缀，只更新每个前缀最后一轮。在本轮输出 $`o`$ 合法标签时给 $`R_{\rm fmt}=1`$，否则零。答案用 token 重叠 F1。$`P,R`$ 是答案重叠精确率、召回率，$`s^\star`$ 为标注搜索查询，$`E(\cdot)`$ 为 Sentence Transformer 编码。代码奖励给处在合规代码块的输出 1，最终答题奖励才约束编辑有没有用。原文描述查询奖励为语义相似，下式保留为相似度函数，原文没有详列每个编码算子的归一化实现。

```math
R_{\rm step}=R_{\rm fmt}+
\begin{cases}
2PR/(P+R)&\mathrm{answer}\\
\mathrm{sim}(E(o),E(s^\star))&\mathrm{search}\\
1&\mathrm{code\ block}.
\end{cases}
```

教学算例：真答案两词，预测三词，重叠两词，则 $`P=2/3,R=1`$，F1=.8，格式有效则本轮得分 1.8。上一轮写了有效代码块仍只算上一轮的奖励，全文中间不会把这些奖励相加打给最后一句。独立轮次有低方差局部反馈的直觉，局限是多步收益难以直接追溯到最早的动作，而且格式和语义相似可能奖励冗余动作。

在同当前前缀采 $`G`$ 条响应，以 $`A_i=(r_i-\bar r)/\sigma_r`$ 求组内优势，$`r_i`$ 为本轮总分。对每个生成词，新旧策略概率比 $`\rho_{it}`$ 乘 $`A_i`$，与裁剪后的乘积取小。$`\epsilon`$ 是裁剪宽度，$`\beta`$ 是相对冻结参考 $`\pi_{\rm ref}`$ 的 KL 系数。下面是 GRPO 的通用教学表示，$`D_{it}`$ 表示参考 KL 项。全组本轮分相等时，该组没有相对优势。

```math
J=\mathbb E_{i,t}\left[\min(\rho_{it}A_i,\mathrm{clip}(\rho_{it},1-\epsilon,1+\epsilon)A_i)-\beta D_{it}\right]
```

```text
prepare image, question and valid answer or tool target
if agent task:
    redrive each current prefix with 8 candidate responses
    run approved image operation or search, append feedback
    reward only the current response according to its type
else:
    reward classification or matched boxes and format
normalize reward in each group and update clipped policy
```

#### 数据、训练成本和同工具对照

MAT-Search 由独立标注的 20 道训练题和 150 道测试题组成。MAT-Coding 基于 VQA 做旋转、亮度调整、模糊、噪声或组合，1,200 训、200 测，按单扭曲/多扭曲标简单和困难。论文声明题、图独立，搜索实体划分、不同标注员及专家复核保障可比。感知采用 Flowers、Pets、Aircraft、Cars 小样本分类，COCO 八类每类 1/4/8 训练图，LVIS 取六个稀有类，论文中检测对照有 200 步的训练设定。Agent 训练用 AdamW、学习率 $`10^{-6}`$、8 GPU、更新有效 16 提问×8 回答、最多 2,048 生成词、BF16 和 ZeRO-3 CPU 卸载，$`\beta=.04`$。100 步墙钟约 MAT-Coding 76 分钟、MAT-Search 60 分钟，折算约 10.1 和 8 GPU 小时。全文 Agent 总硬件型号与 API 成本没有完整账单。[训练与数据](https://arxiv.org/pdf/2611.30193v1#page=8)

![Visual-RFT++ MAT 主结果与 3B、7B 对照](assets/rft-results.png)

图源：[Visual-RFT++ v1，Table VII，第 11 页](https://arxiv.org/pdf/2611.30193v1#page=11)。7B 从直接基座到工具训练，MAT-Coding F1/EM 32.12/21.50→50.68/34.50，MAT-Search 53.49/46.67→63.77/55.33。3B 的 Coding 总 F1 27.89→35.90，但 Hard EM 13.85→13.08。强对照用同工具（Table XII），7B 搜索相对 ReAct +8.04 F1，图片工具相对同基座执行提示 +12.86 F1。同样给 GPT-4o 搜索工具后它高于此 7B。工具本身和学习会用工具两种贡献需要分开估计。[同工具控制](https://arxiv.org/pdf/2611.30193v1#page=14)

![同骨干迁移对照及奖励、采样敏感性](assets/rft-sensitivity.png)

图源：[Visual-RFT++ v1，Tables XIV–XVII，第 15 页](https://arxiv.org/pdf/2611.30193v1#page=15)。左上是同骨干四种纯文本多跳 QA 的平均分。左下比较每问 4、8、16 样本，在 $`\beta=.04`$ 时搜索 F1 61.54、63.77、64.03，8→16 增益较小。右下三随机种子用 F1 训练优于 EM，搜索均值 63.94 对 56.72；右上 IoU 中间门槛最好。MAT 题量较小、工具返回会变、语义相似不代表查询取回真证据，仍需测独立任务。官方仓有原感知及 Visual-ARFT 子目录、模型和 MAT 数据入口。本期核阅这些入口，未核到独立的 ++ 扩展版复跑脚本或其完整计算环境。[作者代码](https://github.com/Liuziyu77/Visual-RFT) · [MAT 数据](https://huggingface.co/datasets/laolao77/MAT) · [GRPO 入门](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-seeing"></a>
### 4. Seeing Right, Writing Wrong｜对照换图让答案步骤学会再看

Chenhao Zhang，2026-11-21。主要诊断横跨 15 个 2B–38B 开源与六个闭源模型。LoRA 只有一个 Qwen3-VL-8B 基座，是试验。论文将「图看错」、「已有感知但写错关系」和「关系写对但按问题映射错答案」分别测量。在先写一段短推理再答的场景，模型常把已写关系当作高可信输入，从而忽略仍在上下文中的相反视觉证据。[原文 v1](https://arxiv.org/pdf/2611.28665v1) · [日期](https://arxiv.org/abs/2611.28665) · [作者项目长图解](https://ming-zch.github.io/seeing-right-writing-wrong/)

![同一对遮挡双胞图的直接作答与推理作答](assets/see-failure.png)

图源：[Seeing Right v1，Figure 1，第 2 页](https://arxiv.org/pdf/2611.28665v1#page=2)。左边交换前后遮挡但不换类别，Direct 会翻答案，CoT 可能复用写下的结论。中间统计先写错一项的比例，右侧比较写前与写后图像影响的下降。不同排使用不同数据和推理设置，图中的「前」不能合成同一平均。

#### 固定推理的反事实量和句间转折

取冻结的一对图 $`v,v'`$，问题 $`q`$ 相同，真答案相反。把模型自己生成推理的最终结论去掉，留下 $`r^\circ`$，在原图和反事实图输入相同推理文本。$`y_v`$ 是原图真答案。概率口径下的图像影响是下式的配对均值；一些数据用硬回答指示函数，不能直接混用。只看原图对不对会把文字记忆和视觉重查混在一起。保持文字固定，减法抵掉两条件共享的文字线索。

```math
E_{\rm img}
=\mathbb E_{(v,v',q)}\left[p(y_v\mid v,q,r^\circ)-p(y_v\mid v',q,r^\circ)\right]
```

教学算例：原图真答案 A。固定推理后给原图 A 的概率 .88，换图仍为 .81，模型其实只对图响应 7 点；无推理时 .86 对 .20 是 66 点。相同的最终正确率可能掩盖这种差别。两图必须只在目标关系变化，若同时改变纹理、颜色或构图，差值还会混入别的视觉因素。

作者做逐句前缀读出 $`P_j(y^\star)`$，$`j`$ 是截至哪句，$`y^\star`$ 是真答案。把图和前 $`j`$ 句保留，强制读出选项概率；在被选中的 Direct 对、CoT 错项目上定位转折句。排序对照还研究「画面越低越近」这个视觉捷径，逐项控制高度、遮挡。后续再测选项和关系句是否相反，例如问题问谁更后，正文已经写出谁更前，却沿用原选项。作者报告错误关系加收尾映射解释约八成的 CoT 损失。越过「转折」的走势部分取决于如何选句，须用零假设和位置匹配的对照解释。

![逐句读出、转折句类型和遮挡效应](assets/see-commit.png)

图源：[Seeing Right v1，Figure 4，第 8 页](https://arxiv.org/pdf/2611.28665v1#page=8)。左边把七模型对齐到转折句周围，横轴不是全段词数；中间叠不同类型，黑线是位置匹配对照；右边横纵是 Direct 与短 CoT 的遮挡边际效应。低于对角线意味着 CoT 对这个线索响应变弱，并不能推出所有图像信息都没了。

![COCO 遮挡反事实对照](assets/see-swap.png)

图源：[Seeing Right v1，Table 6，第 11 页](https://arxiv.org/pdf/2611.28665v1#page=11)。作者用 233 对 COCO 合成图及 1,398 询问，在两图都答对的选择子集里测图效应。七模型均值 Direct +20.5 点，固定正文 +3.0；32B 另列 +45.6 对 +0.4。自然图左右翻转是另一个实验面板，不能直接并入遮挡平均。

#### LoRA 的目标只是答对最后一个字母

新渲染 1,512 对遮挡图和 1,008 对左右镜像，评测图片无交集。MATCH 中每张图接各自冻结基座的去结论推理，约 13.3% 文字与图真值矛盾。CF 对每对只用一个推理，分别贴在两张图上，按每张图的真值标，故有一半冲突。两组 5,040 项，基座相同。$`i`$ 表示训练样本，$`x_i`$ 包含图、题和原推理，$`y_i`$ 为图决定的答案字母。下面写单字母交叉熵。prompt 与 rationale 词都遮掉，RL 奖励不存在。

```math
\mathcal L_{\rm answer}=-\frac1N\sum_{i=1}^N\log p_{\theta,\mathrm{LoRA}}(y_i\mid x_i)
```

假设同一推理说「左边近」，两张图的正确答案为 A、B，而模型在两个输入都给 A 概率 .9。按这两个样本平均损失是 $`-(\log .9+\log .1)/2\approx1.204`$；要同时降低两项，就要让图能改变最终字母。这是教学算例，实际还有不冲突文本。训练 rank 16、1 epoch。附录有 H20 的诊断实验采样成本记录，没有把 LoRA 试验自身的完整 GPU 小时单独列出，避免和诊断时间相加误记。

```text
make mirrored or occlusion-twin training images
collect, freeze and strip conclusions from base rationales
for MATCH and CF with identical number of examples:
    pair each input image with the chosen fixed rationale
    label the answer letter from rendered geometry
    update LoRA on answer only
evaluate paired image effect and retained old-correct answers
```

![再 grounding 微调与文字依赖的权衡](assets/see-lora.png)

图源：[Seeing Right v1，Table 15，第 19 页](https://arxiv.org/pdf/2611.28665v1#page=19)。H1 固定基座 rationale，COCO 图效应 2.9→51.7（MATCH）/58.9（CF），CV-Bench 镜像用回答尺度 1.3→90.7/93.4。H3 用自己生成的 CoT，主池 CoT−Direct 从 −3.0 变到 −0.1/+0.1。H4 换灰图，CF 还更少遵循文字；held-out 原先正确且在固定 rationale 条件下保留的比例 98.9→92.8。看这两行才能判断是否过度压低文字。此单基座的小规模试验不能推广到全部 VLM、复杂说明题或思考长度。基座诊断、固定正文换图规模和商业 API 推理开关各有不同。作者仓库发布数据、提示、逐条输出和分析工具，本期核到 README 与代码目录，未训练适配器。[作者仓库](https://github.com/MING-ZCH/seeing-right-writing-wrong) · [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)

<a name="paper-aerial"></a>
### 5. Fine-Grained Generative Hallucination Detection and Correction for Aerial Image Captioning

Debolena Basak、Somsubhra De、Maunendra Sankar Desarkar，2026-11-11，arXiv 记录 ACCV 2026 接收。航拍图片的高度和视角使小目标难分，已有描述可能错在其中一词。作者把「发现这段文字没证据」和「怎么重写」拆开，训练时可保留一个独立检测器，观察修复阶段是否误改其余描述。[原文 v1](https://arxiv.org/pdf/2611.15809v1) · [版本及接收信息](https://arxiv.org/abs/2611.15809)

![图与描述输入检测模型，再进行针对性编辑](assets/aerial-pipeline.png)

图源：[Aerial Hallucination v1，Figure 1，第 2 页](https://arxiv.org/pdf/2611.15809v1#page=2)。原 caption 在右上，检测器产生中间词列表，编辑器用这组词修订。图中的通路显示检测始终看图，修复可以选择带图或纯文本。这两个条件共用检测输出，便于测最后一步增加视觉是否有用。

#### 训练目标、样本结构和编辑条件

Labelled Illusion Dataset（LID）由人标每组图文中不受图片支持的词或短语，4,884 训、1,232 测。标签覆盖错误的物体、数目、属性、空间关系等，一图可以多处。检测器基座为 InternVL3-Instruct 1B/2B/8B 和 Qwen2.5-VL-Instruct 3B。把原图 $`I`$、待查描述 $`D`$、任务指令 $`S`$ 共同给模型，输出一组经序列化的错误跨度 $`Y=(y_1,\ldots,y_k)`$，允许 None。$`k`$ 表示序列长度，在实现中词组可含多个模型 token；$`y_{\lt i}`$ 表示第 $`i`$ 单元之前的目标。生成概率从链式法则分解。第二式是对应的常规 SFT 教学表示，按有效输出 token 计算，原文没有详列训练 mask 的每个控制符。

```math
p_\theta(Y\mid I,D,S)=\prod_{i=1}^k p_\theta(y_i\mid y_{\lt i},I,D,S)
```

```math
\mathcal L_{\rm detect}=-\sum_i\log p_\theta(y_i^\star\mid y^\star_{\lt i},I,D,S)
```

$`Y^\star`$ 是人工标注序列。概率乘积取负对数变成逐项相加，例如模型先给真实错误词 .8 概率，随后给序列终止 .9，联合 .72，损失约 .329；若第一个概率 .2，联合立刻降到 .18，损失约 1.715。模型可返回置信信号，但概率形状会受序列长度、拆词和模板影响。原文没有训练一个额外的置信校准器。

编辑器用系统指令 $`S'`$，只改检测列表 $`\hat Y`$ 的内容，保留其余描述。带图是 $`M(I,D,\hat Y,S')`$，无图是 $`M'(D,\hat Y,S')`$。该步骤用已有模型做零样本推理，没有追加 SFT、RL 或奖励。若误检一个正确词，准确率再高的修复器也可能被指令引导着改错；若漏检，修复器可按限制保留原错。原文选最佳 8B 检测器的输出喂给不同修复器，未直接用 1B 的 0.064 秒推导整条管线成本。

```text
train detector on image, draft caption -> ordered unsupported spans
for each image and caption:
    spans = detector.generate(image, caption)
    if spans indicate edits:
        edit only those spans, with or without the image
    score exact span matches and corrected-caption metrics separately
```

MS-SWIFT 训练所有线性层的 LoRA，rank 16、有效 batch 8，学习率 $`10^{-5}`$，warmup 比例 .05，训练 4–5 epoch。用两张 RTX 6000 Ada 48 GB，评测检测用单卡温度 0。没有公开总卡时及统一延迟环境下的 API 对照。修复用 Gemma-4 与 Qwen3.5 的多种大小，纯文本也测 GPT-5.2 和 Qwen3。模型和 caption 生成器解耦，只要有照片及描述就能输入。论文中直接给出作者代码地址，公开 README 请求未读到，本次以附录提示和超参为可复现证据。[实现附录](https://arxiv.org/pdf/2611.15809v1#page=18) · [作者给出的代码地址](https://github.com/Debolena7/Hal_Detect) · [LID 数据的一手论文与入口](https://openaccess.thecvf.com/content/WACV2025/html/Basak_Aerial_Mirage_Unmasking_Hallucinations_in_Large_Vision_Language_Models_WACV_2025_paper.html) · [MS-SWIFT 微调基础](https://swift.readthedocs.io/en/latest/)

#### 从术语到实验，怎样量出少编内容同时保留细节

![Aerial 检测总体结果与生成/分类头消融](assets/aerial-detect.png)

图源：[Aerial Hallucination v1，Table 1，第 9 页](https://arxiv.org/pdf/2611.15809v1#page=9)。查找跨度用小写/词形归一和整跨度匹配，逐样本计分再平均。教学例：图中有两处错词，模型报三处且命中两处，$`P=2/3,R=1,F_1=2PR/(P+R)=.8`$。论文中的 All-None 仍有 43.01 F1，来自含无错误样本的任务协议，阅读子集定位表现时要用作者另报的有幻觉子集。8B 微调在同基座从零样本 49.84 到 79.31；1B/2B 微调为 76.87/77.53。以同骨干训练分类头，1B 的 67.36、2B 的 70.62、8B 的 69.66 均低于生成版。SFT 的 8B 与同训 LID 的 HalLocalizer 51.71 差距大，骨干不同；对照底部的分类头能更好控制模型。1B 的单样本约 0.0640 秒来自指定测试环境，线上仍有编解码和修复时延。

![已知错词和预测错词两种修复结果](assets/aerial-refine.png)

图源：[Aerial Hallucination v1，Table 2，第 10 页](https://arxiv.org/pdf/2611.15809v1#page=10)。看同一模型在下半块的无图/有图输入。CHAIRi 是提及物体中幻觉的比例，CHAIRs 是至少有一个物体幻觉的句子比例，越小越好；它们不能代表数量、关系和所有属性都正确。ALOHa 与 CLIP/RefCLIP/BERT 分数提供互补但仍是代理。原始 CHAIRi 7.04、CHAIRs 47.89。预测标签下，Gemma-4-26B-A4B 无图是 2.71/19.48，加图 2.77/19.72，同时 ALOHa 43.18→43.78。比较时两组都用同一 8B 检测结果；第一组真值错误词的极低分属于 oracle。盲目删所有实体会让 CHAIR 变好但损失信息，因此还应看事实保留和定性替换。

![模型编辑有图能换对物体，无图则多泛化或删除](assets/aerial-cases.png)

图源：[Aerial Hallucination v1，Figure 2，第 12 页](https://arxiv.org/pdf/2611.15809v1#page=12)。绿色是正确替换，红色是仍错，蓝色是泛化。两例里有图能把错误的汽车/卡车写成看得见的三轮车或汽车，纯文本回避细节或留下语法问题。主测 LID 上 269 条有多处错词的描述里，全部找齐约 40%；单标签正确 84%。部署到别的图像域还需重新标注、测难例、检查跨模型校准。此处未运行作者权重，也未验证报告延迟可用于实时系统。[误差分析](https://arxiv.org/pdf/2611.15809v1#page=13)

## 按问题选精读

| 你想解决的问题 | 精读入口 | 优先查的证据 |
| --- | --- | --- |
| 搜索遇到新图后不知道如何推进 | [VGR-Searcher](#paper-vgr) | 拿掉任一视觉分支便不唯一，且有同题 SFT/RL |
| 老师答案截断、学生太啰嗦 | [PRFT](#paper-prft) | 严格同 6,656 行、624 步的对照 |
| 手里的分类、检测和工具任务如何定奖励 | [Visual-RFT++](#paper-rft) | 同工具基线、每轮奖励、组大小敏感性 |
| 模型写完推理后忽略图像证据 | [Seeing Right](#paper-seeing) | 固定正文换图，及 MATCH 和 CF 的过度纠偏 |
| 描述只错几个词，想局部修复 | [Aerial hallucination](#paper-aerial) | 同骨干分类头消融、相同检测结果是否带图 |

图表截自列明版本的原 PDF，图号、页码、裁图与哈希见 [图源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-02/assets/SOURCES.md)。外部基础资料和作者项目仅作延伸阅读。未复跑论文训练。
