# CCF-A/B 论文日报 2026-12-21 | 多模态表征与训练策略

## 快速导读

**1. 视觉符号机制。** 模型看见红方块和蓝圆圈时，有时会把颜色和形状串起来。作者先用能控制位置和属性的图像找出模型内部哪些层记录物体位置，再替换少量内部状态，看回答能否按预期转向另一物体，最后在更真实的图像上复核。[查看精读](#user-content-paper-visual)

**2. UALM。** 一套模型既要听懂声音，又要生成声音，需要处理不同的信息形式。作者先给文字模型接上听觉输入和声音输出，在文字、听音和生成任务上混合续训。随后让它生成多个样本，按描述贴合度和音质选优劣，再学习先想、再生成、听回去修改。[查看精读](#user-content-paper-audio)

**3. AutoEP。** 优化算法早期需要多试几条路，后期通常要细磨好解。作者让模型先把交叉和变异等设置的作用翻成通俗规则。搜索途中再根据种群和进展诊断当前状况、出具新参数，并把结果写回历史供下一次调整。[查看精读](#user-content-paper-auto)

**4. DUET。** 训练数据配比影响下游成绩，但团队有时只能看到评测总分。作者每轮先依据以往配方和总分试一个新比例，再在各来源内优先抽估计更有价值的样本，用训练结果反馈下一轮。[查看精读](#user-content-paper-duet)

**5. 重复次数不匹配。** 小预算实验里高质量语料可能才读一遍，大预算会反复读。直接外推容易猜错比例。作者把训练预算和小语料库按相同比例缩小，让代理实验里每份材料被平均读到同样多次，再用代理结果预测最终配比。[查看精读](#user-content-paper-repeat)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Visual symbolic mechanisms: Emergent symbol processing in Vision Language Models](#user-content-paper-visual) | A · Oral | 2025-06-18（arXiv v1） | 25 |
| [UALM: Unified Audio Language Model for Understanding, Generation and Reasoning](#user-content-paper-audio) | A · Oral | 2025-10-13（arXiv v1） | 25 |
| [AutoEP: LLMs-Driven Automation of Hyperparameter Evolution for Metaheuristic Algorithms](#user-content-paper-auto) | A · Oral | 2025-09-27（arXiv v1） | 12 |
| [DUET: Optimizing LLM Training Data Mixtures via Noisy Feedback from Unseen, Downstream Evaluation Tasks](#user-content-paper-duet) | A · Poster | 2025-02-01（arXiv v1） | 13 |
| [Repetition Mismatch: Why Data Mixture Experiments Don’t Scale and How to Fix Them](#user-content-paper-repeat) | B · Poster | 2026-05-29（arXiv v1） | 2 |

五篇均为 2026 年主会长文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用为北京时间 12 月 21 日的 OpenAlex 快照。正文标明手算与作者实测，公开实现只读核对。

[CCF 第七版](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 节目](https://2026.emnlp.org/program/)

<a name="paper-visual"></a>
<a name="user-content-paper-visual"></a>

## 1. 视觉模型如何把某个位置和物体属性绑定

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ffffd32092164225bb302d438cacbc61-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10011644) · [论文列出的代码地址](https://github.com/rimassouel/VSM)

先区分两个问题。一是激活里有没有物体位置，二是改动这部分激活会不会改变回答。论文构造有颜色与形状的多物体网格，让模型续写没被描述的目标。分析提出三个阶段。部分头从已读的物体描述取位置索引，另一组头选择接下来该描述哪个位置，到后层再用这个位置从图像取颜色或形状。位置索引随布局和上下文而变。PCA 把激活投影到主方向，RSA 比较成对相似性与位置、属性模板是否一致。

![三阶段位置索引与四类证据](assets/visual-fig1.png)

图 1-1（原 Fig. 1，物理第 4 页）。依次看结构示意、不同层的主成分、位置信息和属性信息的相关曲线、以及注意力头干预。Qwen2-VL 的第 19 层末词表征更能分开位置，第 27 层更能分开属性。相关曲线提供定位线索，干预提供额外因果证据。

$`M(c)[a]`$ 是模型在上下文 $`c`$ 对答案词元 $`a`$ 的未归一化分数。$`c_1`$ 是干净输入，$`c_1^*`$ 用另一个输入的激活替换候选头后得到。$`a_1`$ 是原答案，$`a_1^*`$ 是预期切换到的答案。先比较同一输入下两个答案的分数差，再比较干预前后，抵消模型原本对两个词的偏好。

```math
s=\big(M(c_1^*)[a_1^*]-M(c_1^*)[a_1]\big)
 -\big(M(c_1)[a_1^*]-M(c_1)[a_1]\big).
```

手算干预前新答案 2、原答案 5，干预后新答案 4、原答案 3。分数差从负 3 变成正 1，所以 $`s=4`$。在真实感动物图的定向干预里，作者又计算不同位置的平均激活 $`d_o,d_t`$，将头输出加上 $`\alpha(d_t-d_o)`$。$`\alpha`$ 控制移动幅度。属性检索头修改查询向量，前两组修改头输出。

```text
生成属性可交换、位置可控制的两组场景与文本
提取同模型、同层、同词元位置的激活
交换指定注意力头的激活，记录预期答案的分数差
按头类型统计，并在真实感图片和留出的图片上检查
```

比较 Qwen2-VL、Qwen2.5-VL 3B、7B、32B 以及 LLaVA 系列，作者对每种简单因果条件平均 50 个样本，后续还用 PUG 的 200 张图和 COCO 场景。模型参数保持固定，本实验无新增训练损失、训练步数或奖励。硬件、峰值显存、耗时与费用未统一披露。论文链接的仓库未能匿名访问。

![真实感图片的三类位置干预](assets/visual-fig3.png)

图 1-2（原 Fig. 3，物理第 7 页）。左示范向模型内部加位置差分，右按模型和头类型读预期切换的比例。论文在扫过干预强度和头数后报告图中组合，五个图示模型的各组值超过 79%。该比例描述受控干预和所选设置。附录用额外任务和图像检查机制是否迁移，复杂遮挡、拥挤场景及任意新模型仍需要重新定位。

<a name="paper-audio"></a>
<a name="user-content-paper-audio"></a>

## 2. 让一个文字模型同时听音、生成和用声音推理

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2a10ddb2917aa396d050cf63bb3e1b36-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10009279) · [作者项目及试听](https://research.nvidia.com/labs/adlr/UALM/) · [作者代码](https://github.com/NVIDIA/audio-intelligence/tree/main/UALM)

UALM 从 Qwen2.5-7B 初始化。理解音频时，16 kHz 单声道经编码器以 25 Hz 提取连续特征，由单层 MLP 投到模型通道。生成时，X-codec 按 50 Hz 量化，每帧八个残差码本词元，用错位排列错开不同码本的预测。解码波形为 16 kHz 单声道，还可用增强 VAE 变成 48 kHz 双声道。词表新增音频标识，文字和音频的目标词元由同一个自回归模型预测。训练只在需要生成的输出上计算交叉熵，一帧和一个文字词元的损失权重对齐。

![听入与生成的同一模型结构及采样比例](assets/audio-fig2.png)

图 2-1（原 Fig. 2，物理第 3 页）。看左侧音频输入如何经适配器到统一模型，右上是输出端。两个饼图分别用样本数和词元数衡量，不能直接把两者当成同一配比。生成数据上调两倍以后，图中约占总词元的 39.2%。

偏好训练先对同一提示生成样本。$`x`$ 是提示，$`y_w,y_l`$ 是同一提示下选出的优、劣样本，$`\pi_\theta`$ 是当前模型，$`\pi_0`$ 是冻结参考，$`\beta`$ 调节相对差，$`\sigma`$ 为 sigmoid。

```math
\begin{aligned}
z &= \beta\left[\log\frac{\pi_\theta(y_w\mid x)}{\pi_0(y_w\mid x)}
      -\log\frac{\pi_\theta(y_l\mid x)}{\pi_0(y_l\mid x)}\right],\\
\mathcal L_{\mathrm{DPO}}&=-\mathbb E[\log\sigma(z)] .
\end{aligned}
```

对数把两个概率比变成相减。对优样本相对参考提高赋值、对劣样本相对参考降低赋值，都会增大 $`z`$ 并减少损失。手算优样本比为 2、劣样本比为 1、$`\beta=1`$ 时，$`\sigma(z)=2/3`$。若两比均为 1，则为 1/2。原文先在自生成优样本上做交叉熵适配，再用 DPO 加交叉熵正则。配对由音文相似和音质分数或外部评判得到，文本说明不等于听感标签。

```text
冻结音频底层模块并做模态对齐
混合听音、生成和文字数据继续训练统一解码器
从同一文字条件采样多段声音，按外部得分构造偏好
交替做监督微调和偏好学习，再以文字贪心或音频 top-k 生成
```

生成池约 3,000 万段 10 秒音频，说明多为模型生成，数据规模约 8 万小时。混合训练还用听音语料、约 2,100 万数学代码文本和 300 万常识样本。预训练 128 张 A100 80GB，约 66 万步，每卡 5,000 token，峰值学习率 0.0001，预热 25,000 步。两轮 SFT 各 15,000 步、两轮 DPO 各 2,000 步。卡的额定显存可确认，实际峰值、整个项目 GPU-hours 和账单未披露。代码中有公开的训练、任务数据加载和推理入口。

![同一协议下的音乐和音效生成指标](assets/audio-table1.png)

图 2-2（原 Table 1，物理第 7 页）。左为 SongDescriber，右为 AudioCaps。FD 低更接近参考嵌入分布，主观 OVL 和 REL 高更好。UALM 的 AudioCaps FD 为 65.87，ETTA 为 80.13。UALM 的 REL 3.86，ETTA 为 3.94，可见指标次序不同。原文表 4 的自我修正主观分从 3.82 到 4.04，标有约 0.1 的区间半宽。声音感知受评审、重采样和测试描述分布影响。

<a name="paper-auto"></a>
<a name="user-content-paper-auto"></a>

## 3. 用搜索反馈动态调节遗传算法

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e2c33c1753e1f1924f5560b11fc4444f-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10008028) · [作者代码](https://github.com/YiZheZhang12/AutoEP)

同一套变异概率很难兼顾搜索初期和收尾。AutoEP 让策略角色一次性给出参数作用表，分析角色读当前种群和最近反馈，执行角色把“多探索”换成具体参数。经验池记录轮次、旧参数和性能。探索性景观分析包括适应度偏度和超额峰度、拟合系数、精英与劣解的分散比以及近期变化。分散比可借来理解为什么同一个均值不能说明种群聚集在哪。

```math
\begin{aligned}
D(Q)&=\frac{2\sum_{i\lt j,\ x_i,x_j\in Q} d(x_i,x_j)}{|Q|(|Q|-1)},\\
D_{\mathrm{ratio}}&=\frac{D(Q_{\mathrm{best}})}{D(Q_{\mathrm{worst}})} .
\end{aligned}
```

$`x_i`$ 是候选解，$`d`$ 是决策空间距离，$`Q_{\mathrm{best}},Q_{\mathrm{worst}}`$ 取最好和最差各 10%。分母的组合数把不重复的两两距离变成平均。同一轮里，若精英两两平均距离 2、末尾群为 10，则比为 0.2。它可以提示精英在当前采样中更集中。但以旅行商问题为例，路径编码可因旋转和反转而表现不同，距离形式和参考组方差会改变诊断。有些指标会产生互相冲突的建议，论文让分析角色结合进步与历史再决定。

![参数调节的闭环结构](assets/auto-fig2.png)

图 3-1（原 Fig. 2，物理第 5 页）。沿箭头看任务状态进入三个推理角色，得到参数交回算法，目标值和景观重新入池。控制只发生在指定决策点。

```text
初始化问题、求解器及交叉和变异概率
每隔指定迭代采集种群状态，计算景观和历史进步
推断需优先探索或利用，转成可行范围内的参数
继续运行求解器并把新性能追加到历史
```

零样本控制无需额外更新语言模型，无训练 loss 或奖励拟合。主控制 Qwen3-30B，经 API 调用。TSP 用 TSPLIB，遗传算法种群 500，最大迭代 500，初始交叉 0.6、变异 0.1。论文每种试验重复 30 次。附录列 i9-13900K 和四张 A800，正文提到单决策约 30 毫秒、附录另称平均每次参数调整约 0.3 秒，计时口径没有统一说明。显存峰值、推理总卡时、API 账单未披露。公开 TSP 实现里可核查变异和交叉、目标计算及调参调用。

![固定数据集上的 TSP 最优差距与平均用时](assets/auto-table1.png)

图 3-2（原 Table 1，物理第 7 页）。同一实例、同一求解器先看差距和时间。dsj1000 普通 GA 差距 21.94%，加 AutoEP 为 14.02%，用时 5.3 到 7.8 分钟；GA-2opt 从 7.14% 到 3.58%，用时 309.8 到 312.8 分钟。DACT 的 4.97% 用时 71.5 分钟，说明跨求解器选择取决于运行预算。去状态特征或去多角色后会变弱。不同 LLM 基线的底模配置不同。

<a name="paper-duet"></a>
<a name="user-content-paper-duet"></a>

## 4. 用下游总分寻找训练数据配比

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7084d0b56afa983ce601aa13a38a4e75-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10011112) · [作者代码](https://github.com/chenzhiliang94/BO-for-LLMs)

训练池来自若干域，外部评测只能反馈一个有噪声的分数。DUET 将题分成先决定每域多少，再在域内挑哪些。$`r_t`$ 是第 $`t`$ 轮配比，$`\mu_t`$ 和 $`\sigma_t`$ 是高斯过程对配比损失的均值和不确定性。$`\beta_t`$ 决定探索力度。$`X_j`$ 是满足配比和总样本预算的第 $`j`$ 个子集，$`\theta_{X_j}`$ 是用该子集微调后的模型，$`L_{\mathrm{eval}}`$ 是外部损失形式的反馈。

```math
\begin{aligned}
r_t &= \arg\min_{r\in\Delta}\bigl(\mu_t(r)-\beta_t\sigma_t(r)\bigr),\\
\widehat L(r_t)&=\min_{1\le j\le k}L_{\mathrm{eval}}(\theta_{X_j}).
\end{aligned}
```

$`\Delta`$ 是非负且和为一的配比空间。减不确定性使某些均值略差但很少探索的比例也能入选。手算两候选均值 0.40、0.43，标准差 0.01、0.10，系数 0.5 时得 0.395、0.380，先试第二个。同一比例里的候选集合用影响函数估计的本域样本价值加权采样。其信号来自训练池内部验证划分，即该样本增权是否有助于本域验证，并不直接访问目标评测样本。最小值只能代表有限抽样中的最佳反馈，受噪声影响。

![下游黑盒反馈与域内样本选择](assets/duet-fig1.png)

图 4-1（原 Fig. 1，物理第 2 页）。左端组配训练数据，右端只返回评测反馈。下方循环更新配比代理模型，重复后保留表现最好的一轮。

```text
每域留本地验证数据，离线估计训练样本影响分
根据已有配比及反馈拟合高斯过程
挑一组比例，在域内按影响分抽样，微调并获取总分
保留当前最优子集，把观察写回后验再迭代
```

九个域包括 WikiText、GSM8K、TruthfulQA、TriviaQA 等。主底模 Llama-3-8B-Instruct，另试 Qwen2.5-7B-Instruct。实验先用 50 个随机配比热启动，再做 10 次决策。每次 $`k=1`$，抽一万例，LoRA 秩 128，Adam 初始学习率 0.00001，每次一轮、一张 L40 约一小时。十次迭代约 10 GPU-hours，热启动与预计算另计。TriviaQA 的影响评分四张 L40 约二至三小时，折约 8–12 GPU-hours。峰值显存和费用未披露。公开实现给出 GP 拟合和 LoRA 配比接口。

![跨四组下游任务的十轮反馈](assets/duet-fig4.png)

图 4-2（原 Fig. 4，物理第 9 页）。横轴是迭代，纵轴是任务表现，较高更好。第一列评测域仍在训练池，后三列带下划线的域从池中移除。绿色曲线通常随反馈抬升。Uniform、LESS、DoReMi 等无反馈基线取重复运行中最好值。运行预算还要计入热启动和域内评分。移除域内选样的消融和不同 $`k`$ 比较测试了两层设计。反复试同一评测可能适配该反馈，迁移仍需独立检验。

<a name="paper-repeat"></a>
<a name="user-content-paper-repeat"></a>

## 5. 让小预算实验匹配正式训练的语料重复次数

[正式论文](https://aclanthology.org/2026.emnlp-main.1713/) · [EMNLP 官方节目](https://2026.emnlp.org/program/) · [作者代码](https://github.com/kevinzhou497/data-mixing-language-models)

若小语料只读有限遍，多给一些同域内容可能有用。大预算里同一比例会反复读同样内容，边际收益会变。让 $`T^*`$ 是目标 token 数，$`n_i`$ 是原始第 $`i`$ 个受限域的 token 数，$`m_i`$ 是其训练比例。其平均重复是分给该域的 token 总数除以可用 token。缩小训练和受限语料为同一倍数，两倍数约去。网页抓取语料足够大时只需按原分布取样。

```math
R_i=\frac{T^*m_i}{n_i},\qquad
R_i'=\frac{(T^*/S)m_i}{n_i/S}=R_i.
```

$`S`$ 为预算缩小倍数。手算正式训练 1,600 万 token，高质量占 25%，原池 100 万，平均四遍。按十六分之一缩到 100 万 token 训练，同时只留 6.25 万 token，仍是四遍。若只缩训练，平均四分之一遍。作者实际按文档抽取，文长不等会让分母有偏差。

```text
固定模型大小与目标总 token 预算
对各个受限域按相同比例取文档子集
用较短的等比例训练预算扫配比，记录持出交叉熵
按较少训练尺度的最优配比近似目标尺度
```

论文从头训练修改的 NanoGPT，沿用 Muon 和旋转位置编码，规模 30M、124M、345M、757M、1.17B。WikiText 或 PubMed 文本与 FineWeb-10BT 混合，另测三源。扫比例步幅 0.05。30M 至 757M 用 80GB A100，1.17B 又用 141GB H200，每次固定两个数据并行工作进程。最小 WikiText 代理约 232M token，目标 3.74B。没有偏好奖励，训练目标和持出度量均为交叉熵。总步数随批量和预算不同，GPU-hours、显存峰值及实际费用未统一披露。代码提供文档子采样和训练入口。

![配比与验证损失在不同预算下的关系](assets/repeat-fig2.png)

图 5-1（原 Fig. 2，物理第 5 页）。横轴为 FineWeb 占比，纵轴为持出损失。757M、WikiText 设定下，虚线直接变训练预算，实线同时缩受限语料。比较各条曲线的最低点横向漂移，纵向绝对损失仍受训练量影响。

![各模型规模下的配比预测误差](assets/repeat-table1.png)

图 5-2（原 Table 1，物理第 6 页）。两源时误差是预测与最优的 FineWeb 比例绝对差。同一列数是用多少个训练预算做预测。1.17B WikiText、单代理时从 0.850 到 0.100；30M WikiText 同口径却从 0.250 到 0.550。三源试验在 757M 需要两条代理尺度来限制搜索空间。方法依赖缩小语料后仍保留源内多样性，结论覆盖有限模型与训练分布。

## 基础材料

多模态解码和偏好训练的背景见 [Transformer 入门](https://jalammar.github.io/illustrated-transformer/) · [DPO 原论文](https://arxiv.org/abs/2305.18290) · [BoTorch 教程](https://botorch.org/docs/tutorials)。

原图、日程与引文记录见 [核验来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-21/assets/SOURCES.md)，排版见 [全文检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-21/assets/QA.md)。
