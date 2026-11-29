# VLM 论文精读｜2026-11-29

本期收录 5 篇。首发窗口为 2026-10-29 至 2026-11-29，以 arXiv v1 的 UTC 日期核验，按全仓历史去重。本期由本机补位。原文实验、本文教学推导和未披露项分开标明。

## 论文速读

### 1. ModalSearcher｜学会主动搜出下一张图

有些检索题的关键图片藏在中间环节，题目也不会说该用图片搜索。作者先把百科实体和图像连成多跳关系图，分开验证文本链接、以文搜图和图片中的实体。从路径末端向前改写问题，藏起中间答案和图片名，迫使代理自己判断缺少什么证据。

先让专家使用真实搜索工具示范，再让 8B 模型自己试多条路线，按最终答案和调用格式训练。推理中它可在文字搜索、以文搜图、局部图反搜和读网页之间选择。[读精读](#paper-search)

### 2. CaptionOPD｜不要问预设答案，让模型描述它看到的东西

问「自行车是什么颜色」会暗示图里有自行车。作者改用不限对象的描述提示，针对同一个框抽取整体描述、细部颜色、读字、材质、计数等多种任务。这些训练题只需图片和框，不需人工问答。

学生先借框说出目标，学习后半段时去掉框，让第一句负责在原图里指代目标。看清局部的教师对比清晰和降质视图，把更有视觉依据的词分布传回学生。[读精读](#paper-caption)

### 3. RecurrentVLM｜把「球在哪」留在内部状态里

猜杯游戏不只要求看懂每次交换，还要不断更新被挡住的球在哪里。作者改造 4B 模型的注意力缓存，让每一组视频帧写回自己处理后的状态，下组继续读它。同时在训练时监督每组帧结束时的球位。

测试只在末尾输出答案，模型不必每次用文字记笔记。训练最长 30 次交换，测试 50 和 100 次仍能追踪；但这种记忆擅长当前状态，回想久以前的画面反而可能变弱。[读精读](#paper-shell)

### 4. Teaching Time｜让视频检索分清「盖上」和「打开」

正放和倒放共享全部画面，许多检索模型给两者几乎相同的向量。作者把视频和倒放版本成对训练，让每种动作的查询都优先匹配自己的方向，又用基座的输出向量牵住样本，尽量保住普通场景检索。

微调主要放在模型合并跨帧信息的中层，部署仍是一段视频一个向量。适合习惯用向量库、又想让索引能区分动作方向的人。[读精读](#paper-time)

### 5. OmniMeld｜四个专项老师教一个 3B 音画学生

老师都看了完整音画时，普通蒸馏只知道候选词的概率，不知道它是靠声音、画面还是两者联合才变得合理。作者先让四个老师分工，再对同一个词做完整输入、只听、只看和无媒体的对照。

老师依据这些变化给候选词之间的误差定价。有类似音画来源的词较容易交换得分，依据不同的词纠错更重。额外视图只在训练时用，3B 学生上线只看完整音画。[读精读](#paper-omni)

## 技术精读

<a name="paper-search"></a>
### 1. ModalSearcher｜用交错图造训练题，再用真实网页训练搜索动作

Zhihan Yin 等，2026-11-04。Qwen3-VL-8B，专家示范为 GPT-5.4。原文、代码、数据集和两个训练阶段的权重均有入口。

[arXiv 记录](https://arxiv.org/abs/2611.06131) · [原文 v1](https://arxiv.org/pdf/2611.06131v1) · [作者仓库及模型](https://github.com/Hans-M-Yin/ModalSearcher)

#### 数据构造｜让中间图变成可以检索的证据

若每个训练问题都给一张图或显式命令「搜索图片」，模型容易学到固定套路。ModalSearch-Pipeline 把百科实体页做文本节点，把图片、描述、来源上下文做图节点。文本到文本边从百科链接候选里排除弱关系或非实体。文本到图边要通过可检索性验证：用描述搜回的多个结果若指同一内容，才建立边。图到文本边通过图像中的实体识别与百科正文、图片确认。模糊图仍可作为初始输入，不能作为训练目标中必须被某描述稳定搜出的节点。

随机游走选深度、模态路径，并限制重复边、环和过早泄露后来实体。把中间「文→图→文」在题面叙述成场景或事件关系，保留原图作为参考证据。从终点提出问答，再逐跳逆向用前驱线索替换显名，其中起点可给图，其余图隐藏。这样题目不直接规定工具。原文也承认，隐去图片名称不能证明不存在文本捷径。

![图文知识图谱、路径采样和问题合成原图](assets/search-pipeline.png)

图源：[原论文 Figure 2，第 4 页](https://arxiv.org/pdf/2611.06131v1#page=4)。上部区分文本、图像节点及三个有类型的边；下部展示路径约束和往回写问题。这个离线图提供题和参考路径，真正的训练/测试检索走开放网页。作者用独立种子构造 20,035 节点的评测图，900 道候选经专家审查保留 300 题，其中 100 道初始图已给、200 道需要找新图。

#### 训练目标｜多条搜索路线互作参照

SFT 用 13.5K 管线生成题、FVQA 1.3K 和 LiveVQA 1.2K，约 16K。专家在离线拿到问题、真实答案和参考路径，再走目标代理同样的工具接口，过滤答错、调用失败或证据不足的轨迹。学生学习专家的文本和调用动作，工具观测作为上下文。SFT 全参，视觉塔和投影未冻，ZeRO-3、bf16、有效 batch 256、学习率 2e−5、4 epochs。之后在额外 5.8K 题上做 RLOO，4 epochs，prompt batch 96，每题 6 条回应。论文附录披露了 worker、推理并发和 rollout 参数，未给可换算全管线 GPU 小时的墙钟或卡型号。搜索结果组内缓存实际命中 18–22%，也减少同组路线遇到的网络随机性。

$`\tau_i`$ 是第 $`i`$ 条完整轨迹，$`r_{\rm acc}`$ 是最终答案判对的 0/1，$`r_{\rm fmt}`$ 是工具调用均符合协议的 0/1。$`K`$ 是同题轨迹数，$`b_i`$ 是排除当前轨迹后的平均报酬，$`A_i`$ 停止梯度。若因模型格式或参数连续失败而提前结束，奖励覆盖为 .1；工具不稳导致的失败覆盖为 0，仍参加组内计算。

```math
\begin{aligned}
r_i &= .9\,r_{\rm acc}(\tau_i)+.1\,r_{\rm fmt}(\tau_i),\\
b_i&=\frac{1}{K-1}\sum_{j\ne i}r_j,\qquad A_i=r_i-b_i,\\
\mathcal L_{\rm RLOO}
&=-\frac{\sum_i\sum_t m_{it} A_i\log\pi_\theta(y_{it}\mid h_{it})}
{\sum_i\sum_t m_{it}}.
\end{aligned}
```

$`h_{it}`$ 是问题与此前的推理、调用与工具返回，$`y_{it}`$ 是需训练的当前位置输出词，$`m_{it}=1`$ 标记模型生成内容，提示、工具结果、padding 为 0。教学推导：给定题目及固定可比的候选分布，若留一基线独立于当前轨迹，则基线乘该轨迹 score function 的期望为零，因为对离散轨迹 $`\sum_\tau\pi_\theta(\tau)\nabla_\theta\log\pi_\theta(\tau)=\nabla_\theta1=0`$。另外 $`A_i=K(r_i-\bar r)/(K-1)`$；RLOO 相对组均值放大固定倍数，不用组标准差。实际组内共享工具缓存，工具结果及 token 级归一化会改变理想分析的条件。

手算三条轨迹奖励 1、.1、0，则留一基线 .05、.50、.55，优势 .95、−.40、−.55。假设第三条只有工具服务出错，其负优势仍会压低已生成动作；记录失败归因才能知道系统在学什么。全 batch 按 token 数归一化意味着同优势轨迹更长就有更多梯度项。如果想控制反复试搜带来的成本，先测 token 和工具预算，本文未假定显式按工具次数计负奖励。

```text
construct typed evidence paths and write questions backward from answers
collect and filter live expert demonstrations for full-parameter SFT
for each RL question:
    rollout six trajectories with shared search-result cache
    run text search, text-to-image, region reverse search, or read_url when chosen
    score final answer and tool format; attribute repeated errors
    subtract leave-one-out reward and update on generated tokens only
```

#### 实验｜把搜图次数、证据命中和答题准确率分开

![五个知识密集问答和搜索集合的原始表](assets/search-results.png)

图源：[原论文 Table 1，第 7 页](https://arxiv.org/pdf/2611.06131v1#page=7)。同一代理工具流程下，Qwen3-VL-8B 五榜平均 40.7，ModalSearcher-8B 为 57.0，论文用未四舍五入值报告 +16.2 点。MMSearch 52.0→70.3、BrowseComp-VL 31.6→48.1。GPT-5 的 55.9 可说明难度，模型来源、成本和部署条件不同。OpenSearch-VL-8B 50.8 也是有价值的独立训练参考，LiveVQA 仍由它以 71.5 超过本文 69.9。

![独立主动视觉搜索和自建的两种证据条件的原始表](assets/search-transfer.png)

图源：[原论文 Table 2，第 8 页](https://arxiv.org/pdf/2611.06131v1#page=8)。VisBrowse 13.6→33.4，BrowseComp-V3 5.5→21.3；自建集合中 Input-only 9.6→62.6，Search-required 15.5→37.4。尤其要把自建部分与两个外部分布并看。网页随时间变化，有真实工具返回和直接推理的基线不可混为同一条件。

![搜索工具使用比例和去掉工具的干预原图](assets/search-tools.png)

图源：[原论文 Figure 3，第 9 页](https://arxiv.org/pdf/2611.06131v1#page=9)。左侧比例须与各柱原始调用数一起读，右侧是保留或移除视觉工具后的准确率。在 200 道需要新图的题里，Table 4 的文本搜图覆盖 19.1%→73.6%，重复调用 70.8%→51.6%；这里 coverage 指参考目标节点被搜索，不保证返回图像正确。

![基础模型、SFT、SFT 加 RL 及训练曲线原图](assets/search-training.png)

图源：[原论文 Table 5 与 Figure 4，第 10 页](https://arxiv.org/pdf/2611.06131v1#page=10)。四个子集平均 27.7→44.4→49.4。右图分别显示 RL 准确率和超过回合上限的比例，短期波动不能解释成单调增益。Table 3 的同量图文路径对比、Table 4 的目标对齐和该分阶段结果回答不同的因果问题。

作者公开 SFT-only 与最终模型、数据、评测与训练入口。复现先固定可回放的查询与返回样本，对解析失败和真实网络错误分别记数；再换实时服务重复计成本、回合数、目标覆盖和证据支持。文本与图像链接的弱标注及结果排名随时间漂移。未核验单独作者博客。[作者发布](https://github.com/Hans-M-Yin/ModalSearcher) · [数据](https://huggingface.co/datasets/hansQAQ/ModalSearch-21K-Full) · [RLOO 官方教程](https://huggingface.co/docs/trl/rloo_trainer) · [方向论文 MMSearch-R1](https://arxiv.org/abs/2506.20670)

<a name="paper-caption"></a>
### 2. CaptionOPD｜把框交给第一句，再蒸馏视觉证据

2026-11-24。Qwen3.5-4B 与 9B。依赖图和区域框，保留 Vision-OPD-6K 的 6,241 对，舍去其中的问答。原文给了计划开源地址，本期 GitHub 读取返回 404，训练仓库与权重尚无法核验。

[arXiv 记录](https://arxiv.org/abs/2611.32463) · [原文 v1](https://arxiv.org/pdf/2611.32463v1) · [论文列出的代码地址](https://github.com/inclusionAI/CaptionOPD)

#### 同一张图生成不同观察任务

一条精细视觉问答通常只验证一个细节，题面甚至告诉模型该物体存在。作者提出一个通用描写模板和十个聚焦模板，覆盖小部件颜色、附着物、分类、OCR、数量、材料、纹理、状态与空间布局等。按框面积占整图比例等分成小、中、大三组，分别给 1、2、3 条通用描述；余下无放回取不同聚焦模板，合计每框 8 个 rollout。6,241×8=49,928 个训练实例。通用描述独立采样，聚焦提示仍要求框内定位。

![传统定制问答和 CaptionOPD 多方面提示与分配原图](assets/caption-prompts.png)

图源：[原论文 Figure 1，第 2 页](https://arxiv.org/pdf/2611.32463v1#page=2)。左边同题反复采样，右边同框按大小分配通用与聚焦提示。统一的是 rollout 预算，监督 token 数仍受回答长度和掩码影响。

通用分支先拿带框原图采样。计算损失时重用整段文本，中途不重生成；拿掉学生的框和指框指令。第一句作为文本锚点且无该句直接损失，从第二句开始用清晰局部教师监督。审阅 Appendix D 的句界条件，标点后有空白才算句尾，并处理首句显式提框的情况。聚焦问句未必有可作锚点的第一句，直接保留带框的学生视图，监督有效输出。

![Caption Handoff 的采样、普通蒸馏和移除框后三路原图](assets/caption-handoff.png)

图源：[原论文 Figure 2，第 5 页](https://arxiv.org/pdf/2611.32463v1#page=5)。灰块是只作前缀的首句。看两张下图的区别，学生改为原图和通用说明，教师清晰裁图和框提示仍在。两者比较同一采样前缀，有可比的下一词条件。测试时模型用题目语义在干净原图找目标，不需要先输出训练所用锚句。

#### 分布投影、重建和词元掩码

用 $`p^S_t,p^T_t,p^-_t`$ 分别表示学生、清晰裁图教师、降质裁图教师在同一前缀的词分布。支持集由学生 top-K 加尾桶组成。中心化 $`\phi(p)_k=\log(p_k+\epsilon)-{\rm mean}_j\log(p_j+\epsilon)`$，用 $`\epsilon`$ 避免取零对数，也从向量减掉无意义的整体 logit 平移。$`r_t`$ 指教师和学生之差，$`u_t`$ 指教师还原细节后的变化。取非负投影系数 $`\beta_t`$ 和范数预算 $`B_t`$。

```math
\begin{aligned}
r_t&=\phi(p^T_t)-\phi(p^S_t),\quad
u_t=\phi(p^T_t)-\phi(p^-_t),\\
\beta_t&=\frac{\max(0,r_t^\top u_t)}{\|u_t\|_2^2+\zeta},
\qquad B_t=\|\beta_t u_t\|_2 .
\end{aligned}
```

教学推导：拟合 $`r_t\approx b u_t`$，解带 $`\zeta b^2`$ 的平方误差，对 $`b`$ 求导为零，再投影至 $`b\ge0`$ 就是上式。真实论文接着把 $`u_t`$ 分成正部 $`u_t^+`$ 和保留负号的 $`u_t^-`$。各自与 $`r_t`$ 的正内积作为支持和反驳大小，除以两者之和加 $`\epsilon`$。仅正部权重 $`\omega_+`$ 有上限 $`\tau_+`$，余量不转给负部。用单位范数方向合成 $`\delta_t`$，再限制每坐标最大调整 $`c`$。

```math
\begin{aligned}
\delta_t &= B_t\left(
\omega_+\frac{u_t^+}{\|u_t^+\|_2+\epsilon}
+\omega_-\frac{u_t^-}{\|u_t^-\|_2+\epsilon}\right),\\
\hat p_t&=\mathrm{softmax}\big(\phi(p^S_t)+\mathrm{clip}(\delta_t,-c,c)\big),\\
a_t&=\mathrm{clip}\!\left(1-\frac{\|\delta_t\|_2}{\|r_t\|_2+\epsilon},0,1\right),\\
\ell_t&=\mathrm{JS}({\rm sg}(\hat p_t),p^S_t)
+\lambda\,{\rm sg}(a_t)\,\mathrm{JS}({\rm sg}(p^T_t),p^S_t).
\end{aligned}
```

$`\mathrm{JS}(p,q)`$ 是两分布到中间分布的 KL 平均，$`\lambda`$ 是弱教师正则，$`{\rm sg}`$ 为停止梯度。$`a_t`$ 用裁剪前的位移长度决定，方向证据薄弱时给予未重建教师一些权重。教学算例：$`r=(1,-1)`$、$`u=(.5,-.5)`$，忽略小量时 $`\beta=2`$、$`B=\sqrt2`$。正负都对齐、各分 .5，假设正部上限未起作用，则 $`\delta\approx(.707,-.707)`$；若 $`r=(-1,1)`$ 则 $`B=0`$，重建目标等同原学生，仅弱正则可产生直接更新。由此遮挡强度和参照分布会直接改变监督幅度。

最后 $`m_{it}=0`$ 判定通用首句与无效位置，$`m_{it}=1`$ 判定其余有效词。全 batch 统计损失而非逐回答等权。$`\theta`$ 为学生，$`\bar\theta`$ 为教师，$`\mu`$ 控制 EMA。无额外正确性奖励。

```math
\mathcal L=\frac{\sum_{i,t}m_{it}\ell_{it}}{\sum_{i,t}m_{it}},
\qquad \bar\theta\leftarrow(1-\mu)\bar\theta+\mu\theta .
```

```text
sample eight caption responses from the student with a boxed image
reuse each response with matching next-token prefixes
for general captions remove box and instruction; mask the first sentence
for focused captions keep the box and train every valid response token
score clean and degraded crops with the EMA teacher, reconstruct the target
backpropagate the two JS terms, then update the moving-average teacher
```

#### 训练、实验与失效场景

论文训练两骨干全参 1 epoch，学习率 2e−6、global batch 768，同权重初始化教师和学生。主比较各法都在同一 Vision-OPD-6K 和每区 8 条 rollout 下训练，带问答基线仍用原问题。硬件、峰值和 GPU 小时未在主设置中给出，不能从训练样本数估算真实成本。

![CaptionOPD 与五种蒸馏基线在八个细粒度基准上的原始结果](assets/caption-results.png)

图源：[原论文 Table 2，第 7 页](https://arxiv.org/pdf/2611.32463v1#page=7)。8 项不加权平均，4B 基座 59.69、Vision-OPD 64.19、VAD 66.40、CaptionOPD 67.30。9B 基座 61.09，Vision-OPD 68.78、VAD 69.50、完整 71.58。4B V*Bench 完整法 87.96，低于 VAD 93.19，说明平均提升不代表每类视觉能力都受益。关闭 thinking，贪心最长 4,096 token；需要裁判的题统一同一裁判。

![错误前提案例与 Caption Handoff 和面积分配开关的原始消融](assets/caption-ablate.png)

图源：[原论文 Figure 3 与 Table 4，第 9 页](https://arxiv.org/pdf/2611.32463v1#page=9)。案例比较问不存在目标时是否顺从，只有定性诊断。9B 使用均匀分配时，加 handoff 将平均从 69.51 提到 70.93，完整面积分配为 71.58。Appendix A 的扩展实验加入 SA-1B，扩大至 24K 框图对，250 步时 ZoomGainBench 与 ZoomBench 两榜均值 66.06，对 6K 训练 63.54；步数、语料均变动，不能当单变量公平对照。

复现优先检测第一句是否真能消除歧义、退化裁图是否删掉文字且未改问题语义，以及尾桶概率守恒。相似物体重叠时，文字锚可能仍定位错误。缺框的原始数据也需要可靠区域来源。作者博客未核验。[Vision-OPD 作者实现](https://github.com/VisionOPD/Vision-OPD) · [Hugging Face 视觉语言入门](https://huggingface.co/blog/vlms) · [GKD 论文](https://arxiv.org/abs/2306.13649)


<a name="paper-shell"></a>
### 3. RecurrentVLM｜让注意力层按帧组写回自己的输出

2026-11-18，Qwen3.5-4B。任务是遮挡期间按运动更新隐变量，例如看着三个倒扣杯子交换，最后找出球的位置。只看单帧无法定位球，当前状态取决于此前运动。作者从注意力缓存改起，用帧组监督把这一操作教给小模型。

[arXiv 记录](https://arxiv.org/abs/2611.25210) · [原文 v1](https://arxiv.org/pdf/2611.25210v1)

#### 为什么普通缓存不容易连做几十次状态更新

标准层存自己**输入**的键值。后帧可以注意早帧，但同一层的查询读不到上一帧经过该层计算后的新状态；依靠更深层逐步组合，交换次数增加会遇到模型深度约束。论文提出让同一个注意力层在帧组结束后，把自己处理过的输出重新投影为键和值，给下一组读取。Qwen3.5-4B 的语言模块有 24 个 Gated DeltaNet 层和 8 个注意力层，修改后者。VET 视频两相邻帧合一组，8 fps 时约 .25 秒；MET 一张交换图成一组。组内并行，组与组依时间递推。

![标准缓存与帧组输出回写的 RecurrentVLM 原始结构](assets/shell-recurrence.png)

图源：[原论文 Figure 2，第 3 页](https://arxiv.org/pdf/2611.25210v1#page=3)。上图缓存浅棕输入，下图蓝色输出被投影回历史 KV，右侧蓝色块显示未来组才看此前组的更新。区域里的标准注意力仍保留原本掩码和位置处理。

设 $`G_s`$ 是第 $`s`$ 组，$`x_j`$ 是某层的词元输入，$`z_j`$ 是经过注意力、MLP 和残差的层输出，横线表示归一化，$`W_K,W_V`$ 是同一层原有投影，$`j`$ 为组内词元索引。$`f_\ell`$ 包括本层既有计算与被替换的过去键值，$`\ell`$ 是注意力层号。位置编码继续用 $`j`$ 的原位置。

```math
\begin{aligned}
k_j &= W_K\bar x_j,\quad v_j=W_V\bar x_j,\\
\tilde k_j &= W_K\bar z_j,\quad \tilde v_j=W_V\bar z_j,
\quad j\in G_s,\\
z^{(\ell)}_{G_t}
&=f_\ell\big(x^{(\ell)}_{G_t},z^{(\ell)}_{G_1},\ldots,z^{(\ell)}_{G_{t-1}}\big).
\end{aligned}
```

上式最后一行把复用 KV 看作对过往同层状态的依赖，程序实际不需要重新计算全部历史输出。课堂例子：球在杯位 1，先交换位置 1↔3，再交换 2↔3，答案是 2。用 $`s_t=P_t s_{t-1}`$ 表示 one-hot 状态和置换矩阵，那么两次的结果是 $`P_2P_1s_0`$。作者的结构不手写置换，需从视频判断运动，并学习类似的「上一状态加本组变化」。对 50 次或 100 次而言，重复同一规则比把每次变化硬塞进不同深层更有机会外推。论文的探针和状态移植支持这一解读，不能据此断言学到了显式排列矩阵。

#### 辅助监督与截断反传

训练时每个帧组最后的视觉终止 token 预测该时刻球位 $`s_t`$；读完视频和问题 $`q`$ 预测最终答案 $`a`$。$`G_{\le t}`$ 指截至本组的观测，$`T`$ 为总组数。论文将这两种负对数似然相加，在最终测试只生成一个答案词，不向提示或状态回填训练标注。

```math
\mathcal L=-\log\pi_\theta(a\mid G_{\le T},q)
-\sum_{t=1}^{T}\log\pi_\theta(s_t\mid G_{\le t}).
```

即联合监督事件在给定各自因果上下文下概率乘积的负对数。若两个帧组标签概率 .7、.6，最终标签 .8，三项合计 $`-\log(.7\cdot.6\cdot.8)\approx1.091`$。强化学习奖励不参与。历史 KV 前向可以贯穿完整序列，但跨 8 组后停止反传；这是截断反传窗口，并非每 8 组丢掉缓存。拿掉逐帧辅助损失和拿掉历史缓存是两个不同对照。

训练混合为 VET 生成器杯子 .35、卡片 .15、MET .50。VET 训练 1–8 次交换，MET 1–30 次，均匀抽交换数且不用测试视频。LoRA rank 16、学习率 1e−4 余弦退火，四张 RTX A5000 每步 4 个视频，模型训练 2,500 步；无递推 SFT 对照反而训 5,000 步，输入和监督一致。公开论文有成本比和推理实测，未列出整个训练的墙钟或 GPU 小时。

```text
for each frame group and attention layer:
    read standard KV inside the group and output-derived KV for earlier groups
    run the regular attention and feed-forward block
    write normalized group outputs back into the history using the original projections
    supervise the visual-end position with the current latent ball position
stop training gradients across the eight-group boundary but retain forward state
at inference answer only after the question
```

#### 长度外推、消融和真实视频代价

![猜杯、猜卡、MET 和超训练长度结果原表](assets/shell-results.png)

图源：[原论文 Table 1，第 4 页](https://arxiv.org/pdf/2611.25210v1#page=4)。匹配基座 SFT 与 RecurrentVLM 都在短 VET 杯子和卡片达到 100%，区分度在 MET 91.6→99.6、Cup×16 37.0→91.0、Shell×50 38.0→99.0。两个模型都只出 1 个答案 token。工具代理与高思考预算的闭源参考有不同机制和 token 成本。

![训练过程突变及 30 至 100 次交换的外推原图](assets/shell-length.png)

图源：[原论文 Figure 4，第 5 页](https://arxiv.org/pdf/2611.25210v1#page=5)。前三格横轴为训练步数，分别看 loss、训练集和 50 次交换测试；末格横轴才是交换次数。训练最长 30，测试 30、50、100 次为 98%、99%、84%。一次拟合跃迁与状态探针同步出现，但作者的更深入分析指出，部分更新规则在准确率跃升前已经存在，不能把曲线转折解释成规则凭空出现。

![帧级监督、递推缓存和历史窗的消融原表](assets/shell-ablate.png)

图源：[原论文 Table 4，第 7 页](https://arxiv.org/pdf/2611.25210v1#page=7)。消融都在 2,500 步版本。Shell×50 99.0，训练去掉逐帧监督为 32.0，推理关缓存为 30.0，只留 8 组历史为 91.0，只留 4 组为 55.0。不同开关干预阶段不同，8 组推理裁剪也不同于 8 组训练梯度截断。

Perception Test 整体从同样微调的 78.5 到 76.7，动作结束状态有所增益，事件先后下降 7.7 点。单 A5000 的 8 fps、1,026 帧样本，延迟从 10.6 到 18.4 s；这个缓存仍可随帧增大，不能把计算改造当作固定内存 RNN。研究重点是可监督的离散状态、合成轨迹和短输入输出，开放场景长期记忆仍待验证。未核验作者单独博客或官方训练实现。复现可先把两帧时序 patch、滚动 RoPE 和视频末尾查询单独做因果掩码测试，并保持监督一致后对比短窗与全窗。[条件、结果与成本](https://arxiv.org/pdf/2611.25210v1#page=8) · [Hugging Face KV cache 基础](https://huggingface.co/docs/transformers/en/kv_cache) · [VET-Bench 作者项目](https://vetbench.github.io/)

<a name="paper-time"></a>
### 4. Teaching Time Without Losing General Retrieval｜正倒序方向与基座向量一起监督

Toya Oyama、Rainer Lienhart、Shin’ichi Satoh，2026-11-24。Qwen3-VL-Embedding-8B 和 InternVL2-8B-RA。任务是训练单向量视频检索，在同图库里正确区分「打开」与「盖上」这种相反动作。

[arXiv 记录](https://arxiv.org/abs/2611.32971) · [原文 v1](https://arxiv.org/pdf/2611.32971v1)

#### 诊断｜图库看到同样画面，却把时间当背景

正倒序视频的帧集合相同，作者测 RTime 上基座正倒视频嵌入平均余弦达 .95；查询文字相反动词已经可辨。对层间输出训探针及在指定层屏蔽跨帧注意力，观察到时间信息常在 Qwen 中层到后中层增强，再到最终输出下降。从 L12 屏蔽跨帧时 CiA-SSv2 Chiral 下降 10.6 点，从 L24 关闭只变最多 .5 点，支持在融合帧的中部插 LoRA。图像外观和动作方向不是同一评价轴。

![同帧倒序示例以及时间敏感和常规检索的原始前沿图](assets/time-frontier.png)

图源：[原论文 Figure 1，第 1 页](https://arxiv.org/pdf/2611.32971v1#page=1)。右列上例把同一手部动作逐帧逆序，查询需要换动词。下图横轴是六个常规集平均 R@1，纵轴为五项时序得分平均。较高才代表较强时序检索，右移才是保住普通检索，两轴单位取法不同。TARA 原训练复现和 TARA 加 keep 是两点，不能把其连线当单模型演化的验证过程。

#### 两个额外目标怎么用

$`x_v,x_t`$ 为编码输出，$`f,g`$ 是视觉/文本低秩残差输出头；对视觉举例 $`f(x_v)=\mathrm{norm}(x_v+x_vU_vV_v)`$，$`U,V`$ 是 rank 256 分解矩阵，norm 是 L2 单位化。基座视频向量 $`x_v^0`$ 由冻结分支缓存，文本分支无 LoRA，基座输出即 $`x_t`$。正倒序训练样本都有 keep 约束。用 $`\tilde x_v,\tilde x_t`$ 表示倒序视频和反动作查询，$`s(v,t)=\cos(f(v),g(t))`$。

```math
\begin{aligned}
\mathcal L_{\rm keep}
&=[1-\cos(f(x_v),x_v^0)]+[1-\cos(g(x_t),x_t)],\\
m&=s(x_v,x_t)-s(\tilde x_v,x_t),\\
\tilde m&=s(\tilde x_v,\tilde x_t)-s(x_v,\tilde x_t),\\
\mathcal L_{\rm pm}
&=\tfrac12\big[\mathrm{softplus}(-m/\tau)+
\mathrm{softplus}(-\tilde m/\tau)\big].
\end{aligned}
```

$`m,\tilde m`$ 因对应查询相同而能直接表示排序间隔。$`\tau`$ 为温度，$`\mathrm{softplus}(z)=\log(1+e^z)`$ 给负间隔更强修正。若正查询对真和假是 .64、.54，倒序查询对真和假是 .62、.68，则两间隔 .10、−.06，教学设 $`\tau=.1`$，两损失约 .313、1.037，平均 .675。只练正方向就会漏掉第二种错误。单位向量空间中把两间隔相加，会得到方向内积，下式中的 $`d_v,d_t`$ 分别为正倒视频及正反文本的向量差。

```math
\begin{aligned}
m+\tilde m
&=\langle f(x_v)-f(\tilde x_v),g(x_t)-g(\tilde x_t)\rangle
 =\langle d_v,d_t\rangle,\\
\mathcal L_{\rm diff}&=1-\cos(d_v,d_t),\\
\mathcal L&=\mathcal L_{\rm nce}+w_t\mathcal L_{\rm template}
+\lambda\mathcal L_{\rm margin}+\beta\mathcal L_{\rm keep}
+w_p\mathcal L_{\rm pair}.
\end{aligned}
```

这是为什么 pair-margin 能在不显式单位化方向的情况下推动对齐，diff 是特意比较方向的消融。第一项 InfoNCE 在 batch 中区分匹配查询与其他候选；第二项用同 SSv2 模板的多条视频作正例；第三项对时序难反例做 softplus margin。$`w_t=\lambda=1,\beta=10`$，主结果 $`\mathcal L_{\rm pair}=\mathcal L_{\rm pm}`$，Qwen $`w_p=3`$、InternVL 为 5，diff 版本为 1。损失来自视频文本配对和冻结输出，没有 RL 奖励。只有 RTime 同时给正反方向描述，因此显式 pair loss 在该子集用。

![中层 LoRA、正倒两路配对和冻结输出约束的原图](assets/time-method.png)

图源：[原论文 Figure 4，第 5 页](https://arxiv.org/pdf/2611.32971v1#page=5)。蓝/橙轨迹代表两种输入，绿虚线把视频向量牵回空心基座位置，紫线强调正倒排序。右图为表示空间示意，实际提升应看后面的独立评估。

数据为一轮 23,955 条源视频，SSv2 8,550、RTime 6,555、MSR-VTT 8,850。每个 batch 64 条源视频，加逆序和乱序平均约 146 视频、82 查询。Qwen 的 12–23 层、InternVL 的 8–19 层做 rank 32 LoRA，仅改注意力 Q/K/V/O。Qwen LoRA 约 10.2M，加输出头 4.2M；LoRA 相对 6.9B 主干可训参数约 .15%，不能把两只头也算在这 .15% 里。AdamW，LoRA 学习率 1e−4、输出头 1e−3、全参版 2e−5。

```text
retain the base output vector of each sampled clip
build a regular retrieval batch plus reversed and shuffled clips
encode video with middle-layer LoRA and text with the frozen backbone
use paired RTime captions to score positive and reversed order in both directions
apply the keep loss on each available base anchor and optimize the weighted loss
index one normalized embedding per clip and retrieve by cosine similarity
```

#### 实验｜区别小的排名变化和真正的时间辨别

![单向量 16 帧检索在两个 8B 骨干上的对比原表](assets/time-results.png)

图源：[原论文 Table 1，第 6 页](https://arxiv.org/pdf/2611.32971v1#page=6)。三种训练种子，同一段 16 帧。Qwen 常规 R@1 六项平均维持 58.4，RTime Hard 55.5→63.2，Binary 62.8→72.0。未见 CiA-Charades/EPIC 的 Chiral 分别增加 10.7、12.6 点，CiA 用 mAP，不要当 R@1。无 pair 仍可保住常规 58.4，但 RTime Hard 58.6。常规五个非训练榜的配对差 −.02，95% 区间 [−.52,.48]，和「证明完全无损」有差别。普通开放库效果也取决于长视频采帧，因为 16 帧可能错过部分事件。

![keep、pair、低学习率与权重衰减对照的原始消融表](assets/time-ablate.png)

图源：[原论文 Table 3，第 7 页](https://arxiv.org/pdf/2611.32971v1#page=7)。较小权重位移未必维持输出结构。作者比较降低学习率和 L2-SP，又在 TARA 的复现上用文本 keep，把常规 44.8 拉到 57.8。单模型和集合模型分开报，部分 wider gallery 下 Charades Static 仍下降，Vinoground 严格成组指标低于随机线。这些结果限制了「通用时间理解」的表述。

在同型单张 A100 80GB 上，Qwen LoRA 约 5.5 h、峰值 64 GiB，所有评测 1.9–2.3 h；全解码层训练 14.4 h、GPU 峰值 38 GiB，但用 CPU offload 77.6 GiB 与额外 checkpoint，不能从峰值反推更高效。本期未核验作者完整实现、权重或独立博客。可用原文附录固定正倒图库、模型帧序、同域/外域数据，再分记各类别方向召回和常规邻域漂移。[原文实现附录](https://arxiv.org/pdf/2611.32971v1#page=11) · [Qwen3-VL-Embedding 作者仓库](https://github.com/QwenLM/Qwen3-VL-Embedding) · [LoRA 原论文](https://arxiv.org/abs/2106.09685)


<a name="paper-omni"></a>
### 5. OmniMeld｜按音画响应给蒸馏误差定价

2026-11-25。四位 Qwen2.5-Omni-7B 领域老师，最终一个 3B 学生。与大规模全模态预训练不同，本篇可在同一 3B 起点分开测 SFT、普通 OPD 和带模态响应的最优传输。

[arXiv 记录](https://arxiv.org/abs/2611.33861) · [原文 v1](https://arxiv.org/pdf/2611.33861v1)

#### 教师分域与证据可回溯的数据

四个老师分别处理定位与对应、时间动态与事件结构、因果与推断、上下文与整体理解。各从 Qwen2.5-Omni-7B 出发做所长领域约 5K 条 SFT；同一任务按域选一位教师，冻结后给学生出目标分布，并非四老师做 logit 平均。学生基座 Qwen2.5-Omni-3B 用 2K 例 SFT 预热，然后用 3,840 例 OPD。两份学生子集来自同一个构造集合，若复跑需要检查两子集、老师集合和评测内容的重合，不能推断来自独立域或完全无泄漏。

![OmniMeld 四教师和模态响应成本计算原图](assets/omni-flow.png)

图源：[原论文 Figure 1，第 2 页](https://arxiv.org/pdf/2611.33861v1#page=2)。左边由多源数据派出四专家，右边只路由一个专家，并给同一学生前缀的四种输入打分。完整音画老师概率是目标，另外三个视图构造匹配成本。后文对照里的 GKD 样本不用三路额外打分。

OmniMeld-20K 汇合 OmniVideo-100K、MiraData、LongVALE、VideoVista、LLaVA-Video。先让音画模型生成按模态标记的可观察证据、推理和答案，独立语言模型核对证据与给定参考回答的叙述一致性。遇到不一致再进行媒体核查，区分证据支持、冲突、无法确认，限制只改小事实，不添加想象观察，最后抽样人审。对于 3B 训练视频，目标 2 fps，上限 144 帧；这使多分钟输入会按较低有效采样率覆盖，间隔短的声画对应可能漏掉。

![OmniMeld 多源筛选、证据复核及示例修正原图](assets/omni-data.png)

图源：[原论文 Figure 3，第 5 页](https://arxiv.org/pdf/2611.33861v1#page=5)。左边方框对应生成、文字一致性核查、媒体复核、受限修正，右边以实际输入及修正回答说明处理。文字一致性通过不代表音画真值正确，媒体核查覆盖范围及其抽样条件仍重要。

#### 公式一｜比较同一词在四个世界下的变化

$`x=(q,a,v)`$ 为问题、音频、视频，$`y_{\lt t}`$ 是学生已经生成的前缀。教师完整输入的 top-K 定义公用词集合，K=64。用学生 logits 和教师完整视图的 log 概率除以 $`\tau=.9`$ 后分别 softmax 为 $`p^S_t,p^T_t`$。以完整输入教师为目标时，基础 GKD 是反向 KL $`\sum_j p^S_{tj}\log(p^S_{tj}/p^T_{tj})`$。该式由学生概率加权，给学生已有的高质量模式更大作用，同时可能忽略学生几乎没覆盖的老师模式。

在用于 OT 的样本，对同一候选如「鼓声」算四个条件的自然 log 概率 $`\ell_j^{AV},\ell_j^A,\ell_j^V,\ell_j^{\varnothing}`$，温度先固定为 1。A 保留音频而黑化图帧，V 禁音频，空视图不输入媒体。问题与输出前缀不变。向量 $`r_j`$ 前两维各取对空视图的增益，第三维扣掉两个单模态支路的增量。若增益可加，第三维为零；非零代表此干预下交互偏差。

```math
\begin{aligned}
r_j &=
\begin{bmatrix}
\ell^A_j-\ell^{\varnothing}_j\\
\ell^V_j-\ell^{\varnothing}_j\\
\ell^{AV}_j-\ell^A_j-\ell^V_j+\ell^{\varnothing}_j
\end{bmatrix},\\
D_{jh}&=\|r_j-r_h\|_2^2,\\
s&=\max\!\left(1,\frac{1}{K(K-1)}\sum_{u\ne v}D_{uv}\right),\\
C_{jh}&=\mathbf 1[j\ne h]+D_{jh}/s.
\end{aligned}
```

$`j,h,u,v`$ 是候选词索引，$`s`$ 是该位置平均异词差下限 1 的尺度，指标项表示换不同词至少有单位成本。同词成本为零，差异大的词再罚。教学算例：某词空/音/图/全的 log 概率 −3、−1.8、−2.8、−1.4，则 $`r=(1.2,.2,.2)`$；另一个词若 $`r'=(.2,1.2,.2)`$，平方差等于 2。假设本位置 $`s=1.5`$，相互运输成本约 2.333。一个音画响应完全相同的不同词成本仍为 1。词义是否接近需要另检，例如否定词和实体词可在退化视图同涨，成本本身不保证可互换。

#### 公式二｜把概率误差当成带成本的质量搬运

$`\Gamma_{jh}`$ 表示从学生候选 $`j`$ 向教师候选 $`h`$ 搬多少概率；所有行和是 $`p^S`$、列和 $`p^T`$。记 $`\Pi(a,b)`$ 为边缘分布是 $`a,b`$ 的非负运输计划集，$`\epsilon=.1`$ 是熵正则。先最小化成本和正则，数值使用 Sinkhorn；再减去两边的自运输去偏。$`B`$ 是 batch、$`L_i`$ 是样本回答的有效长度，$`m_i`$ 是预选 OT 样本指示。

```math
\begin{aligned}
F_\epsilon(a,b;C)&=\min_{\Gamma\in\Pi(a,b)}
\left[\sum_{j,h}\Gamma_{jh}C_{jh}
+\epsilon\sum_{j,h}\Gamma_{jh}(\log\Gamma_{jh}-1)\right],\\
D_\epsilon(a,b;C)&=F_\epsilon(a,b;C)
-\tfrac12 F_\epsilon(a,a;C)-\tfrac12 F_\epsilon(b,b;C),\\
\mathcal L&=\frac{1}{|B|}\sum_i\frac{1}{L_i}\sum_t
\big[(1-m_i)\mathcal L^{\rm GKD}_{it}+m_i D_{\epsilon,it}\big].
\end{aligned}
```

比较两个分布完全相同时，三项精确抵消为零；普通熵正则运输在重合时未必为零。教学算例：学生 $`(.8,.2)`$，教师 $`(.5,.5)`$，去掉熵项作直觉展示，需要从第一词向第二词搬 .3；成本 1 时为 .3，成本 2.333 时约 .7。正文真实损失仍用熵正则和去偏。预选 20% 样本把整个有效输出位置的 reverse-KL 换成 OT，两损失不在同样本叠加。教师分数与成本固定，梯度只回到完整音画的学生。没有另外训练一个 RL 奖励。局限是四路遮挡不是自然数据实验，第三维不是可被解释为现实里的因果交互强度。

```text
fine-tune four 7B specialist teachers on domain-labeled audio-video examples
warm up the 3B student with supervised evidence and answers
sample an answer from the student and route to a frozen domain teacher
freeze the complete-view top-64 vocabulary at every shared prefix
on the selected fifth, score the other three views and compute debiased Sinkhorn
otherwise use reverse KL; update only the complete-view student
```

#### 实验、消融与成本

![OmniMeld 四领域教师和 3B 学生的四榜原始比较表](assets/omni-results.png)

图源：[原论文 Table 1，第 6 页](https://arxiv.org/pdf/2611.33861v1#page=6)。同 3B 基座到学生，DailyOmni 60.1→66.2，OmniVideoBench 31.8→34.7，WorldSense 41.3→43.7，LVOmniBench 32.3→33.1。老师在不同域和题型强，7B Temporal 在 DailyOmni 71.0 高于学生，闭源参考的不同推理设置也不能用于隔离参数效应。看脚注，同一 Qwen2.5-Omni-7B 的 WorldSense 作者复评 42.4、他报 45.4，说明跨报告需留意条件。

![3B 暖启动、普通多教师蒸馏和 OT 的原始消融表](assets/omni-ablate.png)

图源：[原论文 Table 4，第 8 页](https://arxiv.org/pdf/2611.33861v1#page=8)。四榜平均 41.4、SFT 43.4、SFT+MOPD 44.0、加 OT 后 44.4；OT 对 OmniVideoBench 33.6→34.7，而长视频榜保持 33.1。不能把从 41.4 到 44.4 的全部提升归给 OT，也没有主表误差条支撑判断 .4 点是否跨种子稳定。进一步指标 Video-MME（有声音、无字幕）整体 62.2→63.9。对下游最值得补的是同样前向预算下普通 OPD 与 OT 对照，以及去音轨、错时音轨和自然单模态输入的评测。

原文附录使用 ms-swift 的 Megatron 后端。每个老师 SFT 四张 RTX PRO 5000，学生 SFT 八张，蒸馏十二张（四张放老师、八张训学生）；主干学习率分别 1e−5、1e−5、3e−6，global batch 32、20、128。冻结音频和视觉编码器，更新主干及对齐器，采样温度 .9、top-p .9、最长 1,024。账单与峰值显存未披露，OT 会增加教师前向和 Sinkhorn 迭代。未核验作者开源权重、数据或专用训练代码、独立作者博客。[作者论文实现附录](https://arxiv.org/pdf/2611.33861v1#page=12) · [ms-swift](https://github.com/modelscope/ms-swift) · [GKD 原论文](https://arxiv.org/abs/2306.13649) · [Sinkhorn 距离原论文](https://arxiv.org/abs/1306.0895)

## 按问题挑一篇

| 我关心的场景 | 优先读 | 对照 |
| --- | --- | --- |
| 明知缺图却一直搜文字 | [ModalSearcher](#paper-search) | 原始 Figure 3 去工具，Table 5 拆 SFT 和 RL |
| 有框没问答，想做视觉 OPD | [CaptionOPD](#paper-caption) | Figure 2 的框与文本交接，Table 4 同骨干 |
| 开始记得对象，中途遮挡后跟丢 | [RecurrentVLM](#paper-shell) | Figure 4 的 100 次外推，Table 4 窗口与监督 |
| 一个向量要能分正播和反播 | [Teaching Time](#paper-time) | Table 1 常规和时序分开列出 |
| 训练 3B 同时听声和看画 | [OmniMeld](#paper-omni) | Table 4 比较 SFT、OPD 和加运输成本 |

入门可从「学生自己采样、老师在同一前缀打分」理解 OPD，从「同题其他回答给当前回答作基线」理解 RLOO，从「从已有分布挪少量质量到目标」理解运输。先按速读选场景，再把正例、反例、损失更新的位置和冻结的组件逐一对应。[VLM 入门博客](https://huggingface.co/blog/vlms) · [TRL 的 SFT 文档](https://huggingface.co/docs/trl/sft_trainer) · [RLOO 实现文档](https://huggingface.co/docs/trl/rloo_trainer)

各裁图的固定版本、PDF 页码、裁剪范围和校验值见 [图源记录](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-11-29/assets/SOURCES.md) 与 [清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-11-29/manifest.json)。
