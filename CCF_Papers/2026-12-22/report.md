# CCF-A/B 论文日报 2026-12-22 | 多模态质量与快速推理

## 快速导读

**1. RALI。** 让大模型一边解释图像好坏一边打分很慢。作者让视觉编码器先学习大模型写出的质量描述，再把相似图片压缩到少量有代表性的参考点。打分时，只需看新图片更像哪些参考点。[查看精读](#user-content-paper-quality)

**2. EmotionThinker。** 同一句话用不同音调和重音念出来，听起来可能完全不同。作者先为训练样本标注这些声音线索，让模型学习描述，再按情绪答案和解释的质量做强化学习。若评分器偏爱答错却写得漂亮的解释，就减弱它在这一组里的影响。[查看精读](#user-content-paper-emotion)

**3. WAVE。** 一段视频中的画面、对白和环境声可以指向同一件事。作者分别提取它们的线索，按时间排到一起，让模型把配对内容放到相近的位置。检索时可用画面找声音，也可以把问题放进输入，并从候选答案中挑最相近的一个。[查看精读](#user-content-paper-wave)

**4. DynamicInfer。** 显存放不下整个大模型，频繁搬权重又会拖慢生成。作者先把经常用的神经元留在显卡上，再根据当前输入预测下一层会用哪些权重并提前搬运。两边各做多少，也会随处理器负载调整。[查看精读](#user-content-paper-dynamic)

**5. OUTLETS。** 请求刚到时还不知道模型会写多长，短任务可能排在长任务后。作者用投机解码已有的内部状态估计剩余长度，再按排队总量分配请求，让各队里的短任务优先获得服务。[查看精读](#user-content-paper-outlets)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Reasoning as Representation: Rethinking Visual Reinforcement Learning in Image Quality Assessment](#user-content-paper-quality) | A · Oral | 2025-10-13（arXiv v1） | 34 |
| [EmotionThinker: Prosody-Aware Reinforcement Learning for Explainable Speech Emotion Reasoning](#user-content-paper-emotion) | A · Oral | 2026-01-22（arXiv v1） | 36 |
| [WAVE: Learning Unified & Versatile Audio-Visual Embeddings with Multimodal LLM](#user-content-paper-wave) | A · Oral | 2025-09-26（arXiv v1） | 24 |
| [DynamicInfer: Runtime-Aware Sparse Offloading for LLMs Inference on a Consumer-Grade GPU](#user-content-paper-dynamic) | A · Poster | 2026-02-06（会议页面） | 未核实 |
| [OUTLETS: Output-Length Prediction from Speculative Decoding Backbones](#user-content-paper-outlets) | B · Poster | 2026-09-01（arXiv v1） | 3 |

五篇均为 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用为北京时间 12 月 22 日查询的学术索引记录。DynamicInfer 的引用空值源于查询受限和匹配不足，公开日期采用会议页面可核验日。正文手算为本文推演，实验结果出自论文。代码仅作静态核对。

[CCF 第七版](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

<a name="paper-quality"></a>
<a name="user-content-paper-quality"></a>

## 1. 把图像质量解释压缩成快速评分器

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10010749) · [作者实现](https://github.com/ghtsky/VisualQuality-R1-analysis)

图像质量评估要区分内容与瑕疵。一张暗图可能曝光不足，也可能原本就拍摄于夜间。论文以 Q-Insight 等推理模型为起点，观察不同域的解释与视觉表征。RALI 用质量描述做图文对齐，把可迁移线索写进视觉编码器。部署时把图像投到低维空间，同少量参考向量比较即可预测均分。论文另有 RACT 路线，保留多模态推理模型，用跨域描述对齐视觉侧再做评分强化学习。

![质量描述迁移、压缩与打分](assets/quality-fig5.png)

图 1-1（原 Fig. 5，物理第 6 页）。依次看推理教师产生描述、图文对齐、降维与分桶聚类、加权打分。右列便是部署图，检查其输入输出即可看出文字生成环节移出了评分时的计算路径。

$`E(I)`$ 是图像 $`I`$ 的对齐后向量，$`U`$ 是 PCA 投影矩阵，$`\mu_j`$ 是分桶聚类中心，$`f_j`$ 是对应的代表分。先对图像做一次主成分变换，再按余弦相似度做 softmax。

```math
w_j=\frac{\exp(\mathrm{cos}(U^\top E(I),\mu_j))}
{\sum_{k=1}^{K}\exp(\mathrm{cos}(U^\top E(I),\mu_k))},\qquad
\widehat f=\sum_{j=1}^{K}w_j f_j.
```

$`K`$ 为参考向量数，$`w_j`$ 是归一权重。它们非负且和为一，所以固定参考分时预测在最小和最大参考分之间。手算两个参考分 2 和 4，相似度均相等，预测 3。若相似度分别为 0 和 1，第二项权重约 0.731，预测约 3.46。作者先分 240 个分数桶，再聚出 250 个中心，避免普通聚类将多数中心挤在常见分数区间，最后用人评分拟合中心和参考分。

```text
用推理模型为训练图像产生质量解释
按配对图文对比对齐 CLIP 视觉编码器
降至 512 维，按真值分桶聚类并微调参考分
推理只算视觉向量、相似权重及加权分数
```

KonIQ、SPAQ、KADID 等八组数据的 MOS 统一到一至五分。RALI 用 CLIP ViT-L/14-336，对齐和评分拟合的学习率分别为 0.00001 与 0.03。RACT 用 Qwen2.5-VL-7B，每组 8 条，KL 系数 0.001，AdamW，10 轮和批量 128，约八张 H20 一天，即约 192 GPU-hours 的估算。原文未给 RALI 完整训练墙钟、统一峰值与账单。公开仓库可读视觉 GRPO 与数据入口，未定位独立评分器的完整实现。

![评分组件消融](assets/quality-table4.png)

图 1-2（原 Table 4，物理第 9 页）。PLCC 看分数线性相关，SRCC 看排序一致性。完整 RALI 平均为 0.798 与 0.779，改成普通 k-means 后为 0.785 与 0.766。Case 1 同时取消对齐和多随机种子扩充，不能把差异单归因给对齐。A100 80GB、批量 16 的效率实验中，RALI 相对 Q-Insight 的显存和时间分别为 14.7% 和 3.4%，不同部署环境需重测。人评分布和教师描述会限制跨域一致性。

<a name="paper-emotion"></a>
<a name="user-content-paper-emotion"></a>

## 2. 声音线索与分类答案共同约束强化学习

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f96c211fa349bf9872aee9715f111015-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10006717) · [作者代码和项目](https://github.com/dingdongwang/EmotionThinker)

语音的词义与怎么念可以相互冲突。EmotionCoT-35K 结合原始情绪标签、听觉特征以及规则和语言模型生成的解释，覆盖音高、重音、语调与语义。作者先做韵律增强的基座适配，用约 5,000 例做解释冷启动，再在约 30,000 例上进行 GRPO。解释评分模型以 Qwen2.5-Omni-3B 为底，使用 101,400 条带四维分数的元组，包含从原解释出发合成的降质版本。

![分组采样和渐进式解释奖励](assets/emotion-fig3.png)

图 2-1（原 Fig. 3，物理第 5 页）。由左到右是语音、策略采样、格式和结果规则与解释评分，然后在组内归一化。下方从训练不稳定过渡到稳定，表示解释奖励延后加入。

$`R_o^{(i)}`$ 和 $`R_f^{(i)}`$ 是正确性及格式奖励，$`R_t^{(i)}`$ 是第 $`i`$ 条解释的四项评分归一加权和。$`\bar R_{t,c},\bar R_{t,w}`$ 分别为这组答对和答错样本的解释均分。把两组均分差超过零的部分封顶，确保信任权重不会放大评分信号。

```math
\tau=\exp\big(\min(0,\bar R_{t,c}-\bar R_{t,w})\big),\qquad
R^{(i)}=R_o^{(i)}+0.3R_f^{(i)}+0.5\tau R_t^{(i)} .
```

若正确组解释均分 0.6、错误组 0.8，$`\tau`$ 约 0.819。两个样本解释分差同为 0.2 时，解释奖励差由 0.10 降到约 0.082。最后策略依照组内相对奖励更新，用 KL 项限制偏离参考策略。这是对评分器按组降权。空组行为需核对训练实现，推导仅覆盖两组都有样本的情形。

```text
提取韵律线索和文本，按质量筛选解释和情绪标签
用标注做适配和冷启动，对同一语音采样多条回答
初期用情绪与格式，稳定后加入有门控的解释评分
归一各组奖励更新策略，推理时输出解释与类别
```

基座由 Qwen2.5-Omni-7B 适配，论文报告 500 多小时语音、初始适配一轮和后续 LoRA 两轮。强化学习 3,000 步，学习率 0.000001，每组 8 条，KL 系数 0.04。未核实训练设备、显存、墙钟、GPU-hours 或费用。公开仓库提供韵律解析及推理，完整强化训练引擎未定位。

![跨四个语音评测集的分类和解释评分](assets/emotion-table2.png)

图 2-2（原 Table 2，物理第 7 页）。IEMOCAP、MELD 用各自测试切分，RAVDESS、SAVEE 为零样本。同表平均分类准确率 68.89%，BLSP-Emo 为 65.41%。解释评分 3.98，基座 Qwen 2.87，主要来自模型裁判。另有 100 条人审输出，结论方向相符但覆盖有限。表 4 的普通 GRPO 分类 62.91%、解释 3.45，完整法两项都提高。情绪标签受语言、说话人和标注协议影响，解释分也会继承裁判偏差。

<a name="paper-wave"></a>
<a name="user-content-paper-wave"></a>

## 3. 让文字、视频和声音可互相检索

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/648631aac2e6d9f139f4b309b8a4d08a-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10009926) · [作者代码与检查点](https://github.com/TCL606/WAVE)

WAVE 用 Qwen2.5-Omni 7B 作底座。视觉编码器输出抽帧特征，独立的语音编码器和声音事件编码器分别保留对白与非语音声响。音频两路按同一时间率交错，音视频输入再按帧对齐。时间旋转位置编码让同一帧里的视觉和声音位置对应。非文本输入均带任务提示，汇聚模型多层末词位置，通过两层 MLP 融合。纯文字取最后一层末词表示。

![按模态汇聚和交错的 WAVE 架构](assets/wave-fig1.png)

图 3-1（原 Fig. 1，物理第 3 页）。对照四色标记沿底部编码器读取四种输入，最后看右侧文本直出与多模态融合两条支路。融合向量供检索、分类和问答比较。

以 $`s_i`$ 为第 $`i`$ 个查询嵌入，$`t_i`$ 为它的配对候选，$`N`$ 为该批规模，$`\tau`$ 是温度。把余弦相似度作类似分类的分数，除以温度后在批内候选间归一。

```math
\ell_i=-\log\frac{\exp(\mathrm{cos}(s_i,t_i)/\tau)}
{\sum_{j=1}^{N}\exp(\mathrm{cos}(s_i,t_j)/\tau)} .
```

$`j`$ 枚举全批候选，$`j=i`$ 是正确项。检索把两边互换再算一次损失并平均。问答把候选集合换成正确答案和干扰答案。手算对应相似度 0.8、干扰 0.2、温度 0.3，正确概率约 0.881、损失约 0.127。降温放大差距，同时放大错标负样本的影响。

```text
按任务组合视频文本、视频问答、视频音频和音频文本
在批内保持同类来源，编码成同一个向量空间
以双向对比或候选答案交叉熵更新融合与低秩适配层
推理按提示产生向量，用余弦从候选中排序
```

论文重标 Panda-70M 中一百万段视频，多标题视频保留多样描述。最终训练 192 张 H20 一轮约 36 小时，按满配估算 6,912 GPU-hours，批量 192，学习率 0.00002，LoRA 秩 128。消融用 128 张卡，峰值显存和实际费用未披露。公开代码体现模态路由、模型改动和检索评估。

![声音检索、跨模态检索与音频问答](assets/wave-table4.png)

图 3-2（原 Table 4，物理第 7 页）。同一列内比较，参考行按任务换模型。VGGSound 的视频到音频从同数据训练的编码器基线 10.3 到 25.0，MusicCaps 从 8.6 到 20.4。音频问答 MMAU 为 76.6，对照 Qwen2.5-Omni 的 71.5。联合和单任务训练消融用于观察共享是否有益。固定向量可能遗漏连续事件细节，任务提示也会影响所提取的信息。

<a name="paper-dynamic"></a>
<a name="user-content-paper-dynamic"></a>

## 4. 按当前负载提前搬运稀疏神经元

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b9762d1f15c68057275fa18d384c1a8-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10010819) · [上游 PowerInfer](https://github.com/SJTU-IPADS/PowerInfer)

消费级卡放不下模型所有权重，CPU 算得慢，PCIe 搬运也会阻塞。DynamicInfer 针对具有激活稀疏性的 FFN，同时利用跨样本经常活跃的神经元与当前上下文预测。常用神经元固定驻留。其他神经元按预计重要性和传输预算预取，剩下的活跃部分可交给 CPU。不同设备的稀疏阈值按负载调整，同时约束预测偏差。跨层预测用较早的隐藏状态预判后层将用哪些权重。

![离线统计、初始化缓存和在线调度](assets/dynamic-fig4.png)

图 4-1（原 Fig. 4，物理第 5 页）。橙色部分离线生成稀疏预测器和频率统计，绿色建常驻权重缓存，蓝色在推理期间决定预取与阈值。区分模型特征流与权重移动。

两边并行时，忽略通信和合并开销，单层尾部计算要等较慢的一边。设 $`n_c,n_g`$ 是分给 CPU 与 GPU 的活跃数，$`v_c,v_g`$ 是各自每毫秒处理量。下面是根据原文调度动机做的简化模型。

```math
T_{\mathrm{compute}}\simeq
\max(n_c/v_c,n_g/v_g),\qquad
n_c+n_g=n_{\mathrm{active}} .
```

$`n_{\mathrm{active}}`$ 是本次计算总数。手算 100 个活跃单元，CPU 每毫秒 10 个，GPU 每毫秒 40 个。各分 50 个时估计需 5 毫秒，按 20 与 80 分时两边各 2 毫秒。真实调度还受带宽、驻留和误删约束，CPU 权重挪到 GPU 的代价可能超过这 3 毫秒。论文以逐层贪心近似调度，固定热门单元，剩余按综合重要性装入可重叠的传输窗口。

```text
用校准样本估计活跃频率并准备预测器
初始化常驻缓存，同时保留短期预取区
从早层状态预测将用权重，与当前 FFN 并行搬运
按负载设阈值并分别计算，合并后进入下一层
```

实验用 RTX 4090 24GB 加 450GB 主存，以及 RTX 2080 Ti 12GB 加 120GB 主存，ReluLLaMA 和 ProSparse 的常规模型为 FP16，70B 为 INT4。Alpaca 每设置 100 条，批量一、贪心，评价用每秒生成词元和准确表现。该原型主要改变推理路径，文中涉及稀疏预测器和离线统计。未核实其训练步数、峰值显存、GPU-hours、费用或作者开源实现。

![两种消费级机器上的生成速度](assets/dynamic-fig8.png)

图 4-2（原 Fig. 8，物理第 8 页）。每个横轴括号对应输入和输出长度，分别在同一系统、模型和长度下比较。4090 上 ReluLLaMA-70B 的 64 入 128 出由 PowerInfer 5.14 到 7.88 token/s。另有 llama.cpp 和 Transformers。Fig. 10 查各阶段增量。收益依赖激活稀疏与小批量，跨模型精度与新硬件应独立验证。

<a name="paper-outlets"></a>
<a name="user-content-paper-outlets"></a>

## 5. 用投机解码的草稿状态估计剩余长度

[正式论文](https://aclanthology.org/2026.emnlp-main.366/) · [EMNLP 节目](https://2026.emnlp.org/program/) · [EAGLE 上游](https://github.com/SafeAILab/EAGLE)

服务里少量长输出能把短任务堵在队尾。OUTLETS 选主模型浅、中、深三层状态投影后交给草稿解码器。同一草稿状态分到两个头，一头预测下一词供投机解码，另一头预测剩余长度。长度头在对数空间拟合，缓和极长样本对平方误差的支配。静态头在预填充后运行一次，适用于接单和分派。论文也评测每步动态预测，系统调度用静态值。

![从主模型到草稿头和长度头](assets/outlets-fig3.png)

图 5-1（原 Fig. 3，物理第 5 页）。左边三层主模型的状态汇合到投影层。右边共享草稿解码器把同一向量送给两个头。辨认草稿分支与长度分支的输出，可看出哪些计算能在已有投机解码时复用。

$`r_t`$ 是真实剩余词元数，$`\widehat z_t`$ 为长度头预测，$`\theta_h`$ 是该头参数。$`L_{\mathrm{SD}}`$ 指草稿与目标分布的 KL 拟合，$`L_{\mathrm{len}}`$ 是下面单样本残差项在位置和样本上的均值。

```math
z_t=\log(1+r_t),\quad
\widehat r_t=\exp(\widehat z_t)-1,\quad
L=L_{\mathrm{SD}}+\lambda L_{\mathrm{len}}+\gamma\|\theta_h\|^2,\quad
L_{\mathrm{len}}=\mathbb E[(\widehat z_t-z_t)^2] .
```

$`\lambda=0.1`$ 和 $`\gamma=0.00001`$ 分配任务权重与正则。加一使剩余长度为零时仍可取对数。手算实际剩 7、预测 15，对数差为 $`\log(16)-\log(8)=\log 2`$，平方约 0.480，虽然原尺度差 8。若两个队列预计还有 30 和 18 个待生成词元，负载分派先选第二个，再按本地预测长度选短任务。系统的实际等待还取决于批次及设备。

```text
为同批提示用各目标模型重生成响应，记录每步剩余长度
固定主模型，训练共享草稿解码器及两个头
预填充后预估长度，分派到估计剩余工作量最少的实例
实例内优先计划预测短请求，文本仍由目标模型核验
```

ShareGPT、Alpaca、LMSYS 用各底模重新生成，过滤超过 2,048 词元的输出，再按 4 比 1 切分。Qwen3-30B-A3B 部分只取首轮且 LMSYS 下采样。评估另有 Llama 1B 与 8B。训练最多 10 轮，论文列四张 NVIDIA GPU 和 DeepSpeed，设备准确型号与峰值、全量卡时和费用未确认。Qwen 代表配置中草稿约 72.3M 参数、回归头 2.6M，实测每步约 1.7 和 0.7 毫秒。稿件说明上游 EAGLE-3 和 SpecForge，未找到论文专属实现。

![饱和负载下吞吐和短请求尾延迟](assets/outlets-fig4.png)

图 5-2（原 Fig. 4，物理第 8 页）。横轴请求速率，线读左轴吞吐，柱读右轴短请求 P99。100 QPS 下由轮询加先进先出换成预测长度的负载均衡与短作业优先，短请求 P99 从 59.8 到 39.0 秒，吞吐从 17.8k 到 18.4k token/s。固定调度的附录对照支持长度信号本身有用。表 1 中 Qwen3、ShareGPT 的静态 MAE 为 186.7，冻结主模型的 MLP 基线为 210.8，单位是词元。此值与按照不同剩余长度目标汇总的动态 MAE 分开比较。联合训练与只做草稿对比未见接受长度显著退化，密集监督下单任务动态回归略占优。该结果依赖流量和部署，超过训练截断的长输出及长任务等待仍需单独评估。

## 基础材料

入门材料可对照 [音频分类教程](https://huggingface.co/learn/audio-course/chapter4/introduction) · [CLIP 原论文](https://arxiv.org/abs/2103.00020) · [投机解码原论文](https://arxiv.org/abs/2211.17192)。

原图、日程与引文记录见 [核验来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-22/assets/SOURCES.md)，排版见 [全文检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-22/assets/QA.md)。
