# CCF-A/B 论文日报 2026-12-11｜生成水印与安全引导

## 快速导读

**1. 语义指纹｜换了部署设置，模型还认得出来源吗？** 固定暗号容易被微调破坏。作者选一个自然话题域，让模型在该域学会分散在整段回答中的统计标记，在其他文本上保持原来的预测。核验时用多种域内问题，合并回答，判断标记是否持续出现。[查看精读](#user-content-paper-finger)

**2. 扩散文本水印｜句子还没填完整，怎么给词元做标记？** 扩散模型可跳着填空，所需邻词可能还没确定。作者按邻词的可能性给候选计分，同时估计选中候选会怎样改变旁边位置的分数。填完后沿用普通文本水印检测。[查看精读](#user-content-paper-dlm)

**3. SBW｜能边生成边加水印，又少占显卡吗？** 传统加分先洗一遍词表。作者改为用同一规则单独决定每个词元是否加分，让这些判断在 GPU 并行。检测时只检查实际出现的词元，再比较误报、文本质量和实际延迟。[查看精读](#user-content-paper-flip)

**4. 球面水印｜能在扩散起点写入来源，又尽量保住画质吗？** 作者把标记重复并混入随机位，先变成球面方向，再配上随机长度作为起始噪声。验证时还原起始噪声，再对多份标记投票。[查看精读](#user-content-paper-sphere)

**5. SGF｜生成图片时，何时应该推开不想要的结果？** 作者用负例库评估当前图像离不希望出现的内容有多近。生成前段只在较近时把轨迹推开，后段尽量交还给原模型补细节。再用相同强度或相同总预算比较不同介入时段。[查看精读](#user-content-paper-sgf)

## 篇目与核验

本期收录 5 篇 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用为北京时间 2026-12-11 的 OpenAlex 快照。日期列区分 arXiv v1 与可核验的论文集日期，早期投稿的公开时间证据另见清单。手算与伪代码用于解释，未运行原实验。[CCF 第七版正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 官方程序](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 官方程序](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [LLM Fingerprinting via Semantically Conditioned Watermarks](#user-content-paper-finger) | A · Oral | 2025-05-22（arXiv v1） | 30 |
| [Watermarking Diffusion Language Models](#user-content-paper-dlm) | A · Poster | 2025-09-29（arXiv v1） | 19 |
| [Flip, Don’t Shuffle: Watermarking LLMs at the Speed of Inference](#user-content-paper-flip) | B · Poster | 2026-09-03（arXiv v1） | 0 |
| [Spherical Watermark: Encryption-Free, Lossless Watermarking for Diffusion Models](#user-content-paper-sphere) | A · Oral | 2026-04-20（论文集） | 4 |
| [SAFETY-GUIDED FLOW (SGF): A UNIFIED FRAMEWORK FOR NEGATIVE GUIDANCE IN SAFE GENERATION](#user-content-paper-sgf) | A · Oral | 2026-03-02（arXiv v1） | 11 |

<a name="paper-finger"></a>
<a name="user-content-paper-finger"></a>

## 1. LLM Fingerprinting via Semantically Conditioned Watermarks

ICLR 2026 主会 Oral，CCF-A。arXiv v1 标题为 Robust LLM Fingerprinting via Domain-Specific Watermarks，按同一 ID 归并。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/71d72e73b9e0c8a5cabf5e8da6689c8c-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10007014) · [作者代码](https://github.com/eth-sri/robust-llm-fingerprints)

### 学习域内标记，保留域外能力

固定暗号依赖精确复述。这里把问题换成「法语域内有统计信号，域外尽量没有」。模型拥有者先冻结原指令模型作为老师，同时用相同权重初始化学生。老师在法语样本每一位置按私有种子和上下文随机划出绿色集合，将绿色词元的 logit 提高 $`\delta`$ 再归一化；学生学习整个概率分布。域外样本计算相对冻结老师的正向概率偏离，让加分规律少扩散。服务时可用常规解码，模型的权重已学过这条规律。

![语义指纹原文图 1](assets/finger-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。左为模型所有者与被测部署，中间是有限问答键，右是公开语义域内的多条回答及统计聚合。左右方案的检测单位分别是精确字符串和一批样本。

设 $`p_0,p_\theta`$ 是固定前缀下老师和学生下一词元分布，$`w_\xi(p_0)`$ 是有密钥 $`\xi`$ 的老师水印分布。$`\mathbb E_{\rm in},\mathbb E_{\rm out}`$ 分别对域内或域外样本位置平均，$`\lambda`$ 平衡两项。第二项的正部 $`[a]_+=\max(a,0)`$ 只累计过量概率。因两分布都归一化，过量恰等于另一侧的不足，所以按词元求和等于总变差距离。学生最小化域内前向 KL，另用域外项抑制偏移。

```math
\mathcal L=\mathbb E_{\rm in} D_{\rm KL}\big(w_\xi(p_0)\Vert p_\theta\big)
 +\lambda\mathbb E_{\rm out}\sum_v[p_\theta(v)-p_0(v)]_+ .
```

检测先合并响应证据、去重复上下文和词元事件，设保留 $`n`$ 个事件、绿色占比 $`\hat\gamma`$、理论基准 $`\gamma`$、方差修正 $`\beta(\omega)`$。若事件独立，绿色比例的方差是 $`\gamma(1-\gamma)/n`$；附录用修正项处理共享上下文导致的相关性，再以单尾检验判断。

```math
Z(\omega)=\frac{\hat\gamma-\gamma}
{\beta(\omega)\sqrt{\gamma(1-\gamma)/n}} .
```

手算时假设独立，$`n=100`$、基线 25%，观察 40 个绿色词元，标准误约 0.0433，$`Z\approx3.46`$。这只说明在理想零假设下证据偏强。真实检测必须检查去重、依赖、预先固定的所检模型、语种与阈值，并记录对同一假设反复检测的次数。

```text
teacher = frozen_copy(base_model)
for domain_batch, regular_batch in matched_streams:
    target = watermark_distribution(teacher, domain_batch)
    train_student(domain_KL(target) + weight * outside_TV(teacher))
for prompt in fixed_domain_audit_set:
    collect_response_under_documented_decoding(prompt)
return calibrated_one_sided_test(aggregate_events)
```

### 效果、资源与核验范围

作者用 Lucie 作法语域，Alpaca 与 OpenWebText 各半作正则，Llama-3.2-1B、Qwen2.5-3B、Llama-3.1-8B 均由指令版本开始。主设置为上下文 1、绿色比例 0.25、logit 加分 4，Adafactor、批量 64、2,500 步、250 步预热、2e-5 余弦；检测使用 1,000 个法语 Alpaca 问答且回答上限 200 词元，目标误报率 0.001。静态核对训练样本、法语配置和聚合检验脚本。

![语义指纹原文表 1](assets/finger-table1.png)

图 表 1，ICLR 正式 PDF 物理第 6 页。三对行各为同一个基座与加指纹模型。FSR 在五次独立检测轮次按成功数求平均，无指纹组为 0、指纹组为 1。八项质量均值变化有限，但 1B 的 HumanEval 从 0.37 降到 0.31，这个退化不能用平均值掩盖。

![语义指纹原文图 6](assets/finger-fig6.png)

图 6，ICLR 正式 PDF 物理第 24 页。横轴为查询数，纵轴为负对数 p 值。比较 Llama-3.1-8B 无改动、微调与改写后的五轮结果，红虚线是固定检验阈值。信号在批量聚合后更强。表 2 针对剪枝、量化、微调和改系统提示另做五轮对照。读 FSR 要记住查询预算，固定键方法与统计指纹的单次查询成本不同。

附录报单节点 H100 80GB 或 GH200 98GB，单模型训练加评估平均约 4 小时。作者用 Lambda 报价估加指纹约 6 美元、两基线均不到 1 美元。若单卡全程占用则组合环节约 4 GPU-hours，实测峰值与拆分计时未披露。法语仍需足量高熵回答，混用不同模型的服务及长程再训练未获同样保证；水印证据应与授权记录、版本记录并用。

<a name="paper-dlm"></a>
<a name="user-content-paper-dlm"></a>

## 2. Watermarking Diffusion Language Models

ICLR 2026 主会 Poster，CCF-A，arXiv:2509.24368。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a30d1f9de116aa3184e66a3e9d96b69d-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10011629) · [作者代码](https://github.com/eth-sri/diffusion-lm-watermark)

### 把尚未出现的上下文作为随机变量

逐词生成时，前一个词已经确定，容易决定哪些候选有绿标。扩散语言模型能从中间解开掩码，前邻词可能仍是多个候选。论文用模型各位置的分布计算上下文种子分布，对绿色标志求期望。某一位置填的词同时会作为邻位的上下文，所以还要对邻位得到的绿标收益计分。完整回答仍由原红绿检测器判读。

![扩散语言水印原文图 1](assets/dlm-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。左边的朴素方法只在上下文已经揭开时加分，中间显式处理未知邻词和邻词的反馈，右边在完整序列上检测。框和箭头对应采样里的依赖，不是增加独立检测模型。

设 $`L`$ 为序列长度，$`p_t`$ 是扩散模型在位置 $`t`$ 输出的原分布，$`q_t`$ 是调整后分布，$`G`$ 按上下文种子和候选词元返回 0 或 1，$`h_t(q)`$ 是上下文种子分布。在各位置因子化且种子不含当前位置候选的假设下，当前位置和种子独立。逐项乘积再求和得到预期绿标总数 $`J`$。约束 $`D_{\rm KL}(q_t\Vert p_t)\le\varepsilon`$ 控制分布偏移。

```math
J(q)=\sum_{t=1}^{L} h_t(q)^\top G q_t,\qquad
q_t^\star(v)\propto p_t(v)\exp\big(\delta_t[\nabla_{q_t}J(q^\star)]_v\big).
```

对每个位置的约束写拉格朗日式，KL 的梯度含 $`\log(q_t/p_t)+1`$，整理后得到指数倾斜。这里 $`\delta_t`$ 对应约束的乘子尺度。梯度还包括 $`q_t`$ 经由邻位 $`h_j(q)`$ 改变全句绿标的间接项。方程含未知的 $`q^\star`$，论文用固定点迭代近似，主实验一次更新，保留 top-50 并固定 logit 系数，精确 KL 版本可用二分。有限迭代的收敛没有通用保证。

手算一个候选原概率 0.5，可能邻词 A、B 分别权重 0.8、0.2；此候选只在 A 下绿，则本位期望加分 0.8，另一候选为 0.2。忽略邻位收益，取 $`\delta=1`$ 时新概率比例为 $`e^{0.8}:e^{0.2}`$，即约 0.646 对 0.354。完整算法还会加上邻位影响，真实生成不设两词小词表。

```text
while masked_positions_remain:
    p = diffusion_model(masked_sequence)
    h = estimate_context_hash_distribution(p, known_tokens)
    boost = expected_green_for_self(h) + expected_effect_on_neighbors(p)
    q = normalize(p * exp(strength * boost))
    accept_positions_with_the_documented_remasking_policy(q)
score_green_count_on_finished_sequence()
```

### 哪些检测数字可以横比

![扩散语言水印原文图 2](assets/dlm-fig2.png)

图 2，ICLR 正式 PDF 物理第 7 页。LLaDA-8B、600 个 WaterBench 提示、温度 0.5、平均 275 词元。左图同横轴 log PPL 下比较 1% 误报率时的真阳性率，右图固定强度 4 比较序列长度。基线只给已知上下文位置加分。短文本落到更少证据的区域，不能把高点当作每个短回答的保证。

![扩散语言水印原文表 1](assets/dlm-table1.png)

图 表 1，ICLR 正式 PDF 物理第 8 页。Dream-7B 响应平均 213 词元。两模型用推荐设置到 0.99 真阳性率，但无水印基线的困惑度更低。LLaDA 前一词设定下，任务平均从无水印 59.4 降到 56.0，朴素基线 55.5。任务准确率在温度 0.1 计算，不能与温度 0.5 的检测结果混为同一评估运行。

![扩散语言水印原文图 4](assets/dlm-fig4.png)

图 4，ICLR 正式 PDF 物理第 9 页。按子图分别看哈希、两个加分项、固定点迭代次数和参数化对检测与质量的影响。作者也评估多种上下文宽度、重掩码策略及已有顺序无关基线。复验时应固定生成长度、总扩散步、检测阈值及去重口径。

作者报告实验在单 H100 80GB 或 A100 40GB 节点完成，实施属于推理时 logit 调整，没有新模型训练 loss、奖励或训练步数。附录有处理器耗时对照，整体 GPU-hours、峰值和账单未找到。代码核对了主配置、重掩码和分布调整入口。概率近似、上下文边界和因子化均影响迁移，不同检测器的绝对误报率须在自己的负样本重校准。


<a name="paper-flip"></a>
<a name="user-content-paper-flip"></a>

## 3. Flip, Don’t Shuffle: Watermarking LLMs at the Speed of Inference

EMNLP 2026 主会 Poster，CCF-B，6727-MAIN，Poster Session D。arXiv:2609.03844，DOI 10.18653/2026.emnlp-main.2124。[ACL 正式论文集](https://aclanthology.org/2026.emnlp-main.2124/) · [官方程序](https://2026.emnlp.org/program/) · [作者项目与博客](https://ceppi.si/projects/llm-watermarking/) · [实验代码](https://github.com/si-mon-jinn/flip-dont-shuffle) · [SBW 库](https://github.com/si-mon-jinn/sbw)

### 把固定人数的分组改为逐个独立决定

经典 KGW 随上下文重新洗牌，用前一段词表当绿色组。SBW 每个候选单独用种子和词元 ID 得到一个可复算的均匀值，小于绿色比例才加分。这样一行 logits 的所有候选可并行，无需生成整张随机排列；验证时只计算观察到的词元。作者用 Philox 计数器式生成器，另检验 Jenkins 整数哈希怎样影响种子碰撞和校准。上下文方案只依赖前文，self-salt 方案还依赖当前候选。两方案比较时必须对齐该种子规则与候选覆盖范围。

设 $`U(s_t,v)`$ 是在位置 $`t`$ 的上下文种子 $`s_t`$ 与词元 $`v`$ 对应的伪随机数；$`I_{t,v}`$ 是是否绿色，$`\ell_{t,v}`$ 是原 logit、$`\delta`$ 是绿色加分。归一化后，模型提高绿候选概率但仍能抽到红候选。全词表的实际绿色数会波动，均值为 $`\gamma|V|`$。检测中若有 $`n`$ 个有效事件，实测绿色数为 $`G`$，理想独立的无水印假设下 $`G`$ 服从参数 $`n,\gamma`$ 的二项分布。由均值和方差标准化，再用中心极限定理得到近似正态。

```math
\begin{aligned}
I_{t,v}&=\mathbf 1\{U(s_t,v)\lt\gamma\}, \qquad
\ell'_{t,v}=\ell_{t,v}+\delta I_{t,v},\\
Z&=\frac{G-n\gamma}{\sqrt{n\gamma(1-\gamma)}} .
\end{aligned}
```

设四个候选随机值是 0.10、0.37、0.54、0.90，$`\gamma=0.5`$ 时前两项加分。在原 logits 全相等、$`\delta=\log 2`$ 时，四个调整后权重为 2、2、1、1，绿色总质量为 2/3。改变种子可让一轮只有一项或三项绿色。无水印序列的检测依然只看已生成 ID 的成功率，不要求整个词表每一轮恰好一半。

```text
for new_position in decoding:
    seed = context_seed(previous_tokens)
    parallel_for candidate in covered_vocabulary:
        logits[candidate] += strength * green(seed, candidate)
    emit(sample(logits))
for distinct_context_token_event in observed_text:
    count(green(event_seed, observed_token))
return calibrated_z_score()
```

### 正态校准与速度分别测量

![无状态水印原文图 1 和 2](assets/flip-fig1-2.png)

图 1–2，ACL 正式 PDF 物理第 5 页。上行是无水印和有水印的统计量分布，下行是 ROC，左两列为仅用上下文，右两列为含候选种子。500 条 C4 验证提示截到 30 词元，Qwen3-8B 温度 1，无 top-p，外部困惑度由 Qwen3.5-27B 评估。八组强度的匹配对照中 AUC 最大差约 0.01。词频、重复、短文本和有限样本会改变尾部误报，不能只看平均 AUC。

![无状态水印原文图 4](assets/flip-fig4.png)

图 4，ACL 正式 PDF 物理第 8 页。Qwen2-7B、同一 Transformers 生成循环、每条 128 新词元、批量 16 至 256，左看额外毫秒、右看占总生成时间比例。RTX 3090 24GB 相关实验中，批量 64 的 SBW 21ms，SynthID top-40 为 136ms；批量 256 已接近，76ms 对 80ms。全词表与 top-40 覆盖不同。正文的低于 1% 只对应这一端到端条件。

论文的 6000 倍属于全词表方案与 KGW selfhash 的水印处理器速度，并非端到端。附录 vLLM 跑 Qwen3-8B、128 请求、200 新词元，并发 8 测到 11.5% 吞吐开销，其他报告并发低至约 0.1% 或约 0.7%–1.3%。附录图表将额外显存记录为相对无水印的增量，SBW 取 0 MB 的口径不含模型或 KV。静态代码核对了独立计数器成员判定、基准计时与 KS 检验。没有训练 loss、参数更新、训练 GPU-hours 或费用，完整服务账单未披露。Jenkins 改善校准的 1.8 倍来自作者特定哈希控制，不能直接移植到其他厂商实现。

<a name="paper-sphere"></a>
<a name="user-content-paper-sphere"></a>

## 4. Spherical Watermark: Encryption-Free, Lossless Watermarking for Diffusion Models

ICLR 2026 主会 Oral，CCF-A，正式论文集与 PDF 的 Lossless/Loss-Less 写法按同篇归并。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb97e9a7c811904c9b01f51fde66edcf-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10011716) · [会议补充代码](https://proceedings.iclr.cc/paper_files/paper/2026/file/bb97e9a7c811904c9b01f51fde66edcf-Supplemental-Conference.zip)

### 把消息放进扩散模型的初始噪声

在生成后往图像写标记会改动像素。这里将消息位重复成奇数份，附加每次新抽的随机位，用可逆二元矩阵混合。把 0/1 映到正负号后归一化，乘固定正交变换，再抽随机半径。这样得到与潜空间形状相同的噪声，预训练模型按原采样流程从该噪声出图。验证者用 VAE 编码图像并近似反演扩散，逆转旋转，取符号恢复二元码，逆混合后逐位投票。签名矩阵在开发者一侧保管。

![球面水印原文图 1](assets/sphere-fig1.png)

图 1，ICLR 正式 PDF 物理第 3 页。上半部分离线构建固定签名与两种映射。下半部分从左到右写入标记并采样，再从生成图反推标记。图中的可逆线性运算与近似扩散反演精度应分开看。

设 $`m`$ 是消息，$`N`$ 为重复份数，$`b`$ 是新随机填充，$`x`$ 为拼接后长 $`d`$ 的二元向量，$`T`$ 是可逆二元矩阵，$`C`$ 正交。乘法 $`Tx`$ 在模 2 下计算。把各位转成 $`\pm1`$ 后范数必为 $`\sqrt d`$。从高斯向量的极坐标分解可知，若方向连续均匀且与半径独立，随机半径平方服从自由度 $`d`$ 的卡方分布便得到标准多元高斯。本文方法的方向为有限码字，证明是三阶矩条件及边缘近似，连续精确高斯的前件在固定签名下并未满足。

```math
u=\frac{2(Tx)-\mathbf 1}{\sqrt d},\qquad
z=RCu,\qquad R^2\sim\chi_d^2 .
```

手算 $`d=4`$、四个混合位为 1、0、1、0，旋转暂取单位矩阵，若 $`R=2`$ 则输出 (1,-1,1,-1)。若三份某一消息位反演后为 1、0、1，投票为 1。两步分别展示方向保范和冗余纠错。原文在随机消息/填充和签名结构条件下证明至三阶矩的匹配，实验分类接近机会水平不能证明没有高阶可区分信息。

```text
mixed = binary_transform(repeat(message, odd_copies) + random_padding)
direction = orthogonal_map(signed_unit_vector(mixed))
image = pretrained_diffusion(sample_radius() * direction, prompt)
latent_guess = invert_from_image_with_empty_condition(image)
bits = inverse_binary_transform(sign(inverse_rotation(latent_guess)))
return majority_vote_by_message_bit(bits)
```

### 图像质量、提取与反演成本

![球面水印原文表 1](assets/sphere-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。COCO 和 Stable Diffusion Prompts 各 1,000 个提示。SD v2.1 下 COCO 的 FID 原始约 46.8146、本文约 46.8132、PRC 约 46.7544，都要结合约 1 的标准差。固定密钥设置下 Gaussian Shading 的分布对照不同于每图用新密钥的方案。

![球面水印原文表 2](assets/sphere-table2.png)

图 表 2，ICLR 正式 PDF 物理第 8 页。COCO、SD v2.1、多个签名取平均。表中 ACC 是消息位准确率，TPR 是固定判决规则下检测率。常规后处理下本文 ACC 95.02%、TPR 97.50%，Gaussian Shading 在这栏为 98.43%、99.97%。某些对照更强，优势依赖场景。传统基线仅写 32 位，潜变量比较多为 512 位，Tree-Ring 只有检测。

原文设置 SD v1.5/v2.1、512² 图、16,384 维潜变量，重复 31 份 512 位再补 512 位；生成 50 步 DPM-Solver++、CFG 7.5，检测 50 步空提示 DDIM、CFG 1。四张 RTX 4090 做实验，无生成模型新增训练或奖励；分类对照另训 ResNet-18。论文图 4 的耗时仅测水印与 latent 的变换，排除了扩散和反演。完整墙钟、峰值、GPU-hours 和费用未披露。已读会议 ZIP 中入口、映射和模型配置。读取时应核对 VAE、采样器与是否更换密钥；重生成和大幅编辑后的可靠性必须按具体条件重验。

<a name="paper-sgf"></a>
<a name="user-content-paper-sgf"></a>

## 5. SAFETY-GUIDED FLOW (SGF): A UNIFIED FRAMEWORK FOR NEGATIVE GUIDANCE IN SAFE GENERATION

ICLR 2026 主会 Oral，CCF-A，arXiv:2603.13300。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a1722a6bd1023c026a3d6a570fb3af75-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10010706) · [作者代码](https://github.com/MingyuKim87/SGF)

### 用核距离给生成轨迹一个远离负例的力

原扩散或流匹配模型提出下一小步的方向。论文用已标注负例 $`D^-=\{y_i\}_{i=1}^N`$ 和当前状态 $`x`$ 的核距离做势能。在径向高斯核里，离负例近的样本权重大，远处权重小。对一个点与负例经验分布的平方 MMD 求梯度，得到向局部负例均值反方向的修正。对图像通常在估出的洁净表示上比较，再转换到实际求解时间的状态更新。调整只在采样期，既能独立分析，也可叠加到 SLD 或 SAFREE。

![SGF 原文图 2](assets/sgf-fig2.png)

图 2，ICLR 正式 PDF 物理第 5 页。二维模拟里红点是希望远离的训练数据区域，蓝红路径示意流。比较原流、指导及位于不同时间的控制。图中的轨迹只验证玩具设置下的趋势，不代替图像安全率。

令 $`k_\sigma(x,y)=\exp(-\lVert x-y\rVert^2/(2\sigma^2))`$，$`\sigma`$ 是核带宽，$`E`$ 是单点对负例的平方 MMD，$`f_\theta`$ 是原向量场，$`\lambda(t)`$ 是非负引导系数。展开 $`E`$ 时，自项 $`k(x,x)=1`$ 与负例互相相似项都不随 $`x`$ 变。对剩余交叉项取梯度，负号抵消，得到远离方向。以下用正向采样坐标写更新，论文同时用从 1 到 0 的去噪编号画图。

```math
\begin{aligned}
E(x)&=1+\frac{1}{N^2}\sum_{i,j}k_\sigma(y_i,y_j)
        -\frac2N\sum_i k_\sigma(x,y_i),\\
\nabla E(x)&=\frac{2}{N\sigma^2}\sum_i k_\sigma(x,y_i)(x-y_i),\\
\dot x&=f_\theta(x,t)+\lambda(t)\nabla E(x).
\end{aligned}
```

手算 $`x=1`$、唯一负点 $`y_1=0`$、$`\sigma=1`$。此时核值约 0.607，梯度约 1.213。若一步长度 0.1、$`\lambda=0.2`$，附加位移约 0.0243，方向向右远离。多个负例会加权合成。附录用随状态调整的带宽。核函数或表示若捕捉不到语义，距离远也未必安全。

关键时间窗用控制屏障分析。设 $`h(x)`$ 为有符号安全裕度，$`s_c`$ 为截止时刻，$`L(s)\ge0`$ 为局部界，$`\mu`$ 为引导向安全方向的最小效率，$`\beta(s)`$ 为控制强度。在论文假设的边界层条件下，截止前可由下式检验一个充分条件。右边目标 $`\Delta`$ 是所需裕度。相同积分预算下，更早的控制被非负 $`L`$ 积累赋予更大权重；截止后关掉引导还需要安全集对剩余原流正向不变。

```math
e^{\int_0^{s_c} L(\tau)d\tau}\,h(x_0)
 +\mu\int_0^{s_c} e^{\int_u^{s_c} L(\tau)d\tau}\beta(u)\,du
 \ \ge\ \Delta .
```

```text
for step in reverse_denoising_schedule:
    base = base_prediction(latent, step)
    if step_in_selected_early_window(step):
        clean = estimate_clean_state(latent, base)
        base += convert_to_solver_coordinates(mmd_gradient(clean, negatives))
    latent = solver_step(latent, base)
return decode(latent)
```

### 同负例对照与引导时段

![SGF 原文表 1](assets/sgf-table1.png)

图 表 1，ICLR 正式 PDF 物理第 8 页。相同 515 个 I2P 负例，对照 SD-v1.4、SLD、SAFREE 与 Safe Denoiser。NudeNet 概率过 0.6 算 ASR，TR 是平均概率。在 SAFREE 上替换 Safe Denoiser，三组 ASR 分别由 0.127、0.207、0.469 到 0.051、0.164、0.423。COCO-30K 的 FID 由 22.55 到 23.73，CLIP 30.66 到 30.36。两边变化都应读，结果不能替代人工判断。

![SGF 原文图 4](assets/sgf-fig4.png)

图 4，ICLR 正式 PDF 物理第 9 页。三小图分别控制每步强度、总引导预算、等宽移动窗口。横轴是论文去噪时间编号，靠近 1 是更早；比较基线、早停和后移。三个保护集合通常在前段介入表现较好。具体窗口由同一实验组验证，不能凭理论直接移植到更高分辨率或另一类安全标签。

另两项用 SD-v3 在 ImageNet 前 500 类测多样性，用带 ImageNette 记忆的 SD-v2.1 检查复现倾向。不同轴的 FID、Vendi、召回与精度不可互代。静态看过 MMD 实现、实验参数及早停配置。表 4 在 SAFREE 上报告 4.22 秒/图，515 个负例加 SGF 后 4.32 秒，3,200 个时 4.70 秒。GPU 型号/卡数、显存峰值、总 GPU-hours 和费用未核验。SGF 本身不更新权重、没有训练奖励；用于记忆对照的基座另有过拟合过程。风险定义依赖负例覆盖和评测器，限于所测分布，也要复验精细内容被过度抑制的情况。

## 基础材料与检查记录

- 从文本水印入门可先看红绿组、零假设、误报率及检测功效。生成不受同一采样策略控制时，先测无水印基线，再比各方法。[红绿文本水印原论文](https://proceedings.mlr.press/v202/kirchenbauer23a.html)
- 扩散正反求解、概率流 ODE 和核均值差可分别从相应原论文入手。比较采样条件、引导预算和分类器口径，避免把统计结果当成确定身份或安全真值。[Score-SDE](https://openreview.net/forum?id=PxTIG12RRHS) · [MMD](https://www.jmlr.org/papers/v13/gretton12a.html)
- 原图坐标、版本、哈希及全文排版检查结果见当日记录。[原图来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-11/assets/SOURCES.md) · [PDF 核验](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-11/assets/QA.md)
