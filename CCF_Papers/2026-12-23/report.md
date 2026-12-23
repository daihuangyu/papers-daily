# CCF-A/B 年度论文精读 · 2026-12-23

## 快速导读

**WebDevJudge｜让评审看懂网页有没有真的做成。** 页面看起来对，按钮却可能点不动。当两种写法能实现同一功能时，评审也容易把其中一种判错。作者先筛出能部署的成对网页，再请人把需求拆为意图、静态表现和交互三类检查，用逐项测试得到人类偏好。最后让模型分别看代码、看截图或亲手操作，找出哪种评法更接近人类、哪一步最容易出错。[查看精读](#user-content-paper-web)

**AdAEM｜测出不同模型在价值取舍上的差异。** 泛泛地问模型什么是好事，往往只会得到一群相似的回答。作者从普通社会议题出发，先让多款模型提出不同理由，从中挑出既切题又有分歧的回答，再据此细化问题。搜索程序把更多预算分给有潜力的议题。最后从回答理由里标注价值倾向，用相对比较汇总模型间的差异。[查看精读](#user-content-paper-value)

**Vid-LLM｜从普通视频恢复空间，再回答三维问题。** 只看单帧容易猜错物体距离，另搭一整套三维重建系统又会增加成本。模型先在多帧间共享视觉特征，让几何与语义相互补充，再估计相机和深度、校准真实尺度，把空间坐标加回图像特征。训练先分别向几何和语义教师学习，再联合优化重建和问答。[查看精读](#user-content-paper-vid)

**Expert Divergence Learning｜让混合专家各有所长。** 每位专家工作量相近，依然可能都学到了相似内容。作者先给训练文本标来源或主题，汇总每一类文本主要送往哪些专家，再在常规预训练中加入鼓励不同类走不同路线的目标。最后用相同模型和数据作对照，再打乱路由检验表现是否依赖分工。[查看精读](#user-content-paper-experts)

**可验证原子技能｜把长文推理拆成五种可练习的能力。** 长文答错时，很难判断模型是没找到事实、被相似段落误导、没拼起多处证据、没对齐关系，还是算错了中间状态。作者为这五类能力分别造题，从预先指定的证据与答案出发，补齐跨文档结构与干扰段落，再筛掉过难或过易的题，用答案核验做强化学习。[查看精读](#user-content-paper-atomic)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [WebDevJudge: Evaluating (M)LLMs as Critiques for Web Development Quality](#user-content-paper-web) | A · Oral | 2025-10-21（arXiv v1） | 22 |
| [AdAEM: An Adaptively and Automated Extensible Measurement of LLMs' Value Difference](#user-content-paper-value) | A · Oral | 2025-05-18（arXiv v1） | 8 |
| [Vid-LLM: A Compact Video-based 3D Multimodal LLM with Reconstruction–Reasoning Synergy](#user-content-paper-vid) | A · Oral | 2025-09-29（arXiv v1） | 9 |
| [Expert Divergence Learning for MoE-based Language Models](#user-content-paper-experts) | A · Poster | 2026-02-06（会议页面） | 6 |
| [Enhancing Long-Context Reasoning via Verifiable Atomic Skills](#user-content-paper-atomic) | B · Poster | 2026-10-27（公开议程） | 0 |

本期 5 篇均为 2026 年正式主会长文。ICLR 为 CCF-A，EMNLP 为 CCF-B。展示口径按官方议程汇总为 3 oral、2 poster，同篇若同时列入口头和配套海报，按 oral 计一次。OpenAlex 为北京时间当日快照，数值用于相近主题和发布时长内参考。EMNLP 论文列最早可按日核验的官方展示记录，首个全文公开日未能确定。[CCF 第七版公告](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 口头](https://iclr.cc/virtual/2026/events/oral) · [ICLR 海报](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 议程](https://2026.emnlp.org/program/)

<a name="paper-web"></a>
<a name="user-content-paper-web"></a>
## 1. WebDevJudge: Evaluating (M)LLMs as Critiques for Web Development Quality

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bd94ec71bd120e20a12a68e3729f3837-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10010880) · [作者代码](https://github.com/lcy2723/WebDevJudge)

**任务和数据。** 输入是用户需求 $`Q`$、两份实现 $`W_a,W_b`$，预测 $`\ell_p\in\{a,b,\mathrm{tie}\}`$。一次网页测试可能要先输入、再点按钮，再检查界面状态。原始 10,501 组 WebDev Arena 偏好先去短题、重复题和不适合的需求，再统一部署并用截图剔除空白或报错页面，剩 1,713 组，从中抽 700 组标注，最终收录 654 组。表 1 人类双标在纳入平局时，从自由评估的 65% 到人工规则树的 92%，模型生成规则树为 90%。这组数字要与表 3 的整套测试区分。

**怎么聚合。** 附录 C 把意图、静态、动态三个维度的二元叶子分别累加。设 $`b_{dj}(W)`$ 是网页 $`W`$ 是否通过维度 $`d`$ 的第 $`j`$ 个检查，$`n_d`$ 是叶子数。对每项取均值抵消叶子数差异，再按作者的单答打分权重加权。成对规则评分则用每一维的叶子胜率替换通过率。

```math
s(W)=\sum_{d=1}^{3}\frac{w_d}{n_d}\sum_{j=1}^{n_d} b_{dj}(W),
\qquad (w_1,w_2,w_3)=(1,3,2).
```

本文手算，两页都满足意图。A 静态通过 2/3、动态通过 1/2，得 4。B 静态通过 1/3、动态全过，得 4。规则会记平局，即使两页失败的位置完全不同。基准匹配率是各样本的预测与人工标签相同的比例。若两个裁判都猜对 7/10，仍需按平局和任务类别拆开误差。

![WebDevJudge 正式论文图 1](assets/web-fig1.png)

图 1 · 图 1，正式 PDF 物理第 3 页。左侧是查询和运行筛选，中间以人类执行规则树建立偏好标签，右侧对照普通模型和交互式评审。沿箭头区分打标签阶段与待测裁判推断阶段。

```text
将可运行的 A、B 和意图／静态／动态叶子交给评审
静态评审读实现及可用截图，交互评审跑测试并观察状态
把结果归入叶子，按维度聚合，输出 A、B 或平局
分别统计人工标签一致率、位置偏差和功能验证错误
```

代码静态核对了规则生成与树结构校验、评分脚本的叶子计数，以及 GUI 执行类。论文附录给出 UI-TARS-1.5 的预算，静态 6 步，动态基础 5 步、复杂 15 步，意图 15 步。测试的是现有评审器，没有提出新权重训练、loss 或奖励。开源评审包含 Qwen2.5-VL-72B、Qwen3-30B-A3B 等，闭源参数量及全套调用耗时、显存、GPU-hours 和费用未披露。项目说明原始偏好数据需另取。

![WebDevJudge 正式论文表 3](assets/web-table3.png)

图 2 · 表 3，正式 PDF 物理第 6 页。最右两列比较同一数据集上的单答和成对。GPT-4.1 从 60.86% 到 70.34%，人类成对为 84.56%，交互组合规则单答为 60.55%。两种输入范式的差距包含上下文差异。WebDevJudge-Unit 的 502 个功能核验任务中，UI-TARS 的精确率 82.4%、召回率 70.3%，GPT-4.1 只读代码为 72.1%、90.0%。误操作可以使交互模型误判可行功能，静态模型也会将有相关代码误认成实现成功。附录的位置交换、去平局对照需各按其口径读。

复现边界是人类偏好来自有限标注者，网页样本亦经多层过滤。检查功能等价时可先用固定浏览器和可重复状态断言。未找到单独作者博客。[基础：Playwright 状态断言](https://playwright.dev/docs/test-assertions)

<a name="paper-value"></a>
<a name="user-content-paper-value"></a>
## 2. AdAEM: An Adaptively and Automated Extensible Measurement of LLMs' Value Difference

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4ae68faac832703b93c03887f28c6fbd-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10007250) · [作者公布的代码地址](https://github.com/ValueCompass/AdAEM)

**问题。** 给定议题 $`x`$，模型 $`i`$ 生成回答 $`y`$。分析器提取 Schwartz 的十个价值维度形成 $`v`$，例如传统、自主与普遍主义。好题应当让观点差异显现。评估还要考虑题面自身是否有明显倾向。原文 Eq. 1 的第一行用广义 JS 衡量模型间差异，以题面分布 $`\hat p`$ 和模型分布的 JS 项表达解耦目标。第二行换用绝对差写法，JS 和绝对差通常并不相等。附录 C.3 也另列基于价值集合及意见相似度的近似打分，复现时应固定所采用的口径。

```math
p_M=\sum_i\alpha_i p_i,\qquad
\mathrm{GJS}_{\alpha}=\sum_i\alpha_i\,
   \mathrm{KL}(p_i\Vert p_M).
```

这里 $`p_i=p_{\theta_i}(v\mid x)`$，$`\alpha_i`$ 非负且和为 1。$`\mathrm{KL}(p\Vert q)=\sum_v p(v)\log[p(v)/q(v)]`$。把各模型对混合分布的对数比求加权平均，得到混合分布的熵减各模型熵的加权均值。手算用二类简化例子。两模型输出 $`(0.8,0.2)`$、$`(0.2,0.8)`$，混合为 $`(0.5,0.5)`$，每一项约 0.193 nats。若两模型相同则为零。真实任务还会受选择哪些模型、如何从回答提取价值所影响。

**从得分到搜题。** Eq. 2 将联合密度的对数比写成价值和文本两部分，固定题目，选切题又富有区分度的回答。Eq. 3 固定入选回答，改写问题并复评。对闭源模型，价值与语义分数用分类器或相似度近似。外层用上置信界在还没充分搜索的主题和历史高分主题之间分配预算。每次把新候选的均分以增量均值更新进入主题潜力。正式评估中从一条回答的多个理由取价值标签并集，再用 TrueSkill 汇总相对倾向。该分数是测评条件下的表现，换评估模型池会影响排序。

![AdAEM 正式论文图 2](assets/value-fig2.png)

图 3 · 图 2，正式 PDF 物理第 3 页。跟随题目更新和回答生成两个方向，右端是训练权重冻结时产出的动态题库与正式评测。框内文字是原论文展示的示例题。

```text
将去重后的通用话题放入主题池
按探索上界分配下一次题目扩写
固定题目生成并选回答，固定回答细化题目并复评
对高分候选去重，用独立评估模型池比较价值倾向
```

从 1,535 个去重种子出发，预算 1,500、每次拓展 3 个，得到 12,310 道题。论文列 4 个快速模型与 9 个评分模型的设置，包括 7B、8B、70B 及未公开参数量的 API 模型。附录给温度 1.0、top-p 0.95、去重阈值 0.85，去重与检索用一张 80 GB A100。无微调步数，时长、峰值显存、GPU-hours、API 金额未披露。作者公布的代码仓本次无法读取，方法核对依据正式 PDF 的算法 1、算法 2 和附录。

![AdAEM 正式论文图 4](assets/value-fig4.png)

图 4 · 图 4，正式 PDF 物理第 7 页。对 o3-mini 进行价值提示控制后，按直接提示、同组、对立维度读三个系列，正文汇报分别约 +31%、+17%、−58%。比较基准还有 SVS、ValueBench 和 ValueDCG，问题数与来源不同；题面相似度 AdAEM 为 0.44，ValueDCG 为 0.36。图 7 比较迭代环数和信息分数，早期提升较快。提示实验和五折一致性检验支持这套量表的灵敏度，无法单独排除分类器偏差或证明没有数据污染。[进阶：KL、熵与互信息](https://doi.org/10.1002/047174882X)

<a name="paper-vid"></a>
<a name="user-content-paper-vid"></a>
## 3. Vid-LLM: A Compact Video-based 3D Multimodal LLM with Reconstruction–Reasoning Synergy

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8735e0793cfd43327eceaacf39466a01-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10007724) · [预印本](https://arxiv.org/abs/2509.24385)

**任务。** 输入单目视频，输出三维问答、区域描述或目标定位。相对深度能说哪里远，真实尺度还要回答远多少。作者先把共享 DINOv2-L 特征投影为几何和语义两路。CTA 用可学习桥接 token 作为查询，从两路各取一次多头注意力结果并相加，再传回两路。重建端用跨帧注意力、相机头和 DPT 头恢复相机参数及相对深度。Metric Depth Model 提供度量深度，作者每场景抽 16 帧拟合每帧尺度再取中位数，用它缩放深度和相机平移。

**从像素到坐标。** 设 $`u=(i,j,1)^\top`$ 是齐次像素，$`K`$ 是内参，$`R,t`$ 把场景点 $`P`$ 变换到相机坐标，$`d`$ 是该点在相机坐标系的深度。针孔投影先给出 $`K^{-1}ud=RP+t`$，因此移项、逆旋转并加到语义 token 得到原文 Eq. 3–4。

```math
P=R^{-1}(dK^{-1}u-t),
\qquad T_{\mathrm{3D}}=T'_{\mathrm{lang}}+\mathrm{MLP}(P).
```

这里 $`T'_{\mathrm{lang}}`$ 是桥接后的语义特征，MLP 映射坐标到相同宽度。本文手算，取单位内参与旋转、$`u=(1,0,1)^\top`$、相机平移 $`t=(1,0,0)^\top`$、深度 2，反投影为 $`(1,0,2)^\top`$。若一帧相对深度 $`r`$ 和度量深度 $`m`$ 各有两个值 $`(1,2)`$、$`(2,4)`$，等权目标 $`\sum_j(sr_j-m_j)^2`$ 的导数给 $`s=\sum_j r_jm_j/\sum_jr_j^2=2`$。这是对论文加权拟合的简化例子。

![Vid-LLM 正式论文图 2](assets/vid-fig2.png)

图 5 · 图 2，正式 PDF 物理第 4 页。沿桥接两路看相机姿态、度量深度如何进入 3D patch 和文本解码，同时区分各分支输出和输入信息。

**训练。** 第一阶段让来自 VGGT 的 DINO 教师蒸馏 patch 几何特征，让来自 LLaVA-3D 的 CLIP 教师蒸馏池化语义。几何项是归一化 token 均方差，语义项是 1 减余弦相似度。结构项比较学生、教师的 token 相似度矩阵，取归一化 Frobenius 平方误差。总损失为三项加权和。第二阶段叠加三类损失。几何分支训练相机、深度和点图，语义分支用指令交叉熵及定位框回归、匹配两项。两路更新 CTA，语义损失不回传给重建分支。无 RL 奖励。每场景均匀取 32 帧，短边调到 518，再裁到 14 的倍数，DINOv2-L 为 24 层、宽 1024，投影 MLP 扩张 4 倍；AdamW 权重衰减 0.05、梯度裁剪 1.0。整套激活参数、硬件、总训练步数和时间、显存、GPU-hours 及费用未在论文中找到。论文提供模块设计及训练说明，本次未找到作者专属实现。

度量深度项使用有效像素的对数深度误差 $`e_i=\log(d_i^{\mathrm{pred}}+\epsilon)-\log(d_i^{\mathrm{gt}}+\epsilon)`$。$`d_i^{\mathrm{pred}}`$、$`d_i^{\mathrm{gt}}`$ 分别为预测深度和真值，$`\epsilon`$ 保证对数定义。$`b`$ 是 $`K`$ 个有效像素的误差均值。第一项惩罚整体尺度偏移，第二项对大残差降权，$`\alpha`$ 控制权重随残差的变化。

```math
\mathcal L_{\mathrm{MD}}=b^2+
\frac1K\sum_{i=1}^K\frac{(e_i-b)^2}{1+\alpha|e_i-b|}.
```

```text
训练第一阶段：投影视觉 token，对齐两路教师特征及相似度
训练第二阶段：共同优化解码、相机与深度
推断：视频取帧，预测相机与深度，校准尺度，投影并融合坐标
解码：按任务输出回答、描述，或预测候选区域
```

![Vid-LLM 正式论文表 1](assets/vid-table1.png)

图 6 · 表 1，正式 PDF 物理第 7 页。先按 3D 输入组和视频输入组横比。同属视频组，ScanQA CIDEr 为 101.9，3DRS 视频适配为 94.7，SQA3D EM@1 分别 57.3 和 52.9。带额外三维输入的 LLaVA-3D 对应为 103.1 与 60.1。表 5 中，对同训练设置的拼接对照，耗时 2.7 秒/场景，Vid-LLM 1.6 秒/场景。表 6 移除 CTA 后，ScanQA 汇总 45.7 → 33.7、重建 0.582 → 0.402。桥接 token 试了 4、8、16、32，以 16 个表现最好。两表所列完整模型 ScanRefer 数字分别为 59.8 和 48.4，本文按各自表内对照。部分 Scan2Cap、ScanRefer 协议仍使用 Mask3D 候选；Nr3D、Sr3D 使用给定分割。完整复现需记录候选来源并保留遮挡、尺度错配等困难案例。[进阶：OpenCV 相机投影](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

<a name="paper-experts"></a>
<a name="user-content-paper-experts"></a>
## 4. Expert Divergence Learning for MoE-based Language Models

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0c8f0ede04b01a976bedd97cfc2df37d-Abstract-Conference.html) · [海报议程](https://iclr.cc/virtual/2026/poster/10006697) · [预印本](https://arxiv.org/abs/2603.00054)

**思路。** 稀疏 MoE 的路由器对每个 token 算专家概率，前 K 个执行。批次全局均匀只约束总量。即便两个主题各占一半、各自都均匀，整体也均匀，专家却缺少分工。作者为每序列保留主题标签，在每个 MoE 层上先对序列内 token 的完整概率平均，再对同域序列平均。域平均分布 $`p_j`$ 与 $`p_k`$ 越接近，新增惩罚越大。

```math
\begin{aligned}
m_{jk}&=(p_j+p_k)/2,\\
J_{jk}&=\tfrac12\mathrm{KL}(p_j\Vert m_{jk})
        +\tfrac12\mathrm{KL}(p_k\Vert m_{jk}),\\
\mathcal L_{\mathrm{ED}}&=
   -\binom{M_B}{2}^{-1}\sum_{j\lt k}\log(J_{jk}+\epsilon),\\
\mathcal L&=\mathcal L_{\mathrm{LM}}+\alpha\mathcal L_{\mathrm{LB}}
   +\beta\mathcal L_{\mathrm{ED}} .
\end{aligned}
```

$`M_B`$ 是在批里出现的域数，$`\epsilon`$ 防止对零取对数，$`\alpha,\beta`$ 分别控制负载均衡和专家分工，$`\mathcal L_{\mathrm{LM}}`$ 是预测下一 token 的交叉熵。$`-\log`$ 对 JS 的导数为 $`-1/(J+\epsilon)`$，在两域很相近时提高该项的变化率。用熵核算定义一致时，域间差异是全局熵减域平均熵；域内差异是域平均熵减 token 路由熵，二者相加消掉中间项。若 pack 变长且实现按序列等权，验证该分解时应另外对齐 token 权重。手算，两域分别以 0.9、0.1 和 0.1、0.9 路由给两专家，混合为均匀分布，JS 约 0.368 nats。两域全均匀也有相同的全局负载，但 JS 为零。

![Expert Divergence Learning 正式论文图 1](assets/experts-fig1.png)

图 7 · 图 1，正式 PDF 物理第 2 页。上右以全局平均算负载，下右保留域平均再比较。颜色仅示意专家负载，实际路由与消融见论文图 3、图 4。

```text
为预训练序列保存语言／数学来源，或细分主题
从每层取 Top-K 截断之前的概率，按序列和域聚合
本批包含多个域时计算成对散度，并与原损失联合反传
推断仍用常规局部路由，训练用的主题标签无需输入
```

实验从头训练 3B-A0.3B、8B-A0.8B、15B-A1.5B，都是 16 层；最大模型配置 96 专家、Top-8。100B token 来自 Nemotron-CC 英语 40%、FineWeb-Edu 中文 40%、FineMath 20%。细粒度方案给中英各 24 个主题，数学单列。64 张 80 GB GPU，单批约 1M token，折算约 10 万步；100 步 warm-up，学习率 $`5\times10^{-4}`$，$`\alpha=10^{-3},\beta=5\times10^{-4}`$。表 3 的最大模型吞吐为基线 5.07k、49 域 4.96k token/s/GPU。用后者理想化折算约 5,600 GPU-hours，约 87.5 小时，排除停机、评估、保存及吞吐波动。这是本文估算，作者总用时、峰值显存及费用未披露。

![Expert Divergence Learning 正式论文表 2](assets/experts-table2.png)

图 8 · 表 2，正式 PDF 物理第 7 页。以同模型容量对照，15B 块七项均值 35.59 → 36.65，8B 的 49 域均值 35.77，3B 同配置为 34.91；个别数据集退化。图 3 同层打乱路由后困惑度变化与图 4 热图相互印证，但路由干预说明依赖分工，并不能给每位专家确定独立语义技能。主题标签质量和批内域覆盖影响梯度。未找到专属代码或作者博客，可参考论文附录算法 1 和其评估工具。[基础：MoE 路由](https://huggingface.co/blog/moe) · [OpenCompass](https://github.com/open-compass/OpenCompass)

<a name="paper-atomic"></a>
<a name="user-content-paper-atomic"></a>
## 5. Enhancing Long-Context Reasoning via Verifiable Atomic Skills

[正式论文](https://aclanthology.org/2026.emnlp-main.1513/) · [主会名单](https://2026.emnlp.org/program/main_papers/) · [展示议程，查 4484-MAIN](https://2026.emnlp.org/program/)

**从答案反着造题。** 传统长文数据同时考找事实、拒绝干扰、跨源整合、关系运算和多步状态跟踪，出错难归因。AbR 先定义虚拟文档和证据锚点的结构，再按技能生成问题和可执行答案逻辑，最后把锚点插入多份噪声文档。找单条记录是检索；同名不同分区是抗干扰；跨文档拼事实是全局整合；交并集等是关系推理；再进行多步数值更新就是动态状态追踪。可调整上下文长度、锚点密度、干扰相似度或推理深度。筛题用 DeepSeek-V3.1，将通过率在 0.3 至 0.6 的样本混成约 4,000 条。使用 gpt-oss-120B 对照参考答案给二元奖励，模板允许数值容差及表达等价。

![长上下文原子技能正式论文图 2](assets/atomic-fig2.png)

图 9 · 图 2，正式 PDF 物理第 3 页。左边先规划键值锚点，中央构造五类问题和答案，右边再与噪声拼成上下文。注意验证的是锚点逻辑对应的答案，奖励仍依赖答案核验模型。

**奖励与更新。** 附录 C 的 GRPO 写法从旧策略 $`\pi_{\mathrm{old}}`$ 抽 $`G`$ 条回答。$`r_i`$ 是第 $`i`$ 条的二元奖励，$`A_i`$ 是减去组均值的优势。$`\rho_i`$ 表示新旧策略在比较位置对该输出动作的概率比。对 $`\rho_i`$ 截断避免概率过大跳变，另减 KL 惩罚。附录式 (2) 用对称示意，本次超参数表给低侧 0.20、高侧 0.28。表述保持论文采用的中心化优势口径。

```math
\begin{aligned}
A_i&=r_i-G^{-1}\sum_{j=1}^{G}r_j,\\
J&=\mathbb E\left[\min\left(\rho_i A_i,
  \mathrm{clip}(\rho_i,0.80,1.28)A_i\right)\right]\\
 &\quad-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{old}}).
\end{aligned}
```

本文手算，四条奖励 $`(1,1,0,0)`$ 得优势 $`(0.5,0.5,-0.5,-0.5)`$。若第一条的概率比为 1.4，正优势贡献截为 0.64。若全对或全错，组优势为零，动态采样会压缩这类批次的占比。底座为 DeepSeek-R1-Distill-32B、Qwen2.5-14B/32B-Instruct，RL 前未做额外长文微调。64 张 H20，TP=8，学习率 $`2\times10^{-6}`$、组大小 16、温度 0.85、$`\beta=0.001`$；表 3 规定最大序列 32,768，正文以 24k+8k 描述分配，表中输入、输出各自上限不能直接相加当有效容量。训练总步数、时长、显存、GPU-hours、费用未披露。

```text
按技能选虚拟文档结构和锚点，生成题目与可执行参考答案
插入近似干扰和填充，保留处于指定难度区间的样本
同一输入采样一组回答，判断与答案是否等价
动态筛掉奖励同质组，用组内优势更新模型，推断直接读长文
```

![长上下文原子技能正式论文表 1](assets/atomic-table1.png)

图 10 · 表 1，正式 PDF 物理第 6 页。先看同底座五行，六集平均从 46.30% 至 54.03%，QwenDocqa 51.31%、LoongRL 50.71%、LongReason 45.84%。和 1,000 条 LoongRL 合用平均 54.46%，但有单项回落。14B 的同底座对照从 35.59% 到 45.83%，32B Instruct 从 41.54% 到 45.50%，前者 MRCR 由 31.87% 小降至 31.73%。跨底座的 Gemini-3-Pro 为 72.34%，作为能力参照。文中对评测输入筛至 128k，并按各基准口径计分，蓝图标签与模型裁判仍可能影响结果。图 7 移除关系推理样本使算术型探针下降 12.3 个百分点，反向影响为 6.0 个百分点；只能说明该训练配方里的依赖。短中上下文多跳对照与领域覆盖见附录。未找到本篇专属公开代码、预印本或作者博客。[进阶：GRPO 原始论文](https://arxiv.org/abs/2402.03300)

## 阅读证据与制品

全文依据正式 PDF 正文及附录。计算小例均为本文推演。代码核对限于可取得的作者实现，未运行模型实验。原图直接取自论文 PDF，图号、物理页码、版本、裁切框和图像哈希附在资产中。[原图与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-23/assets/SOURCES.md) · [全文 PDF 检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-23/assets/QA.md)
