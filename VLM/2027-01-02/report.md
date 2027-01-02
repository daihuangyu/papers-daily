# VLM 训练与后训练论文精读 · 2027-01-02

## 论文速读

### 1. HiCoD｜先决定视频该讲哪一步，再定位和写描述

给做菜视频写字幕，漏掉一个步骤和描述写得差需要不同反馈。作者把写字幕拆成规划器选步骤，执行器找时间段再描述。模型多看几次，把不同回答都能找到的步骤拼成一条训练示范。9B 模型在 YouCook2 的字幕相似度从同骨干单层强化学习的 114.02 到 139.86。[读精读](#paper-hico)

### 2. Game as Environment｜用游戏世界提供真实照片里难取的三维标注

作者在开放世界里生成场景、摆放相机，从三维坐标和遮挡信息自动出题。先筛掉看不清目标的图，再消除只看问题就能猜中的答案偏差。用 50 万例训练后，8B 在六项空间测试的平均准确率从 52.6% 升到 65.4%。[读精读](#paper-game)

### 3. ChrestoMed｜把已有医学影像标注改成小模型可学的问答

作者把 43 个数据集的类别、框和轮廓变成题目，再按赛事公布的模态比例调整训练频次。视觉编码器冻结，只训练语言层的小适配器。2B 的开发集裁判准确率从 16.90% 到 35.60%，但模型对训练里没学过的答案类别几乎没有迁移。[读精读](#paper-med)

### 4. Splice｜用 2B 模型看视频，让另一家模型接着推理

给大模型逐层复制小模型的缓存会丢掉不少视频信息。作者用无标签视频拟合一张特征对照表，搬运较早层的视觉状态，让大模型自己完成后面的计算。以 8B 为目标，2B 同家族来源在 VSI-Bench 上从逐层缓存迁移的 47.5% 到 61.1%，接近目标自己看视频的 62.1%。[读精读](#paper-splice)

### 5. DriveTime-R1｜用边界误差区分“差一点”和“差很远”

预测时间段如果没跟真值重叠，普通交并比都会给零分。作者先用少量视频教模型输出时间段，再训练它兼顾重叠和起止时间的接近程度。7B 在交通视频定位测试上的平均交并比从 25.44% 到 45.54%。[读精读](#paper-drive)

## 技术精读

本期时间窗为 2026-12-02 至 2027-01-02，按北京时间记录 arXiv v1 首次提交。五篇按论文 ID、DOI、规范地址和标题与历史清单比对。实际执行环境为 macOS 本机补位。原文结果与本文手算例各自标注。

<a name="paper-hico"></a>

### 1. HiCoD · 分层决策信用与跨轨迹共识蒸馏

2027-01-01 北京时间首发。主实验为 Qwen3.5-9B，另测 T5-base。未核验到独立公开训练代码。[原文 v1](https://arxiv.org/pdf/2612.50856v1) · [PPO 原论文](https://arxiv.org/abs/1707.06347) · [GAE 原论文](https://arxiv.org/abs/1506.02438)

#### 1.1 同一个视频可以有不同的合理分段

每轮先从规划器采样语言子目标或停止，执行器据此产生时间区间和描述，下一轮可看前面结果。一个常见错配是“选中了倒油的正确步骤，却把倒油写成加水”，整段打低分会同时惩罚选步骤和写错词。HiCoD 先用带标注视频做分层 SFT，再对完成事件的增量评分做 PPO，最后从多个模型轨迹构造跨层监督。该方案用帧特征、语音转录和预测的步骤边界，9B 还用带时间戳的视觉关键词。

![分层规划、执行和蒸馏流程](assets/hico-method.png)

图源为 [HiCoD v1 Figure 1，PDF 第 2 页](https://arxiv.org/pdf/2612.50856v1#page=2)。上排展示多轮状态传递和三种决策的信用，下排把不同轨迹同一事件的多个版本拼成新计划，右侧指标对应 YouCook2 的完整实验。

#### 1.2 用可匹配的事件权重代替回报全平均

令 $`I,y`$ 为预测区间和描述，$`I^\circ,y^\circ`$ 为真值。$`\mathrm{loc}`$ 是 tIoU 达到四个阈值 0.3、0.5、0.7、0.9 的比例，$`\mathrm{sim}`$ 合并缩放的 METEOR 与 CIDEr-D。给前 $`k`$ 个预测与 $`M`$ 个真事件作保持顺序的一对一匹配，$`W_k`$ 是匹配最大权重和。式 5–6 给出

```math
\begin{aligned}
w&=\tfrac12\mathrm{loc}(I,I^\circ)\,[1+\mathrm{sim}(y,y^\circ)],\\
S_k&=2W_k/(k+M),\qquad r_k=S_k-S_{k-1}.
\end{aligned}
```

$`S_0=0`$，因此各轮奖励望远镜相消为 $`S_K`$。重复事件如果不增加匹配权重，却增加分母，惩罚自然出现。设实际描述相似度为 $`s_{kj}`$、从其他轨迹同一真值事件与条件 critic 估出的期望为 $`\hat s_{kj}`$，文中式 7 把描述信用写成

```math
C_k=\frac{\mathrm{loc}(I_k,I_j^\circ)}{K+M}(s_{kj}-\hat s_{kj}),
\qquad \tilde r_k=r_k-C_k.
```

$`K`$ 是完整预测的事件数，$`j`$ 为匹配真值编号。类似控制变量，若预测期望正确，条件下平均 $`C_k`$ 为零。将实际相似度替换为期望后向规划与定位发送较少受措辞波动影响的奖励，用 GAE 估优势，再用裁剪 PPO 更新。未匹配字幕的分项信用为零。

**手算示例。** 真值有两步。预测第一步定位命中四个阈值中的三个，相似度 0.6，则匹配权重 0.6，$`S_1=0.4`$。第二步若重复前者且无新匹配，$`S_2=0.3`$，第二步奖励 -0.1。在两预测两标注的例子里，若第一步描述的期望相似度仅 0.4，它的描述信用为 $`0.75(0.6-0.4)/4=0.0375`$。

#### 1.3 多条回答怎样合成一条监督

每个候选事件与其他轨迹里最像的事件取最大匹配权重，再对其他轨迹平均为共识分。只留至少两条轨迹共同找到的事件。令 $`Q(u)`$ 为某步最佳版本的共识，$`P`$ 为无明显重叠且按时间排序的计划，$`\bar M`$ 是平均轨迹长度，$`c`$ 是每步成本。式 9–10 为

```math
P^\ast\in\arg\max_P\frac{2\sum_{u\in P}Q(u)}{c|P|+\bar M},
\qquad
\mathcal L_{\mathrm{con}}=-\mathbb E_T\log p_\theta(\tau^\ast(T)\mid h_1).
```

$`T`$ 是一组轨迹，$`h_1`$ 是初始视频语境，$`\tau^\ast`$ 取最佳事件区间和具有代表性的表述并加停止标记。分子奖励不同轨迹一致，分母控制重复或过密。动态规划搜索这些计划，学生最大化示范似然，采样策略随学生指数移动平均更新。

```text
warm-start the planner and executor on supervised steps
roll out multiple plans and match events to reference intervals
estimate caption-specific credit and PPO advantages by decision
align events across sampled rollouts and assemble a consensus plan
distill planner, interval and caption tokens on the new plan
update the sampling policies by exponential moving average
```

#### 1.4 同骨干对照与计算花费

YouCook2 和 ViTT 均为有步骤标注的教学视频，9B 与单层对照用相同输入和附加视频。主骨干冻结，每个策略用 rank-64 适配器。额外的 9B 蒸馏每轮 45 个视频、48 轮共 2,160 个，起点为 SFT 和三次 RL 权重平均的中点。单张 96 GB GPU 的 9B 事件奖励训练约 1.5/1.2 小时，蒸馏约 1.9/1.5 小时，依次是 YouCook2/ViTT，未包含完整预处理预算。

![HiCoD 两个视频任务的主结果](assets/hico-main.png)

图源为 [HiCoD v1 Table 1，PDF 第 5 页](https://arxiv.org/pdf/2612.50856v1#page=5)。9B 同骨干的 YouCook2 CIDEr 从单层 RL 114.02、加整轨迹 MBR 116.71 到 HiCoD 139.86。ViTT 测试对应 65.64/67.00/74.93。YouCook2 定位 F1 44.79 到 45.71，但召回 43.39 到 41.03，精确率则 46.28 到 51.59。CIDEr 为论文缩放分数，可大于 100。

![HiCoD 训练顺序和目标消融](assets/hico-ablation.png)

图源为 [HiCoD v1 Table 2，PDF 第 7 页](https://arxiv.org/pdf/2612.50856v1#page=7)。9B 验证集贪婪解码，YouCook2 的 CIDEr 从 SFT 100.63 到事件奖励 122.25，再蒸馏 139.86。若只取最好整轨，128.85，若冻结采样器，131.04。奖励放在共识之后时 F1 46.68 高于完整方法 45.71，字幕分则较低。

**复现与边界。** 检查轨迹交叉匹配的事件去重、阈值与 critic 在未见视频上的校准，同时分开报告召回与措辞。多个轨迹一致也可能共同漏掉罕见动作，对开放式或多种合理解读的视频要谨慎判断。公开奖励对齐依赖带事件标注的训练集。

<a name="paper-game"></a>

### 2. Game as Environment · 用可见性和反捷径筛选训练空间推理

2026-12-30 首发。官方项目仓库根目录公开了说明与素材，尚未核验到完整数据引擎代码。[原文 v1](https://arxiv.org/pdf/2612.47971v1) · [作者项目](https://github.com/zecongtang0410/Game-as-Environment) · [OpenCV 相机投影文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

#### 2.1 从体素世界提取可验证问题

在生成的 Minecraft 风格场景中能直接读取物体尺寸、姿态、相机位置与朝向。作者用三维网格射线遍历给每个图像像素找首个遮挡体，由此知道哪些物体实际看得到。之后按任务模板生成视角、方向、相对距离等问题，并核验目标面积、截断、未知遮挡、边缘对比与重复。相同空间关系在不同环境和不同视角生成可控对照。

![游戏空间数据引擎](assets/game-method.png)

图源为 [Game as Environment v1 Figure 1，PDF 第 3 页](https://arxiv.org/pdf/2612.47971v1#page=3)。沿编号看场景构造、射线得到几何、空间问答合成和质量控制。可见分数来自当前视角，区别于仅凭世界表知道物体存在。

#### 2.2 数据质量由两层统计控制

对题模板 $`t`$，令 $`A_t`$ 为答案集合，$`K_t=|A_t|`$，$`c_a`$ 为答案 $`a`$ 的原始频次，$`\rho_t`$ 为允许比均匀份额高的倍数。式 3 选满足

```math
\frac{m}{\sum_{a\in A_t}\min(c_a,m)}
\leq \frac{\rho_t}{K_t}
```

的最大整数帽 $`m=M_t`$，各答案最多保留 $`M_t`$ 条。左侧是出现最多的答案在截断后可能占的份额。随后对模板内物体词 $`w`$ 和常见答案 $`a^\ast`$ 联合分组，限制其保留占比不超过模板上限与“组外同答案比例加容忍量”的较小值。这样既减少“某类题总选左”也减少“看到杯子一词就选近”。作者额外用只看文字的审计剔除易猜样本。SFT 精确公式可写为 $`\mathcal L=-\sum_t m_t\log p_\theta(y_t\mid I,q,y_{\lt t})/\sum_t m_t`$，此处 $`m_t`$ 是答案 token 掩码，常规训练无额外 RL 奖励。

**手算示例。** 三个答案的频次为 50、20、10，设 $`\rho_t=1.5`$，允许最大份额 0.5。上限 30 时最高频占 $`30/(30+20+10)=0.5`$，上限 31 就超标。先截去 20 个最高频例，再查某个物体名内部是否仍偏向这答案。

```text
generate whole worlds with controllable cameras and geometry
trace visibility and material cues for every referenced object
build spatial questions and remove ambiguous or duplicate renders
cap answer frequencies per template and control lexical group skew
audit with a text-only baseline
train answer-only SFT with the vision encoder and projector frozen
```

#### 2.3 结果、训练规模与成本口径

公开比较含 Qwen2.5-VL-3B/7B 与 Qwen3-VL-4B/8B，主表为 7B/8B。50 万例来自 33,105 个独立训练世界，完整一轮 3,907 个优化步。只更新语言骨干，AdamW、BF16、全局 batch 128、峰值学习率 $`2\times10^{-5}`$、3% warmup。数据引擎为 CPU 生成，模型训练卡型及总 GPU 小时未核验。

![Game as Environment 六项空间测试](assets/game-main.png)

图源为 [Game as Environment v1 Table 1，PDF 第 7 页](https://arxiv.org/pdf/2612.47971v1#page=7)。相同评估协议下 7B 平均 48.9%→64.4%，8B 52.6%→65.4%；8B MindCube 30.2%→52.0%。单看均值可能掩盖任务差异，例如 8B 各列起点不同。跨模型对照含视觉专家和未调大模型。

![Game as Environment 数据规模与真图混合对照](assets/game-scale.png)

图源为 [Game as Environment v1 Figure 3 和 Table 2，PDF 第 9 页](https://arxiv.org/pdf/2612.47971v1#page=9)。上方左图训练损失随样本数量下降，右图横轴为对数样本规模，真实任务的平均表现整体上行。下表的 MindCube 实图监督 10K 为 78.3%，保留实图再加 100K 游戏数据为 85.0%。另一组冻结消融中，固定视觉前端平均 62.0%，同时解冻视觉编码器和投影后为 50.8%，该组设置有别于全文 500K 主表。

**复现与边界。** 按世界划分训练和验证，统计模板频率与纯文本作答水平，报告投影遮挡和截图识别是否一致。跨域收益依赖空间结构、问答模板和预训练视觉前端。训练图像严重下采样伤害细节。省掉真实采集不等于获得所有真实环境的语义和外观分布。

<a name="paper-med"></a>

### 3. ChrestoMed · 在冻结视觉编码器的 2B 上验证数据覆盖

2026-12-30 首发。作者 GitHub 根目录公开 chrestomed、configs、data 和 docs，提供重建训练集的管线。本文讨论赛事基准上的训练设计与测量。[原文 v1](https://arxiv.org/pdf/2612.47743v1) · [作者代码](https://github.com/akaliutau/chrestomed) · [PEFT LoRA 文档](https://huggingface.co/docs/peft/main/conceptual_guides/lora)

#### 3.1 把原生任务标签编成考试请求

每个公开数据源提供类别、框或分割掩码。作者将类别变为全图问答，将框和掩码用于区域标记或定位问答，同时生成图像元信息请求。训练用固定模版近似赛事答题形式，输出简短理由加结构化 JSON。考试使用两次独立贪婪调用，第一遍回答任务问题，第二遍回答元信息问题。训练源经公开测试图片排查与数据源划分，目标类别名称可能与赛事题相通，这正是论文分析的覆盖变量。

![ChrestoMed 训练流程](assets/med-method.png)

图源为 [ChrestoMed v1 Figure 1，PDF 第 2 页](https://arxiv.org/pdf/2612.47743v1#page=2)。五个框从 43 个数据源依次到训练请求、模态重采样、LoRA 和合并权重。从相近图标注得到相近问法，同一张图可以产生多个请求。

#### 3.2 模态曝光怎样改变损失的权重

设 $`p_m`$ 为赛事公布的私有集合总体中模态 $`m`$ 占比，$`q_m`$ 为源训练请求中该模态占比。式 3 给重复系数：

```math
r_m=\min\{4,\max(1,2p_m/q_m)\}.
```

小数部分按请求的稳定哈希决定，多轮重复等价于把同一类别的目标交叉熵放入更多次更新。若不考虑裁剪，重采样之后的模态概率正比于 $`q_m r_m=2p_m`$，归一化会恢复目标配比；触发上下限时仅部分补偿。训练用生成目标的最大似然，文本与图像条件下逐 token 交叉熵忽略提示位置，没有 RL 奖励。

**手算示例。** 某模态在训练池占 5%，目标占 20%，原系数 $`2(0.2)/0.05=8`$，被限制成 4。若有 100 条该类样本，会暴露 400 次，较限制前少一半。正式得分另有任务和元信息加权，$`S=0.8T+0.2C`$，其中 $`T,C`$ 各用比例表示。举例任务 0.35、元信息 0.75 时聚合为 0.43。

```text
screen public image sets, labels, boxes and masks
convert native annotations to benchmark-shaped tasks and metadata requests
weight modality exposure using aggregate challenge frequencies
train language-side rank-16 LoRA while freezing the image tower
merge the adapter and evaluate task and metadata passes separately
report label coverage and distance to training images in separate slices
```

#### 3.3 训练配置与两种评估协议

基于 2,127,532,032 参数的 Qwen3-VL-2B-Instruct，LoRA rank 16、alpha 32、无 dropout，应用于 28 个语言层的注意力与 FFN 投影。43 源包含 41,558 个进入加权请求的图像，55,872 条独立请求加权为 109,224 条，训练约 13,653 步，每步 8 条。AdamW $`2\times10^{-4}`$、20 步 warmup，单张 24 GB L4 一次约 5.2 小时。Figure 2 的距离分析使用其论文说明的 42,244 张训练图像口径。

![ChrestoMed 本地匹配器四种子](assets/med-main.png)

图源为 [ChrestoMed v1 Table 2，PDF 第 4 页](https://arxiv.org/pdf/2612.47743v1#page=4)。本地字符串匹配使用 3,107 题，基线 8.7%，适配器 27.2% 至 28.9%。正文第 8 页报告的裁判评价口径为 16.90% 到两个选中种子的 34.41% 和 35.60%，需按对应口径比较。计数没有训练样本，四种子的计数命中从 65 到 121 不等，底座 121。模型只作一步贪婪生成，输出习惯也会影响匹配。

![训练答案覆盖与视觉距离](assets/med-ablation.png)

图源为 [ChrestoMed v1 Figure 2，PDF 第 5 页](https://arxiv.org/pdf/2612.47743v1#page=5)。左是冻结视觉特征的 UMAP 投影，右按与训练图距离五等分，区分答案见过和没见过。2,681 道排除计数及检测的题里，训练词表覆盖组约 44.2%，未覆盖 1.3%。另一个数据对照 Table 4 固定模型和优化器，Core 每条请求重复两次的 Track 3 为 0.397，加权版本四种子均值 0.404，不能把新增训练步的贡献全归到模态配比。

**复现与边界。** 先复核源数据许可和病人、玻片或过程级切分，复查公开测试去重。读本地匹配与裁判指标时固定生成和别名规则，按是否学过该答案分层。超声和数字病理的弱迁移说明，文中收益描述的是赛事任务分布而非临床效用。

<a name="paper-splice"></a>

### 4. Splice · 冻结骨干后的闭式特征适配

2027-01-01 北京时间首发。论文采用配对无标签视频求线性映射，未核验到专用公开实现。本期将其作为与梯度式蒸馏对照的轻量适配研究。[原文 v1](https://arxiv.org/pdf/2612.50862v1) · [岭回归文档](https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification) · [Transformers KV cache](https://huggingface.co/docs/transformers/main/en/kv_cache)

#### 4.1 把早期感知交给小模型

逐层缓存映射给目标注意力一组预测的 K 和 V，但不要求目标中间的计算相互一致。作者先在三等分层深上局部换回目标自己的缓存，再观察影片增益主要在哪里恢复。Splice 的实现是在切入层之前使用逐层缓存映射，切入点附近对源隐状态做一次映射，从那里开始让目标对视觉 token 运行自己的网络。问题 token 由目标处理，源侧只运行早段，目标无需再跑自己的视觉编码器。

![Splice 的模型间切入](assets/splice-method.png)

图源为 [Splice v1 Figure 2，PDF 第 2 页](https://arxiv.org/pdf/2612.50862v1#page=2)。上排是每层搬一份缓存，与图中灰色词元对应。下排把一处状态送到目标后段，由目标重新计算后续缓存。示意的一道房间问题不代表整体准确率。

#### 4.2 映射如何求解与重新缩放

配对输入用相同帧，目标每个图块对应的源图块采用面积池化。以 $`Z`$ 为配对的源特征加常数列，$`Y`$ 为目标需要的特征，$`W`$ 为未知线性映射，$`\bar I`$ 用零对角项排除偏置惩罚。$`c`$ 为源 Gram 矩阵的平均对角元素，$`\lambda`$ 由校准集确定。最小化

```math
\mathcal L(W)=\lVert ZW-Y\rVert_F^2+
      \lambda c\,\mathrm{tr}(W^\top\bar I W)
```

求导令零得到 $`Z^\top ZW-Z^\top Y+\lambda c\bar I W=0`$，所以 $`W=(Z^\top Z+\lambda c\bar I)^{-1}Z^\top Y`$。实现宜解线性方程。目标切入层 $`p`$ 对应源相对层 $`s=\lfloor pL_S/L_T\rfloor`$，$`L_S,L_T`$ 是模型深度，输入拼接 $`s`$、$`s+1`$ 残差状态和偏置。输出岭回归会收窄波动，故按协方差迹之比开根进行尺度修正：

```math
\tilde x=\hat\mu+\gamma(\hat x-\hat\mu),\qquad
\gamma=\sqrt{\mathrm{tr}(\Sigma_Y)/\mathrm{tr}(\Sigma_{\hat x})}.
```

$`\hat x,\hat\mu`$ 是预测特征与其均值，迹是各维方差的和。这一步对齐总方差，不恢复每个维度的独立相关性。

**手算示例。** 一维已中心化样本 X 为 -1、1，Y 为 -2、2，取 $`\lambda c=2`$。$`X^\top X=2`$、$`X^\top Y=4`$，斜率为 1，相较真斜率 2 收缩。预测方差为 1、真方差 4，尺度系数 2。此例说明为什么一项二次惩罚后还做总体尺度校正。

```text
run both frozen models on aligned, unlabeled calibration frames
accumulate fp64 Gram matrices for early cache and splice features
solve ridge mappings with held-out regularization selection
predict early cache and a residual state at the splice boundary
rescale values and state using calibration variance statistics
run the target remainder, then evaluate with identical question decoding
```

#### 4.3 训练数据、算力和消融

VSI-Bench 校准 133 个场景，评估 155 场景、2,416 道题，取 64 帧；RoboMME 评估 1,647 个多选决策，校准来自训练阶段视频历史。校准只用图像帧，既不看问句也不看答案。模型参数冻结，无反传。文中报告在两张 24 GB GPU 上拟合时间约 18–61 分钟。不同源-目标对各需重拟合。

![Splice 四种来源与同一个 8B 目标](assets/splice-main.png)

图源为 [Splice v1 Table 2，PDF 第 5 页](https://arxiv.org/pdf/2612.50862v1#page=5)。目标 Qwen3-VL-8B 的 VSI-Bench 无视频 32.0、自己看视频 62.1，用 2B 源的逐层缓存 47.5、Splice 61.1。因此视频增益保留率为 $`(61.1-32.0)/(62.1-32.0)\approx96.7\%`$。SmolVLM2 源为 55.7，保留率约 79%。RoboMME 的无视频对照保留当前帧，这一列分母不同。

![Splice 组件和较少校准场景](assets/splice-ablation.png)

图源为 [Splice v1 Tables 5–6，PDF 第 9 页](https://arxiv.org/pdf/2612.50862v1#page=9)。左侧同 Qwen 2B/8B，原逐层映射 47.5，加值重缩放 52.0，计算 12–23 层 57.1，再加状态重缩放 59.8，最后完整 61.1。右侧另用 Gemma 3 4B 源，7 个拟合场景加固定 26 个选惩罚场景，Splice 53.5，逐层映射 38.2。较少校准降低绝对精度而保持方法差距。

**复现与边界。** 对齐同一帧索引和空间 patch，检查位置编码、掩码和缩放前的尺度。论文的跨层现象以两任务和已测模型为限，缓存搬运也并非每个系统都节省端到端时延。应在相同目标模型下比较自己的前向、逐层映射与切入映射。

<a name="paper-drive"></a>

### 5. DriveTime-R1 · 用区间运输距离补足无交集的训练信号

2026-12-24 首发。论文声明将公开模型、数据和源码，目前未核验到专用训练仓库。任务是事后时间定位。[原文 v1](https://arxiv.org/pdf/2612.43208v1) · [Wasserstein 距离文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html) · [GRPO 教程](https://huggingface.co/docs/trl/grpo_trainer)

#### 5.1 给没有交集的有效预测一个坡度

给驾驶记录和一条含原因的事件描述，模型输出起止秒数。训练先用 20% 人标样本的解释式查询做 SFT 暖启，再对剩余样本从模型生成多个时间段。只按 tIoU 做强化学习时，离真值 1 秒和几十秒的两个区间可能同为零。作者将两个时间窗口视作各自区间上的均匀分布，再计算平均分位点移动距离。

![DriveTime-R1 两阶段 LoRA 设置](assets/drive-method.png)

图源为 [DriveTime-R1 v1 Figure 2，PDF 第 2 页](https://arxiv.org/pdf/2612.43208v1#page=2)。左边监督拟合标准时间，右边在监督产物上做奖励优化。图里视频与事件解释都进模型，奖励读取生成的区间。

#### 5.2 从端点误差推导 Wasserstein 奖励

以 $`Y=[s,e]`$ 为真区间，$`\hat Y=[\hat s,\hat e]`$ 为预测，端点误差为 $`\Delta_s=\hat s-s,\Delta_e=\hat e-e`$。两均匀分布在分位数 $`u\in[0,1]`$ 上的时间差等于从起点误差插值到终点误差：

```math
\begin{aligned}
W_1&=\int_0^1 |(1-u)\Delta_s+u\Delta_e|\,du,\\
r_{\mathrm{valid}}&=\frac{|Y\cap\hat Y|}{|Y\cup\hat Y|}
                            +\exp(-W_1/(e-s)).
\end{aligned}
```

竖线对区间表示时长，对积分内数值表示绝对值。误差同号时，绝对线性函数面积为 $`(|\Delta_s|+|\Delta_e|)/2`$。异号时，零点将它切成两个三角形，高为各端点绝对值，底长与各自高度成比例，合为 $`(\Delta_s^2+\Delta_e^2)/(2(|\Delta_s|+|\Delta_e|))`$。指数项以真事件长度归一化，保持和尺度相关。无效输出奖励 -1。有效时最大可以同时拿满重叠和边界各 1 分。

**手算示例。** 真值 [10,15]，两个候选为 [8,9] 与 [25,30]，均无交集。第一个的边界误差 -2、-6，$`W_1=4`$，奖励 $`e^{-0.8}\approx0.449`$。第二个整体平移 15 秒，奖励 $`e^{-3}\approx0.050`$。组内比较能分出远近。SFT 只对目标 token 算交叉熵，RL 用同组回报的均值与标准差归一化优势，使用 clipping 与到冻结 SFT 权重的 KL 约束。

```text
build event-plus-explanation queries with timestamp labels
train the base VLM to output intervals on the SFT subset
sample four intervals per training video and query on the RL subset
parse intervals and penalize invalid outputs
compute temporal IoU and normalized endpoint transport reward
normalize within each group and update the LoRA with reference KL
```

#### 5.3 数据、训练成本和消融

BDD-X 训练 18,188 问、4,641 个视频，BDD-TG 是 523 个视频上的 2,153 个测试事件问题。底座 Qwen2.5-VL-7B-Instruct，2 FPS、两个阶段均 LoRA rank 32、alpha 64、dropout 0.05。20% SFT 一轮后，剩余 80% 做五轮 RL，学习率分别 $`2\times10^{-5}`$ 与 $`10^{-6}`$。四张 48 GB L40S 上 SFT 1.81 小时、RL 93 小时，约 95 小时墙钟时间，按四张同时使用估计约 379 GPU 小时。组采样 8 因显存不足降到 4。

![BDD-TG 主结果](assets/drive-main.png)

图源为 [DriveTime-R1 v1 Table 1，PDF 第 5 页](https://arxiv.org/pdf/2612.43208v1#page=5)。比较同 7B 底座，mIoU 25.44%→45.54%，R1@0.7 11.24%→31.26%。其中 R1@0.7 表示第一候选的区间交并比至少 0.7。定位预训练模型最高 mIoU 30.57%，各路线的训练分布、长度和专门化数据不同。

![DriveTime-R1 奖励变体与按长度拆分](assets/drive-ablation.png)

图源为 [DriveTime-R1 v1 Table 3 和 Figure 7，PDF 第 8 页](https://arxiv.org/pdf/2612.43208v1#page=8)。左表控制五轮奖励训练，单 tIoU 的 R1@0.5 为 41.15，组合为 40.87，但较严格的 R1@0.7 为 25.55 对 25.92。右图按真值短段与长段比较 mIoU。作者的另一个消融中纯 RL 五轮为 40.42 mIoU，20% SFT 暖启再 RL 为 45.54，比较时也改变了 RL 子集覆盖。

**复现与边界。** 按原视频划分以避免共享帧泄漏，独立核查无效区间率、短长事件误差和两套非重叠距离。主要评测视频平均约 37.6 秒，恶劣天气和更长流式定位的外推尚待测试。这里的指标衡量事件时间段定位，没有测闭环驾驶结果。

## 按问题选精读

事件字幕 [HiCoD](#paper-hico) · 空间数据 [Game as Environment](#paper-game) · 2B 领域适配 [ChrestoMed](#paper-med)

跨骨干特征 [Splice](#paper-splice) · 边界奖励 [DriveTime-R1](#paper-drive)

版本、代码与裁图记录见 [来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2027-01-02/manifest.json) 和 [图表索引](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2027-01-02/assets/SOURCES.md)。
