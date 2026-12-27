# VLM 训练与后训练论文精读 · 2026-12-27

检索窗口为 2026-11-27 至 2026-12-27（北京时间）。本期收录五篇。云端日程仍暂停，本期由本机补位。

## 论文速读

### 1. OIF · 给三维模型纠错时，让它真的参考场景

模型见到熟悉的问法时，可能先猜答案，再用另一套常见答案替换原来的猜测。OIF 先找出空看文字和加看场景都被同一错答案带偏的训练样本。然后冻结底模，只给它一条同时接收文字和场景的新纠错支路。其余样本继续跟原模型学习，避免纠错影响太多题。 [读精读](#paper-oif)

### 2. AnomalyPruning · 多裁几块看小瑕疵，但把视觉预算给到该看的地方

高分辨率检测会把全图和多个局部一起送入模型。作者先按纹理重复程度给每个局部不同的保留额度，再让浅层的小分支学习深层注意力。上线时由小分支及早选出更值得看的图块，深层只处理留下的部分。 [读精读](#paper-anomaly)

### 3. Propose, then Execute · 让 4B 模型提议方向，由地图执行器走路

模型从路线文字和画面提议短距离动作，执行器用深度、位姿和行人位置规划具体走法。训练时把执行器放进模拟环境。先回放成功轨迹给模型做模仿，再比较同一路线的多次尝试做强化学习，最后验证哪种检查点更适合提交。 [读精读](#paper-nav)

### 4. CM² · 把图文训练集压小，同时让每张图还配得上那句话

图像与文字各做一次聚类，最后再配对，可能把两类相近但不同的东西凑到一起。CM² 让图片和原配文字相互预测对方应该落在哪个槽位，并让所有槽位分到样本。最后把每一槽的图像向量生成图片，文字向量找训练集中最接近的句子，得到可训练的小数据集。 [读精读](#paper-cm2)

### 5. FlashRobo · 让机器人策略把推理花在难例上

同一个任务有时很快就能做成，有时值得多想。作者只在模型经常成功的场景中优先奖励短轨迹，然后用策略自己的输出训练小草稿模型，由原模型批量核对草稿。最后优化双卡解码，把生成量、每步生成量和每步耗时三个瓶颈拆开测。 [读精读](#paper-flash)

## 技术精读

<a name="paper-oif"></a>

### 1. OIF · 限制三维问答纠错支路能学到什么

arXiv v1 为 2026-12-18。研究用 Chat-Scene 和 3D-LLaVA 测试语言先验。对同一题把场景拿掉，如果适配引起的输出变化仍大量保留，提升可能来自重新学了一层答题偏好。作者称此现象为 Shortcut Relocation。 [论文](https://arxiv.org/abs/2612.30240v1) · [PDF](https://arxiv.org/pdf/2612.30240v1) · [作者仓库](https://github.com/lixiangqi707/OIF)

#### 风险样本与冻结底座

![OIF 冻结模型并添加居中双线性交互，按风险选损失](assets/oif-method.png)

图源为 Figure 3，第 6 页。语言向量与场景向量分别居中、投影，再逐维相乘。风险集用标准答案纠错，其余样本用冻结父模型的分布约束。只有图中的三个线性矩阵更新。 [原图](https://arxiv.org/pdf/2612.30240v1#page=6)

对文本 $`L`$，$`\ell(L)`$ 取情境描述与问题的冻结 token 向量平均。对三维场景 $`X`$，$`s(X)`$ 拼接冻结物体特征的均值、标准差、最大值及 $`\log(1+K)`$，$`K`$ 是物体数。两者用 SQA3D 训练集的行加权统计量逐坐标中心化、标准化得到 $`\widetilde\ell,\widetilde s`$。将修正 $`\Delta h`$ 加到最后 decoder 隐状态，在答案 token 位置广播。$`W_L,W_X`$ 把两边投到同宽的秩 $`R=512`$，$`W_O`$ 投回 decoder 维度。

```math
 \Delta h(L,X)=W_O\big[(W_L\widetilde\ell(L))\odot(W_X\widetilde s(X))\big].
```

$`\odot`$ 是按坐标乘。令参考分布 $`Q_{\mathrm{ref}}=P_L\otimes P_X`$，即分别从语言和场景的经验边缘随机独立抽。在这个约定下固定语言时，乘积里的场景项平均为零，所以 $`\mathbb E_{Q_{\mathrm{ref}}}[\Delta h\mid L]=0`$；同理固定场景也为零。实际训练仍用原始配对，因此这项证明只针对指定参考和新增隐状态修正，不直接保证真实配对上的答案一定因场景改变。教学例取语言 2，场景经居中后为 $`+1,-1`$ 且等概，各映射在一维为 1，则修正为 $`+2,-2`$，平均 0。若改成相加，修正为 3 和 1，平均仍留下语言项 2。$`W_O=0`$ 初始化让模型首步复现底座行为。

#### 哪些题学标准答案

先用盲模型找出其答案与真值不同的 13,159/26,623 行。再用冻结父模型在文字条件和完整条件下分别计算真值相对盲模型错误回答的平均 token 对数概率差。两个差均不为正才进入严格风险集，最后 5,162 行。$`m_i=1`$ 表示第 $`i`$ 行入集，$`C_0`$ 是冻结底座，$`p_i`$ 为相同真值前缀下的 token 分布，KL 使用教师到学生的方向。

```math
 \mathcal L_i=m_i\mathcal L_{\mathrm{CE},i}+
   (1-m_i)D_{\mathrm{KL}}\big(\mathrm{sg}[p_{C_0,i}]\|p_{\mathrm{OIF},i}\big).
```

$`\mathrm{sg}`$ 停止梯度，CE 是标准答案负对数似然。比如底座真值对错答案的差在文字条件为 -0.3，加场景后为 -0.1，归为风险。若第二个差为 +0.2，场景已经扭转偏见，走分布保留。盲模型预测只用于划分样本。方案是带风险掩码的监督训练与蒸馏，没有环境奖励。

```text
risk = mark_blind_conflicts_persistent_under_both_parent_inputs(train_rows)
for row in train_rows:
    parent = frozen_parent_logits(row, teacher_forced_prefix=True)
    correction = output_map(text_map(center_text(row)) * scene_map(center_scene(row)))
    logits = frozen_head(parent.hidden + correction)
    loss = cross_entropy(logits, row.answer) if risk[row] else forward_kl(parent, logits)
    update_only_interaction_maps(loss)
```

主模型只更新 5.77M 参数，bf16、AdamW、峰值学习率 $`10^{-4}`$、global batch 128，训一轮 208 步。3D-LLaVA 迁移仍用同秩和一轮预算，有效 batch 32、峰值 $`2\times10^{-5}`$。论文 A800 数字是推理测量，训练 GPU 小时未核实。作者仓库目前可读到 README，复现主要参考补充材料的配置与风险定义。 [训练附录](https://arxiv.org/pdf/2612.30240v1#page=19) · [KL 与交叉熵接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html)

#### 成绩和「看图」指标分别看

![OIF 在 Real-3DQA 和 3D-POPE 与不同去偏方法比较](assets/oif-main.png)

图源为 Table 1，第 7 页。Real-3DQA 的严格准确率 EM 由父模型 17.91 到 19.60，放松匹配 EM-R 由 22.49 到 24.44，Dir-VRS 从 19.69 到 20.58，但整体 VRS 从 11.90 到 11.57。3D-POPE 准确率 72.01→72.19，而 F1 从 77.38 到 77.20。先验使用减少和所有视觉子项一齐提升是两个不同指标。 [原表](https://arxiv.org/pdf/2612.30240v1#page=7)

![OIF 保持预算时改变交互形式或风险样本的对照](assets/oif-ablation.png)

图源为 Table 3，第 9 页。三次运行 OIF 的 EM-R 为 24.56±0.26，等参数 Full-BM 23.36±0.18，匹配大小的随机风险集 23.71±0.42。主效应和交互共存的结构给出更大的可选函数族，但这组训练没有得到更高分。测试时模型仍可能通过冻结原支路使用语言先验，压缩物体集合统计也可能丢失局部空间细节。 [原表](https://arxiv.org/pdf/2612.30240v1#page=9)

<a name="paper-anomaly"></a>

### 2. AnomalyPruning · 让浅层分支学习深层注意力

首发 2026-12-24。以 LLaVA-OneVision-7B 做工业图像异常分类。全图帮助识别物体，局部裁剪帮助发现小瑕疵。高分辨率不能简单换成所有局部一律剪一半。 [论文](https://arxiv.org/abs/2612.40326v1) · [PDF](https://arxiv.org/pdf/2612.40326v1) · [作者仓库](https://github.com/HUST-SLOW/AnomalyPruning)

#### 两次裁剪的预算

![AnomalyPruning 的局部预算分配与深浅注意力蒸馏](assets/anomaly-method.png)

图源为 Figure 2，第 3 页。进入 LLM 前按冗余分别给全图和局部份额，LLM 浅层再按预测的题目相关性统一选 token。橙色是可训练的浅层分支，深层教师只负责训练分布。 [原图](https://arxiv.org/pdf/2612.40326v1#page=3)

设 $`R_c`$ 是局部裁剪 $`c`$ 的冗余 proxy，由两项均值加起来，一项是裁剪内各 patch 对局部特征均值的余弦，另一项将裁剪映回全图，计算这块全图特征对其区域均值的余弦。平均一致度越高，看起来越重复。用 $`p_c=\mathrm{softmax}_c(-R_c/\tau)`$ 算优先级。$`N`$ 是每裁剪原始 token 数，$`n`$ 是裁剪数。目标总裁剪率 $`\rho`$ 带阶段系数 $`\lambda`$，令局部总预算 $`B=\lceil nN(1-\lambda\rho)\rceil`$。$`k_{\min}`$ 是每个裁剪最少 token，$`\gamma`$ 让数额之和等于 $`B`$，用最大余数分配得到整数。

```math
 \widehat K_c=k_{\min}+\min(\gamma p_c,N-k_{\min}),\qquad
 \sum_c\widehat K_c=B .
```

教学例两块裁剪，最少各 4，余额 12。若 $`p=(0.75,0.25)`$ 且均未封顶，保留 13 和 7。满幅图另有自己的保留量 $`\lceil N(1-\lambda\rho)\rceil`$。这项估计能优先保存变化多的局部，也可能把正常复杂纹理当重要内容。

#### 训练时同一序列，部署时从压缩序列预测

训练把未剪的图文序列同时送给冻结主干和浅层分支。分支挂在第 $`s=2`$ 层，复制 3 到 5 层初始化。用最后输入提示位置查询所有输入 key，截取视觉列并做跨头平均，再在所有视觉列归一。$`p_T(i),p_S(i)`$ 分别是教师最终层和学生分支对第 $`i`$ 个视觉 token 的概率。

```math
 \mathcal L_{\mathrm{KD}}=\sum_{i\in\mathcal V_{\mathrm{full}}}
     p_T(i)\log\frac{p_T(i)}{p_S(i)} .
```

若教师在两块图上的概率为 $`(0.8,0.2)`$，浅层给 $`(0.5,0.5)`$，KL 为约 0.193 nat。浅层给 $`(0.75,0.25)`$ 时约 0.007 nat。概率只表示教师注意力，不等同于真实瑕疵标注。部署时分支接收已做预算剪枝和合并的序列，最终保留 $`\lceil N(1-\rho)\rceil+\lceil nN(1-\rho)\rceil`$ 个视觉 token。训练看完整、推理看压缩输入，因此可复现时应另外测蒸馏在不同裁剪率的偏差。

```text
for image, prompt in visa_training:
    states, deep = frozen_backbone_with_attention(full_tokens(image, prompt))
    shallow = copied_branch_attention(states[layer_two])
    optimize_kl(visual_probabilities(deep), visual_probabilities(shallow))
visual = keep_crop_tokens_using_redundancy(test_image)
visual = early_joint_selection(visual, copied_branch, target_keep_count)
answer = finish_frozen_decoder(visual, prompt)
```

AnyRes 的每张图或裁剪缩放 384×384，取 SigLIP 第 21 层用于图像特征与排序。$`\tau=0.05,k_{\min}=4,\lambda=0.7`$。只在 MMAD 的 VisA 子集对预测头做 AdamW 一轮，学习率 $`5\times10^{-5}`$，验证用 MVTec AD 和剔除 VisA 后的 MMAD。A100 是效率测试硬件。训练总 GPU 小时、分支实际参数数目未核实，作者仓库已核对 README 和许可。 [LLaVA-OneVision 项目](https://llava-vl.github.io/blog/2024-08-05-llava-onevision/) · [MVTec AD 基准](https://www.mvtec.com/company/research/datasets/mvtec-ad)

![AnomalyPruning 在三档预算的准确率和首 token 延迟](assets/anomaly-main.png)

图源为 Table 1，第 7 页。70% 目标剪枝下 MVTec AD 为 91.01%，未剪 91.18%，同档 PyramidDrop 89.57%。首 token 910.31→294.69 ms，后 prefill KV 392.52→75.81 MiB。MMAD 同档 62.02%，未剪 60.85%。比例和实际模型成本会随视觉与文本序列长度变化，首 token 指标也不等于整段生成。 [原表](https://arxiv.org/pdf/2612.40326v1#page=7)

![AnomalyPruning 移除预算分配或注意力蒸馏的组件消融](assets/anomaly-ablation.png)

图源为 Table 2，第 7 页。在同 70% 预算下，MMAD 的两阶段朴素基线为 52.37%，只加自适应预算 53.08%，只加蒸馏为 61.87%，完整 62.02%。在这组对照中，加入深浅注意力对齐的增益最大。小而低对比的缺陷、高密度正常纹理和分支泛化是适合复查的场景。 [原表](https://arxiv.org/pdf/2612.40326v1#page=7)

<a name="paper-nav"></a>

### 3. Propose, then Execute · 把导航语义和局部规划分开训练

首发 2026-12-23。RoboWorld Challenge 的 HA-VLN 2.0 仿真。Qwen3-VL-4B 从公开 SimpleVLN 检查点开始，语言策略看 RGB，地图侧额外看深度和位姿。 [论文](https://arxiv.org/abs/2612.38127v1) · [PDF](https://arxiv.org/pdf/2612.38127v1) · [赛事](https://roboworld2026.github.io/)

#### 从短动作提议到执行

![4B 导航器提议短目标，深度地图与格点执行器规划](assets/nav-method.png)

图源为 Figure 1，第 2 页。导航器读取命令、最近画面和历史采样，输出若干短动作。执行器把前两个短动作转换成局部目标，再按离散的前进、转头和俯仰动作规划。 [原图](https://arxiv.org/pdf/2612.38127v1#page=2)

输入最多取八张过去图加当前图，RGB 历史保留至 200 张。每个提议由 0.25 米平移与 15 度转动离散化，目标最远 1.5 米。地图由深度投影到 5 厘米格点。动态行人由检测器和深度定位，和静态障碍分开记录。每个前进边先筛不可行，再计算：

```math
 c_{\mathrm{fwd}}=1+\overline c_{\mathrm{clear}}+4u_{\mathrm{blind}}+160p_{\mathrm{risk}} .
```

$`\overline c_{\mathrm{clear}}`$ 是扫掠采样点的近障碍、近行人和未见区域成本平均，$`u_{\mathrm{blind}}`$ 是扫掠区域未观察的比例，$`p_{\mathrm{risk}}`$ 来自 27 KB 的小 CNN，输入为局部占用、地面及未观测三通道。仿真训练和早停分别使用 51 场景的 95,977 步、另 9 场景的 15,108 步。教学例两条同长可行动作，第一条有 $`0.1`$ 的未见比例、预测风险 $`0.02`$，第二条分别 0.35 与 0.002。设近障碍代价同为 0.2，则成本 4.8 和 2.92。对两个候选做 A* 的后续路径比较，单边选择还会受整条路径影响。

#### 先模仿成功轨迹再做在线策略更新

从 10,681 条有至少 4.5 米起终点距离的 HA-R2R 训练任务抽样。前三轮 RFT 各抽 2,000 条任务，各跑两次，最多保留一条。需在目标 3 米内停下、进成功圈后未离开、总动作不超过 400 且输出可解析。成功的 STOP 样本重复，加大其模仿频率。基础损失是目标动作回答的负对数似然。半轮训练，LoRA rank 8、scale 16、有效 batch 8、AdamW $`10^{-4}`$。完成三轮后进行 30 步 GRPO，每次基本 32 任务组、每组 8 条，混合结果组过少可再加任务。

```math
 A_{i,t}=g_i\left(R_i-\frac1{G-1}\sum_{j\ne i}R_j+\delta_{i,t}\right).
```

$`R_i`$ 是整条轨迹奖励，含成功停步的 +1、临近目标的 bonus、进度及误停、离圈、格式错等惩罚。$`\delta_{i,t}`$ 是非 STOP 查询的局部进度信号。$`g_i`$ 表示组内到达情况，全到达时 0，全未到达时 0.5，混合时 1。示意例四条得分 $`(1,0.6,-0.1,0)`$，第一条局部进度 0.05，则其组相对优势约 0.883。GRPO 用概率比区间 $`[0.8,1.3]`$，无 KL 项，LoRA rank 32、scale 64、AdamW $`10^{-5}`$。最后再做一轮 RFT，与 GRPO 检查点比较。VLM 训练耗时和硬件在报告中未核实。

```text
navigator = load_public_simple_vln()
for stage in [rft, rft, rft, grouped_rl, rft]:
    rollouts = sample_agent_with_lattice_executor(navigator, train_episodes)
    if stage is rft:
        navigator = imitate_selected_arrivals(navigator, rollouts, duplicate_stop=True)
    else:
        navigator = update_from_group_relative_progress(navigator, rollouts)
```

![本地五组导航配置的同条件比较](assets/nav-main.png)

图源为 Table 1，第 5 页。在 300 条 val unseen 选模样本关闭主动环视时，加地图执行器使分数 20.58→38.57，碰撞率 0.789→0.239，但平均终点误差 4.05→4.54 米。三轮 RFT 达 43.41，GRPO 达 46.62，最后 RFT 为 45.05。作者选择最后 RFT 版本参加测试，在 Phase 2 拿到第五，考虑了完整验证集上动作额度被耗尽更少的现象。挑战复现核验与这 300 条本地结果分开。 [原表](https://arxiv.org/pdf/2612.38127v1#page=5)

![验证轨迹上行人、不可达局部目标和回退转向](assets/nav-case.png)

图源为 Figure 2，第 6 页。线是运行轨迹，绿色圆圈标起点、蓝色方框标停止点，橙点是近路行人。这个例子里局部目标屡次不可达，回退转向改变视角后才继续。模拟器可用位姿、传感器与碰撞反馈，论文验证不能替代实体部署测试。公开专用训练实现未核实。 [原图](https://arxiv.org/pdf/2612.38127v1#page=6) · [Habitat 仿真文档](https://aihabitat.org/docs/habitat-sim/)

<a name="paper-cm2"></a>

### 4. CM² · 把成对图文训练数据压缩到同编号槽位

首发 2026-12-23。用于训练图文检索模型的数据蒸馏。两座向量库中相同编号对应同一图文概念，让冻结的生成器能读出有效图文训练样本。 [论文](https://arxiv.org/abs/2612.38161v1) · [PDF](https://arxiv.org/pdf/2612.38161v1) · [作者代码](https://github.com/SaharR1372/CM2)

#### 图预测文，文预测图

![CM² 冻结图文编码器，相互预测并生成成对样本](assets/cm2-method.png)

图源为 Figure 2，第 4 页。左侧将原配对编码。中间每种特征既预测自己的分槽，也计算平衡目标分槽给另一模态。右侧加入同编号对比和位置约束，随后才生成实际图与匹配文字。 [原图](https://arxiv.org/pdf/2612.38161v1#page=4)

设 $`m\in\{I,T\}`$ 分别为图与文。冻结 CLIP 编码结果 $`e_i^m`$ 单位归一为 $`z_i^m`$。$`C^m\in\mathbb R^{K\times d}`$ 是 $`K`$ 个可训练模式，行在比较时单位归一。$`p_i^m=\mathrm{softmax}(C^mz_i^m/\tau_p)`$ 表示自由预测的模式分布。$`Q^m`$ 是给整批求出的平衡分配，$`S^m`$ 为模式与样本的相似度矩阵。目标匹配要让大相似度获较多质量，同时用熵平滑，并令每行和为 $`1/K`$、每列和为 $`1/|B|`$。

```math
 Q^m=\arg\max_Q\left(\sum_{k,i} Q_{ki} S^m_{ki}
                    -\epsilon\sum_{k,i}Q_{ki}\log Q_{ki}\right),\qquad
 q_i^m=|B|Q^m_{:,i}.
```

正则使最优分配形如 $`Q_{ki}\propto u_k\exp(S_{ki}/\epsilon)v_i`$，分别缩放行列满足目标质量就是 Sinkhorn 迭代。教学例两模式两配对，即使两个样本的自由预测都是 $`(0.9,0.1)`$，平衡目标也须给每个模式一半总质量。接着图像预测对应文字的目标 $`q_i^T`$，文字预测对应图像目标 $`q_i^I`$。若一对的文字目标 $`(0.2,0.8)`$，图像预测 $`(0.9,0.1)`$，单向交叉熵约 1.86；预测改为 $`(0.3,0.7)`$，约 0.526。共同编号由真实配对引导。

#### 同编号对比与原向量尺度

$`\mathcal L_{\mathrm{CM}}`$ 把归一化模式跨模态作双向 InfoNCE。同编号正样本得较高相似度，不同编号是负样本。对齐方向不确定原始向量的范数。令 $`\mu_k^m`$ 是平衡分配给该模式的原始特征均值，$`\mathrm{sg}`$ 表示该统计量不反传。添加单位尺度的锚定损失，使训练出的模式能直接给生成器用。

```math
 \mu_k^m=\frac{\sum_iQ^m_{ki}e_i^m}{\sum_iQ^m_{ki}},\qquad
 \mathcal L=\mathcal L_{\mathrm{swap}}+\lambda_{\mathrm{mode}}\mathcal L_{\mathrm{CM}}
       +\sum_m\frac1K\sum_k
           \frac{\|c_k^m-\mathrm{sg}[\mu_k^m]\|_2^2}{\|\mathrm{sg}[\mu_k^m]\|_2^2}.
```

若某个模式 $`c=(2,0)`$、均值 $`\mu=(1,0)`$，归一化方向一致，锚定损失为 1，说明合成编码器仍接收更大的向量。若模式移到 $`(1,0)`$ 为 0。最终选最近的原 caption 作文字，图像模式交给冻结 unCLIP 生成 224×224 图片。无 RL 奖励。下游用这些合成图文对做双向 InfoNCE。

```text
images, captions = cache_frozen_clip_embeddings(paired_training_corpus)
for _ in range(1000):
    image_codes, text_codes = balanced_sinkhorn(images, captions, mode_banks)
    loss = swapped_prediction(image_codes, text_codes)
    loss += mode_contrastive_alignment() + anchor_to_raw_corpus_means()
    update_only_mode_banks(loss)
dataset = [(decode_image(img_mode), nearest_caption(txt_mode))
           for img_mode, txt_mode in paired_modes()]
```

冻结 CLIP ViT-L/14，$`d=768`$，优化器 AdamW，全批 1,000 次。基准超参 $`\tau_p=\tau_m=0.1,\epsilon=0.05`$，每次平衡归一 3 次。作者一张 A100 上报告 Flickr30K、$`K=1000`$ 时模式挖掘 79 秒，生成器 100 个去噪步约 80 分钟，编码和下游训练另算。作者代码有训练、评估入口及配置。 [时间附录](https://arxiv.org/pdf/2612.38161v1#page=17) · [CLIP 作者解读](https://openai.com/index/clip/)

![CM² 与其他数据蒸馏方法在跨架构检索上的对照](assets/cm2-main.png)

图源为 Table 1，第 5 页。Flickr30K 上 $`K=300`$、NF-ResNet50 下 CM² 平均召回 40.14，PDS 37.57，TESLA-VL 29.93。附录两数据集、四预算、两下游主干的 16 格对 PDS 全赢，平均差 Flickr30K +2.60、MS-COCO +1.61。指标是双向 Recall@1/5/10 平均。原协议用测试集挑检查点，因此作者另做了验证选点的锚定复核。 [原表](https://arxiv.org/pdf/2612.38161v1#page=5)

![CM² 的跨模态预测、对比和锚定消融](assets/cm2-ablation.png)

图源为 Table 2，第 8 页。$`K=500`$、Flickr30K、NF-ResNet50 下，把完整流程的 44.61 与去锚定直接解码的 41.23 比，检索差 3.38 点。有意义的尾部概念可能违反均衡槽位假设，被分割或合并。生成采样和编码器预训练图文分布都可能影响压缩质量，论文的检索结果也未检验新数据用作开放式推理的作用。 [原表](https://arxiv.org/pdf/2612.38161v1#page=8)

<a name="paper-flash"></a>

### 5. FlashRobo · 用长度奖励与 on-policy 草稿压缩机器人推理

arXiv v1 为 2026-12-22。PEAR-27B 用于机器人任务推理与动作，实验主要在仿真。收录此篇是为了看能迁移到更小模型的后训练和草稿蒸馏。 [论文](https://arxiv.org/abs/2612.36461v1) · [PDF](https://arxiv.org/pdf/2612.36461v1) · [作者项目](https://xiyuanyang45.github.io/FlashRobo/) · [代码](https://github.com/xiyuanyang45/FlashRobo)

#### 奖励短的成功，对罕见成功保留宽容

![FlashRobo 与同规模 PEAR 在四种设定的生成 token 数](assets/flash-method.png)

图源为 Figure 2，第 5 页。每组蓝灰为 PEAR、橙为 FlashRobo，设上限 128k。比较的是每局所有生成 token，包括失败局，不包含观察 token。横轴变短可能同时来自每次少想与动作次数不同。 [原图](https://arxiv.org/pdf/2612.36461v1#page=5)

每步采 12 个场景，每场景 8 条。$`L_i`$ 为生成 token 数加上每次决策固定税 $`c`$，$`L_{\min}`$ 是同场景成功条目中的最短长度。$`p`$ 是成功比例。当不到或等于一半成功时 $`\lambda(p)=0`$，之后线性增加到 1。$`f`$ 是长度分数保底。失败得 0，成功按下式打分：

```math
 r_i=1-\lambda(p)\left[1-\max\left(f,\frac{L_{\min}}{L_i}\right)\right],
 \qquad A_i=r_i-\frac1G\sum_{j=1}^{G}r_j .
```

教学例八条全部成功且最短 4,000、当前 8,000，$`f=0.6`$，则当前得 0.6。若只有六条成功，$`\lambda=0.5`$，同样长度得 0.8；若只有四条，得 1。最短成功始终得 1。每次决策也计虚拟 token 费用，因此把同一段推理拆成更多交互并不能免费。GRPO 只做组均值中心化，省略除以标准差。LoRA rank 64 调注意力与 Gated DeltaNet 投影，学习率 $`2\times10^{-5}`$、76 步，约 8 张 H100 用 28 小时（约 224 GPU 小时，本文算术换算）。LIBERO 的 $`c,f`$ 为 900、0.60，RoboDojo 为 2,500、0.75。

#### 草稿匹配策略自己的输出

五层 DFlash2 读 27B 隐状态，一次提议后续七个 token。首先在 PEAR-27B 的 6,490 个 LIBERO 轨迹（3.76 亿生成 token）上训 60,000 步，再用 FlashRobo 的 296 局训 3,000 步，第二阶段离线接收增益约 0.2%。成功和失败序列都进草稿训练。教师给自己的下一 token 分布，训练目标是期望可接受长度。以下给出标准投机采样的直觉推导，实际采用论文引用的块式接受训练。

设草稿对 token $`x`$ 的概率为 $`q(x)`$，主策略为 $`p(x)`$。草稿先按 $`q`$ 抽样，再以 $`\min(1,p(x)/q(x))`$ 接受。对全部 token 加总，一步平均接受率为 $`\sum_x\min(p(x),q(x))`$。拒绝时补主模型与草稿之间的正残差，接受部分和补齐部分合起来恢复 $`p`$。教学例 $`p=(0.7,0.3)`$、$`q=(0.5,0.5)`$，平均接受率 0.8。若每位置条件接受率均为 0.8，七个位置连续接受的期望数是 $`\sum_{j=1}^{7}0.8^j\approx3.16`$，这只计算草稿前缀，实际每次验证产出还依赖补偿 token 和上下文。论文实测的接受长度为 4.06，原 PEAR 草稿 3.20，PEAR 重训草稿 4.04。草稿训练总 GPU 小时未核实。

```text
for scenes in training:
    rollouts = sample_eight_attempts_per_scene(policy, scenes)
    policy = update_grpo(policy, success_and_soft_length_reward(rollouts))
for prefix in robot_policy_rollouts:
    train_draft_with_policy_distribution(prefix, maximize_expected_acceptance=True)
while robot_waits_for_action:
    block = draft_propose(seven_tokens=True)
    commit_verified_prefix_using_target_policy(block)
```

#### 三处加速合在一起才算控制延迟

从纯解码近似读作 $`t_{\mathrm{think}}\approx(N_{\mathrm{gen}}/a)t_{\mathrm{step}}`$，$`N_{\mathrm{gen}}`$ 是生成数，$`a`$ 每次验证平均接受 token，$`t_{\mathrm{step}}`$ 是单次验证耗时。双卡持久 kernel 将一批算子融合，执行步之间用 NVLink 汇总分片。与同权重同草稿的 SGLang 对比，步长 8.2→4.6 ms，刚好区分了工程吞吐和策略训练收益。等待首 token、传感器开销和实际运动时间还要另算。 [投机采样原理](https://arxiv.org/abs/2211.17192)

![FlashRobo 在训练任务、未见任务和未见机械臂上的成功率](assets/flash-main.png)

图源为 Table 3，第 10 页。128k 预算，LIBERO 74.3 对 PEAR 71.6，LIBERO-Pro 63.6 对 62.6，未见机械臂 RoboLab-120 33.3 对 31.7。专训 LIBERO 的动作模型在该训练域达 96.9，不能把仿真子任务表现混为通用胜率。主文八个 64k/128k 配置中七个较好，RoboDojo 128k 低 1.8 点。 [原表](https://arxiv.org/pdf/2612.36461v1#page=10)

![逐项加入后训练、草稿模型与双卡 kernel 后的延迟](assets/flash-ablation.png)

图源为 Figure 6，第 9 页。面板 a 的横轴为平均思考秒数，过长一行截轴。PEAR 起点 18.2 秒，硬件等效对照后约 4.3 秒，再加入压缩推理、草稿与 kernel 到 1.3 秒。面板 b 用中位长度加 0.3 秒首 token 延迟估算决策频率。原结果是仿真，长尾和上下文增长都会拖慢策略，物理控制闭环仍待验证。 [原图](https://arxiv.org/pdf/2612.36461v1#page=9)

## 按问题选精读

- 做三维偏差诊断，从 [OIF](#paper-oif) 看居中交互和风险掩码。
- 想微调轻量模块保住图像细节，从 [AnomalyPruning](#paper-anomaly) 看跨层蒸馏。
- 想把执行器接进 4B 策略训练，从 [导航报告](#paper-nav) 看拒绝采样、组奖励和闭环。
- 想缩小配对图文训练集，从 [CM²](#paper-cm2) 看交叉预测与生成分布锚定。
- 想把生成延迟拆成可测的训练变量，从 [FlashRobo](#paper-flash) 看长度奖励与草稿模型。

实验结果沿用论文条件，本期未重跑训练。 [检索与去重](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-27/manifest.json) · [原图出处](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-27/assets/SOURCES.md)
