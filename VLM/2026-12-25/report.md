# VLM 训练与后训练论文精读 · 2026-12-25

检索窗口为 2026-11-25 至 2026-12-25（北京时间），本期 5 篇，均为 arXiv v1 首发。云端日程仍暂停，本期由本机补位。

## 论文速读

### 1. STPI · 让玩游戏的模型从自己的失败中学习

模型看着游戏画面，可能认错敌人或误判距离。训练时给同一个模型多看一份模拟器记录，让它解释局面再行动。动作失败后，在新画面上反思并作下一步。只留下解释和状态相符、动作又成功的例子，删掉状态记录再让学生学习。上线只用画面，越需要长程规划的游戏越值得看反思消融。 [读精读](#paper-stpi)

### 2. Geometry of Forgetting · 微调视觉时，为什么音频能力可能退步？

研究先量出模型原有能力对哪些修改敏感，再记录不同优化器真正迈出的每一步。两个优化器就算走得一样远，碰到的敏感位置也可能不同。作者用少量旧任务样本估计敏感度，缩小这些坐标上的更新，并用打乱对应位置的对照验证效果。适合读完就想给自己的多模态微调加一套遗忘诊断的人。 [读精读](#paper-geo)

### 3. S3D-CLIP · 学会区分「红杯子」和「杯子旁的红盘子」

先请句法分析器圈出属性和关系的短语，让模型学会分别表示它们。模型接着用每种短语去图上找对应区域。部署时先按普通图文相似度找候选，再用属性和关系证据复排。适合看如何把句法监督压进小编码器，并保留大图库的快速检索。 [读精读](#paper-s3d)

### 4. ConWise-FT · 每类只有几张图时，怎样微调图文分类器？

团队预先算好冻住的图像特征，然后用同一批特征训练数百个很小的投影层。每个投影层先根据验证集与原始权重混合，再把这些权重平均成一个层。训练同时看类别文字和同类图片是否聚在一起。适合关心少样本训练和低部署成本的人。 [读精读](#paper-conwise)

### 5. VIVA · 压缩视觉 token 时，优先保留能回答问题的证据

一条训练支路知道题目和标准答案，可以找得更准。另一条只有图片和题目，从前者学习，也直接练习回答。上线时把这条支路提炼出的摘要与原始图块放在一起，在固定名额内选互补证据。适合想弄清少传视觉 token 为何能省缓存、端到端又能快多少的人。 [读精读](#paper-viva)

## 技术精读

<a name="paper-stpi"></a>

### 1. Self-Taught Policy Improvement for Vision-Language Game Agents

首发 2026-12-23。主模型为 Qwen3-VL-8B-Instruct，另有 Bigfish 上 2B、4B、8B、32B 规模实验。方法最接近本期关注的「学生当前策略采样、训练时用额外信息」路线。 [论文](https://arxiv.org/abs/2612.38204v1) · [原文 PDF](https://arxiv.org/pdf/2612.38204v1)

#### 同一模型如何同时扮演教师和学生

![STPI 训练时用真实状态，部署时从画面产生推理和动作](assets/stpi-method.png)

图源为 Figure 1，第 2 页。左侧像素模型负责最终部署。右侧增强提示提供环境状态。下方循环用增强模型生成、纠错，再把文本推理蒸馏回只看像素的模型。 [原图](https://arxiv.org/pdf/2612.38204v1#page=2)

设 $`o_t`$ 是画面，$`s_t`$ 是模拟器状态，$`w_t`$ 是显式推理，$`a_t`$ 是动作，$`z_t`$ 是环境返回的执行状态。第 $`k`$ 轮用当前参数 $`\theta_k`$ 建立增强策略 $`\pi_{\theta_k}^+(w_t,a_t\mid o_t,s_t)`$。它如何走路取决于本轮模型，所以采样会随迭代更新。第一阶段执行动作。若失败，第二阶段拿失败线索、前一步动作与推理、新图以及新状态，生成失败原因、修正推理和下一步动作。失败已消耗了一个环境步，第二阶段要在改变后的棋盘上行动。学生训练输入保留自己上线能获得的失败反馈和历史，去掉仅教师可见的真实状态。

固定的预训练模型先把生成推理解析成 JSON。用 $`E_c(w)`$ 表示它抽取的第 $`c`$ 项，$`H_c(s)`$ 是模拟器真值。$`q_c`$ 对类别做精确比对，对坐标等连续值容许误差。原文阈值 $`\tau=0.7`$。

```math
Q(w,s)=\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}q_c(E_c(w),H_c(s)),\qquad
G(w,a,s)=\mathbf 1[Q(w,s)\ge\tau\land \mathrm{Exec}(a)=\mathrm{success}].
```

$`\mathcal C`$ 是核对属性集合。一次动作成功仍可能只是碰巧选对，所以 $`G`$ 还要验证推理。教学算例中，五项属性命中四项，$`Q=0.8`$。动作成功会收这条，失败则进入反思。另一条命中三项时 $`Q=0.6`$，即使走对也丢弃。反思样本只来自原动作为失败的场景，纠正后的动作也必须成功。训练只用通过筛选的文本，真实奖励另用于策略评估和验证选点。

#### 学生损失与策略梯度联系

保留目标序列 $`y=(y_1,\ldots,y_T)`$，它包含推理、动作，必要时还有反思。$`x`$ 是删掉真实状态后的可部署输入。若 $`j\lt k`$，过往轮次以 $`\rho_j^{(k)}=\alpha\beta^{k-j-1}`$ 比例重放。论文表 5 用 $`\alpha=0.2,\beta=0.8`$。双重条件区域越少，越可能集中在容易成功的局部状态，衰减重放保留早期覆盖面。

```math
\mathcal L_{\mathrm{STPI}}=-\mathbb E_{(x,y)\sim D_k^{\mathrm{final}}}
 \sum_{i=1}^{T}\log\pi_\theta(y_i\mid x,y_{\lt i}).
```

$`D_k^{\mathrm{final}}`$ 是当前通过过滤的样本加历史重放。原文 $`3.5`$ 和附录把更新连到二元奖励的 REINFORCE。本文推演如下。固定采样分布为当前策略，且把 $`G`$ 视作给定轨迹的分数，则 $`\nabla_\theta \mathbb E_\pi[G]=\mathbb E_\pi[G\nabla_\theta\log\pi]`$。对通过事件条件化得到 $`\Pr(G=1)\mathbb E[\nabla_\theta\log\pi\mid G=1]`$。通过率只改这次梯度的尺度。用于解释过滤的代理梯度时，还要承认实际采样有特权提示、学习输入移除了提示、重放来自老策略。作者推到真实目标还依赖代理目标和真实收益的排序假设。

```text
for round in training_rounds:
    privileged_policy = add_state_prompt(current_student)
    current = []
    for frame, state in run_environment(privileged_policy):
        reasoning, action = sample(privileged_policy, frame, state)
        next_frame, next_state, status = step_environment(action)
        if state_agrees(reasoning, state, threshold=0.7) and succeeded(status):
            current.append(pixel_only_pair(frame, reasoning, action))
        if failed(status):
            correction, new_action = reflect_on_new_frame(
                next_frame, next_state, reasoning, action, status)
            if agrees_and_executes(correction, next_state, new_action):
                current.append(pixel_history_pair(next_frame, status, correction))
    current_student = supervised_update(current_student, current + decayed_replay())
```

#### 实验、成本和复现边界

![STPI 不同游戏和训练方法的结果](assets/stpi-main.png)

图源为 Table 1，第 7 页。先横读同一游戏。Full 与 act. 对比监督中是否包括推理。SFT 用预采专家演示，GRPO 与 GiGPO 用游戏轨迹。三种训练方法在同一验证协议下选择检查点，表内写的是独立测试。 [原表](https://arxiv.org/pdf/2612.38204v1#page=7)

Bigfish 全版赢率 31.3%，GRPO 6.3%，SFT 和动作监督版均为 0%。全版推理幻觉率 14.6%，初始 Qwen3-VL 是 48.3%。MiniHack 全版赢率 58.1%，SFT 53.8%，GRPO 36.9%。Crafter 全版奖励 27.9，GiGPO 20.5，动作监督版 15.2。动作监督保留采样与过滤而删掉解释目标，差值更直接指向「推理监督是训练信号」。幻觉率是作者按环境状态定义的指标，不能和通用图文幻觉分数互换。

![STPI 移除反思、真实状态、过滤及重放的消融结果](assets/stpi-ablation.png)

图源为 Table 3，第 9 页。每个数是相对完整模型变化。Crafter 移除状态使奖励少 10.9，同时推理幻觉率增 29.4 个百分点。移除反思使奖励少 6.8，Bigfish 同一消融只少 0.3。任务复杂度影响纠正样本的收益。 [原表](https://arxiv.org/pdf/2612.38204v1#page=9)

8 张 H20 的实验平台上，三任务约 23k、25k、47k 次交互，保留 15k、18k、30k；全流程 43、48、80 GPU 小时，GRPO 为 180、200、420，专家 SFT 的 5、8、30 仅算训练。成本含 rollout、反思、解析和优化。2B 同样有增益，但底模生成合格教师轨迹的能力限制上限。三类模拟环境易拿真值，迁移到真实多模态搜索要重新定义何为执行成功及可核验的证据。独立训练仓库未核实，附录可查提示、种子和超参。 [成本与规模表](https://arxiv.org/pdf/2612.38204v1#page=24) · [GRPO 入门](https://huggingface.co/docs/trl/grpo_trainer)

<a name="paper-geo"></a>

### 2. The Geometry of Forgetting Depends on the Optimizer

首发 2026-12-22。作者在 Qwen2.5-Omni-3B/7B、Qwen2.5-VL-7B 和 LLaVA-1.5-7B 上研究视觉、音频或文本之间的干扰。关键设计是用优化器实际提议的步子解释旧任务分布漂移，再做真正的双向微调。 [论文](https://arxiv.org/abs/2612.39713v1) · [原文 PDF](https://arxiv.org/pdf/2612.39713v1)

#### 为什么只看梯度余弦不够

![自然更新、谱变化与探针混合对照](assets/geo-method.png)

图源为 Figure 1，第 3 页。图 a 以旧模态前向 KL 衡量实际行为变化，图 b 检查预测干扰符号的 AUROC，图 c 用可控的谱尾改变做反向检验。独立重置优化器历史、真 FP32、同一权重起点的探针条件和连续训练应分别读。 [原图](https://arxiv.org/pdf/2612.39713v1#page=3)

$`X`$ 是正在学习的模态，$`Y`$ 是要保护的模态。$`d`$ 是优化器提议的更新方向，可能已经过动量、预调节或正交化。$`\alpha`$ 是步长，$`P_\theta^Y`$ 是旧任务条件输出分布，$`F_Y`$ 是它在起点 $`\theta`$ 的 Fisher 矩阵。前向 KL 在原点值为零，一阶项也为零。二阶泰勒展开给出下式，取期望后用 $`d^\top Fd=\mathrm{tr}(Fdd^\top)`$。

```math
 D_{\mathrm{KL}}(P_\theta^Y\|P_{\theta+\alpha d}^Y)
 \simeq \tfrac{\alpha^2}{2}d^\top F_Yd,\quad
 C_X=\mathbb E[dd^\top],\quad
 K=F_Y^{1/2}C_XF_Y^{1/2},\quad
 \mathbb E[D_{\mathrm{KL}}]\simeq\tfrac{\alpha^2}{2}\mathrm{tr}(K).
```

$`C_X`$ 是未中心化二阶矩，所以保存持续有偏的更新。$`F_Y^{1/2}`$ 先把更新坐标换到旧输出敏感的度量，$`K`$ 的特征值分布就表示干扰落在哪些方向。如果扰动太大或漂移跨许多步，起点的 Fisher 可能很快过期。本文教学例取 $`F_Y=\mathrm{diag}(9,1)`$。两步用同一个 $`\alpha=0.1`$，单位方向分别为 $`(1,0)`$、$`(0,1)`$，预测 KL 分别 0.045、0.005。哪怕方向一来自更小的原始梯度，也要看优化器实际怎样缩放它。

#### 秩预算、训练损失与保护映射

把 $`K`$ 的前 $`r`$ 个特征向量记为 $`U_r`$。在白化后的坐标里去掉 $`U_r`$ 内分量，理想均值余量是剩余特征值之和。论文把真实保护误差拆为谱尾和投影子空间、映射等偏差。高秩尾能量大时，精确找到几个首方向仍会遗忘。实际保护选项包括在 AdamW 步上按旧任务对角 Fisher 衰减坐标，以及在 Muon 的正交化之后使用静态秩低保护方向。以论文的谱软收缩写法，$`u_j`$ 是保护基，$`\mu_j`$ 是校准谱强度，$`\gamma`$ 控制阻尼。正交坐标里 $`u_j^\top d`$ 的系数除以 $`1+\gamma\mu_j`$。

```math
 \widetilde d=d-\sum_{j=1}^{r}
 u_j\frac{\gamma\mu_j}{1+\gamma\mu_j}u_j^\top d .
```

教学例中 $`d=(1,1)`$、$`u_1=(1,0)`$ 且 $`\gamma\mu_1=3`$，得到 $`\widetilde d=(0.25,1)`$。如果全模型梯度只有第一坐标，再强的阻尼也会拖慢目标任务。作者因此同时报告真实离散指标、旧输出 KL、按累计漂移 $`D_T^2`$ 归一化的量，以及不同学习率比较。核心目标仍是 EuroSAT 或 Noisy-ASR 的任务损失和优化器更新，保护层不用奖励模型。按新任务结果和保留能力联合选点才有意义。

```text
calibration = sample_old_task_items()
fisher_diag = estimate_coordinate_sensitivity(model, calibration)
for batch in target_task:
    raw_update = optimizer_proposal(gradient(target_loss(model, batch)))
    protected_update = damp_coordinates(raw_update, fisher_diag)
    apply(protected_update)
    record_cumulative_drift_and_old_task_output_kl()
evaluate_new_task_and_held_out_old_task()
```

#### 从探针到真实微调

![Geometry of Forgetting 的双向微调与打乱对照](assets/geo-main.png)

图源为 Table 3，第 6 页。左半用遥感图像分类训练并保护音频，右半用噪声语音识别训练并保护视觉。3B 的视觉训练中，Diag-Fisher AdamW 准确率 66.2%，旧音频 KL 0.0003，普通 AdamW 63.8% 与 0.0023，打乱 Fisher 坐标的对照为 61.7% 与 0.0009。后者保留整套系数分布却打乱它们的地址，控制「只是整体步变小」的一部分影响。 [原表](https://arxiv.org/pdf/2612.39713v1#page=6)

![Geometry of Forgetting 的学习率与跨模态漂移曲线](assets/geo-sweep.png)

图源为 Figure 3，第 7 页。横轴是要保护的模态输出 KL，左图纵轴是新视觉准确率，中央图是新音频词错误率。视觉侧越高越好，音频错误率越低越好。没有命中同一漂移区域时，不宜只比两曲线最外端。 [原图](https://arxiv.org/pdf/2612.39713v1#page=7)

独立探针合并后，作者对自然符号给出的 AUROC 为 0.833，但自然负例仅 35/600，零阈值召回仅 5/35。秩 8 OGD 与 Adam-NSCL 使用论文层级代理实现。Muon+SpecTR 较稳定地降低 KL，离散任务收益不一致。单张 B200 真 FP32 开销实测中，3B AdamW 每步 813.1 毫秒、峰值 59.22 GiB。对角方法是 845.2 毫秒、80.07 GiB，单次校准 11 秒、24 个样本。延长训练或换校准样本时谱基可漂移，归一化 KL 也不能替代真实旧任务分数。未核实独立训练代码。 [开销表](https://arxiv.org/pdf/2612.39713v1#page=14) · [AdamW 官方实现](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

<a name="paper-s3d"></a>

### 3. S3D-CLIP · Syntactically-Steered Subspace Distillation

首发 2026-12-23。以 CLIP ViT-B/32 做检索编码器后训练。这里的视觉语言模型是双编码器，实验衡量图文表示与匹配。 [论文](https://arxiv.org/abs/2612.38390v1) · [原文 PDF](https://arxiv.org/pdf/2612.38390v1)

#### 用解析结果约束教师查询能看哪里

![S3D-CLIP 的语法蒸馏、角色池化和两段式检索](assets/s3d-method.png)

图源为 Figure 2，第 3 页。左侧把句法 span 对齐到子词后形成遮罩，中间用属性和关系分别找图块，右侧先做单向量检索再复排。训练与上线都共享学生路径。 [原图](https://arxiv.org/pdf/2612.38390v1#page=3)

「红杯子在盘子左侧」有颜色、物体绑定与空间关系，单全局分数容易同时给相反描述高分。设 $`k\in\{a,r\}`$ 对应属性和关系。对同一句话，学生查询能读正常文本，特权查询只能注意解析器对齐到 BPE 的支持集合 $`S_k(T)`$，以及自身行。其余注意力 logits 加 $`-\infty`$ 后归一化为零。共享后几层文本参数使教师随训练移动。教师角色向量 $`z_k^p`$ 在蒸馏支路使用停止梯度，另有冻结的原版 CLIP 全局向量作锚。解析失败和截断使该角色的训练 mask 变成无效，推理可以照常走学生。

学生文本向量 $`z_k^s`$ 乘 $`W_Q`$ 得第 $`k`$ 个查询 $`u_k`$，冻结图像块矩阵 $`V`$ 乘 $`W_K,W_V`$ 给键 $`K`$ 和值 $`U`$。权重 $`\alpha_k`$ 沿图块归一化，汇聚后的证据与原全图特征进行残差融合。

```math
 \alpha_k=\mathrm{softmax}(Ku_k^\top/\sqrt d),\quad
 \widetilde v_k=\alpha_k^\top U,\quad
 s_{\mathrm{rerank}}=s_g+\lambda_a\langle z_a^v,z_a^s\rangle+
                         \lambda_r\langle z_r^v,z_r^s\rangle .
```

$`d`$ 是向量宽度，$`z_k^v`$ 是归一化后的角色图像向量，$`s_g`$ 是全局余弦。教学例中两候选全局分分别 0.66 与 0.68，属性分 0.8 与 0.4，关系分 0.6 与 0.1，用论文权重 0.20、0.15 后是 0.91 与 0.775。两段检索第一步若漏掉第一张，复排无法找回它。

#### 四项监督怎样配合

```math
 \mathcal L=\mathcal L_{\mathrm{role}}+\beta_{\mathrm{feat}}\mathcal L_{\mathrm{feat}}+
             \beta_{\mathrm{rel}}\mathcal L_{\mathrm{rel}}+
             \beta_{\mathrm{pres}}\mathcal L_{\mathrm{pres}},\qquad
 G_k^x=Z_k^x(Z_k^x)^\top .
```

$`\mathcal L_{\mathrm{role}}`$ 在每个有效角色子批内，分别计算图检文、文检图的交叉熵，以对角配对为正。非匹配条目也根据该列文字角色查询做池化。$`\mathcal L_{\mathrm{feat}}`$ 是对应学生与教师归一化向量的平方距离，除以有效项数。$`Z_k^x`$ 把有效角色向量堆成矩阵，$`G_k^x`$ 是样本间相似度，$`\mathcal L_{\mathrm{rel}}`$ 对学生、停止梯度教师的 Gram 矩阵做 SmoothL1。$`\mathcal L_{\mathrm{pres}}`$ 约束适配文本向量的全局结束 token，与冻结 CLIP 对应向量的余弦尽量接近 1。比如两张图的属性在教师空间相似度 0.9，学生只有 0.2，就有 0.7 的关系差别，即使单个学生向量对各自教师都有相似度。训练直接用这些可微损失。

```text
align_offline_dependency_spans_to_bpe(captions)
for images, captions in batches:
    image_patches = frozen_image_encoder(images)
    shared_text = frozen_lower_text_layers(captions)
    student_roles = trainable_upper_layers(shared_text, normal_mask)
    teacher_roles = stop_gradient(trainable_upper_layers(shared_text, syntax_mask))
    scores = pool_patches_per_candidate_caption(image_patches, student_roles)
    optimize(role_alignment(scores) + feature_and_gram_distillation()
             + preserve_frozen_global_text_embedding())
```

#### 实验、开销与数据边界

![S3D-CLIP 与 ViT-B 图文基线在组合性、检索和分类的比较](assets/s3d-main.png)

图源为 Table 1，第 5 页。先看同检查点的 global 与 role 两行，SugarCrepe 的 Add 分项 91.7→95.1，ImageNet-1K 分类为 69.3→72.9，MSCOCO mean Recall@5 为 80.9→83.1。C2LIP 是更强对照，其 Flickr30K mean Recall@5 为 97.0，与 role 持平。基线使用可比 ViT-B 初始化或检查点。 [原表](https://arxiv.org/pdf/2612.38390v1#page=5)

![S3D-CLIP 核心组件移除对比](assets/s3d-ablation.png)

图源为 Table 3，第 7 页。去掉关系蒸馏的 TokenRole-AUPRC 为 52.0%，完整 role 是 65.3%。去掉全局保持使 SugarCrepe++ 子项平均降到 67.8%，完整 role 为 70.9%。同表 ImageNet-1K 准确率由 72.9% 降至 66.5%，体现组合性与全局分类之间的权衡。 [原表](https://arxiv.org/pdf/2612.38390v1#page=7)

MSCOCO Karpathy train split 排除 restval，使用 224×224 图像、有效 batch 256、AdamW 训 8 epochs。单张 RTX 4090，更新文本第 10–12 层、查询、投影和池化层。预训练参数学习率 $`5\times10^{-6}`$，新参数 $`10^{-4}`$。作者报告复排的离线图库延迟权衡，未给总训练 GPU 小时。解析器错误会污染教师支路，英文 COCO 的收益无法直接推广到跨语言或开放式推理。未核实独立训练代码。 [CLIP 作者博客](https://openai.com/index/clip/) · [依存句法入门](https://universaldependencies.org/)

<a name="paper-conwise"></a>

### 4. ConWise-FT · Fine-Tuning and Blending the Image Projector

首发 2026-12-23。从 BiomedCLIP 出发，只更新图像投影原有的 393,216 个矩阵权重，分别在每类 1、2、4、8、16 张训练图下实验。 [论文](https://arxiv.org/abs/2612.39196v1) · [原文 PDF](https://arxiv.org/pdf/2612.39196v1) · [作者代码](https://github.com/alperbahcekapili/conwise-ft-midl2027)

#### 先训练类别分割，再做权重平均

![ConWise-FT 冻结主干、缓存特征、批量训练并合并投影](assets/conwise-method.png)

图源为 Figure 1，第 4 页。蓝色方块是冻结的图文主干或原始投影，红色是缓存特征之后的小矩阵，最下方是逐配置混合后平均。图像集合中每张图先生成 100 个随机裁剪或翻转视角，冻住编码器一次性提取特征。 [原图](https://arxiv.org/pdf/2612.39196v1#page=4)

冻结图像特征 $`h_i\in\mathbb R^{768}`$，图像投影 $`W\in\mathbb R^{512\times768}`$，投影结果 $`z_i=Wh_i`$。第 $`n`$ 类文本原型 $`w_n`$ 由冻结文本编码器对多种类别提示取平均。分类 logits 为 $`s\cos(z_i,w_n)`$，$`s`$ 是冻结温度尺度。交叉熵校正候选类别概率。SupCon 则对同批其他样本的相似度做 softmax，平均同类正例的负对数概率。

```math
 \mathcal L=\mathcal L_{\mathrm{CE}}+\lambda\mathcal L_{\mathrm{SupCon}},\qquad
 \mathcal L_{\mathrm{SupCon}}=
 -\sum_i\frac{1}{|P(i)|}\sum_{p\in P(i)}
 \log\frac{\exp(\widetilde z_i^\top\widetilde z_p/\tau)}
  {\sum_{a\ne i}\exp(\widetilde z_i^\top\widetilde z_a/\tau)} .
```

$`P(i)`$ 只含同类且不同索引，$`\widetilde z`$ 是单位向量，$`\tau`$ 是温度。实现应保证有正例或跳过缺正例的锚点。若代表同类、异类的指数 logits 为 7.39 和 2.72，一个正例的损失为 $`-\log(7.39/10.11)\approx0.313`$。交叉熵还会把嵌入拉向现有文本原型，即便 batch 内同类距离已经很近。以上是监督学习信号。

每组超参 $`g`$ 从同一个预训练矩阵 $`W_0`$ 出发，训练 50 epoch 后得 $`W_T^{(g)}`$。对每个独立的 $`\alpha_g`$ 在 0 到 1、步长 0.1 的网格上用验证集选点，最后统一平均。把平均式展开，就会发现每次微调的残差都以它的 $`\alpha_g`$ 单独加权。先平均再找唯一混合比例相当于让所有残差共用一个幅度。

```math
 W^\star=\tfrac1G\sum_g[(1-\alpha_g)W_0+\alpha_g W_T^{(g)}]
 =W_0+\tfrac1G\sum_g\alpha_g(W_T^{(g)}-W_0).
```

取教学例 $`W_0=(1,1)`$，两个残差为 $`(0.4,0.8)`$ 与 $`(0.4,-0.8)`$。都取 0.5，平均得到 $`(1.2,1)`$。若第二组验证集选择 0.25，结果是 $`(1.15,1.1)`$。部署只有单个矩阵，验证集仍可能选择偶然占优的插值系数。

```text
features = cache_frozen_features(augment_each_image(train))
prototypes = encode_and_average_prompts(frozen_text_encoder)
weights = repeat(pretrained_projection, 432)
for _ in range(50):
    for batch in feature_batches(features):
        weights = batched_optimize(weights, batch, prototypes)
blends = interpolate_each_with_initial_weights(weights, alpha_grid)
alpha_per_configuration = best_validation_alpha(blends)
serve(average_selected_weights(blends, alpha_per_configuration))
```

#### 效果是否来自更多参数或昂贵验证

![ConWise-FT 少样本准确率和文本提示基线](assets/conwise-main.png)

图源为 Table 2，第 7 页。读同一 shot 列再看 Mean。11 数据集五个 shot 档和随机种子协议下，ConWise-FT 67.70%，BiomedCoOp 64.17%。1-shot 为 58.75% 对 57.03%，16-shot 为 76.54% 对 72.42%。小心表中带符号的方法覆盖不同数据集或复用的验证协议。 [原表](https://arxiv.org/pdf/2612.39196v1#page=7)

![ConWise-FT 的 SupCon、插值和跨配置平均消融](assets/conwise-ablation.png)

图源为 Table 5，第 10 页。同基准与 shot 档下，去 SupCon 降至 66.44%，不插值 65.14%，先平均再做一次插值 66.37%，用验证集直接选一配置 67.08%。权重平均和模型预测集成是不同运算，作者在该实验中测得两者差距在 0.5 个百分点内。 [原表](https://arxiv.org/pdf/2612.39196v1#page=10)

在缓存特征上批量训练 432 配置，单张 A100 或 RTX PRO 6000，1-shot 和 16-shot 的中位训练时间分别 11、93 秒，每个档 33 次。应另测图像增强、编码和验证。有些同域结果可提高，也有跨域目标丢掉准确率。小验证集、预训练提示质量和目标病种分布都会影响结果。论文库可核查 medical、probes、scripts、results 路径及 README，本期未重跑这些实验。 [BiomedCLIP 模型卡](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) · [监督对比学习](https://arxiv.org/abs/2004.11362)

<a name="paper-viva"></a>

### 5. VIVA · Keep What the Answer Needs

首发 2026-12-20。用题目和图像做压缩的 prior，在训练时由读得到标准答案的 posterior 指引。实验涵盖 LLaVA-1.5-7B、LLaVA-NeXT-7B 和 Qwen2.5-VL-7B。 [论文](https://arxiv.org/abs/2612.32775v1) · [原文 PDF](https://arxiv.org/pdf/2612.32775v1)

#### 假设图上有两只猫，为何问题会决定保留什么

![VIVA 的答案教师、问题先验和共享回答模型](assets/viva-method.png)

图源为 Figure 2，第 4 页。左侧训练支路可看答案，中间推理支路只接收题目和图，右侧共用同一语言模型。共享接口在固定总预算里让压缩向量与原始图块互补。 [原图](https://arxiv.org/pdf/2612.32775v1#page=4)

问「左边那只猫戴什么」要留左猫头部和附近信息。问「相对位置」要保留两只与空间关系。设 $`x=(q,v)`$ 是问题 token $`q`$ 和原始图像 token $`v`$，$`a`$ 是标准答案。后验 $`q_\phi(z\mid x,a)`$ 与先验 $`p_\theta(z\mid x)`$ 各自有查询序列，先通过因果自注意读取题目或题目加答案，再跨注意力读图。MLP 给每个潜 token 生成均值 $`\mu`$ 与对角标准差 $`\sigma`$。$`z=\mu+\sigma\odot\epsilon`$、$`\epsilon\sim\mathcal N(0,I)`$ 令采样可沿均值、方差反传。输出空间共享投影，解码器用两条支路选出的视觉证据预测同一个 $`a`$。

#### 从 ELBO 推到可部署的双路训练

给定 $`x`$，$`p(a\mid x)=\int p(a\mid x,z)p_\theta(z\mid x)\,dz`$。在被积式乘除 $`q_\phi(z\mid x,a)`$，用 Jensen 不等式把对数移进期望，得负 ELBO 上界 $`\mathrm{NTP}_q+D_{\mathrm{KL}}(q_\phi\|p_\theta)`$。$`\mathrm{NTP}`$ 是答案所有位置的负对数条件概率之和。它是回答误差，训练没有像素重建解码器。$`q_\phi\|p_\theta`$ 方向意味着后验认为重要的潜 token 不能落到先验几乎不支持的位置。以单维高斯为例，对数密度比在 $`q`$ 下取期望，$`\mathbb E_q[(z-\mu_p)^2]=\sigma_q^2+(\mu_q-\mu_p)^2`$，得到：

```math
 D_{\mathrm{KL}}(q\|p)=\log\frac{\sigma_p}{\sigma_q}
 +\frac{\sigma_q^2+(\mu_q-\mu_p)^2}{2\sigma_p^2}-\tfrac12 .
```

教学例中两者标准差都是 1，均值差为 1，KL 为 0.5 nat，均值差缩为 0.4 后为 0.08 nat。让先验贴近答案教师还不足以保证直接用先验答得准，所以原文加上 $`\mathrm{NTP}_p`$。聚合先验 $`\widetilde p_\theta`$ 为批内条件先验的均匀混合，$`p_0=\mathcal N(0,I)`$。

```math
 \mathcal L_{\mathrm{VIVA}}=
 \left\langle\frac{\mathrm{NTP}_p+\omega\mathrm{NTP}_q}{1+\omega}
       +\beta D_{\mathrm{KL}}(q_\phi\|p_\theta)\right\rangle_{\mathcal B}
       +\lambda D_{\mathrm{KL}}(\widetilde p_\theta\|p_0).
```

$`\omega`$ 控制后验重建答案的权重，$`\beta`$ 是每例对齐，$`\lambda`$ 锚定全体混合分布。为何按批正则？在 $`\mathbb E_x[D_{\mathrm{KL}}(p(z\mid x)\|p_0)]`$ 的对数比中乘除边缘先验 $`\overline p(z)`$，就能拆成 $`I(X;Z)+D_{\mathrm{KL}}(\overline p\|p_0)`$。逐例压向相同标准高斯意味着还压低图像与题目相关的互信息。只约束边缘给不同样本的均值留下分工空间。作者用重参数化样本和 log mixture 密度估计聚合 KL。

#### 固定保留预算与可复现实现

上线丢弃后验，用先验均值。解码器的参数还和多模态投影器一起调。先把 $`K`$ 个潜候选与 $`N`$ 个原始图块并起来。覆盖目标 $`r`$ 同时来自问题和图像，候选 $`y`$ 的分数 $`c_r(y)`$ 用带温度余弦的指数和同目标下原始块的归一化常数计算。已选集合对目标的最优覆盖是 $`b_r`$，选择边际增益 $`\sum_r[c_r(y)-b_r]_+`$ 最大的候选。若两目标当前覆盖是 $`(0.9,0.2)`$，两候选分别覆盖 $`(1,0.3)`$ 和 $`(0.5,0.8)`$，边际收益分别 0.2、0.6。第二个候选补回更缺的证据。

```text
for image, question, answer in training_batch:
    visual = project(frozen_vision_encoder(image))
    prior = compress(visual, question)
    posterior = compress(visual, question, answer)
    z_p, z_q = reparameterize(prior), reparameterize(posterior)
    nll_p = answer_nll(question, greedy_cover(visual, z_p), answer)
    nll_q = answer_nll(question, greedy_cover(visual, z_q), answer)
    update_dual_path_objective(nll_p, nll_q, prior, posterior)
inference_tokens = greedy_cover(visual, prior.mean, total_budget)
```

训练用 LLaVA-665K 剔除纯文本样例，AdamW 5,000 步，学习率 $`10^{-6}`$ 和有效批 256，8 个 PPU-810e 加速器。$`K=16`$、每个潜向量 $`d_z=2048`$。附录给出 $`\omega=\beta=\lambda=10^{-6}`$，混合 KL 估计抽 100 次。总训练小时和新增参数量需另核，未核实独立训练代码。

#### 用相同 token 预算读结果

![VIVA 在 LLaVA-1.5 的九项基准与三种 token 预算](assets/viva-main.png)

图源为 Table 1，第 6 页。从同预算内横向比。64/576 token 时 VIVA 的九基准相对平均为 98.35%，微调 MMTok 是 96.92%，微调 VisionZip 94.95%，FastV 75.55%。相对值是各基准先除以未压缩分数再取平均。POPE 从 85.90 变成 80.71，而 MMMU 从 36.30 变成 39.32，相对均值掩盖了这类单项变化。 [原表](https://arxiv.org/pdf/2612.32775v1#page=6)

![VIVA 先验回答监督和聚合 KL 消融](assets/viva-ablation.png)

图源为 Table 5，第 8 页。同一 64 token 设置，去掉聚合 KL 为 97.58%，去掉先验答案监督为 97.75%，标准 ELBO 为 97.19%，完整模型 98.35%。后验蒸馏、先验直接任务监督和全局正则各有可测的贡献。 [原表](https://arxiv.org/pdf/2612.32775v1#page=8)

LLaVA-1.5-7B 的 576→64 token 在附录实测中将 prefill 从 89.5 降到 45.1 毫秒，整次生成从 550.0 降到 461.0 毫秒，KV cache 从 350.6 降到 65.4 MB，峰值显存只从 14.54 降到 14.45 GB。压缩器本身也要耗时和驻留。训练语料覆盖不足时，答题教师仍可能漏掉小字或新领域细节。上线追踪每个子任务、输入图量和生成长度的收益会比只盯 token 压缩率更有信息。 [效率表](https://arxiv.org/pdf/2612.32775v1#page=15) · [VAE 原文](https://arxiv.org/abs/1312.6114) · [PyTorch 分布与重参数化](https://docs.pytorch.org/docs/stable/distributions.html)

## 按问题选精读

- 想做学生采样、自生成推理与反思的后训练，从 [STPI](#paper-stpi) 比较监督解释与只监督动作。
- 想微调视觉又保住音频或语言输出，从 [Geometry of Forgetting](#paper-geo) 看旧任务 Fisher、随机打乱和算力匹配。
- 想把组合性监督放到小检索模型上，从 [S3D-CLIP](#paper-s3d) 看句法教师和同检查点复排。
- 想在极少样本上训轻量分类器，从 [ConWise-FT](#paper-conwise) 看缓存特征、插值和跨配置权重平均。
- 想降低视觉 prefill 和 KV 容量，从 [VIVA](#paper-viva) 找相同 token 预算的强基线与端到端实测。

本期逐篇核对 arXiv v1、历史清单与公开实现入口。教学算例和伪代码是复述机制的简化，实验结果沿用论文条件。 [检索与去重清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-25/manifest.json) · [原图出处](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-25/assets/SOURCES.md)
