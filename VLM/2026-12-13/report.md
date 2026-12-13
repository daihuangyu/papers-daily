# 2026-12-13 VLM 后训练论文精读

## 论文速读

### 1. VED-OPD｜老师的判断里，哪一部分真的来自图像？

老师看清某个局部后改变了看法，这个改变比老师和学生之间的全部差异更可能来自视觉。作者让同一个老师看两次，一张原图，另一张只降低标注区域的细节，四周及同一病例的其他图仍保持清楚。

如果老师看到细节后的改判方向与它想纠正学生的方向一致，就把这部分纠正分配给学生。它既能提高被细节支持的词，也能压低被反驳的词。学生上线后仍读原图，不用额外区域标注。[精读](#paper-ved)

### 2. VEC-TTA｜答题前练几步，再把改动清掉

小模型先给眼前这张图出几道辅助题，再用自己刚生成的答案临时训练。训练先要求照片稍微变亮或变暗时答案保持一致，再要求同一个答案在有照片时比在纯黑图上更有把握。

每题训练完就重置小适配器，不积累到下一个请求。它用更多计算换当前题的视觉依赖，和训练一个以后所有题都能用的新模型是两种成本口径。[精读](#paper-vec)

### 3. MoSMaVL｜先看少量帧搞清楚谁在动，再逐帧描边

镜头在动时，静止物体也会在画面中移动；水波和影子在变，但通常不是要跟踪的物体。作者先挑少量有变化且清楚的帧，用微调后的小模型在这些帧上给运动物体编号和画框。

分割模型从框向前和向后传播，填好帧间的掩码。分段时留一帧重合，让相邻片段里的同一个物体沿用编号。[精读](#paper-mos)

### 4. GeoZip｜把整段视频的三维线索压进少量记号

普通视频模型早期看到的帧还读不到未来画面。作者把一串几何记号放在所有帧和问题之后，保证它能读完整个片段。训练时，小重建器只能通过这些记号去复原三维老师看完全部帧后提取的特征。

训练结束，三维老师和重建器都可移除。记号仍作为提示词的一部分帮助模型回答空间问题，特别适合比较 2B 模型能用多小的额外推理开销学习多视角几何。[精读](#paper-geo)

### 5. JoyAI-Retail-VL｜先练有改进空间的难题，再合并各业务老师

模型先读商品、图文和通用语料，再交替做监督微调和强化学习。强化学习时，同一个问题采多份答案，优先更新已经偶尔答对、还不够稳定的题。第一轮筛出的好解法再用于第二轮监督学习。

最后多个业务老师在同一学生回答上评分。如果某次更新会损害另一项业务的学习方向，就缩去冲突部分，同时保留一部分原更新力度。报告重点看 4B 版本，并标明哪类实验没有公开成本和独立消融。[精读](#paper-joy)

## 技术精读

窗口为 2026-11-13 至 2026-12-13。首次公开日按原始发布记录，本文图表及页码采用固定 arXiv v1。报告由 macOS 本机沿用已有 SSH 补位，托管环境绑定尚未验证。手算和分析用例均与原论文实测分开。MM-SkillRouter 的 arXiv 虽新，ACM 同文已于 11 月 9 日在线发表，因此未计入。[ACM DOI 记录](https://api.crossref.org/works/10.1145/3841452.3841490)

<a name="paper-ved"></a>

### 1. VED-OPD｜对齐局部证据之后，限定老师的纠正幅度

**Visual Evidence Direction-driven On-Policy Distillation for Medical Visual Reasoning**，2026-12-08 首发。另有 12 月 10 日的 v2，同一论文。学生 Qwen3.5-4B，冻结老师 Qwen3.5-27B。本节讨论公开问答训练和基准，无专用代码、模型或作者博客可核验。[arXiv 版本记录](https://arxiv.org/abs/2612.14095) · [固定原文 v1](https://arxiv.org/pdf/2612.14095v1)

![VED-OPD：清晰和局部降质教师、预算及正反证据](assets/ved-method.png)

图源：原文 Figure 2，p.4。上方三分支共享问题与学生前缀；中段清晰老师减降质老师得到证据，清晰老师减学生得到普通纠正；下方从夹角与幅度决定预算，分给上调和下调，最后反传给学生。图上柱子为说明用。[原图所在页](https://arxiv.org/pdf/2612.14095v1#page=4)

#### 用同一老师、同一上下文测量视觉变化

$`I_j`$ 是第 $`j`$ 张病例图，$`M_j`$ 是所有标注框的像素并集，$`D`$ 将每边缩到约 10% 再最近邻放大。清晰视图保留原图，降质视图 $`I_j^-=(1-M_j)\odot I_j+M_j\odot D(I_j)`$。无标注的同病例图不变。学生从全图采样，冻结老师按每个学生已输出的前缀预测下一个 token。三份概率统一放在学生 top-100 加「其余词表」共 101 个桶，尾项为余下概率和，避免把教师分到尾部的质量直接丢掉。

设 $`\mathrm{clr}(p)_i=\log p_i-\mathrm{mean}_j\log p_j`$。记清晰、降质教师与学生的 CLR 为 $`\phi_+,\phi_-,\phi_s`$。$`u=\phi_+-\phi_-`$ 给出图像细节的方向，$`r=\phi_+-\phi_s`$ 给出老师的完整纠正。$`u_i-u_j`$ 直接等于该视觉干预前后「词 $`i`$ 对词 $`j`$」log-odds 的变化。减均值去除 softmax 共同分母带来的常数项。

```math
\begin{aligned}
\beta&=\arg\min_{a\ge 0}\tfrac12\|r-au\|_2^2+\tfrac\lambda2 a^2
       =\frac{[\langle r,u\rangle]_+}{\|u\|_2^2+\lambda},\\
b&=\beta\|u\|_2,\qquad \lambda=10^{-3}.
\end{aligned}
```

$`[x]_+=\max(x,0)`$，$`\lambda`$ 是岭惩罚。对 $`a`$ 求导是 $`a(\|u\|^2+\lambda)-\langle r,u\rangle`$，负的解投影到零，故方向冲突时视觉分支无预算。Cauchy–Schwarz 给 $`b\le\|r\|_2`$，把纠正幅度限在普通教师的差距以内。

#### 分配正反证据，再求有效目标

将 $`u`$ 逐项拆为 $`u^+=\max(u,0)`$、$`u^-=\min(u,0)`$。用其与 $`r`$ 的正内积 $`s_\pm=[\langle r,u^\pm\rangle]_+`$ 分预算，$`\pi_\pm=s_\pm/(s_++s_-+\epsilon)`$，$`w_+=\min(.8,\pi_+)`$，$`w_-=\pi_-`$。$`\hat u^\pm`$ 将每支除以自身 L2 范数加 $`\epsilon=10^{-8}`$。分出的预算加起来至多 1，上调的截断份额不会挪给另一支。

```math
v=b(w_+\hat u^++w_-\hat u^-),\quad
\Delta=\mathrm{clip}(v,-20,20),\quad q=\mathrm{softmax}(\phi_s+\Delta).
```

词对 log-odds 改变量为 $`\Delta_i-\Delta_j`$。裁剪、中心化均不增大 L2 范数，因此 $`\|\mathrm{clr}(q)-\phi_s\|_2\le b`$。手算例：三桶的学生均匀，$`u=(1,-1,0),r=(.6,-.2,-.4)`$。忽略微小稳定项，$`b\approx .565`$，权重 .75/.25，$`\Delta\approx(.424,-.141,0)`$，目标概率约 (.450,.256,.294)。第一对候选的对数优势增加 .565。普通蒸馏直接用全 $`r`$，会把第三桶往下压得更重。

```math
\begin{aligned}
\ell&=D_{\rm KL}(p_s\|q)+\omega D_{\rm KL}(p_s\|p_+),\\
\omega&=.1\,\mathrm{clip}\left(1-\frac{\|v\|_2}{\|r\|_2+\epsilon},0,1\right),\\
q_{\rm eff}(i)&\propto q(i)^{1/(1+\omega)}p_+(i)^{\omega/(1+\omega)}.
\end{aligned}
```

$`p_s`$ 是活学生概率，$`p_+`$ 是清晰教师。$`q,\omega`$ 构造后停止梯度。两次反向 KL 展开后，$`\sum_i p_s(i)\log p_s(i)`$ 共出现 $`1+\omega`$ 次，其余目标项取 log 后线性相加，所以等价于对几何混合目标做加权反向 KL 加一常数。对每个前缀的权重仍是 $`1+\omega`$。视觉预算小时锚点可保留少量通用教师信号。

```text
for case in annotated_cases:
    clear, degraded = full_images_and_region_degraded_twins(case)
    for y in student.sample(question, clear, n=8):
        for prefix in y:
            p, p_plus, p_minus = pooled_same_prefix_scores(prefix, clear, degraded)
            u, r = form_centered_directions(stop_gradient(p), p_plus, p_minus)
            q, anchor = make_bounded_target(u, r, stop_gradient(p))
            accumulate(reverse_kl(p, q) + anchor * reverse_kl(p, p_plus))
update_student_only()
```

#### 数据、实验与局限

MedThinkVQA 6,689 个唯一训练病例，补齐 6,720 行，最多 20 张图/例，留出 720 问。区域由 GPT-6.1 Sol 用病例图、来源上下文及答案生成、校正。更新学生全参 280 步，24 例/步×8 rollout，温度与 top-p 均为 1，输入/输出上限 8,192/4,096 token。AdamW 预热 10 步至 $`2\times10^{-6}`$，权重衰减 .01。具体卡型、训练墙钟、区域标注费用未披露。

![VED-OPD：同源留出集和四个外部队列的准确率](assets/ved-main.png)

图源：原文 Tables 1–2，p.5。左表的同骨干结果，基础 36.94%、标准 OPD 40.56%、VAD 42.22%、Med-R1 43.89%、VED 45.56%。右表 ChestAgentBench 为 63.75%，OPD 54.38%、VAD 58.13%。公开权重零样本组与所训学生的监督条件不同。Vision-OPD 保留 4B EMA 自教师，也与 27B 师生消融区别开。[原图所在页](https://arxiv.org/pdf/2612.14095v1#page=5)

![VED-OPD：与视觉方向对齐如何改变 token 组成](assets/ved-tokens.png)

图源：原文 Figure 3，p.6。词图和下方比例都来自筛选后的高改动位置；临床词占比由直接目标 18.9%、筛过 24.4%、限幅后 23.5%。右下看相邻词在预算目标的相对改动。词类别审计是对过程的诊断，需与答题率对照。[原图所在页](https://arxiv.org/pdf/2612.14095v1#page=6)

![VED-OPD：固定题目后循环改变答案位置](assets/ved-tests.png)

图源：原文 Figure 4，p.8。均值与五轮都对分别为 46.7%、24.3%，VAD 41.1%、19.7%。右侧分别按所显示位置和长度排序看偏好。附录还用同面积错位掩码检查证据选择；自动区域和自动理由审核会共同影响结论。建议保存每个病例掩码、去除视觉的对照、解析失败率及分组区间。研究结果属于已筛选的医疗问答，不涉及临床部署验证。[原图所在页](https://arxiv.org/pdf/2612.14095v1#page=8) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/en/distillation_trainer)

<a name="paper-vec"></a>

### 2. VEC-TTA｜为每题临时优化图像证据一致性

**VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models**，2026-12-09。测试 SmolVLM2-2.2B-Instruct、Qwen3-VL-2B-Instruct。未核验到专用代码、权重或作者博客。纳入理由是它实际执行局部梯度适配，成本在请求时发生。[arXiv](https://arxiv.org/abs/2612.14657) · [原文 v1](https://arxiv.org/pdf/2612.14657v1)

![VEC-TTA：问题构造、视觉一致性和有图对黑图校准](assets/vec-method.png)

图源：原文 Figure 2，p.3。从左往右读 QEE、IEC、CEC。第一段产生监督样本；第二段训练弱增强的一致性；第三段对照同一答案在有图、黑图下的得分。骨干冻结，每题适配器起点相同。[原图所在页](https://arxiv.org/pdf/2612.14657v1#page=3)

#### 先构成题内伪标签，再让小改图的预测稳定

QEE 给输入 $`(I,q)`$ 生成辅助的可观察子问题和等义问题，在原图上独立解码。另生成一个固定亮度或对比度扰动，复用原问题答案。黑图答复只用来写考虑先验的新问法，把原图放回去并使用原图答案。合计五条监督。$`(J_k,q_k,y_k)`$ 是第 $`k`$ 条图、问题和伪答案。训练时只掩住提示与填充位置并计算答案 token 损失。

```math
\ell(J,q,y)=-\frac1{|y|}\sum_{t=1}^{|y|}
      \log p_{\theta,\phi}(y_t\mid J,q,y_{\lt t}).
```

$`\theta`$ 是冻结底座，$`\phi`$ 是可训练 LoRA。IEC 在每步为银行里每条图重新采样弱增强 $`\tilde J_k`$。令 $`p,\tilde p`$ 为同一伪答案前缀上的全词表预测。两个 KL 各有一个停止梯度的教师，分别推动原图和增强图的学生分支。在下式中尖括号表示对题内样本平均，SKL 还按有效答案 token 平均。

```math
\begin{aligned}
D_{\rm SKL}&=\tfrac12\left\langle
D_{\rm KL}(\mathrm{sg}[p]\|\tilde p)+D_{\rm KL}(\mathrm{sg}[\tilde p]\|p)\right\rangle,\\
L_{\rm IEC}&=\langle\ell(J_k,q_k,y_k)\rangle
+\lambda_w\langle\ell(\tilde J_k,q_k,y_k)\rangle+\lambda_{\rm KL}D_{\rm SKL}.
\end{aligned}
```

$`\lambda_w=.5,\lambda_{\rm KL}=.1`$。一致性本身允许两个视图一同答错，伪标签拟合提供共同参考。反过来伪目标也可能错，弱增强「保持题意」尤其在问颜色、对比度或暗光细节时应单独验证。

#### 再让同一答案更依赖有内容的图

```math
\Delta_k=\ell(J_k^{\rm black},q_k,y_k)-\ell(J_k,q_k,y_k),\qquad
L_{\rm CEC}=\frac1N\sum_{k=1}^{N}\log(1+\exp(-\Delta_k)).
```

$`N=5`$ 为银行条数。正差越大，有图更支持答案。对 $`\Delta_k`$ 的梯度为 $`-1/[1+\exp(\Delta_k)]`$，差很小或负时推得更强。手算例：有图 NLL .95、黑图 .65，差 −.30，损失 .854；若有图 NLL 降到 .55、黑图升到 .90，差 .35，损失 .533。CEC 可通过降低有图 NLL 或升高黑图 NLL 达成，所以用真证据区域和无关区域遮挡再区分机制。没有 RL 奖励，都是单题内的可微损失。

```text
for image, query in evaluation:
    phi = fresh_adapter_from_same_initialization()
    bank = construct_five_pseudo_examples(frozen_model, image, query)
    for _ in range(5): update_lora(iec_loss(bank, resample_weak_views=True))
    for _ in range(5): update_lora(cec_loss(bank, same_size_black_counterparts=True))
    yield answer_original_query(image, query, phi)
    discard_adapter_and_optimizer_state()
```

#### 提升、成本和对照范围

LoRA rank 4、alpha 8，AdamW $`10^{-4}`$，每题 IEC 与 CEC 各 5 步，在 8 张 A6000 上做全部实验。QEE 还需额外解码。作者未公开统一单题秒数、总 GPU 小时和批处理吞吐。临时更新发生在每题，复测要把问法生成、弱增强、两阶段前反传及最后生成一起计入成本，并与同预算的多采样比较。

![VEC-TTA：两种小骨干与五个基准的对比](assets/vec-main.png)

图源：原文 Table 1，p.6。COCO 用 ROUGE-L，其余为准确率，Avg 仅作异质指标的论文汇总。SmolVLM 的 Quest 45.5→VEC 54.9，Qwen 的 Quest 49.38→VEC 52.1。SmolVLM COCO 尤其从 TTAdapt 15.9 到 45.3，需复核输出格式、题型与打分敏感性。[原图所在页](https://arxiv.org/pdf/2612.14657v1#page=6)

![VEC-TTA：独立去除 IEC 或 CEC、扫描伪样本数量和低秩容量](assets/vec-ablation.png)

图源：原文 Table 2 与 Figure 3，p.7。SmolVLM QEE 配方固定，二者皆无、只 IEC、只 CEC、完全版本的 COCO 为 8.8、44.2、26.1、45.3。下方横轴是题内样本数、rank 与损失权重，超过 4–5 条后收益趋缓。Fig.4 则测先训练 IEC 再 CEC 对比同时优化。[原图所在页](https://arxiv.org/pdf/2612.14657v1#page=7)

![VEC-TTA：证据遮挡、同面积控制遮挡和纯黑输入的差异](assets/vec-control.png)

图源：原文 Table 3，p.8。以 SmolVLM 为例，完整图准确率 39.3，遮真证据 23.2，遮控制区域 38.6。相比 IEC-only，证据与控制 NLL 差 ES 从 .25 到 .65，纯黑与证据遮挡差 PG 从 .80 到 .32。黑图既是代理也可能是分布外图像；局部遮挡组能检查收益是否只来自识别黑色。没有精确预算相同的统一对比。[原图所在页](https://arxiv.org/pdf/2612.14657v1#page=8) · [PEFT LoRA 教程](https://huggingface.co/docs/peft/en/developer_guides/lora) · [SmolVLM2 模型卡](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)


<a name="paper-mos"></a>

### 3. MoSMaVL｜训练 VLM 在关键帧给运动物体框和编号

**Moving Object Segmentation via Motion-Aware Vision-Language Localization**，2026-12-09。Qwen3-VL-8B-Instruct 加 LoRA，输出框；SAM2 Hiera-Tiny 传播掩码。未核验 MOS-Instruct 文件、专用 LoRA、作者博客或训练仓库的公开入口。[arXiv](https://arxiv.org/abs/2612.14860) · [原文 v1](https://arxiv.org/pdf/2612.14860v1)

![MoSMaVL：关键帧、结构化运动定位和双向掩码传播](assets/mos-method.png)

图源：原文 Figure 1，p.3。左上抽帧，右侧 VLM 从片段生成框、类别、ID，左下框送入 SAM2，箭头显示相邻关键帧之间的双向传播。稀疏框监督来自运动标签。[原图所在页](https://arxiv.org/pdf/2612.14860v1#page=3)

#### 对运动做定义，再挑代表帧

运动实例在场景坐标系里位置、姿态、朝向或形状发生变化。镜头平移使背景像素变化，影子与水流也会变；标签在这些情况下依照物体运动定义。设 $`\tau`$ 是上次入选帧，$`t`$ 是当前帧，$`d_t=t-\tau`$。$`Q_t`$ 用灰度图的 NIQE 衡量失真，越小越可信。ORB 比较同一局部对应，HSV 直方图比较整体颜色分布。两帧都可提 ORB 时，令 $`n_t,n_\tau`$ 为关键点个数，$`n_{\rm match}`$ 为汉明距离至多 48 的双向最近匹配数。

```math
C_t^{\rm orb}=1-\frac{n_{\rm match}}{\min(n_t,n_\tau)},\qquad
C_t=\beta_o C_t^{\rm orb}+\beta_h C_t^{\rm hist}.
```

$`C^{\rm hist}`$ 为色相、饱和度的直方图距离。无描述子用直方图一支。阈值按 $`\theta_0-\gamma d_t`$ 下降，保障静态较长时能再定位；仍需质量和最小间隔过门槛。作者设 $`\beta_o=.75,\beta_h=.25,\theta_0=1,\gamma=.025,Q_{\max}=20,d_{\min}=8`$，触发后在 ±2 帧中选通过时间和质量限制且 NIQE 最低的帧。手算：100、120 个 ORB 点，60 对匹配，变化 .4；直方图 .8，综合 .50。间隔 12 时阈值 .70，当前不会触发；间隔 22 时阈值 .45，质量合格则进入窗口挑选。质量不合格时仍须等待。

#### 只训序列化框，后处理才建稠密轨迹

每个 VLM 子窗口至多 6 帧，相邻窗口共享 1 帧。框 $`b=(x_1,y_1,x_2,y_2)`$ 归一化到 [0,1]。视频级 ID 跨帧一致，框用固定顺序序列化。$`\mathcal K`$ 是有序关键帧集合，$`y_\ell`$ 是输出中计数、ID、类和框的词元。用标准监督目标训练：

```math
\mathcal L_{\rm SFT}=-\sum_{\ell=1}^{L}
\log p_\theta(y_\ell\mid Q(\mathcal K),y_{\lt \ell}),\qquad
b_{\rm px}=(Wx_1,Hy_1,Wx_2,Hy_2).
```

$`W,H`$ 是像素宽高，$`Q(\mathcal K)`$ 是图帧与指令输入，$`L`$ 是有效回复长度，输入部分掩蔽。没有 RL；稠密掩码用于生成紧边界框及评估。640×480 的 $`(.1,.2,.4,.5)`$ 像素框是 (64,96,256,240)。推理在重合帧按 IoU 从大到小一对一匹配，只收正重合；未匹配者新建 ID。双向到相邻关键帧及视频边界，相同 ID 的逐像素 logit 取 max。阈值 3.5，跨 ID 抢一个像素时取最高 logit。重叠区域较小的误匹配和跨段遮挡会让错误传播。

```text
frames = quality_gated_change_sampling(video, min_gap=8, window_radius=2)
chunks = chunks_with_one_shared_frame(frames, max_frames=6)
for chunk in chunks:
    boxes = parse_valid_structured_output(tuned_qwen, chunk)
    associate_ids_at_shared_frame_by_positive_iou(boxes)
for frame, object_id, box in all_prompt_boxes:
    propagate_both_ways_with_sam2(frame, object_id, box, until_neighboring_keyframe)
return merge_by_per_id_max_logit_and_resolve_conflicts(threshold=3.5)
```

#### 训练预算、测量和误差来源

320 视频、652 运动轨迹、52 类、30K+ 随机采帧指令。Kubric 50、Dynamic Replica 30、MOSEv1 60、YouTubeVOS 180。合成用运动元数据，真实视频人工排除仅由视角、反射或阴影引起的混淆。256/64 按视频分训练与验证，YouTubeVOS-moving 测试序列从调参与选提示中排除。单 RTX A6000、一台 i9-10940X，LoRA r=32，attention 与 MLP 投影，batch 2、学习率 $`2\times10^{-5}`$、3 epochs；总训练时长和峰值显存未披露。

![MoSMaVL：四来源组成的运动指令数据](assets/mos-data.png)

图源：原文 Figure 2，p.4。左边是合成、渲染和真实帧，中间显示随机帧组与结构答案，右边是可用掩码与类别。30K+ 指令并非 30K 独立视频，复现应按视频分组计算。[原图所在页](https://arxiv.org/pdf/2612.14860v1#page=4)

![MoSMaVL：前景联合掩码与实例区分的结果](assets/mos-main.png)

图源：原文 Tables II–III，p.8。$`J`$ 为掩码 IoU，$`F`$ 为边界精确率和召回率的调和平均，J&F 为二者均值。Grouped YouTubeVOS 83.6，SegAny 75.5；DAVIS2016 88.2，低于 SegAny 90.9。Instance DAVIS2017-moving 83.3 对 SegAny 80.5。外部结果混合引自文献与作者复跑。Table IV 的 35 s/序列是完整离线运行，不能当视频实时逐帧延迟。[原图所在页](https://arxiv.org/pdf/2612.14860v1#page=8)

![MoSMaVL：训练和帧选择消融，以及真值框和 ID 的上界测试](assets/mos-ablation.png)

图源：原文 Tables V–VI，p.9。YouTubeVOS grouped 的完整版/等距帧/去指令微调/仅前向 SAM2 为 83.6/80.2/53.8/81.5。右表固定关键帧和 SAM2，DAVIS2017-moving 用全部真值框和 ID 以及正确实例数得到 87.2。只换已匹配框不会补回漏检，因此须区分上界设定。复现先测识别运动、框召回、ID 相同率，再分别测掩码准确度和延迟。[原图所在页](https://arxiv.org/pdf/2612.14860v1#page=9) · [SAM2 官方代码](https://github.com/facebookresearch/sam2) · [ORB 文档](https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html)

<a name="paper-geo"></a>

### 4. GeoZip｜把跨帧三维教师特征蒸馏到一段短提示

**Latent Geometry Compression for Spatially Intelligent Multimodal LLMs**，2026-12-09。主设置 Qwen3-VL-2B/8B，另验 InternVL3.5-2B 和 Qwen2.5-VL-3B，教师是冻结 VGGT。未验证 GeoZip 专用代码、权重或作者博客。[arXiv](https://arxiv.org/abs/2612.15037) · [原文 v1](https://arxiv.org/pdf/2612.15037v1)

![GeoZip：全视频特征教师、几何提示 token 和轻量预测器](assets/geo-method.png)

图源：原文 Figure 2，p.3。顶端 VGGT 的全局注意力读取所有帧，橙色虚线预测器只读几何 token，监督沿橙线流回学生。几何 token 在所有视频帧和问题之后，能访问整个场景。预测器和教师只在训练图上。[原图所在页](https://arxiv.org/pdf/2612.15037v1#page=3)

#### 让信息在正确位置汇合

因果学生的第一帧视觉 token 只能看第 1 帧，若要求它复现双向教师融合未来帧后的几何，目标要求超出当前感受野。GeoZip 把 $`K`$ 个共享嵌入的几何 token 和两个边界 token 放到问题后、答案前，它们在位置编码上彼此不同。前向段 $`[X_v;X_q;G;y]`$ 中，$`X_v`$ 是帧特征，$`X_q`$ 是问题，$`G`$ 是几何段，$`y`$ 是答案。只有答案参与语言预测。推理预填充 $`G`$，额外处理 $`K+2`$ 个 token，无须生成它们。

令 $`H_G\in\mathbb R^{K\times d}`$ 是最终层几何向量，$`d`$ 为学生宽度。训练时预测器先做 $`Z=\mathrm{LN}(H_G)W_{\rm in}`$。$`M`$ 个可学习查询 $`Q`$ 先 cross-attention 读 $`Z`$，再加 RoPE 做自注意力和 FFN，四个预归一化块，最后线性投到教师宽度 $`C`$。固定 $`M=1,024`$，输出沿扁平轴插值到教师长度 $`N\le4096`$。查询参数为所有样本共享，预测器不能绕过几何向量取当前视频。$`K=128`$ 时若 $`N=4096`$，token 计数压缩比为 32；这不是字节压缩率或互信息的直接估计。

```math
\begin{aligned}
\mathcal L_{\rm geo}
&=\frac1N\sum_{n=1}^{N}
 \left[1-\cos(\widehat y_n,f_n)+\frac{\|\widehat y_n-f_n\|_2^2}{C}\right],\\
\mathcal L&=-\sum_{\ell}\log p_\theta(y_\ell\mid X_v,X_q,G,y_{\lt \ell})+\lambda\mathcal L_{\rm geo}.
\end{aligned}
```

$`f_n`$ 是每视频逐通道标准化后的 VGGT target，$`\widehat y_n`$ 是预测的对应项，$`\lambda=1`$。余弦约束方向，平方误差还保比例尺度。例：某 token 教师 (1,0)，预测 (2,0) 时余弦项 0，均方 .5；预测 (0,1) 则余弦项 1，均方 1，总 2。视觉编码器冻结，学生 LLM、视觉投影、几何嵌入和预测器更新。没有逐步奖励。

```text
cache = precompute_joint_vggt_features(videos, spatial_downsample=True)
for sampled_frames, question, answer in spatial_training_examples:
    geo_states, logits = vlm(visual_tokens, question, prefilled_geo_tokens, answer)
    recovered = interpolate(predict_from_geo_queries(geo_states), cache.length)
    optimize(answer_cross_entropy(logits) + cosine_and_mse(recovered, cache.standardized))
export_vlm_and_geo_token_embeddings_without_teacher_or_predictor()
```

#### 训练账和如何分离数据、计算与几何监督

VSI-590K 加 VLM-3R 的 VSI 子集，共 798K QA，视频问答只来自 6,077 个唯一视频。论文报告每个视频平均约 96 次，从固定密采样帧网格做随机轻微抖动以配合缓存。每个视频 32 帧，每帧至多 128 视觉 token，预测器宽 512。8 A100、总 batch 128，1 epoch，小规模约 30 h（240 GPU 小时）、8B 约 48 h（384 GPU 小时）；另算教师特征预提取。骨干与视觉投影学习率 $`10^{-5}`$，几何嵌入与预测器 $`10^{-4}`$。

![GeoZip：VSI-Bench 与跨域单图多图的精度和开销](assets/geo-main.png)

图源：原文 Tables 1–2，p.6。主表 2B 通用基座 53.2/26.1 TFLOPs/281.2 ms，GeoZip-2B 71.6/26.7/282.1 ms。8B 为 73.2/84.5/597.8 ms，对 GeoThinker-8B 的 72.6/232.7/1933.7 ms。VSI 有超过 5K 室内视频题，延迟在单 A100 的特定输入上测得；他法输入分辨率/帧数可能不同。下表跨域是多任务平均，GeoZip-2B 45.9 接近 Cambrian-P-7B 46.3。[原图所在页](https://arxiv.org/pdf/2612.15037v1#page=6)

![GeoZip：同数据控制、注入位置和几何 token 数消融](assets/geo-ablation.png)

图源：原文 Table 3 与 Figure 3，p.7。同数据监督基线已从通用的 53.2 升到 69.5；全局几何 71.6，空 token 69.6，逐帧视觉监督 70.5，加在线 VGGT 72.2 但需 106.2 TFLOPs。几何 token 数曲线的峰值在 128 附近，右图训练重建损失更低未必推理更好。[原图所在页](https://arxiv.org/pdf/2612.15037v1#page=7)

![GeoZip：几何探针和跨层跨帧注意力](assets/geo-probe.png)

图源：原文 Figure 4，p.8。左图是相对原 2B 模型的姿态和点坐标误差降低，橙色是预测器输出特征。右图按层、帧读注意力，后几层覆盖变广。可线性/轻量解码和注意力覆盖都不能单独证明回答一定通过几何 token。复现可比较将 128 个特征置乱、替换的差值，确保同训练视频隔离、同帧预算和缩放设置。[原图所在页](https://arxiv.org/pdf/2612.15037v1#page=8) · [VGGT 官方仓库](https://github.com/facebookresearch/vggt) · [VSI-Bench 作者项目](https://vision-x-nyu.github.io/thinking-in-space.github.io/)

<a name="paper-joy"></a>

### 5. JoyAI-Retail-VL｜低成本 4B 中整合强化学习与多教师后训练

**JoyAI-Retail-VL: E-Commerce Native Multimodal Foundation Models**，2026-12-10。架构有 4B/27B dense、35B-A3B MoE。本节主要写共享的后训练机制及 4B 测量。未核验到该专用模型的可下载权重、训练代码、完整语料或独立作者博客。[arXiv](https://arxiv.org/abs/2612.16321) · [原文 v1](https://arxiv.org/pdf/2612.16321v1)

![JoyAI-Retail-VL：不同尺寸的多模态结构](assets/joy-model.png)

图源：原文 Figure 3，p.5。图片编码和文本嵌入组装后，进入混合序列解码器。左边是 dense 4B/27B，右边是稀疏激活 MoE；A3B 说的是激活规模。[原图所在页](https://arxiv.org/pdf/2612.16321v1#page=5)

![JoyAI-Retail-VL：中训、两轮监督与 RL、业务蒸馏](assets/joy-method.png)

图源：原文 Figure 4，p.6。左侧领域训练加通用回放，SFT 与 RL 的虚线把第一轮正确轨迹回灌第二轮 SFT，右侧多教师协议用同一学生前缀比较老师。各规模共享阶段顺序，超参和计算分配随大小调整。[原图所在页](https://arxiv.org/pdf/2612.16321v1#page=6)

#### 一题内部给答案排序，一题之间给问题加权

对每题抽 $`N`$ 条回复，$`r_i=\alpha_{\rm acc}R_{\rm acc}(q,o_i)+\alpha_{\rm fmt}R_{\rm fmt}(q,o_i)`$。准确项有规则判分与 LLM judge，部分多选可部分得分。格式评分 JSON、schema 与思考模式标记。常见权重 1:1，个别例外。组内优势为 $`\widehat A_i=(r_i-\bar r)/(\sigma_r+\epsilon)`$，优秀格式会进入优势；WAM 选题权重只看准确性 $`a_i=R_{\rm acc}(q,o_i)`$。

```math
w(q)=\sum_i\frac{\exp(a_i)}{\sum_j\exp(a_j)}a_i-\frac1N\sum_i a_i,\qquad
J_{\rm RL}=\mathbb E[w(q)S(q;\theta)-\beta D_{\rm KL}(\pi_\theta\|\pi_{\rm ref})].
```

$`S`$ 是用组优势和 SAPO 软门控构成的策略代理。$`\pi_\theta,\pi_{\rm ref}`$ 分别为当前与参考策略，$`\beta`$ 控制 KL。权重在当次策略更新固定，只乘代理项。$`w`$ 是指数倾斜均值减原均值，与排序同向，非负；若都一样则为零。推演：二元准确性的组中成功率为 $`p`$，倾斜成功率是 $`ep/[ep+(1-p)]`$。令 $`p=.25,.75`$，虽然二者伯努利方差相等，WAM 分别约 .225、.141，偏向少数成功的组。作者还在训练前用约八个 rollout 筛题，寻找 3–5 次能正确的中间难度，并分开记录格式造成的方差。

#### 业务老师共享学生样本，再约束梯度冲突

对前缀 $`h_t`$ 的已采样 token，$`\ell_t^r,\ell_t^\theta,\ell_t^{\rm ref}`$ 是目标教师、学生和参考策略的 log 概率。$`\lambda_t`$ 是跨教师一致度给出的正权重，$`C`$ 是裁剪阈值。令 $`g`$ 与 $`g'`$ 是同一采样上目标损失与辅助教师的梯度向量。

```math
\begin{aligned}
A_t^{\rm agr}
&=\mathrm{sg}\!\left[\mathrm{clip}\left(
 \lambda_t(\ell_t^r-\ell_t^{\rm ref})-(\ell_t^\theta-\ell_t^{\rm ref}),-C,C\right)\right],\\
\tilde g&=g-\alpha^\star\,\frac{\langle g,g'\rangle}{\|g'\|_2^2}g',
\qquad \|\tilde g\|_2\ge m\|g\|_2 .
\end{aligned}
```

第一式的 $`\lambda_t=1`$ 还原截断的老师减学生。当内积为负，第二式只移去沿辅助梯度的冲突分量，$`\alpha^\star\in[0,1]`$ 为满足范数下限的最大比例，$`m`$ 是保留比例。若 $`g=(1,-1),g'=(0,1)`$，完全投影得 (1,0)，与辅助梯度正交。假设 $`m=.9`$，范数不能低于 $`.9\sqrt2`$，需保留第二分量约 −.787，故只投影 .213。这个例子说明范数约束可保留一部分冲突；多教师依次投影也不自动保证同时满足所有正交条件。新增业务时用目标业务老师与学生 EMA 作辅，比对新技能风险。报告未公开完整的 $`\lambda_t`$ 实现、全部业务阈值与梯度裁剪调度，伪代码按论文公开子步骤概括。

```text
student = domain_continue_training(base, retail_and_general_replay)
for round_id in range(2):
    student = sft(student, verified_instructions_and_accepted_rollouts)
    groups = sample_old_policy_and_score_accuracy_and_format(student)
    student = update_sapo_group_policy(groups, accuracy_only_wam)
    add_filtered_rollouts_to_next_round_supervision(groups)
for business_prompt in mixed_prompts:
    rollouts = student.sample(business_prompt)
    g, aux_grads = score_shared_prefixes_and_compute_teacher_gradients(rollouts)
    update_with_norm_bounded_conflict_projection(g, aux_grads)
```

#### 训练数据、落地结果和可比较的部分

中训精选 1,000 万以上记录，按总 token 约零售 50%、通用多模态 35%、通用纯文本 15%。有效监督目标 token 则通用:零售约 4:1。SFT 约 17B token，用公开强模型的正确轨迹、部分带参考的补全再查答案泄漏。RL 先做多轮难度预评估，平衡任务、思考模式、标签和正确选项位置。作者描述加速器与 FlowTrain 解耦训练，未披露 4B 每阶段的精确步数、完整 GPU/加速器小时或教师总成本。未找到同数据同预算只去掉 WAM 和 RoadMOPD 的成套 4B 消融，应把最终收益理解为整个训练组合。

![JoyAI-Retail-VL：通用能力的思考及非思考评估](assets/joy-general.png)

图源：原文 Tables 3–4，p.23。先读各自最后一行，4B 的通用平均 67.97（54 项思考）和 69.39（49 项非思考），Qwen3.5-4B 是 67.12/68.30。两张表项目不同。零售 Table 1 的 59 项思考评估 4B 78.66，Qwen3.5-4B 71.97，WeMM-Ecom-4B 73.50，测试集大多为内部数据。[原图所在页](https://arxiv.org/pdf/2612.16321v1#page=23) · [零售结果页](https://arxiv.org/pdf/2612.16321v1#page=21)

![JoyAI-Retail-VL：零售分、延迟和通用分的权衡](assets/joy-frontier.png)

图源：原文 Figure 10，p.24。纵轴为所报零售均分，左横轴为单请求延迟，右横轴为共享通用任务平均。4B 报 0.62 s/请求，尺寸匹配通用模型 1.87 s；同一提示逐请求复测，接口、输出 token 数和硬件可能不同。图中的共享任务口径按正文及图注，不从散点位置反算表格。[原图所在页](https://arxiv.org/pdf/2612.16321v1#page=24)

![JoyAI-Retail-VL：后续业务微调的不同起点与收益](assets/joy-adapt.png)

图源：原文 Figure 12，p.26。每组左边是业务微调前，右边是后，彩色和灰色比较零售基座与尺寸匹配的公开基座。4B 品牌抽取由 73.5% 到 86.5%，该图检验整个零售基座迁移和微调，并未单独移除投影模块。复现应固定裁图和提示，对新业务、旧业务及通用回放分别记录效果，做 WAM、token 一致加权、梯度投影三组消融。[原图所在页](https://arxiv.org/pdf/2612.16321v1#page=26) · [TRL GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer) · [SAPO 原论文](https://arxiv.org/abs/2511.20347)

## 按问题选精读

| 正在解决的问题 | 跳转 | 先对照的量 |
| --- | --- | --- |
| 蒸馏教进了过多语言先验 | [VED-OPD](#paper-ved) | 局部证据方向、预算、换答案顺序 |
| 小模型可用额外计算处理当前请求 | [VEC-TTA](#paper-vec) | 有图和控制遮挡、每题总延迟 |
| 视频中跟踪真正运动的物体 | [MoSMaVL](#paper-mos) | 框召回、ID 匹配、双向传播 |
| 不想在推理时外挂三维网络 | [GeoZip](#paper-geo) | 同数据 SFT 对照、TFLOPs |
| 多业务教师更新冲突 | [JoyAI-Retail-VL](#paper-joy) | 奖励分布、梯度内积和原任务保持 |

基础材料：[Hugging Face 监督微调课程](https://huggingface.co/learn/smol-course/unit1/1) · [GRPO 课程](https://huggingface.co/learn/llm-course/chapter12/4) · [TRL SFT 文档](https://huggingface.co/docs/trl/en/sft_trainer)

原文版本、页码及裁图 SHA 见 [图源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-13/assets/SOURCES.md) 和 [manifest](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-13/manifest.json)。
