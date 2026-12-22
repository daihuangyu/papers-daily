# VLM 训练与后训练论文精读 · 2026-12-22

检索窗口为 2026-11-22 至 2026-12-22（北京时间），实际收录 5 篇。按 arXiv 公开 v1 记录和历史归档核对，本期由本机补位。下列数值均来自各论文自己的评测协议，算例另作标记。

## 论文速读

### 1. MixOPD · 学生框对了，坐标写法不同也可以

给图片中的同一个按钮画框，边界挪一两个像素依然能框住它，但模型学习时可能把这两种坐标写法当成差很远的答案。MixOPD 先让学生自己看图、回答并画框，再让拥有真值答案和证据提示的老师给学生的输出打分。它利用老师一次读过学生答案时留下的分数，拼出老师可能接受的一组方框。学生框和这些框大多重合时，减轻对坐标的纠正；重合很少时，保留更强的信号。解释文字照常学习。适合关心「怎样让模型真的标出证据」的读者。[读精读](#paper-mix)

### 2. MoSDeR · 分别回答镜头和物体有没有动

相机平移时，静止物体也会在画面里横移。论文先让模型把注意力绑到问题所指的对象，把对象区域和周围背景分开，再用两条小训练分支分别追踪物体和镜头的变化。两条线都能进入模型原本的回答过程，因而允许「镜头和物体都在动」。训练时先教会两条线各自的任务，再教模型组织完整回答，最后单独微调视觉补偿。这篇适合想比较少量参数微调和直接给答对奖励的人。[读精读](#paper-mos)

### 3. KRIOS · 给医学问答模型规定证据能支持到哪一步

胸片能支持的描述有边界，历史相似病例也只能供参考。论文先找相似病例，再挑与检查方式、部位和提问相关的规则，用这些规则约束描述粒度和诊断语气。学生先回答，老师沿同一回答路径逐字提供指导，老师额外看得到该例参考答案。学生输出格式合格时，同时学老师的判断和参考答案；格式不合格时，仍训练它写出规范答案。适合想在领域任务里同时使用规则和蒸馏的读者。[读精读](#paper-kri)

### 4. SpikeVLM · 把较大的图文模型压成事件驱动学生

小模型如果只学老师选了哪个答案，容易丢掉图里物体之间的关系。SpikeVLM 把连续数值的老师转换出一种能按步发脉冲的版本，用它告诉学生每一层、每一步应该保留哪些图片区域之间的关系；同时保留原老师做图文对齐，让学生汇总几步脉冲后仍能把问题和图片配上。最后还学真实答案与老师的答案分布。适合关心极小模型或想分辨「能耗估计」和「实际硬件实测」的人。[读精读](#paper-spike)

### 5. MORSE · 先提出候选，再回到 3D 影像核对证据

在一整套三维扫描里任意找细节很难。MORSE 先学器官层面的视觉表示，再分阶段练习从判断单个问题到开放回答。它让异常检测器缩小搜索范围，然后从知识图谱取出每个候选应有的征象，回到影像逐项核对。训练时额外保留一个复查步骤来学习识别候选清单之外的异常，并用强化学习同时奖励最终答案和中途核对的结果。适合想研究「过程奖励到底给了什么」的人。[读精读](#paper-morse)

## 技术精读

<a name="paper-mix"></a>

### 1. Learn in Space · MixOPD

首发 2026-12-18。主要学生为 Qwen3-VL-4B/8B-Instruct 和 InternVL3.5-8B-Instruct。冻结教师分别为同系列 32B 与 14B。 [arXiv 首发](https://arxiv.org/abs/2612.30065v1) · [论文 PDF](https://arxiv.org/pdf/2612.30065v1)

#### 问题与核心改动

在策略蒸馏（OPD）用学生自己生成的轨迹提供前缀，老师在同一前缀上提供下一 token 概率。坐标字符串由多位数字组成，同一种视觉证据可能被很多近似框支持。逐 token 蒸馏会对字符串差异施加梯度，可能把已框对的证据当成错误。原论文先按「框是否命中目标证据」分区，再看每一区域内的坐标写法。写成链式法则为

```math
D_{\mathrm{KL}}(P_S\|P_T)
=D_{\mathrm{KL}}(P_S(Z)\|P_T(Z))
+\mathbb E_{z\sim P_S(Z)} D_{\mathrm{KL}}(P_S(B\mid z)\|P_T(B\mid z)).
```

这里 $`P_S`$ 和 $`P_T`$ 是学生与老师给所有可解析坐标串和非法串分配的分布，$`B`$ 是框的离散序列，$`Z`$ 表示是否框中了所需证据，非法串归负类。将联合概率写成 $`P(B)=P(Z)P(B\mid Z)`$，再把对数比拆成两项，按 $`Z`$ 汇总即可。第二项数值很大时，第一个分歧仍可能接近零。论文并未直接观测到每个学生框的正确分区，所以用老师支持的框分布作替代。

#### 如何搜框和调梯度

![MixOPD 训练路径图](assets/mix-method.png)

图源为原论文 Figure 4，第 5 页。蓝色候选和橙色表示搜索与下游逐位监督。先沿学生轨迹做一次教师强制前向，再用缓存的位置分数构造候选框。最后只有框内的坐标 token 被重加权，框外推理文字继续走原蒸馏目标。 [原图](https://arxiv.org/pdf/2612.30065v1#page=5)

设 $`b_j`$ 是学生第 $`j`$ 个完整框，$`\mathcal B_j`$ 是约束搜索留下的至多 $`K`$ 个老师框，$`u_j(b)`$ 是候选各位数字在缓存中对数概率之和，$`I_j`$ 是学生该框的坐标位置。令 $`m_t`$ 为有效响应位置掩码，$`S_t`$ 为基础蒸馏的局部代理目标。论文 Eq. 2–3 的核心是

```math
\begin{aligned}
\widehat p_j(b)&=\frac{\exp u_j(b)}{\sum_{b'\in\mathcal B_j}\exp u_j(b')},\\
\omega_j&=\sum_{b\in\mathcal B_j}\widehat p_j(b)[1-\mathrm{IoU}(b_j,b)],\\
\mathcal L&=\mathbb E\frac{\sum_t m_t w_t S_t}{\sum_t m_t},
\quad w_t=\mathrm{sg}(\omega_j)\ \text{for }t\in I_j.
\end{aligned}
```

$`\mathrm{IoU}`$ 是交面积除以并面积。$`\mathrm{sg}`$ 停止梯度，避免训练去「改权重」以降低当前损失。其余位置或搜索失败的框权重均为 1，分母是有效 token 数，非权重之和。故在固定当前样本及候选的反传中，受影响位置直接乘上 $`\omega_j`$。标准 OPD 的 $`S_t`$ 使用冻结老师与旧学生对已采样 token 的 log 概率差作为蒸馏优势，渐进更新用 PPO 式比率剪裁；EOPD 额外在老师分布熵达到门槛时加入 Top-64 老师支持上的前向 KL。两种用的是同一个空间校准。GRPO、DAPO 是论文对照，另用正确性和双向 IoU 奖励，不属于 MixOPD 的训练损失。

**手算。** 两个教师框概率 0.75 和 0.25。学生与它们重合度分别为 0.8 和 0.4，坐标的权重为 0.30。若两个重合度改为 0.1 和 0.2，则权重为 0.875。此时两个学生框的原坐标梯度即使相同，第二个也得到约 2.92 倍的修正。这里局部权重只能相对于基础目标降权，空间相离只意味着少降权。

#### 训练、数据和实现

约 145K 样本来自 TreeVGR-RL-37K 和 ZwZ-RL-VQA，按图像与问题双哈希查重，使用 DeepScan 细化证据，约 280K 框。老师看到高亮证据与正确答案；学生仅看到原图和问题。两端图像前缀不同，需要分别生成 position IDs、attention masks 和序列。16 张 H800 80GB 跑一遍训练集，VeRL/FSDP 搭配 vLLM 0.11.0；AdamW 峰值学习率 1e-6，rollout batch 256、minibatch 32，OPD 每题采 1 条而 RL 对照采 8 条。报告未给完整卡时和峰值显存。 [附录 B 与 Table 8](https://arxiv.org/pdf/2612.30065v1#page=22)

```text
response = sample(old_student, image, question)
teacher_scores = teacher_force(frozen_teacher, privileged_input, response)
weights = ones_for_response()
for proposal in parse_grounding_spans(response):
    digits = keep_top_vocab_digits(teacher_scores, proposal, vocab_cap=64)
    axes = combine_digits_and_keep_partial_values(digits, per_axis_cap=64)
    boxes = pair_axes_and_rank(axes, min_side=16, keep=128)
    if boxes:
        weights[proposal.coordinate_tokens] = stop_gradient(expected_iou_error(proposal, boxes))
update_student(masked_token_mean(weights * base_opd_or_eopd_surrogate))
```

#### 实验、消融和局限

![MixOPD 后训练模型对照表](assets/mix-main.png)

图源为 Table 2，第 8 页。先选学生模型，再成对比较同一 OPD 或 EOPD 算法有无 Spatial Div；第一、二列是 TreeBench mIoU 和正确率，量纲不同。8B Qwen 的标准 OPD 从 0.28、49.96% 变为 0.46、53.33%；同一学生的 EOPD 从 0.42、51.52% 到 0.48、53.99%。4B 的标准 OPD 从 0.26、47.00% 到 0.45、51.03%。InternVL3.5-8B 的 DAPO mIoU 为 0.48，比该模型 MixOPD 的 0.44 更高，但后者在同表正确率为 48.89%，DAPO 为 46.18%。核对定位与答案，别用单列排名。 [原表](https://arxiv.org/pdf/2612.30065v1#page=8)

![MixOPD 老师特权消融](assets/mix-ablation.png)

图源为 Table 4，第 9 页。左右为 OPD/EOPD，行上改变老师是否看原始输入、标注区域、参考答案，学生设定相同。视觉特权帮助 mIoU 较多，答案特权对 EOPD 的正确率更有帮助。Table 3 显示 V=64 相比 128 在 8 个比较中 6 个更优，扩大搜索并不保证提升。附录 Table 6 另报告冻结前缀搜框与宽度 128 beam 的空间权重一致性约 0.759，比较的是额外 span 搜索开销而非完整训练成本。候选若漏掉老师真实高概率区，或老师本身看错了图，权重也会偏。 [特权消融](https://arxiv.org/pdf/2612.30065v1#page=9) · [搜索成本](https://arxiv.org/pdf/2612.30065v1#page=18)

复现优先固定师生 token 序列化和坐标网格，用少量样本和重新条件化的 beam 对照。检查特权泄漏、零面积框回退、坐标与非坐标损失分母。论文原文和发布页可查，未核验作者独立实现或博客。入门从框的重合度和一条学生轨迹开始，进阶再读 OPD 与 GRPO 的差异。 [Torchvision box IoU](https://pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html) · [GKD 原论文及项目](https://arxiv.org/abs/2306.13649) · [VeRL](https://github.com/volcengine/verl)

<a name="paper-mos"></a>

### 2. Whose Motion Is It? · MoSDeR

首发 2026-12-18。论文评估 NVILA-Lite-8B、Qwen3-VL-8B-Instruct、Molmo2-O-7B。后训练仅更新约 2.57M、2.98M、3.01M 参数；这是可训练增量，总模型仍为 7B–8B 级。 [arXiv 首发](https://arxiv.org/abs/2612.31264v1) · [论文 PDF](https://arxiv.org/pdf/2612.31264v1) · [作者代码](https://github.com/5vb76/MoSDeR)

#### 来源分配、证据路由和训练

![MoSDeR 对象与镜头分支](assets/mos-method.png)

图源为 Figure 3，第 5 页。读图从目标掩码向右，目标和背景由互补权重送往两条时序分支，再分别注入视觉 token 和本来就会生成文本的解码器。雪花标出冻结组件，三阶段编号对应来源监督、回答对齐和残差校正。 [原图](https://arxiv.org/pdf/2612.31264v1#page=5)

给定帧序列 $`V`$ 和问题 $`q`$，论文先获得目标掩码 $`M_q`$。MoSA 控制实验用给定框；普通视频问答用冻结问题向量与视觉 token 计算缩放点积，加可学习偏置后过 sigmoid。分配器在训练集上用框占用的平衡二分类损失训练并冻结。给目标区域和互补区域分别聚合即可得到两条输入 $`H_o,H_c`$，$`o`$ 为物体，$`c`$ 为镜头。两条独立 adapter 取相邻时间特征差，将原特征与差分拼接，经窄 GELU 瓶颈再做时间混合，得到 $`S_o,S_c`$。区域分流本身没有保证物理解耦，来源监督让两条分支学习不同的决策作用。

四种规范回答记为 $`n,c,o,b`$，分别是都不动、仅相机、仅物体、都动。$`\ell_s(k)`$ 是仅开来源 $`s`$ 的路径时，候选 $`k`$ 的答案 token 平均对数概率。$`y_s`$ 为由轨迹派生的二值标签，$`b_s`$ 为训练的截距。原论文 Eq. 5–6 为

```math
\begin{aligned}
m_c&=\ell_c(c)-\ell_c(n),\\
m_o&=\tfrac12[\ell_o(o)-\ell_o(n)+\ell_o(b)-\ell_o(c)],\\
\mathcal L_F&=\sum_{s\in\{c,o\}}\mathrm{softplus}(-(2y_s-1)(m_s+b_s)).
\end{aligned}
```

物体项比较「镜头不动」和「镜头动」两个切面，从各切面里只切换物体；镜头项按作者的实现只比较 $`c`$ 与 $`n`$。若令 $`z_s=m_s+b_s`$，由于 $`-\log\sigma(z_s)=\log(1+\exp(-z_s))`$，最后一项即作用在解码器相对偏好的二元交叉熵。

**手算。** 假设物体分支对 $`n,o,c,b`$ 的得分依次是 -2.0、-1.0、-3.5、-2.7，物体边际为 0.9。取截距 0，若真值是物体动，损失约 0.341；若物体静止，损失约 1.241。镜头是否移动不会直接改变对应比较配对。

视觉路径按 $`M_q`$ 与 $`1-M_q`$ 把各自残差写回原视觉 token。解码器投影是冻结底座、两条来源 LoRA 和共享语言 LoRA 的和。每条来源 LoRA 先将隐藏状态降秩，用由 $`S_s`$ 产生的 tanh 门控逐元素调制，再升秩回模型维度。之后冻结来源模块，用四个回答字段各自平均的负对数似然学语言适配，防止长字段压过短字段。最后只训练零初始化且幅值有界的视觉残差。在下游使用常规 QA 与有框来源样本一起训练，两个平均答案 NLL 相加，保住原来的来源区分。MoSDeR 本身用监督目标，GRPO 的答对即得 1 是对照组。

```text
allocator = train_on_sparse_box_occupancy(train_only_boxes)
for source in (camera, object):
    enable_only(source)
    train_adapter_and_route_with_answer_margins()
freeze_source_components()
train_shared_language_with_equal_weight_per_field()
train_only_zero_initialized_bounded_visual_residuals()
adapt_to_general_video_qa_with_source_rehearsal()
```

#### 数据、对照和边界

MoSA 由 ADT、HOT3D、TACO、AV2 派生 7,400 个目标级样本，训练 5,000、验证 1,200、测评 1,200，按采集组等单位切分，四种状态全局平衡。20 帧、瓶颈 32、解码秩 8、有效 batch 8，每阶段 625 更新。来源阶段 AdamW 对时序、解码、截距分别用 1e-4、2e-4、1e-2，后两阶段用 1e-4、5e-4。正文与所读配置没有提供完整训练硬件或卡时。代码仓库可访问，含配置、模型程序、脚本、数据清单和测试。数据的下载和整跑未验证。 [数据与切分](https://arxiv.org/pdf/2612.31264v1#page=21) · [训练和实现](https://arxiv.org/pdf/2612.31264v1#page=7) · [作者仓库](https://github.com/5vb76/MoSDeR)

![MoSDeR 四种运动状态与模型基线](assets/mos-main.png)

图源为 Table 1，第 8 页。Within-backbone 比较使用相同的输入帧、给定框和 QA。Qwen3 的 MoSDeR 总准确率 84.83%，对照同级微调为 73.08%，高 11.75 个百分点；同表另报相机、物体、共动和均不动，重点核查 Both。论文给 Qwen3 的约 2.98M 新增参数和 3.267s 推理延迟，对照预算匹配微调约 3.41M 和 3.298s，只适用于其测量配置。无框的 OmniVCHall 下游三底座平均 Overall 为 74.07%，且相对预算匹配微调的增益在 Qwen3 仅为 0.11 个百分点。 [原表与下游结果](https://arxiv.org/pdf/2612.31264v1#page=8)

![MoSDeR 训练预算、数据量和残差对照](assets/mos-ablation.png)

图源为 Figure 7，第 10 页。左图按状态列出 SFT、GRPO 与本文方法，中图增加训练数据，右侧两图分别观察切换路由及使用预测框后的变化。Molmo2 对照全文参数 GRPO 82.83% Overall、62.00% Both；本法为 88.08%、88.67%。Table 3 的验证集上去掉解码路由 Overall 89.17% 降到 42.75%，去掉视觉注入后仍为 87.25%。两种消融影响的功能和幅度差很多。结果主要覆盖短片中的刚体目标；目标定位不准、画面缺可用背景、遮挡或非刚体是应另外验证的情形。 [控制图](https://arxiv.org/pdf/2612.31264v1#page=10) · [组件消融](https://arxiv.org/pdf/2612.31264v1#page=9)

复现可以先固定外部框，核查在同一镜头下换目标，物体边际是否变且镜头判断是否稳定。再移除框对照 MoSA 和普通视频 QA，避免把定位收益当作来源归因收益。未核验作者独立博客。 [LoRA 入门](https://huggingface.co/learn/llm-course/chapter11/4) · [GRPO 实现说明](https://huggingface.co/docs/trl/main/en/grpo_trainer)

<a name="paper-kri"></a>

### 3. KRIOS · 在胸片问答的蒸馏里引入可观测边界

首发 2026-12-09。在 LLaVA-Med-1.5 上做报告和视觉问答两个独立 LoRA。底座公开模型卡为 Mistral 7B 级。论文结果为回顾性数据评测。 [arXiv 首发](https://arxiv.org/abs/2612.19176v1) · [论文 PDF](https://arxiv.org/pdf/2612.19176v1) · [底座模型卡](https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b)

#### 案例检索、边界规则与老师输入

![KRIOS 三部分架构](assets/kri-method.png)

图源为 Figure 2，第 4 页。上左先检索历史病例，上右将「能否看见」「能描述多细」「可以推断到哪一步」拆成规则。下半部两支分别在学生自己续写的前缀上对齐分布和在参考序列上学习。规则用来指导生成和训练，并没有一个对医学陈述逐项判真伪的强制验证器。 [原图](https://arxiv.org/pdf/2612.19176v1#page=4)

论文区分观察层和疾病层。给定检查方式 $`m`$ 与解剖部位 $`a`$，令 $`\mathcal A_{m,a}`$ 是可评估发现集合，$`\mathcal D_{m,a}(f)`$ 是对发现 $`f`$ 允许描述的属性。生成句中主张的属性应落在允许集合内。疾病主张的用词强度还应满足 $`\ell(z_d)\preceq\ell_{\max}(d\mid F,\widehat R)`$，即实际声称的置信程度不高于当前证据 $`F`$ 和命中规则 $`\widehat R`$ 所支持的上限。报告生成先由 MedGemma 拟初稿用来查规则，问答直接用问题匹配概念、别名和断言状态。两项任务各用历史病例补上下文，IU-Xray 取 5 个，MIMIC-CXR 取 3 个。

#### JSD、参考答案锚定和格式门控

用 $`x_R`$ 表示图像、问题、历史例子与规则组成的同一输入，$`\widehat y_{\lt t}`$ 为学生生成到位置 $`t`$ 前的内容，$`y^\star`$ 为参考答案。学生下一 token 分布 $`p_t`$ 基于 $`x_R,\widehat y_{\lt t}`$，关闭 LoRA 的冻结教师分布 $`q_t`$ 还看到了 $`y^\star`$。对于通过格式检查的输出，沿学生轨迹做均值

```math
\begin{aligned}
m_t&=(p_t+q_t)/2,\\
\mathcal L_{\mathrm{JSD}}
&=\frac{1}{2T}\sum_{t=1}^T
 \left[D_{\mathrm{KL}}(p_t\|m_t)+D_{\mathrm{KL}}(q_t\|m_t)\right],\\
\mathcal L_{\mathrm{CE}}
&=-\frac1{T^\star}\sum_{t=1}^{T^\star}
\log p_\theta(y_t^\star\mid x_R,y_{\lt t}^\star).
\end{aligned}
```

$`m_t`$ 为两分布等权混合，$`T`$ 与 $`T^\star`$ 分别是采样答和参考序列长度，含 EOS 时算入。词表上把两项分别展开为概率乘对数比，再合并，可写成混合分布的熵减两个分布的平均熵。JSD 对称且用自然对数时最高约 0.693 nats。$`\mathcal L_{\mathrm{CE}}`$ 用另一遍参考前缀前向。输出格式合格便优化 $`\mathcal L_{\mathrm{JSD}}+0.1\mathcal L_{\mathrm{CE}}`$，否则仅用 $`\mathcal L_{\mathrm{CE}}`$。这是格式门控，不是临床真值奖励。教师分布在 JSD 反传中固定，推理只跑带 LoRA 的学生。

**手算。** 一个两词位置上，若学生为 (0.8, 0.2)，老师为 (0.2, 0.8)，均值为 (0.5, 0.5)，两项 KL 均约 0.193 nats，所以 JSD 也是 0.193。若真实词概率为 0.6，参考 CE 约 0.511，单词示意中合格路径损失为 0.244，格式失败为 0.511。它展示的是训练信号如何切换，不能据此判断报告措辞是否有医学依据。

```text
context = retrieve_cases_and_boundary_rules(image, question)
response = sample(student_adapter_on, context, no_grad=True)
reference_ce = teacher_force_ce(student_adapter_on, context, reference)
if passes_output_format(response):
    teacher_p = replay(adapter_off, context_with_gold, response)
    student_p = replay(adapter_on, context, response)
    loss = mean_full_vocab_jsd(student_p, teacher_p) + 0.1 * reference_ce
else:
    loss = reference_ce
update_only_student_adapter(loss)
```

#### 数据、成本和怎么读结果

报告任务训练、验证分别为 624、77 例，问答为 4,372、277。报告测试 IU-Xray 590 例、MIMIC-CXR 700 例。先筛掉缺上下文、问答不一致或标签不可靠的评测项，VQA 最后为 1,952 和 2,518 问。LoRA rank 8，scaling 16，有效 batch 8；报告和 VQA 学习率分别 2e-6、1e-6，每题采一条，top-p 0.9、温度 0.7；选择第 125、900 步的 adapter。论文给最大上下文 3,072、报告输出上限 512、VQA 128，未核验卡时或峰值显存。 [实现与评测规模](https://arxiv.org/pdf/2612.19176v1#page=6) · [训练超参](https://arxiv.org/pdf/2612.19176v1#page=13)

![KRIOS 报告与问答的分指标比较](assets/kri-main.png)

图源为 Figure 3，第 7 页。左图各轴是报告指标，右图是问答指标。每轴应看标注值并到 Table 1–2 查基线，不能把雷达图面积当成统一指标。MIMIC-CXR 的平均报告分 30.55，RULE 为 25.32；IU-Xray 的宏平均 VQA F1 为 88.98，MMed-RAG 为 85.89。报告是 ROUGE-L、METEOR、BERTScore-F1、RadGraph-F1 的综合，和 VQA F1 不是同一尺度。 [原图](https://arxiv.org/pdf/2612.19176v1#page=7) · [原表](https://arxiv.org/pdf/2612.19176v1#page=6)

![KRIOS 历史检索、规则和蒸馏消融](assets/kri-ablation.png)

图源为 Table 4，第 8 页。IU-Xray 报告均分从底座 19.34，经检索 27.30、加规则 36.62、加蒸馏 37.59。VQA F1 从 81.69 到 85.81、85.76 和 88.98。单加规则在问答上略降，表现和报告并不一致。这是顺序加入的消融，无法从单表估计所有交互效应。自动参考相似度和论文的 LLM 裁判也无法代替临床验证。 [原表](https://arxiv.org/pdf/2612.19176v1#page=8)

可先验证检索库与测试隔离，记录每例规则覆盖、格式失败率、师生上下文差异、JSD 与 CE 梯度尺度，并重跑固定规则和专家双盲评价。没有核验独立的 KRIOS 代码、adapter 或作者博客。 [Jensen–Shannon 定义与距离](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html) · [MIMIC-CXR 数据文档](https://physionet.org/content/mimic-cxr/2.1.0/)

<a name="paper-spike"></a>

### 4. SpikeVLM · 将图文知识蒸馏进按时间发脉冲的小模型

首发 2026-12-17。论文以 ALIGN、OpenCLIP、SigLIP2 为冻结教师，重点例为 427M OpenCLIP 向 19.52M 学生压缩。学生是用于视觉问答的小型 spiking Transformer，延展至自回归开放生成仍需验证。 [arXiv 首发](https://arxiv.org/abs/2612.28168v1) · [论文 PDF](https://arxiv.org/pdf/2612.28168v1)

#### 两个教师视角和脉冲累积

![SpikeVLM 两类蒸馏与图文对齐路径](assets/spike-method.png)

图源为 Figure 3，第 10 页。左边固定老师的图文编码器及其脉冲转换副本。TCH-KD 用转换副本的时间和层内信号指导学生；SMMA 将学生若干时间步的输出总结，再与原始连续老师的图、文空间对齐。图中的两条监督都只用于训练。 [原图](https://arxiv.org/pdf/2612.28168v1#page=10)

论文 Eq. 1–4 中，$`\tau`$ 是仿真时间，$`\ell`$ 是层，$`v_{\ell,\tau}`$ 是软重置后状态，$`m_{\ell,\tau}`$ 是本步发放前电位，$`W_\ell x_{\ell-1,\tau}`$ 是上层输入，$`\vartheta_\ell`$ 为阈值。达到阈值便发一枚脉冲 $`s_{\ell,\tau}\in\{0,1\}`$，并从状态减去阈值。形式写作

```math
\begin{aligned}
m_{\ell,\tau}&=v_{\ell,\tau-1}+W_\ell x_{\ell-1,\tau},\\
s_{\ell,\tau}&=\mathrm H(m_{\ell,\tau}-\vartheta_\ell),\\
v_{\ell,\tau}&=m_{\ell,\tau}-\vartheta_\ell s_{\ell,\tau},\\
\overline x_\ell&=\vartheta_\ell T^{-1}\sum_{\tau=1}^T s_{\ell,\tau}.
\end{aligned}
```

$`\mathrm H`$ 为阶跃，反传用代理梯度。把重排后的状态增量在时间上相加得 $`\overline x_\ell=\overline{W_\ell x_{\ell-1}}-(v_{\ell,T}-v_{\ell,0})/T`$。有限步数时，末态残差仍可能使发放率偏离连续激活。**手算。** 阈值 1、初值 0，每步输入 0.6，四步发放 0、1、0、1，末态 0.4；平均读出 0.5，恰为输入均值 0.6 减 0.4/4。这解释为何转换只提供教师信号的起点。

#### 损失、训练路径与成本可比性

TCH-KD 的视觉部分先把老师和学生 token 归一化。令 $`D_{ij}=1-\widehat f_i^\top\widehat f_j`$ 衡量同一步里两个 token 的相对距离，以 Huber 损失对齐老师与学生距离矩阵，降低偶发大脉冲差的影响。时间正则把归一化脉冲特征拉向归一化后的膜电位与可学习时间相位。语言部分同时拉近两端的问题向量，并用温度 $`\rho`$ 蒸馏答案分布 $`\rho^2 D_{\mathrm{KL}}(\mathrm{softmax}(a_T/\rho)\|\mathrm{softmax}(a_S/\rho))`$，其中 $`a_T,a_S`$ 是词表 logits。温度平滑各分数，$`\rho^2`$ 补偿梯度尺度。

SMMA 在一个 batch 内把同一样本的学生脉冲摘要和教师图像或文本表示作为正对。若 $`\widehat x_i`$ 和 $`\widehat y_i`$ 是归一化的匹配向量、$`\theta`$ 是温度、$`B`$ 是 batch 大小，则单向 InfoNCE 为

```math
\mathcal L_{x\to y}=-\frac1B\sum_i
\log\frac{\exp(\widehat x_i^\top\widehat y_i/\theta)}
{\sum_j\exp(\widehat x_i^\top\widehat y_j/\theta)}.
```

交换两端再取平均，学生对图、对文、选定中间层分别计算。分母把匹配变成在 batch 所有候选中的相对选择。总目标为真值答案预测，加视觉蒸馏、语言蒸馏、两种模态的对齐与多尺度对齐。图文老师、转换编码器都冻结。论文说关系损失早期从小权重热身；公开 v1 里未核验完整权重、种子、训练卡时或端到端硬件功耗记录。 [方法 Eq. 5–17](https://arxiv.org/pdf/2612.28168v1#page=10)

```text
freeze(analog_teacher, converted_spiking_teacher)
spikes, voltages, answer_logits = student(image_or_event_input, question)
align_geometry = huber_distance_matrix_loss(spikes, converted_teacher_tokens)
align_dynamics = normalized_membrane_consistency(spikes, voltages)
align_language = match_question_embedding_and_answer_distribution()
align_modalities = symmetric_pair_contrast_on_temporal_readouts_and_layers()
update(student, projection_heads, answer_loss + weighted_auxiliary_losses)
```

数据主要是 Visual7W、VQA v2、OK-VQA 的图像、问题、答案，原文另外展示事件输入的定性例子。本文未核验事件任务用于训练的样本规模，也未找到独立发布的完整训练实现、权重和作者博客。 [原文比较](https://arxiv.org/pdf/2612.28168v1#page=4) · [事件样例](https://arxiv.org/pdf/2612.28168v1#page=5)

#### 核心结果与消融

![SpikeVLM 准确率和估计能耗](assets/spike-main.png)

图源为 Table 2，第 6 页。OpenCLIP 的规模从 427M 到 19.52M，约为 4.57%。同一对照从 86.20 到 13.55 mJ，比例下降 84.28%；论文说明能效分析用操作计数及每操作能耗模型，需硬件实测验证。FLOPs 和突触操作 SOPS 的数字不能同单位相减。VQA v2 为 68.20%→61.18%，OK-VQA 为 57.86%→51.73%。换 ALIGN 教师时 VQA v2 为 66.97%→61.92%，保留 92.46%，这个最高比例不对应 84.28% 的节能设置。 [原表](https://arxiv.org/pdf/2612.28168v1#page=6) · [估算限制](https://arxiv.org/pdf/2612.28168v1#page=8)

![SpikeVLM 三训练模块消融](assets/spike-ablation.png)

图源为 Table 3a，第 7 页。Visual7W 里同为 19.52M 的 KD only 为 48.94%，转换加 KD 为 59.83%，三项齐全是 65.91%。比较 427M 的转换模型时，容量也一同改变。Table 1 还显示同一 19.52M 的 OpenCLIP 路径在 Visual7W 从无 KD 的 40.58% 到 65.91%，老师为 74.11%。复现建议锁住头、输入和时间步，再比较错误率、脉冲稀疏率、端到端吞吐。能效比较应纳入预处理、编码、内存搬运、峰值功耗与设备边界。 [原消融](https://arxiv.org/pdf/2612.28168v1#page=7) · [CLIP 作者博客](https://openai.com/index/clip/) · [snnTorch 脉冲神经元教程](https://snntorch.readthedocs.io/en/latest/tutorials/tutorial_2.html)

<a name="paper-morse"></a>

### 5. MORSE · 把三维影像推理改成先假设、再验证

首发 2026-12-17。论文列 Qwen2.5-VL-3B 为通用基线，并描述从预训练 Qwen2.5-VL 微调的 2D tokenizer 对照。本法另接器官级 3D tokenizer 与 QFormer。公开正文没有易于核查的最终 checkpoint 及全模型参数统计，因此不把通用基线的 3B 当成整套系统参数。 [arXiv 首发](https://arxiv.org/abs/2612.28370v1) · [论文 PDF](https://arxiv.org/pdf/2612.28370v1)

#### 从器官表示到逆向推理轨迹

![MORSE 3D tokenizer、QFormer、课程学习和逆向后训练](assets/morse-method.png)

图源为 Figure 3，第 5 页。左上 nnUNet 系 3D tokenizer 学器官分割与器官图文对比，右上每个器官的可变长 token 由 QFormer 压到固定数的查询。下方两阶段先学不同难度的问答，再学异常筛选、候选验证、复查与归纳。 [原图](https://arxiv.org/pdf/2612.28370v1#page=5)

EmergeCT 为一家三级医院 30,827 份急诊腹部 CT，其中按患者切成 23,827 / 2,000 / 5,000，关注八个器官中 19 类疾病。标签经 LLM 初提取再由两名放射科医生核验。用 TotalSegmentator 生成候选器官掩码，报告拆为器官描述供 tokenizer 对比训练。课程集有 301,890 条问答，依次是二分类、单选疾病、多疾病和开放异常描述，按作者的模板扩写和平衡提示采样策略制作。课程 SFT 先在前两题型只训桥接层，再在四类上更新整条链路。对第 $`i`$ 个器官，视觉序列 $`z_i`$ 由 $`q_i=\mathrm{QFormer}(z_i;W_Q)`$ 压缩，$`W_Q`$ 是学习查询向量，$`v_i=\mathrm{MLP}(q_i)`$ 投到语言模型输入空间。

作者训练异常检测器选器官，然后用器官–疾病图和疾病–征象图编排候选与核对的轨迹。第四步综合支持与否定证据。造 49K 条逆向轨迹时，复查阶段用参考报告补回遗漏的候选，含知识图谱范围外的情况；推理时没有这份真实报告。冷启动对配对的疾病标签 $`y`$ 与轨迹 $`r`$ 做最大似然，优化 $`-\log p_\theta(y,r\mid x)`$，$`x`$ 是 3D CT 输入。之后才用模型现采轨迹做 RL。 [数据和训练顺序](https://arxiv.org/pdf/2612.28370v1#page=3)

#### 为什么过程奖励和答案奖励分开

设 $`y_{\mathrm{pred}}`$ 是预测疾病，$`\mathcal S`$ 为被核对的疾病–征象对，$`p_{d,s}`$ 与 $`p_{d,s}^{\mathrm{ref}}`$ 是模型在理由中声称的征象状态、由参考报告解析的对应标签。论文主文的奖赏为

```math
\begin{aligned}
R_{\mathrm{rule}}&=\mathbf 1[\mathrm{format\ valid}]+\mathbf 1[y_{\mathrm{pred}}=y],\\
R_{\mathrm{proc}}&=\frac1{|\mathcal S|}
\sum_{(d,s)\in\mathcal S}\mathbf 1[p_{d,s}=p_{d,s}^{\mathrm{ref}}],\\
R_k&=R_{\mathrm{rule},k}+R_{\mathrm{proc},k},\quad
A_k=R_k-\frac1K\sum_{j=1}^K R_j.
\end{aligned}
```

两个奖励默认等权。指示函数符合条件为 1，否则 0。$`A_k`$ 是主文用的中心化优势，组内其和为零，因此在相同输入下能改变各采样轨迹的相对偏好。主文写成对数似然代理，附录另给实际 GRPO 的参考 KL 系数 0.01、rollout group 16、batch 256。论文没给所有 clipping 与优势标准化细节，需要具体实现来对齐。过程标签来自报告的弱监督，句子和报告一致仍可能只是在模仿报告习惯。

**手算。** 三条轨迹的格式与诊断两项合计依次为 2、2、1；核对正确率分别是 3/4、1/4、2/4。因此总分为 2.75、2.25、1.50；组均值为约 2.167，居中的优势约为 0.583、0.083、-0.667。前两条都诊断正确，过程项让第一条得到更强的信号。这个算例不假设论文如何处理空征象集合，复现时应检查这一分支。

```text
train_3d_tokenizer(organ_masks, organ_specific_report_pairs)
train_bridge_then_full_model_on_progressive_vqa()
sft_on_reverse_reasoning_and_review_traces()
for volume in data:
    candidates = filter_by_abnormal_organs(volume)
    rollouts = sample_group(policy, volume, candidates, n=16)
    for trace in rollouts:
        trace.reward = answer_and_format(trace) + signs_match_report(trace)
    apply_group_relative_update(rollouts, reference_kl=0.01)
```

#### 核心实验、消融和复现

![MORSE 两个数据集的疾病诊断 AUC](assets/morse-main.png)

图源为 Table 2，第 6 页右栏。上下分别为内部 EmergeCT 和外部 Merlin，横列为器官分组与最终平均。MORSE 为 85.6% 和 81.4% AUC，LingShu 为 69.2% 与 66.8%。查看本文与同数据微调的基线时换看 Table 4，MORSE 的 EmergeCT 平均 VQA 准确率 71.1%，微调 LingShu 61.5%、M3D 47.1%；其他强模型未在同样训练集上重跑。外部语料的文本理由评估用 Qwen-Max 作裁判，报告 Merlin 的患者级 F1 32.9% 和按器官汇总的疾病级 F1 23.2%。AUC 衡量排序表现，理由 F1 是另一套协议。 [AUC 原表](https://arxiv.org/pdf/2612.28370v1#page=6) · [公平对照及理由评测](https://arxiv.org/pdf/2612.28370v1#page=7)

![MORSE Tokenizer、SFT、冷启动和奖励消融](assets/morse-ablation.png)

图源为 Table 5，第 7 页右栏。相同 3D 对比 tokenizer 与课程 SFT 下，前向与逆向冷启动的均分为 72.0% 与 75.8%。已经采用逆向冷启动时，规则奖励为 78.5%，加过程奖励到 79.6%。Table 4 另显示去掉复查的 EmergeCT 测试 VQA 为 67.9%，完整版 71.1%。这里消融表用验证集、复查表用测试集。 [原表](https://arxiv.org/pdf/2612.28370v1#page=7)

3D tokenizer 在 16 张 H20、batch 64 跑 30 epochs。SFT 和冷启动为 BF16、AdamW、batch 16、学习率 2e-5，分别训练 10、5 epochs。RL 在 16 张 H20 上跑 1,000 步；全文称每方法通常只一轮训练，没报卡时和多种子波动。未核验作者代码或博客，内部 EmergeCT 不具备本文可验证的公开完整训练入口。可以从公开 Merlin、3D 体素重采样和器官切分开始，在自有已授权训练集上分别审计漏过器官、征象弱标签、不同域校准和复查覆盖。结果范围限于作者的回顾性实验。 [训练设定](https://arxiv.org/pdf/2612.28370v1#page=10) · [Merlin 项目](https://github.com/StanfordMIMI/Merlin) · [GRPO 训练文档](https://huggingface.co/docs/trl/main/en/grpo_trainer)

## 按问题选精读

- 学生看对了证据但坐标不完全一样，读 [MixOPD](#paper-mix)。
- 对同一视频的多个目标分别判断运动，读 [MoSDeR](#paper-mos)。
- 当领域规则能明确什么结论缺少证据，读 [KRIOS](#paper-kri)。
- 关注 20M 量级图文学生和可检验的能效分析，读 [SpikeVLM](#paper-spike)。
- 想把可分解的核对过程写成强化学习奖励，读 [MORSE](#paper-morse)。

五篇均核对固定 v1 PDF。正文的手算示意不计入实测。实验图和表局部裁图的页码、授权与文件指纹见 [图源表](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-22/assets/SOURCES.md)，全文和渲染检查见 [版面核验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-22/assets/QA.md)。按月找旧论文请用 [12 月归档](https://github.com/daihuangyu/papers-daily/blob/main/VLM/archive/2026-12.md)。
