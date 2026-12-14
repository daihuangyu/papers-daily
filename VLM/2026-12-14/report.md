# 2026-12-14 VLM 后训练论文精读

## 论文速读

### 1. PROVE

同一张图问 32 次，多数答案仍可能来自模型的惯性。PROVE 先把不同措辞的同义答案归在一起，再按回答的分散程度调整这种共识的权重。它还减弱模型读取图像的能力，重算同一候选答案的概率。拿掉部分视觉信息后信心掉得多，说明答案对图像更敏感。

同一套评分既能挑答案，也能训练模型。InternVL3-2B 上，八项受限回答任务的平均分从最强复现基线的 67.26 升至 69.82。[精读](#paper-prove)

### 2. Latent Depth Recursion

作者把模型中相邻的一段层重复执行一次，逐条检查原来错的题是否能被救回来。随后用开发数据给每类任务选一段层，让模型从生成训练答案到更新参数都经过这段重复路径，权重始终共享。

2B 模型分任务训练时，六类中五类优于普通强化学习。用一条路线训练所有任务时，平均分反而下降。[精读](#paper-recur)

### 3. JoyInside-Perception-VL

视频里相邻帧经常差不多。作者让关键帧照常编码，把其他帧的移动方向和预测误差压成 16 个视觉词元。先教压缩模型在每帧末尾获得跟完整视频相似的内部表示，再让它在标准答案和自己生成的答案前缀上学习教师接下来会说什么。

在 1,200 条受控样本上，压缩版少用 84.23% 的视觉词元。在另一项 H200 压测里，批量 16 时首词元中位延迟从 39.20 秒降到 24.24 秒。[精读](#paper-codec)

### 4. AMaSa2VA

视频分割容易在目标被挡住后认错对象。模型给每个目标保留几条历史记录，按当前指令检索，再把历史映射成分割提示。如果新旧提示差得太远，就回到原来的提示。训练时让一个小适配器模仿看过完整视频的教师。问答则另用问题给帧分配资源。

1B 模型在 MeViS val_u 的分割分数由 53.2 升至 54.6，单样本耗时由 7.88 增至 9.55 秒。[精读](#paper-memory)

### 5. FociAgent

超大图像里的微小目标容易被缩略图漏掉。代理先把用户请求写成分割、计数或测量程序，让专用工具找候选，再用一个微调过的视觉模型看放大的局部。筛完候选才执行程序，答案会返回支撑它的像素区域。

在 39 张病理切片、546 条请求的研究评估上，准确率为 74.5%，共用分割工具的程序代理基线为 67.8%。[精读](#paper-foci)

## 技术精读

资料窗口为 2026-11-14 至 2026-12-14（北京时间），5 篇均采用 arXiv v1。原图表裁自固定版本，页码按 PDF 物理页。实验数字来自原文。标为「手算」和「实现推演」的内容用于解释机制。模型规模按论文命名，参数更新预算和推理开销分别说明。本日运行环境为 macOS 本地补位，使用仓库已有 SSH 授权。

<a name="paper-prove"></a>

### 1. Consensus Is Not Evidence: Rethinking Self-Reward for Test-Time VLM Improvement

2026-12-09 · arXiv:2612.14308 · InternVL3-2B 为主，另测 Qwen2.5-VL-7B-Instruct 和 InternVL3-8B。作者仓库当前树仅见 README 和补充材料，训练实现尚未核实。[论文](https://arxiv.org/abs/2612.14308) · [作者仓库](https://github.com/mingsiliu557/PROVE/tree/edf5af21c1bebe363f3c7f32a8ff7b92100bbead)

**问题和实证出发点。** 无标签测试时训练常用组内多数答案当伪标签。这里有三个不同的失败源。第一，开放词表下 “stop sign” 和 “a stop sign” 可能被拆票。第二，答案分散时，用同一强度放大微弱多数会推高噪声。第三，语言先验能造成与图像无关的高共识。作者用 InternVL3-2B 对每道题采 32 次，事后利用真值作诊断。更换无关图像后，原图一致率不超过 62.5% 的组，有 45.48% 仍给出相同多数答案。原图一致率高于 87.5% 的组，这一比例达 61.86%。这两个比例按共识分桶计算，无法单独判断替换后答案是否正确。

![PROVE 原论文诊断](assets/prove-diagnosis.png)

图源为原文图 1。先对照左图的语义和精确匹配，再读中图不同熵组的 Maj@32 准确率，最后看右图的图像替换不变率。三幅图的纵轴含义不同。[原论文第 3 页](https://arxiv.org/pdf/2612.14308v1#page=3)

![PROVE 原论文评分流程](assets/prove-method.png)

图源为原文图 2。左侧产生候选，中间比较答案含义，右侧对同一候选做正常和弱视觉两个评分，最后合成一个标量。[原论文第 5 页](https://arxiv.org/pdf/2612.14308v1#page=5)

**语义支持和组内温度。** 对同一图问对 $`x=(I,q)`$ 得到有效回答 $`y_1,\ldots,y_N`$，抽取归一化的最终答案 $`a_i`$，用 VLM 文本编码器末层均值池化 $`f(a_i)`$，单位化为 $`e_i`$。令 $`p_k`$ 为第 $`k`$ 类抽取答案的经验频率，$`K`$ 是类别数。用余弦相似度 $`s_{ij}`$ 衡量组内答案的语义近邻。下式对应原文式 3、5–7。

```math
\begin{aligned}
e_i&=\frac{f(a_i)}{\|f(a_i)\|_2},\qquad s_{ij}=e_i^\top e_j,\\
H&=-\frac{\sum_{k=1}^{K}p_k\log p_k}{\log K}\quad(K>1),\\
\tau&=\tau_0+\beta H,\qquad
u_i=\sum_{j\ne i}\exp(s_{ij}/\tau),\\
r_i^{\rm den}&=\frac{u_i}{\sum_m u_m}.
\end{aligned}
```

单一答案类时定义 $`H=0`$。$`\tau_0`$ 和 $`\beta`$ 均为正。分母归一化后语义分在组内加和为 1。若把共享熵作为每一条奖励的同一加项，$`R_i+c-\mathrm{mean}_j(R_j+c)=R_i-\mathrm{mean}_j R_j`$，方差也不变。让熵进入指数的温度，会改变不同候选的相对距离。手算时，令三条两两相似度为 $`s_{12}=0.9,\ s_{13}=s_{23}=0.1`$，温度 0.2 时语义分约为 0.491、0.491、0.018。温度 0.4 时约为 0.447、0.447、0.107。离群答案在高温下较少被压扁。

**视觉干预和 GRPO。** 论文式 8–13 在每层每头对答案查询到抽样图像键的连接乘以 $`\gamma`$ 后再归一化。设 $`S_{uk}^{(\ell)}`$ 为第 $`\ell`$ 层查询位置 $`u`$ 与键 $`k`$ 的 softmax 前打分，$`m_{uk}`$ 对被选连接为 $`\gamma`$，其余为 1。数学上等价于把这些打分加上 $`\log\gamma`$。先固定原候选序列，再对正常分支与弱视觉分支分别 teacher-force。

```math
\begin{aligned}
\widetilde A_{uk}^{(\ell)}
 &=\frac{m_{uk}\exp S_{uk}^{(\ell)}}
 {\sum_j m_{uj}\exp S_{uj}^{(\ell)}},\\
\ell_i^b
 &=\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
 \log\pi_{\rm old}^{\,b}(y_{it}\mid I,q,y_{i,\lt t}),\\
v_i&=\ell_i^{\rm nor}-\ell_i^{\rm sup},\qquad
r_i^{\rm vis}=\frac{v_i-\bar v}{\sigma_v+\epsilon_v},\\
R_i&=r_i^{\rm den}+\alpha r_i^{\rm vis},\qquad
A_i=\frac{R_i-\bar R}{\sigma_R+\epsilon}.
\end{aligned}
```

$`b`$ 为分支，$`t`$ 为回复位置，$`|y_i|`$ 为回复长度。$`\bar v,\sigma_v`$ 和 $`\bar R,\sigma_R`$ 分别为组均值和标准差。$`\epsilon_v,\epsilon`$ 稳定小方差组。$`\alpha`$ 调节语义和视觉依赖信号。选优取最大 $`R_i`$。适配把 $`A_i`$ 送入标准 GRPO，包括基于旧策略的概率比与裁剪目标。手算时，一条候选由 −0.40 降到 −0.95 nats/token，$`v=0.55`$。另两条若为 0.10 和 0.25，按总体标准差，其视觉分约 1.34，乘 $`\alpha=0.03`$ 得 0.040 分。依赖图像只能改变候选排序，概率下降也可能发生在视觉相关的错误上。

```text
同一图问对采样 32 条 → 提取答案 → 从奖励统计中排除无效解析
计算有效答案的频率、嵌入和语义分
抽样图像键 → 同一候选跑 normal 与 suppressed → 组内标准化视觉分
合并评分
若为选优，返回最高分候选
若为适配，按协议取 16 条做组优势更新，最后贪心评估
```

**设置和预算。** 八项受限回答基准和三项开放词表基准。每个 benchmark 复制一份起始模型，以同 benchmark 的 20 条无标签样本适配，之后测全量，属于 transductive 协议。两轮 AdamW，峰值学习率 $`5\times10^{-7}`$，预热比例 0.03，单机四张 A800 80 GB，veRL 更新、vLLM 采样。采样温度 1、top-p 1、回复上限 1,024。$`(\tau_0,\beta,\rho,\gamma,\alpha)=(0.2,0.2,0.4,0.3,0.03)`$，其中 $`\rho`$ 是采样图像键比例。作者排除无法解析的候选，避免所有无效答案共享一个高频标签。论文未给 verifier 按候选计时和完整训练时长。[补充材料](https://arxiv.org/pdf/2612.14308v1#page=10)

![PROVE 原论文主结果](assets/prove-main.png)

图源为原文表 1。只在同一区域内横比。冻结式挑选复用同一批候选，平均 64.39 对 Self-Certainty 60.31。2B 强化学习 69.82 对复现 TTRV 67.26，MathVerse 的 PROVE 47.73 低于官方 TTRV 的 48.51。7B 的强化学习增益为 74.47→75.54。CAPTURe 列用 1−SMPE，均分包含该指标。[原论文第 6 页](https://arxiv.org/pdf/2612.14308v1#page=6)

![PROVE 消融和分桶诊断](assets/prove-ablation.png)

图源为原文表 3 和图 3。六项消融均分 63.53（仅语义）、64.36（再加熵温度）、66.77（语义和视觉）、67.75（全量）。开放题强化学习另在表 2 报 40.32 对 TTRL 27.77。图 3(c) 的 55.4% 是换图后的准确率保留比例。附录在 Pass@8 协议下报告 85.48 对 TTRV 79.30。[原论文第 7 页](https://arxiv.org/pdf/2612.14308v1#page=7) · [补充实验](https://arxiv.org/pdf/2612.14308v1#page=10)

**复现时的关键对照。** 用同一候选集跑三个打分器，记录可解析比例和每题组方差。用保留有效数字、单位、否定词的答案归一化再做同义比较。视觉图像替换和内部注意力抑制分别测，便于区分语言先验和模型对干预的脆弱性。论文的效果来自预印本评测，弱视觉打分增加两路教师强制算力，同 benchmark 无标签适配也应与严格外部测试单独报告。

<a name="paper-recur"></a>

### 2. Latent Depth Recursion Reveals Post-Training Dynamics in Multimodal LLMs

2026-12-07 · arXiv:2612.11435 · 分析含 21 个检查点，训练实验以 InternVL3.5-2B 为主。论文全文和补充已查阅，未独立核实专用代码或权重。[论文](https://arxiv.org/abs/2612.11435) · [InternVL 官方仓库](https://github.com/OpenGVLab/InternVL)

**问题和干预。** 如果让模型在中间再走一次同样的计算，原来不会的问题能否做对？作者枚举一个连续层段 $`[s,e]`$，把该段追加执行一次，参数继续共享。$`L`$ 层有 $`L(L+1)/2`$ 个非空连续段，另有默认路线 $`r_0`$。对 28 层而言共 406 条递归路线和一条默认路线。记第 $`j`$ 层映射为 $`f_j`$，重复块为 $`B_{s,e}=f_e\circ\cdots\circ f_s`$。在块后各层和块前各层保持顺序时，干预可写成

```math
F_{s,e}
=f_L\circ\cdots\circ f_{e+1}
 \circ B_{s,e}\circ B_{s,e}
 \circ f_{s-1}\circ\cdots\circ f_1 .
```

**可挽回量。** 设 $`D`$ 为题集，$`c(x,r)\in\{0,1\}`$ 为题 $`x`$ 经路线 $`r`$ 的正确性。定义逐题最优 $`O_{\rm inst}`$、单一最优 $`O_{\rm task}`$ 和挽回预算 $`B`$。最大值路线空间含默认路线。

```math
\begin{aligned}
O_{\rm inst}&=\frac1{|D|}\sum_x\max_r c(x,r),\\
O_{\rm task}&=\max_r\frac1{|D|}\sum_x c(x,r),\\
B&=\frac1{|D|}\sum_x(1-c(x,r_0))\max_r c(x,r).
\end{aligned}
```

逐题恒有 $`\max_r c=c(x,r_0)+(1-c(x,r_0))\max_r c`$，因此 $`O_{\rm inst}-\mathrm{acc}(r_0)=B`$。单一路线则要扣回破坏的题。手算 10 题，默认对 6。若路线 A 救回 2 道，同时改错 1 道，准确率为 70%。路线 B 独自救回不同的 1 道且无回退，也为 70%。若再没有其他救回，则预算 30 个百分点，逐题 oracle 为 90%。

![层递归原论文概念与训练图](assets/recur-method.png)

图源为原文图 1。左侧是随阶段变化的可挽回量，中间比较选择路线与随机正确路线，右侧展示把重复路径直接放进强化学习训练。[原论文第 2 页](https://arxiv.org/pdf/2612.11435v1#page=2)

![跨模型递归预算与路线迁移](assets/recur-budget.png)

图源为原文图 2。上图对齐同一个模型的默认、逐题 oracle 与单路线 oracle，下图实心柱用 MMStar 一半选路后在另一半验证，虚线轮廓为验证半集自己的固定路线 oracle。逐题选择需要知道哪个输出正确，线上不能直接拿它做路由。[原论文第 4 页](https://arxiv.org/pdf/2612.11435v1#page=4)

**内部表征证据。** 对早期默认、晚期默认和早期递归的层 logits 记为 $`z_\ell^0,z_\ell^1,z_\ell^r`$。比较 $`\Delta z_\ell^{\rm post}=z_\ell^1-z_\ell^0`$ 与 $`\Delta z_\ell^{r}=z_\ell^r-z_\ell^0`$ 的余弦。对照三组分别为最佳路线、同一题上其他随机正确路线、其他题上最佳路线打乱配对。作者去掉多项选择选项 token 重算，也比较隐藏状态。这样能减少「两条方法都把正确选项抬高」造成的混淆。InternVL3.5-4B 的 MPO→GSPO 转段部分层有较清晰分离，小规模 1B/2B 的隐藏状态效应弱。几何相似还不足以证明两种干预实施了同一计算。[原文第 6–7 页](https://arxiv.org/pdf/2612.11435v1#page=7)

**训练目标。** 先在 Vero-600k 的 2,000 条子集穷举，按类别选最高准确率路线。六类各用约 100k 样本分别训一个模型。训练和采样均走预先选好的路线。$`G=8`$，$`y_i`$ 为第 $`i`$ 条候选，$`A_i`$ 是组内归一化奖励，$`T_i=|y_i|`$，$`s_i`$ 是新旧策略的序列级几何平均比。论文沿用 GSPO 式 7–8。

```math
\begin{aligned}
A_i&=\frac{R_i-\bar R}{\sigma_R},\\
\log s_i&=\frac1{T_i}\sum_{t=1}^{T_i}
 \left[\log\pi_\theta(y_{it}\mid x,y_{i,\lt t})
       -\log\pi_{\rm old}(y_{it}\mid x,y_{i,\lt t})\right],\\
L&=-\mathbb E\left[\frac1G\sum_i
 \min\bigl(s_i A_i,\mathrm{clip}(s_i,1-\epsilon_l,1+\epsilon_h)A_i\bigr)
 \right].
\end{aligned}
```

长度归一化使 2 个 token 的概率比分别为 1.10 和 0.90 时，序列比例为 $`\sqrt{0.99}\approx0.995`$。若优势为 −1，则在下界 0.9997 处取更负的目标，防止把坏答案的概率一次压得过头。权重共享意味着同一块两次调用都会对同一组参数累积梯度，这是实现推演。组内奖励规则依题型，短答主要由 Vero scorer 判定，描述和指令遵守使用 Qwen3-32B judge。无 KL、无熵奖励、无参考模型。

```text
routes = 所有连续层段 + 默认路线
用 Vero 开发子集按任务精度挑固定路线
对每个任务训练集采 8 条回复，用该任务评分器计算组优势
用相同的递归路径 teacher-force，计算序列比和 GSPO 梯度
在独立的 held-out 任务套件测标准 GSPO、只在推理递归、训练和推理均递归
```

**设置与局限。** 28 层 2B，冻结 ViT，全量更新 LLM。AdamW，固定学习率网格 $`10^{-6},10^{-5}`$，一轮，PPO minibatch 128，上下文 4,096，短答最多 64 新 token，描述和指令任务表列 512。重复区间不同，每步墙钟成本为普通方法的 1.06–1.23 倍。参数量公平，训练与推理 FLOPs 并未匹配。论文未报完整 GPU 小时。路由先验需要开发集上的枚举开销。

![训练路径对比](assets/recur-main.png)

图源为原文表 2。三随机种子列报均值和标准误。Captioning & IF 63.58→66.70，Spatial & Action 49.18→51.57，Knowledge & Recognition 59.22→58.55。最下行是同一混训模型的 28 基准平均，54.07→53.33，不能用六次专门训练结果替换这一行。[原论文第 8 页](https://arxiv.org/pdf/2612.11435v1#page=8)

![路线的跨类别迁移对照](assets/recur-transfer.png)

图源为原文图 6。列是训练类别，行是评估类别。每格相对未继续训练基座。右图对角线经常更绿，左图非对角更稳定。复现实验应同时报告乱序路线、同额外算量的非递归控制、训练与部署是否使用同路线。[原论文第 9 页](https://arxiv.org/pdf/2612.11435v1#page=9)

<a name="paper-codec"></a>

### 3. JoyInside-Perception-VL: Two-Stage Predictive-Encoder Self-Distillation for Codec-Based Video-Language Models

2026-12-07 · arXiv:2612.10616 · Qwen3.5-9B。未独立核实专用编码器权重及内部训练数据的下载入口。[论文](https://arxiv.org/abs/2612.10616) · [Qwen3.5 官方仓库](https://github.com/QwenLM/Qwen3.5)

**预测帧保留什么。** 直接跳帧会丢动作，降低每帧分辨率会丢局部纹理。作者把视频拆成 GOP（图像组）。I 帧原样过视觉编码器，P 帧把块运动、预测残差和位置压成 16 个词元。令 $`x_t`$ 为第 $`t`$ 帧，$`\ell_{ti}`$ 为当前块 $`i`$ 在上一采样帧中的最佳匹配代价，累计 $`C_t=\sum_i\ell_{ti}`$ 过阈值则新开 GOP。视频转场与大幅运动会影响实际 I 帧比例和总压缩率。

![教师、阶段 A 和阶段 B](assets/codec-method.png)

图源为原文图 2。上排训练完整帧教师，中排对齐视觉结束标记，下排对齐答案分布。蓝色是冻结路径，橙色是 P-tokenizer 路径。[原论文第 5 页](https://arxiv.org/pdf/2612.10616v1#page=5)

**教师训练。** Qwen3.5-9B 用 96,000 条视频 QA 做 SFT，冻结视觉编码器和 merger，更新 LLM 的最终助手答复。3,000 步、全局 batch 32、学习率 $`2\times10^{-5}`$。再以 21,343 条 QA 做 GRPO，每题采 8 条，学习率 $`10^{-6}`$，KL 权重 0.01，视觉编码器可训练，选择第 200 步。每题 1–6 条原子事实，$`C`$ 是文本 judge 的事实覆盖，$`F`$ 是另一个多模态 judge 看最多 12 帧给的证据支持，$`T`$ 是相关性。

```math
r(C,F,T)=
\begin{cases}
 C, & \text{fixed form},\\
 0.8C+0.2F, & \text{short answer},\\
 \dfrac{2CF}{C+F}(0.9+0.1T), & \text{descriptive},\ C+F>0 .
\end{cases}
```

$`C+F=0`$ 时长答为 0，空答、冲突、格式错误可得 −1，严重视觉错误和泛答得 0，必要 judge 缺失则遮整组。手算长答 $`C=0.8,F=0.5,T=0.9`$ 给约 0.609。仅有事实覆盖而没有图像支持时，长答的调和项为 0。之后教师学生共用冻结主干 $`\theta^\star`$。[原论文附录 A](https://arxiv.org/pdf/2612.10616v1#page=16)

**阶段 A 对齐帧末隐藏状态。** $`P(X)`$ 是窗口 $`X`$ 的 P 帧集合。状态 $`h_t^T,h_t^S`$ 取教师和学生相应帧的结束词元，压缩后两者绝对位置不同。$`d`$ 为状态宽度，$`r`$ 为坐标，$`s`$ 为训练窗口中教师状态的 RMS，$`\varphi`$ 是 P-tokenizer 权重。原文式 5–6 先按每个窗口的 P 帧平均，再对窗口平均。

```math
\begin{aligned}
d_t&=1-\cos(h_t^S,h_t^T)
+\frac{\beta}{d}\sum_{r=1}^{d}
 \mathrm{SmoothL1}_{\delta}
 \left(\frac{h_{t,r}^S-h_{t,r}^T}{s}\right),\\
L_A(\varphi)&=\mathbb E_{X\sim D_A}
 \left[\frac{1}{|P(X)|}\sum_{t\in P(X)}d_t\right].
\end{aligned}
```

$`\beta=0.1,\delta=1`$。SmoothL1 小误差二次、大误差线性。手算教师状态 (2,0)、学生 (1,0)、$`s=2`$，余弦损失为零，首坐标归一误差 −0.5，SmoothL1 为 0.125，合计损失 0.00625。窗口移除问题、答复和历史，跳过无 P 帧样本。

**阶段 B 混合参考与 on-policy 轨迹。** $`a`$ 是标注回答，$`b`$ 是蒸馏时共用的完整回答，$`\pi^{\rm roll}_{\varphi_k}`$ 为第 $`k`$ 步学生采样策略，$`\delta_a`$ 是点质量。$`m^b_j`$ 遮蔽 prompt/padding，有效回答 token 数 $`M_b=\sum_j m_j^b`$。两路以同一文本前缀 $`b_{\lt j}`$ 预测下一词元，$`p^\tau_{T,j},p^\tau_{S,j}`$ 是温度处理后的全词表分布。

```math
\begin{aligned}
\rho_k&=(1-\alpha_k)\delta_a+\alpha_k\pi^{\rm roll}_{\varphi_k},\\
L_{\rm KD}(b)&=\frac{\tau^2}{M_b}\sum_j m_j^b
 \sum_v p^\tau_{T,j}(v)\log\frac{p^\tau_{T,j}(v)}{p^\tau_{S,j}(v)},\\
L_{\rm CE}(a)&=-\frac1{M_a}\sum_j m_j^a\log p_{S,j}(a_j),\\
L_B&=\mathbb E_{X,c,a}\left[
 \mathbb E_{b\sim\rho_k}L_{\rm KD}(b)+0.25L_{\rm CE}(a)\right].
\end{aligned}
```

$`v`$ 遍历完整词表，$`c`$ 是文本上下文，CE 用标注前缀和常温 logits。$`\tau=2`$，$`\alpha_k`$ 前 200 步为 0，再用 200 步升至 0.5。梯度经冻结 LLM 的中间计算传到视觉词元，不流经抽样动作。手算温度处理后教师 (0.8,0.2)，学生 (0.6,0.4)，正向 KL 约 0.0915 nats，乘 4 为 0.366。若常温标注 token 概率 0.6，CE 加 0.128。实际两条答复分别按各自有效长度归一。

```text
训练完整帧教师 → 冻结共享主干
A: 去重视频窗口 → 提取 I/P → 用帧身份配对结束标记 → 对齐
B: 标注或学生生成轨迹 → 两路算同前缀 KL，标注另算 CE
两阶段均只更新 P-tokenizer，推理只走学生路径
```

**数据和账单。** A 用 68,880 个唯一窗口，B 用 95,999 条 QA，混合内部数据与 LLaVA-Video。两阶段 AdamW，全局 batch 64、8 个数据并行 worker，分别以 $`5\times10^{-5}`$、$`10^{-5}`$ 为峰值学习率，选第 1,050、1,100 步。A 用 256 个窗口估 RMS。作者按路径、序列和视频 ID 排训练与开发集重叠，覆盖不了不同 ID 下的同一视频。公开推理设备和训练 worker 数，训练硬件型号、总墙钟和内部 judge 实现未充分披露。[原论文附录 B](https://arxiv.org/pdf/2612.10616v1#page=17)

![视频理解主结果](assets/codec-main.png)

图源为原文表 1。主对照用同采样帧和同权重。九项中七项距教师不超过 1 点，TempCompass 同为 76.8，LongVideoBench 68.7→64.9，MLVU 66.2→64.0。外部模型来自各论文的评测，资源预算可能不同。[原论文第 10 页](https://arxiv.org/pdf/2612.10616v1#page=10)

![单 H200 的视频端到端效率](assets/codec-efficiency.png)

图源为原文图 4。96 帧/请求，batch 16 时 0.37→0.53 请求/s，首词元中位延迟 39.20→24.24 秒，峰值显存 85.51→29.98 GiB。计时含预处理和运动估计。[原论文第 11 页](https://arxiv.org/pdf/2612.10616v1#page=11)

![控制预算和 P 通道消融](assets/codec-control.png)

图源为原文表 2–3。1,200 条控制样本实际保留 15.77% 视觉 token。混合加权分为 54.29，教师 58.58，降分辨率 51.25，稀疏帧 50.54，池化 47.00。三个压缩对照的实际保留比例接近但不同。置零、换噪声、组内倒序、跨视频替换保持预算并造成掉分；移除整个 P 块会同时改变 token 数。复现可在同视频同帧对照上先检查画质，再做严格同 token 的 P 消融。[原论文第 12 页](https://arxiv.org/pdf/2612.10616v1#page=12)

<a name="paper-memory"></a>

### 4. Adaptive Memory-Augmented Large Multimodal Model for Unified Video Segmentation and Understanding

2026-12-10 · arXiv:2612.16148 · Sa2VA-1B、InternVL3-2B 与 Qwen2.5-VL-3B。作者仓库含适配、记忆、融合和评测模块，本文未运行训练或核验权重下载。[论文](https://arxiv.org/abs/2612.16148) · [作者仓库固定版本](https://github.com/18180000/AMaSa2VA/tree/d8aa810b13b60c7a9a47c04c2c727c1e37fdeafb)

**对象记忆。** 视频中被挡住的人重新出现时，单帧分割可能换错身份。作者按指代表达维护历史，用原分割掩码 $`m_i`$ 在当前特征图 $`F_i`$ 上做归一化池化，$`u`$ 是像素对齐后的格点。下式对应有效掩码，空掩码时跳过写入可作为实现推演。

```math
v_i=\frac{\sum_u m_i(u)F_i(u)}{\sum_u m_i(u)}.
```

每条容量 8，一旦溢出就比较相邻 256 维条目的相似度，将最大相似对换成平均值。重复历史被压成一项，短时出现的重要特征也可能被平均稀释。

![记忆分割与问答双路径](assets/memory-method.png)

图源为原文图 2。左下的分割走对象记忆、稀疏检索和门控；右上的问答用问题为帧重新分配资源。[原论文第 4 页](https://arxiv.org/pdf/2612.16148v1#page=4)

![原论文相邻记忆压缩](assets/memory-merge.png)

图源为原文图 3。0.9 的相邻对被合并，剩余记录仍保持时序关系。[原论文第 5 页](https://arxiv.org/pdf/2612.16148v1#page=5)

**检索和门控。** 基座用分割 token 投影产生 $`q_t=\phi_{\rm seg}(h_t^{\rm SEG})`$。条目 $`v_i`$ 同作键 $`k_i`$ 和值。余弦得分只保留前 $`K=4`$，以温度 $`\tau=0.4`$ 归一化。$`e_t`$ 是合成证据，$`x_t`$ 是当前视觉特征，$`\widehat p_t`$ 是适配器的 prompt，$`p_o`$ 是原 prompt，$`\alpha=0.5`$ 为最大混合比例。原文式 8–12 可合并成下式。

```math
\begin{aligned}
s_i&=\frac{q_t^\top k_i}{\|q_t\|_2\|k_i\|_2},\quad
w_i=\frac{e^{s_i/\tau}}{\sum_{j\in\mathcal T}e^{s_j/\tau}},\\
e_t&=\sum_{i\in\mathcal T}w_i v_i,\quad
\widehat p_t=\mathrm{Adapter}(e_t,x_t),\\
g&=\mathrm{clip}\left(
\frac{\cos(\widehat p_t,p_o)-0.80}{0.95-0.80},0,1\right),\\
p_{\rm route}&=p_o+\mathbf 1[g\ge0.6167]\,\alpha g(\widehat p_t-p_o).
\end{aligned}
```

$`\mathcal T`$ 为取出的索引集。先连续调节融合量，再用硬阈值拒绝不兼容提示。手算只取两条时相似度 0.8、0.4，经 0.4 温度软化后为 0.731、0.269。新旧余弦 0.90 时门值 0.667，注入比例约三分之一；降到 0.88 时门值 0.533，完全回退。硬阈值在 MeViS 训练子集离线校准，折合原余弦约 0.8925。一致性也可能发生在两个提示都错时。

**训练信号与问答支路。** 用看完整视频的离线 Sa2VA 教师导出优化过的 prompt $`p_T`$，冻结 MLLM 与 SAM2。$`d`$ 为 prompt 维度，式 14 用余弦调整方向、MSE 约束尺度。

```math
L=1-\cos(\widehat p_t,p_T)+\frac{0.1}{d}
  \sum_{j=1}^{d}(\widehat p_{t,j}-p_{T,j})^2.
```

问答只用测试时后交互 $`s_i^{QA}=m^{-1}\sum_{j=1}^m\max_k Q_j^\top E_{ik}`$。$`m`$ 是问题词元个数，$`Q_j`$ 是词元嵌入，$`E_{ik}`$ 是帧 $`i`$ 的第 $`k`$ 个图块。InternVL 提高相关帧权重，Qwen 路径在固定预算中给它们更多视觉 token。问答无对象记忆和额外训练。

```text
离线：MeViS 训练视频 → 全序列教师 prompt → 适配器蒸馏
分割：当前帧的原 prompt 查询历史 → 适配 → 门控 → SAM2
分割：按掩码池化对象并写入历史 → 超限合并最相似相邻对
问答：问题和帧 patch 打分 → 按预算重分配 → 原模型输出
```

**复现配置。** 新增 0.79M 可训练参数，AdamW 初始学习率 $`10^{-3}`$，权重衰减 $`10^{-4}`$，全局 batch 128，2,000 迭代，种子 42。教师数据和门槛仅来自 MeViS train。总训练耗时和教师信号预处理投入未充分披露。

![分割、问答及原论文组件消融](assets/memory-main.png)

图源为原文表 I–III。J&F 是区域 IoU（J）与轮廓 F-score（F）的平均。1B MeViS val_u 53.2→54.6，ReVOS 47.6→54.6，2B Ref-DAVIS17 74.5→75.8。1B MeViS val 基线来自原论文，其他 Sa2VA 对照为作者复跑。只启用问答 QCR 时，2B Video-MME 49.5→52.4，短中视频涨幅更大。表 III 的逐块移除有助于区分门控和回退的贡献。[原论文第 7 页](https://arxiv.org/pdf/2612.16148v1#page=7)

![1B 的准确率、延迟和显存](assets/memory-cost.png)

图源为原文表 V。同一批 793 条指代表达、同设置，单样本 7.88→9.55 秒（约 +21.2%），峰值显存 24,686→24,824 MiB。复现时固定采样与基础模型，再比 FIFO、合并、无记忆、打乱历史。错误掩码作为记忆写回和域外门值漂移都可能造成累积误差。[原论文第 9 页](https://arxiv.org/pdf/2612.16148v1#page=9)

<a name="paper-foci"></a>

### 5. FociAgent: A Vision-Language Agent that Answers Whole-Slide Requests with Pixel-Grounded Programs

2026-12-09 · arXiv:2612.14475 · Qwen3-VL-8B。作者专用实现、NodeGround 下载和 adapter 未独立核实。以下讨论图像研究原型及其评估。[论文](https://arxiv.org/abs/2612.14475) · [CAMELYON16 评测说明](https://camelyon16.grand-challenge.org/)

**从请求到像素。** 缩略图容易漏微小区域，像素分割工具又可能把正常结构当作目标。规划器把用户请求编译为有类型的工具程序，预检失败会修订。候选分割器和浅层扫描器先提出基础区域和额外区域，再按重要性选高倍率图块给 verifier。得到每个对象的掩码、直径、面积和置信度后再执行计数、筛选和测量，返回与答案同源的证据掩码。

![规划、查验、提交对象集合](assets/foci-method.png)

图源为原文图 2。工具提供像素边界，视觉模型复核区域；运行时按预算检查局部，最终程序读同一个对象集合。验证结果可复用给同切片多条请求。[原论文第 4 页](https://arxiv.org/pdf/2612.14475v1#page=4)

**训练只动 verifier。** 规划器用指令模型、14 条示例和贪心解码。Verifier 在 Qwen3-VL-8B 加 LoRA，rank 16、缩放 32，训练一轮。训练数据是 78 张 CAMELYON16 切片的 10,186 条区域和 8,000 条 tile 请求，两 GPU 85 分钟。工具置信度用折外预测，标签用像素标注生成，避免在同数据上训练出的工具过度自信。原文未完整披露优化器和 GPU 型号。用二元答案的 token 交叉熵可实现这种提示训练，属于本文推演。

**融合两种证据。** $`x_i`$ 是第 $`i`$ 区域的图像与上下文，$`p_i^0`$ 是工具原置信，$`z_i`$ 是 Yes/No 对数概率差，$`p_i`$ 是合成概率。用另外 8 张切片拟合 $`w_0,w_1,w_2`$，未查验候选保留工具原分数。

```math
\begin{aligned}
z_i &= \log\pi(\mathrm{Yes}\mid x_i)-\log\pi(\mathrm{No}\mid x_i),\\
p_i &= \sigma(w_0\mathrm{logit}(p_i^0)+w_1 z_i+w_2).
\end{aligned}
```

$`\sigma(a)=1/(1+e^{-a})`$。手算 $`p_i^0=0.8`$，Yes/No 比 1:4，令两权重均为 1、截距 0，两个证据在 log-odds 空间抵消，合成概率 0.5。换工具时原文重拟合相关参数。

**整张图的动态阈值。** $`a_i`$ 为候选面积，$`S`$ 是最终保留集合，$`C=\sum_jp_ja_j`$ 估计真实面积。用期望替代分子与分母中的未知面积。近似假设区域标签同质、相互不重叠，少量重叠会在 surrogate 里被双计。对当前目标值 $`\lambda`$，比值式线性化如下。

```math
\widehat D(S)=\frac{2\sum_{i\in S}p_i a_i}{\sum_{i\in S}a_i+C},
\qquad
F_\lambda(S)=\sum_{i\in S}a_i(2p_i-\lambda)-\lambda C .
```

当分母为正，$`\widehat D(S)>\lambda`$ 等价于 $`F_\lambda(S)>0`$。固定 $`\lambda`$ 后，每项独立，只需收下 $`p_i>\lambda/2`$，再更新 $`\lambda\gets\widehat D(S)`$，直至收敛。手算两个等面积候选 $`p=(0.9,0.3)`$，均留时为 $`2.4/3.2=0.75`$，只留第一项为 $`1.8/2.2\approx0.818`$，最终阈值约 0.409，第二项被排除。错误校准或严重重叠会影响这套替代目标。

**把视野预算花在哪。** 查验前只用工具置信度，求 $`\lambda^\star_0`$。如果查验等于知道标签，则查验的期望贡献为 $`p_i^0a_i(2-\lambda^\star_0)`$，未查验的贡献为 $`\max(0,a_i(2p_i^0-\lambda^\star_0))`$。两者之差化简为

```math
\mathrm{VOI}_i=a_i\min\{p_i^0(2-\lambda^\star_0),
                       \lambda^\star_0(1-p_i^0)\}.
```

按 $`\mathrm{VOI}_i/(1+|V_i|)`$ 调度，其中 $`V_i`$ 是需放大的 tile 集合，1 计上下文视野。默认预算无限；有限预算时大、接近阈值的候选优先。删除基础候选要求 $`p_i\lt \min(\lambda^\star/2,\widehat t)`$；新增额外候选要求 $`p_i>\max(\lambda^\star/2,\widehat s)`$。两护栏用折外工具置信度与切片级损失校准，$`\alpha=0.05`$。跨医院和融合概率下是经验性结果。存在性问题的判断还用 $`c_{\rm FP}/(c_{\rm FP}+c_{\rm FN})`$ 根据错报和漏报的代价调整阈值。[原论文第 5 页](https://arxiv.org/pdf/2612.14475v1#page=5)

```text
离线：像素标签转区域与 patch 提示 → LoRA 学局部判断 → 拟合概率与阈值
在线：用户请求 → 有类型程序 → 参数验证
工具：提出候选 → 用信息价值排查验 → 合成置信度
运行时：求整图阈值并套护栏 → 对同一对象集合产出答案和像素证据
```

![答案和原论文像素证据示例](assets/foci-example.png)

图源为原文图 3。下排用于对比三种系统各把哪块区域当作测量依据。蓝色是返回且与标注重叠的区域，橙色表示错误候选。例图用于解释错误路径。[原论文第 6 页](https://arxiv.org/pdf/2612.14475v1#page=6)

![NodeGround 与分割主结果](assets/foci-main.png)

图源为原文表 2–3。39 张切片上七类 546 个请求。类和计数须匹配，尺寸误差上限为真值 15% 或 0.2 mm 中较大者，有掩码时还须 Dice 至少 0.5。共享 DeepLabV3、规划器和 API 的 code agent 为 67.8%，FociAgent 为 74.5%，配对置信区间 +1.1 至 +13.4 点。官方 C16 Dice 对同分割器 DeepLabV3 为 0.553→0.682，对 Phikon-v2 为 0.613→0.705。[原论文第 7 页](https://arxiv.org/pdf/2612.14475v1#page=7)

![组件消融与 verifier 对照](assets/foci-ablation.png)

图源为原文表 5 和图 4。完整方法的 held-out 措辞 75.1%，规划器加示范为 68.1%。加入 harness 但无适配 verifier 的整体准确率 69.4%。正文报告单 GPU 每张约 3 分钟，其中验证约 28 秒。复现须固定候选生成器及扫描输入、按切片分训练和测试、记录每条预测的像素支持。结果受候选召回、联合校准与医院分布影响，临床效用未在本研究验证。[原论文第 8 页](https://arxiv.org/pdf/2612.14475v1#page=8)

## 按问题选精读

| 你想弄清的问题 | 推荐段落 |
| --- | --- |
| 如何避免用 VLM 的多数答案奖励对图像不敏感的输出 | [PROVE](#paper-prove) |
| 如何在 2B 模型的层上做额外计算并把它编入 RL | [层递归](#paper-recur) |
| 如何把完整视频模型的能力搬到更少视觉词元 | [JoyInside](#paper-codec) |
| 如何让小型分割模型检索历史，并在不兼容时回退 | [AMaSa2VA](#paper-memory) |
| 如何训练视觉代理的局部 verifier，并返回像素证据 | [FociAgent](#paper-foci) |

## 入门资料

- 先看怎样按一组回答算优势，再对比按 token 和按整条回复做策略更新。[TRL 的 GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer) · [GSPO 原论文](https://arxiv.org/abs/2507.18071)
- 手算一个二分类 token 的正向 KL，理解教师的软分布如何传递非真值 token 的相对可能性。[蒸馏原论文](https://arxiv.org/abs/1503.02531) · [PyTorch 知识蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- 学习视频分割解码器如何接收提示，再看对象历史怎样改变提示向量。[Meta 的 SAM 2 技术介绍](https://ai.meta.com/blog/segment-anything-2/) · [Sa2VA 官方实现](https://github.com/magic-research/Sa2VA)
- 了解 LoRA 哪些权重会更新，再对照规划器与局部 verifier 的训练边界。[Hugging Face PEFT LoRA 指南](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) · [Qwen3-VL 官方仓库](https://github.com/QwenLM/Qwen3-VL)

[来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-14/manifest.json) · [原图位置与文件校验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-14/assets/SOURCES.md)
