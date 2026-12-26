# CCF-A/B 论文精读 · 2026-12-26

## 快速导读

**1. MotionStream** 把视频生成做成可以当场拖动的工具。难点是模型既要跟住鼠标拖出的路线，又得快速给下一批画面，不能等整段做完。作者先从大量视频自动追踪运动点，让一个教师模型学会按文字和轨迹生成，再让轻量学生模仿教师并练习接着自己生成的画面往下画。播放时，模型保留开头和最近片段的记忆，一收到新轨迹就生成下一小段，最后用更轻的解码器把画面呈现出来。 [查看精读](#user-content-paper-motion)

**2. Stable Video Infinity** 处理视频接着自己生成时越画越偏的问题。作者先把模型曾犯的错误加到训练用的视频、噪声和参考画面里，让模型从受干扰的状态走向干净视频。再从模型预测中估算它刚犯的新错误，按生成阶段存起来，供后面的训练重复使用。学会纠偏后，模型拿上一小段的结果接着生成，也能配合随时间变化的文字、音频或骨架。 [查看精读](#user-content-paper-svi)

**3. VIST3A** 试图把一个会按文字画视频的模型，接到一个会重建三维场景的模型上。难点是前者生成的内部表示，后者未必能读懂。作者先用同一组照片找出最容易接通的重建层，再训练一个转接层，让拼接模型模仿完整的重建模型。最后让视频模型从噪声实际生成一遍，同时检查直接解码画面和三维渲染画面有没有贴合文字、两者是否一致，再用这些信号调整生成器。 [查看精读](#user-content-paper-vist)

**4. FLoC** 想把两小时视频塞进有限的模型输入，又保住一闪而过的细节。它先把画面编码成一小块一小块的视觉表示，再按时间分段。每选一块，都看它能为多少原始内容提供更好的代表，和入选块很像的候选自然会往后排。筛完的视觉块按时间保留，用户后来提问时可直接复用。 [查看精读](#user-content-paper-floc)

**5. CoFiE** 想让模型在看直播式画面时更快回答，同时少漏掉和问题有关的瞬间。它先用亮度分布变化去掉明显重复的帧，并定期留帧兜底。剩下的画面经过视觉编码后，再用问题里的词去衡量每帧和问题的关联。模型保留高分帧、恢复观看顺序，然后在缩短的上下文上完成回答。 [查看精读](#user-content-paper-cofie)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [MotionStream: Real-Time Video Generation with Interactive Motion Controls](#user-content-paper-motion) | A · Oral | 2025-11-03（arXiv v1） | 129 |
| [Stable Video Infinity: Infinite-Length Video Generation with Error Recycling](#user-content-paper-svi) | A · Oral | 2025-10-10（arXiv v1） | 107 |
| [Text-to-3D by Stitching a Multi-view Reconstruction Network to a Video Generator](#user-content-paper-vist) | A · Oral | 2025-10-15（arXiv v1） | 28 |
| [FLoC: Facility Location-Based Efficient Visual Token Compression for Long Video Understanding](#user-content-paper-floc) | A · Poster | 2025-10-31（arXiv v1） | 25 |
| [CoFiE: Coarse-to-Fine Evidence Selection for Efficient Streaming Video Understanding](#user-content-paper-cofie) | B · Poster | 2026-09-03（arXiv v1） | 1 |

共收录 4 篇 CCF-A、1 篇 CCF-B，含 3 篇 Oral、2 篇 Poster。

引用数为 2026-12-26 OpenAlex 快照。见 [图源与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-26/assets/SOURCES.md)。

阅读了五篇正式论文及附录，静态检查两篇的官方实现。实验数字来自论文和作者公开配置，手算例子为本文推演。

<a name="paper-motion"></a>
<a name="user-content-paper-motion"></a>
## 1. MotionStream: Real-Time Video Generation with Interactive Motion Controls

ICLR 2026 主会 · CCF-A · Oral。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0cece806cd3d1dfad4a893f016ad3d7d-Abstract-Conference.html)、[会议程序](https://iclr.cc/virtual/2026/oral/10006850)、[作者项目](https://joonghyuk.com/motionstream-web/)和 [Adobe 研究博客](https://research.adobe.com/news/motionstream-control-in-ai-video-creation/)。

**问题与机制。** 用户给首图、提示词和二维轨迹，系统要持续合成新帧。轨迹只说明少数点去哪里，遮挡、物体姿态和未标注区域还要靠生成模型补足。作者用 CoTracker3 在视频均匀网格上取点，将可见点带编号的特征画到低分辨率网格，压缩后和带噪视频潜变量拼接。教师能看完整片段，全局对照轨迹与文字。学生换成因果注意力，用教师轨迹先适应掩码，再从自己已生成的块接续，蒸馏教师的分布和条件引导。KV 缓存存注意力历史，固定保留开头的块并滚动更新近期块。速度来自因果少步生成、定长缓存和小型 VAE 解码器三处。

![MotionStream 正式论文 Figure 2](assets/motion-fig2.png)

图 1-1。ICLR 正式论文 Figure 2，PDF 物理第 4 页。顺着上半图读轨迹与潜变量进入双向教师，再沿蒸馏箭头读下半图的因果学生。注意力掩码图区分全因果、局部窗口与保留开头的局部窗口。

**原文公式与推导。** $`z_0`$ 是干净视频潜变量，$`z_1\sim\mathcal N(0,I)`$ 是同形状噪声，$`t\in[0,1]`$ 是混合系数。由 $`z_t=(1-t)z_0+tz_1`$ 对 $`t`$ 求导得到 $`z_1-z_0`$。教师以文字 $`c_{\mathrm{text}}`$、轨迹 $`c_{\mathrm{mot}}`$ 和移位时间 $`t'`$ 为条件，拟合这个速度。$`w(t)`$ 为原文的时间步权重，$`\theta`$ 为可学习参数。

```math
\mathcal L_{\rm FM}=\mathbb E_{z_0,z_1,t}\!\left[w(t)\left\|v_\theta(z_{t'},t',c_{\mathrm{text}},c_{\mathrm{mot}})-(z_1-z_0)\right\|_2^2\right].
```

**手算。** 一维时取干净值 2、噪声 6，四分之一处潜变量是 3，目标速度为 4。若预测为 3 且权重为 1，单样本平方误差为 1。联合引导另外比较去掉文本或去掉轨迹的教师预测，让自然动作和跟踪精度各自可调。学生的分布匹配蒸馏使用教师与学生分布所对应的分数差，训练短 rollout 时截断梯度，只回传选中的去噪步。原图表 3 单独比较轨迹表征，图 5 则展示强化轨迹约束带来的画质折衷。

```text
annotate real and synthetic clips with visible 2D tracks
teacher = flow_match(latents, tracks, text)
student = regress_causal_trajectories(teacher)
distill(student, teacher, condition_guidance, student_rollout)
while interaction_is_active:
    latent_chunk = few_step_sample(new_tracks, text, kv_cache)
    stream(tiny_vae_decode(latent_chunk))
    retain_initial_and_roll_recent_kv()
```

**数据、成本与复现。** 原文从 OpenVid-1M 筛到约 60 万视频，教师先训 4,800 步，再用分别由 Wan 生成的约 7 万或 3 万合成视频微调。主干为 Wan 2.1-I2V 1.3B 和 Wan 2.2-I2V 5B。因果适配用约 4,000 条 ODE 轨迹训练 2,000 步，批量 128。分布匹配约 400 步，批量 64。Tiny VAE 训练约 20 万步，含重建、感知和对抗信号。Wan 2.1 教师约三天、32 张 A100，按持续占用估算约 2,304 GPU 小时。因果适配加蒸馏约 20 小时，5B 更久。峰值显存、Tiny VAE 的总 GPU 小时和实际费用未找到。作者公开了演示与附录细节，对应工程实现未查到。

![MotionStream 正式论文 Table 1](assets/motion-table1.png)

图 1-2。ICLR 正式论文 Table 1，PDF 物理第 7 页。DAVIS 和 Sora demo 子集做运动重建。先在同一 Wan 主干内比教师与学生，再跨方法看 PSNR 越高越好、LPIPS 和轨迹 EPE 越低越好。Image Conductor、ATI 等的分辨率、输入轨迹形式和上下文长度有差异。

**结果的适用范围。** 表 1 的 Wan 2.1 教师和学生在 DAVIS 上 EPE 为 5.35 与 7.80，速度从 0.79 到 16.7 fps，说明蒸馏提速伴随跟踪精度损失。Tiny VAE 的 29.5 fps／0.39 秒、Wan 2.2 的 23.9 fps／0.49 秒来自单 H100 的另一个速度配置。交互的瓶颈还包括等待完整一块，吞吐量与首段响应时延要分别读。遮挡和主动松手都可能在轨迹张量里变成零，论文用 0.2 概率随机掩去中间块缓解，仍可能突变。

[补基础：扩散模型课程](https://huggingface.co/learn/diffusion-course/unit0/1) · [Flow Matching](https://arxiv.org/abs/2210.02747)

<a name="paper-svi"></a>
<a name="user-content-paper-svi"></a>
## 2. Stable Video Infinity: Infinite-Length Video Generation with Error Recycling

ICLR 2026 主会 · CCF-A · Oral。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2858f8c8683aaa8c12d487354cf328dc-Abstract-Conference.html)、[会议程序](https://iclr.cc/virtual/2026/oral/10009001)、[作者项目](https://stable-video-infinity.github.io/homepage/)及 [作者代码](https://github.com/vita-epfl/Stable-Video-Infinity)。

**问题与机制。** 接续一段视频时，上一段真实末帧训练起来容易，上一段生成末帧推理时会带来变形或风格偏移。SVI 用训练期间模型自己产生的误差模拟这种情况。它扰动潜在视频、噪声和参考图像，仍要求模型回到干净视频端。为了不为每个样本跑完一条扩散链，作者用当前速度分别向前和向后做一步积分近似，把估计端点相对纠偏目标的差作为新误差。视频端和噪声端的误差按最接近的推理时间步分别入库，参考帧误差则从视频误差库跨时间步和帧取样。论文写明 1,000 个训练时间步对齐到通常 50 个推理格点，每类每格上限 500，满时替换最相似误差。

![SVI 正式论文 Figure 3](assets/svi-fig3.png)

图 2-1。ICLR 正式论文 Figure 3，PDF 物理第 5 页。依次看上方错误注入、右下双向端点估计、左下按时间分桶的回放库。区分训练产生的扰动与推理中可选的文本、骨架和音频控制。

**原文公式与推导。** $`X_{\mathrm{vid}}`$ 为干净视频，$`\tilde X_{\mathrm{vid}}`$ 为加误差的视频端，$`\tilde X_{\mathrm{noi}}`$ 为加误差的噪声端。本文的 $`t=0`$ 是噪声端。$`C`$ 是额外条件，$`\tilde X_{\mathrm{img}}`$ 是加扰参考图，$`u_\theta`$ 是速度网络。原文使用纠偏目标 $`X_{\rm vid}-\tilde X_{\rm noi}`$，它是从带误差噪声到干净视频的端点差。

```math
\tilde X_t=t\tilde X_{\rm vid}+(1-t)\tilde X_{\rm noi},\qquad
\mathcal L_{\rm SVI}=\mathbb E\left\|u_\theta(\tilde X_t,\tilde X_{\rm img},C,t)-(X_{\rm vid}-\tilde X_{\rm noi})\right\|_2^2.
```

固定同一时刻状态，用预测速度 $`\hat v`$ 与目标速度 $`v^\star`$ 做一步向前积分。两次的起点相消，端点差是 $`(1-t)(\hat v-v^\star)`$。向后得到 $`-t(\hat v-v^\star)`$。实际入库还区分注入的是哪一个端点，按论文公式（4）选择参照端点。

**手算。** 若干净端点为 8、带误差的噪声端点为 2、带误差的视频端点为 10，则 $`t=0.5`$ 时模型输入为 6，纠偏速度目标为 6。假设预测 4，单样本误差为 4。针对同一状态向两端一步估算，与纠偏速度估算的两个端点差是 −1 和 +1。这展示了端点差如何从速度差产生，一步估算本身并不保证回到干净端点。

```text
for clean_clip, reference, control in training:
    sample t; perturb clip, noise and reference from appropriate bins
    predict velocity; fit clean-video minus perturbed-noise target
    estimate both endpoint errors at this input; refresh memory bins
at inference: keep generating the next chunk from recent output and control
```

**数据、成本与复现。** 原文在 GH200 集群上对 Wan2.1-I2V-14B-480P 训练 LoRA，秩 128，每个设定 10 个 epoch，训练片段 81 帧、832×480。Shot 和 Film 用约 6,000 条 MixKit 视频，Talk 用 5,000 条 Hallo 3 视频，Dance 用 TikTok 骨架数据。官方 `train_svi.py` 的输入加入三类误差，调用调度器从干净视频和扰动噪声构造目标，MSE 另乘调度器权重。`test_svi.py` 和启动脚本可对照片段生成。训练卡数、总步数、墙钟时长、峰值显存、总 GPU 小时和费用未找到同一口径的披露。

![SVI 正式论文 Table 1](assets/svi-table1.png)

图 2-2。ICLR 正式论文 Table 1，PDF 物理第 7 页。按固定提示的单场景、随时间变化的创意提示及长短设置分组，对照 StreamingT2V、HistoryGuidance、FramePack。主体与背景一致性越高越好，仍要同时看动态程度和成像质量。

**结果的适用范围。** 250 秒创意设置中，SVI-Shot 主体一致性 91.96%，FramePack 为 70.95%。同组 SVI-Shot 运动平滑 97.97%，FramePack 为 99.48%。要同时看动态程度，FramePack 在这组接近静态。图 5 检查一致性随片段长度变化，附录表 8 比较误差库容量。演示与主实验覆盖 50 秒、250 秒等有限时长，音频口型实验为 300 秒。分块机制允许继续生成，质量能维持多长仍取决于数据和控制条件。

[补基础：Flow Matching](https://arxiv.org/abs/2210.02747)

<a name="paper-vist"></a>
<a name="user-content-paper-vist"></a>
## 3. Text-to-3D by Stitching a Multi-view Reconstruction Network to a Video Generator

ICLR 2026 主会 · CCF-A · Oral。早期标题有 VIST3A 前缀。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40121c4f72e384c6d1d2c1366c39b57e-Abstract-Conference.html)、[会议程序](https://iclr.cc/virtual/2026/oral/10007803)、[作者项目](https://gohyojun15.github.io/VIST3A/)及 [作者代码](https://github.com/gohyojun15/VIST3A)。

**问题与机制。** 预训练视频模型提供丰富的外观先验，多视图重建器擅长从同一场景的多个视角恢复 3D。先解码成一串 RGB，再调用完整重建器，可能把逐帧看似合理但彼此不一致的图像交给 3D。作者用真实多视图图像同时走视频编码器与重建器，搜索可用线性变换接近的重建层。拼好后微调接口和重建器后半，用原重建器的深度、姿态、点图等输出做伪监督。最后为生成时从噪声得到的潜变量补上奖励微调，让结果对得上文字，也能被 3D 解码器稳定读取。

![VIST3A 正式论文 Figure 3](assets/vist-fig3.png)

图 3-1。ICLR 正式论文 Figure 3，PDF 物理第 4 页。上图找可拼接层，再用伪标签微调接口与下游重建层。下图同时走视频解码和三维渲染，从成像质量、文字相关性、配对视角的一致性反馈给生成器。

**拼接的推导。** $`B`$ 的每行是一个视图位置的视频潜特征，$`A_k`$ 是相同输入在重建器第 $`k`$ 层的响应，$`S_k`$ 是从潜空间映到该层的矩阵。$`\|\cdot\|_F^2`$ 对所有位置和通道误差平方求和。对 $`S_k`$ 求导得 $`2B^\top(BS_k-A_k)`$，令其为零。若 $`B^\top B`$ 可逆，得到原文闭式解。

```math
S_k^\star=\arg\min_{S_k}\|BS_k-A_k\|_F^2
          =(B^\top B)^{-1}B^\top A_k.
```

**手算。** 两个标量样本的潜特征为 1、2，重建特征为 2、4。$`B^\top B=5`$、$`B^\top A_k=10`$，故接口系数为 2 且残差为零。若另一个候选层的响应为 2、5，系数是 2.4，残差平方和为 0.2。这个算例说明搜索在比较可预测程度。真实实现还对齐特征的时间和空间尺寸，使用 3D 卷积并以 LoRA 微调下游。

**原文奖励。** $`R_{\rm mv}`$ 是视频分支的画面质量奖励，$`R_{\rm 3D}`$ 是三维输出渲染画面的质量奖励，二者都把 DFN CLIP 与 HPSv2.1 评分相加再减 2。$`R_{\rm con}`$ 为解码图和同视角渲染图的负像素 L1 距离再减 0.25 倍 LPIPS。分数越大越好。训练把下式和多视图生成损失一起优化，代码中将奖励转换为要最小化的项。

```math
R=\tfrac{1}{16}R_{\rm mv}+\tfrac{1}{16}R_{\rm 3D}+0.05R_{\rm con}.
```

```text
for candidate layer: fit adapter on paired activations; record residual
stitch at best layer; train adapter and decoder to match 3D teacher
sample a noise-to-latent trajectory from text
score direct decoded views and corresponding rendered 3D views
update video LoRA with multiview loss and differentiable rewards
at inference: generate latent, then decode Gaussian splats or pointmaps
```

**数据、成本与复现。** 拼接层搜索用 DL3DV 子集，AnySplat 用 800 场景、每场景 13 视角。DL3DV 与 ScanNet 伪监督训练 50 个 epoch，AnySplat 拼接微调批量 12。生成微调用 DL3DV-10K 与 HPSv2 训练提示，生成批量 12、奖励批量 4。奖励分支在 10 到 50 步内选择 rollout 长度，仅两步保留反传，在两个抽样视角上打分。主论文主要用 Wan 2.1 T2V large，作者代码另提供 14B 与 1.3B 的 LoRA，通过 `model_stitching_training.py`、`train_vdm.py`、`inference_t23d.py` 走三个阶段。作者 README 报告使用 4 张 GH200。生成微调总步数、墙钟、峰值显存、GPU 小时和费用未找到可与表 1 明确对应的披露。

![VIST3A 正式论文 Table 1](assets/vist-table1.png)

图 3-2。ICLR 正式论文 Table 1，PDF 物理第 7 页。T3Bench 使用全部 300 条提示，SceneBench 用 80 条场景提示。对照 VideoRFSplat、Director3D、SplatFlow 等，按数据集分别比较成像、美感、CLIP 和 Unified Reward，多数列度量视觉或语义而非真实几何误差。

**结果的适用范围。** SceneBench 成像 AnySplat 64.87、VideoRFSplat 58.19、同法 MVDUSt3R 62.08。附录表 6 同一场景基准上只加三维一致性时成像 38.67，比仅多视图损失的 54.56 更低。合用画质奖励和一致性的 64.87 表明两类反馈互补，美感则略低于仅加画质奖励。CLIP 和感知分数无法覆盖所有几何破绽，生成分布仍继承视频和重建主干的偏差。

[补基础：3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

<a name="paper-floc"></a>
<a name="user-content-paper-floc"></a>
## 4. FLoC: Facility Location-Based Efficient Visual Token Compression for Long Video Understanding

ICLR 2026 主会 · CCF-A · Poster。见 [论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a87d3a6b4884108c0dff392c1c7e2d82-Abstract-Conference.html)及 [会议程序](https://iclr.cc/virtual/2026/poster/10006982)。

**问题与机制。** 长视频有大量重复镜头，视觉编码后每帧仍产生多个 token。抽帧可能跳过短暂证据，只找最热门的特征又会留下多个近似副本。FLoC 按时间切块，用区域覆盖目标在每块内选 token。选好的原始 token 按时序整理，和文字 token 拼接给原有视频语言模型。选择不依赖问题，面向同一视频的多个问题可以复用。

![FLoC 正式论文 Figure 2](assets/floc-fig2.png)

图 4-1。ICLR 正式论文 Figure 2，PDF 物理第 2 页。循左侧视觉编码、中央分块与压缩，到右侧文字和视觉 token 拼接。红色选择标记表示保留的原 token，覆盖来自特征相似度。

**原文目标与推导。** $`V`$ 是一个块内全部视觉 token，$`S`$ 是预算 $`K`$ 下的入选集合，$`s(v,u)`$ 为余弦相似度。已选集合对 $`v`$ 的最好覆盖是 $`m_S(v)`$。加入 $`a`$ 后逐项取原覆盖与新相似度的最大值，相减得到右侧增益。集合变大时，各 $`m_S(v)`$ 不下降，新增候选的收益上界因此不升。

```math
F(S)=\sum_{v\in V}\max_{u\in S}s(v,u),\qquad
\Delta(a\mid S)=\sum_{v\in V}\max\{0,s(v,a)-m_S(v)\}.
```

实现用最大堆保留旧增益，每轮只重算出堆候选，更新后的增益仍不低于堆顶上界时才选。对归一化非负单调次模目标和基数约束，每轮贪心至少弥合最优差距的 $`1/K`$，迭代 $`K`$ 次后有 $`1-1/e`$ 的保证。带负余弦的空集基线需要先明确，例如用非负基线或对相似度平移后解释该保证。按块分配预算时，这也不等于对全视频一次性选的最优保证。

**手算。** 三个 token A、B、C 自相似均为 1，A 与 B 的相似度 0.9，C 与二者均为 0.1。先选 A 的覆盖分为 2.0。加 B 只让 B 从 0.9 提到 1，增益 0.1。加 C 把 C 从 0.1 提到 1，增益 0.9。预算为 2 时，最终 A、C 代表重复内容与稀有内容各一份。

```text
for temporal block of video embeddings:
    initialize coverage and heap of singleton gains
    while budget remains:
        pop and recompute the best candidate's marginal gain
        accept if it still leads the heap; otherwise push back
    keep original positions of selected tokens
append the user question to the compressed video context
```

**算力与实现。** 压缩无额外训练和 loss。比较覆盖 Qwen2.5-VL-7B、32B 等视觉语言模型，使用 H100 和多进程，数据有 VideoMME、MLVU、LongVideoBench。表 3 的计时是 Qwen2-VL-7B 上做压缩的耗时，随块长与预算变化，不能直接当整次问答用时。长视频实验将上限扩至 7,200 帧，压到 24,576 视觉 token。还有 1/8、1/16、1/32 的独立压缩实验。峰值显存、总 GPU 小时和费用未查到。官方实现未找到，可按正文堆更新和附录对齐基线复现。

![FLoC 正式论文 Table 2](assets/floc-table2.png)

图 4-2。ICLR 正式论文 Table 2，PDF 物理第 7 页。输入采样率 1 fps。横着看 7B 和 32B 在三组视频问答数据的准确率与平均分。对等长输入应比较 7,200 帧组的 LongVU、DyCoke、PruneVid 等。768 帧未压缩行用于观察延长时间覆盖的收益。

**结果与局限。** 7B 平均 67.03，比 768 帧基线 65.82 高，32B 为 70.63 对 68.19。和同为 7,200 帧的 DyCoke 比，7B 为 67.03 对 66.69。7B 的 VideoMME 单列仍是 65.85 对未压缩 66.33。表 2 混合了更多帧与筛选策略的影响，压缩率结果和表 3 耗时另读。相似度覆盖能照顾离群特征，稀有内容和当前问题之间的相关性仍未进入目标。

[补基础：次模函数与贪心算法](https://arxiv.org/abs/1111.6453)

<a name="paper-cofie"></a>
<a name="user-content-paper-cofie"></a>
## 5. CoFiE: Coarse-to-Fine Evidence Selection for Efficient Streaming Video Understanding

EMNLP 2026 主会 · CCF-B · Poster。见 [ACL Anthology](https://aclanthology.org/2026.emnlp-main.518/)、[官方日程](https://2026.emnlp.org/program/)及 [官方分场表](https://docs.google.com/spreadsheets/d/1aXGTy_7Xeh-OXIs3iJSbDpUsZ6YhbfA76b17kBZH0Yk/edit?gid=943432490#gid=943432490)。官方排期为 10 月 26 日 Hall H，Session 5 Poster Session C，307 号展板。

**问题与机制。** 边看视频边回答时，每帧通过视觉编码器本身就贵。若进入语言模型后才删 token，已经花掉了前端成本。CoFiE 先由 NGFF 检查灰度直方图，过阈值或离上次保留足够远才进视觉编码器，同时保留首尾并均匀补到最少帧数。再用 QER 在多模态预填充时计算文本到视觉的关联，选出的帧按时间重排。预填充指生成答案之前处理输入、填好可复用注意力缓存的过程。

![CoFiE 正式论文 Figure 2](assets/cofie-fig2.png)

图 5-1。ACL Anthology 正式论文 Figure 2，PDF 物理第 3 页。先看视觉编码之前的红色 NGFF，再看多模态预填充内部的蓝色 QER。底部比较基线与两次删帧的处理顺序。

**粗选公式与手算。** $`h_t`$ 是第 $`t`$ 个采样帧的归一化灰度直方图，$`r(t)`$ 是最近入选帧。$`\ell_1`$ 差的一半是在概率桶之间需要搬动的质量。取相邻帧差和参考帧差的最大值，分别覆盖突变和缓慢漂移。设最近保留的帧是 (0.6, 0.4)，紧邻帧是 (0.55, 0.45)，当前为 (0.45, 0.55)，两种差为 0.10、0.15。若阈值 0.12 则由累计变化触发保留。这是两桶手算，原文实现采用 32 桶。

```math
d(h_i,h_j)=\tfrac12\|h_i-h_j\|_1,\qquad
s_t=\max\{d(h_t,h_{t-1}),d(h_t,h_{r(t)})\}.
```

**精筛公式与手算。** $`q_i^{h}`$ 是第 $`h`$ 个注意力头中问题 token $`i`$ 的查询向量，$`k_j^h`$ 是视觉 token $`j`$ 的键，$`d_h`$ 为每头维度。对积除以 $`\sqrt{d_h}`$ 控制量级，再平均 $`H`$ 个头。对每个视觉 token 取问题所有词中的最高关联，然后在同帧 token 集 $`V_f`$ 内平均。两个视觉 token 与两个问题 token 的关联分别为 (0.2, 0.6)、(0.3, 0.1)，该帧得分为 0.45。排序后按预算选帧，并按原始时间顺序恢复。

```math
a_{ij}=\tfrac1H\sum_{h=1}^H \frac{\langle q_i^h,k_j^h\rangle}{\sqrt{d_h}},\qquad
w_f=\tfrac1{|V_f|}\sum_{j\in V_f}\max_{i\in Q}a_{ij}.
```

```text
candidates = histogram_gate(sampled_frames, threshold, max_gap)
force endpoints; fill temporal slots if candidate count falls below minimum
encoded = vision_encoder(candidates)
scores = tiled_text_to_visual_scores(question, encoded)
rank frames by aggregated scores; retain top frames in temporal order
prune matching hidden states, positions, and compatible caches
complete prefill and decode answer
```

**训练与复现。** 两个筛选算子自身不需要学习参数。完整 CoFiE 的附录 A 说明冻结 Qwen3-VL-8B-Instruct 的 ViT，微调多模态投影器与语言模型，使其使用稀疏证据。训练和评测用 NVIDIA Pro6000-96GB、FlashAttention-2 与 LMMs-Eval。正文写 QER 分 512 大小的块计算，附录说明取最后一层的关联。正文提及同时删隐状态、位置和兼容缓存，未找到详尽缓存复用代码。正文和附录未找到足以复现微调的明确训练数据配方、损失、总步数、卡数、墙钟时间、峰值显存、GPU 小时或费用。官方代码未查到。

![CoFiE 正式论文 Table 6](assets/cofie-table6.png)

图 5-2。ACL Anthology 正式论文 Table 6，PDF 物理第 11 页。OvO-Bench 的 Real-Time Visual Perception 子集，以 Qwen3-VL-8B 无裁减为速度基线。分别看不同删减比例的端到端均时、相对加速及准确率。TimeChat-Online 为论文复现的末端 token 裁减对照。

**结果与局限。** 表 6 中基线 2.68 秒、65.03，CoFiE 丢 50% 帧为 1.81 秒、68.72，丢 80% 为 1.06 秒、66.00、2.54 倍。表中 80% 行的 −2.72 等于相对该方法 50% 行的降幅，对无裁减基线实际为 +0.97 个百分点。表 4 的组件消融在 50% 和 80% 总裁减下是 66.85 与 64.95，须按各自实验设置解读。先删帧会节省视觉编码，灰度直方图相同但物体位置或文字改变，粗筛仍可能丢关键证据。最后一层才精筛时，对前面层预填充的节省有限，端到端结果还需考虑硬件与微调差异。

[补基础：Transformer 注意力图解](https://jalammar.github.io/illustrated-transformer/)
