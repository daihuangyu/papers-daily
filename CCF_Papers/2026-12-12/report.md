# CCF-A/B 论文日报 2026-12-12 | 压缩上下文与并行解码

## 快速导读

1. **FlashVID**｜把更多视频帧送进模型，显存和等待时间都会涨，但很相似的画面也会反复消耗计算。作者先按镜头变化切段，再从每帧挑出显眼且彼此不同的画面特征。其余特征只在相邻帧中寻找最像的邻居，跟着邻居形成小组并取平均。最后在语言模型里再删一轮，腾出的预算可以用来看更多帧。 [查看精读](#user-content-paper-flash)

2. **LPD**｜图片如果按从左到右一格一格画，等待的轮数很多。一下画几个挨在一起的格子又容易接不上。作者把「已经画了什么」和「接下来画哪里」分开交给模型，先画少量格子，再逐步增加同时画的数量。待画的格子尽量靠近已经填好的部分，同时彼此隔开。上一批入缓存时就预测下一批。 [查看精读](#user-content-paper-lpd)

3. **SANA-Video**｜长视频越来越难生成，因为每段都要参考前文，缓存容易越攒越大。作者先把视频压进更紧凑的表示，再把已完成片段的注意力信息积成两份固定大小的摘要，另外保存一帧给相邻镜头衔接。每段去噪完成后才更新摘要。训练后期让模型用自己生成的前文练习，降低错误越滚越大的风险。 [查看精读](#user-content-paper-sana)

4. **ES-dLLM**｜扩散语言模型反复填空，即使大部分位置变化很小，常规实现也会重算它们。作者先缓存全局信息，再用上轮预测把握和内部表示的变化挑出最值得重算的位置。后面的层只推进这些位置，仍能查到其他位置的旧缓存。定期完整刷新，避免一直沿用过时的信息。 [查看精读](#user-content-paper-es)

5. **Beyond**｜聊天越长，模型给过去词元保存的缓存越大。作者把缓存数值分组，再用小整数表示每个值。如何分组内的区间、每个区间用什么数值代表，都从预测下一个词的误差中学习。部署时注意力算子直接读压缩后的缓存，边计算边恢复数值，减少显存读写。 [查看精读](#user-content-paper-beyond)

## 篇目与核验

本期 5 篇均为 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用是北京时间 2026-12-12 的 OpenAlex 快照。ICLR 行列出可核验的 arXiv v1 日，FlashVID 和 ES-dLLM 的更早投稿公开日未核实。Beyond 的 ACL 论文集标注到月，表内为官方海报日。本文静态阅读了代码和正式 PDF，未运行训练或推理实验。 [CCF 第七版目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 程序](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [FlashVID: Efficient Video Large Language Models via Training-free Tree-based Spatiotemporal Token Merging](#user-content-paper-flash) | A · Oral | 2026-02-08（arXiv v1） | 53 |
| [Locality-aware Parallel Decoding for Efficient Autoregressive Image Generation](#user-content-paper-lpd) | A · Oral | 2025-07-02（arXiv v1） | 13 |
| [SANA-Video: Efficient Video Generation with Block Linear Diffusion Transformer](#user-content-paper-sana) | A · Oral | 2025-09-29（arXiv v1） | 146 |
| [ES-dLLM: Efficient Inference for Diffusion Large Language Models by Early-Skipping](#user-content-paper-es) | A · Poster | 2026-03-10（arXiv v1） | 11 |
| [Beyond: Better-than-Full-Precision KV Caches via Learnable Non-Uniform Quantization as Implicit Regularization](#user-content-paper-beyond) | B · Poster | 2026-10-26（议程） | 0 |

<a name="paper-flash"></a>
<a name="user-content-paper-flash"></a>

## 1. FlashVID：把重复画面合起来

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a0698477f358a6adeab2c2b44f109e5e-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10010431) · [作者项目](https://fanziyang-v.github.io/FlashVID/) · [代码](https://github.com/Fanziyang-v/FlashVID)

### 从视频帧到代表特征

视频模型把一帧切成很多图块，图块变成视觉 token。读完输入再回答的第一遍语言模型计算叫 prefill。多帧里有同一人物和背景，直接删相同位置会漏掉在画面里移动的人。FlashVID 在已训练模型上压缩输入，目标是在每层平均视觉 token 数相近时保留更多回答所需的信息。它也能用压缩换取更密的时间采样。

![FlashVID 原论文总览](assets/flash-fig4.png)

图 4，ICLR 正式 PDF 物理第 5 页。右上回到语言模型，左边 ADTS 从单帧保留代表，右边 TSTM 把剩余相邻帧的相似特征接成树。图画的是机制，性能要看同模型、同预算的表格。

正式论文式 4–9、11 与附录算法 3 用到两种相似度。设 $`e_{f,i}`$ 为第 $`f`$ 帧第 $`i`$ 个特征向量，$`N_v`$ 是每帧位置数，$`d`$ 是特征维度。先取帧均值 $`m_f`$，用相邻均值的余弦检测切镜头，阈值 0.9、最少 8 段。段内使用 $`D_{ij}^{(f)}=1-\cos(e_{f,i},e_{f,j})`$ 衡量同帧两个位置差异。$`a_i`$ 是视觉编码器里的 CLS 注意力，SigLIP 无独立 CLS 时用位置收到的平均权重。$`h_i`$ 是该 token 与各帧均值点积的平均，表示事件相关性。附录按候选行用两者缩放距离后贪心选择。

```math
\begin{aligned}
\widetilde D_{ij}^{(f)} &= a_i h_i D_{ij}^{(f)},\qquad
i^*=\arg\max_{i\notin I}\min_{j\in I}\widetilde D_{ij}^{(f)},\\
p(f,i)&=\arg\max_j\cos(e_{f,i},e_{f-1,j}),\qquad
c_{\mathcal T}=\frac{1}{|\mathcal T|}\sum_{(f,i)\in\mathcal T}e_{f,i}.
\end{aligned}
```

$`I`$ 是已挑集合。首个代表用候选间最小距离最大者，随后用它与已有代表的最小校准距离。最大化最小距离可避免同组反复挑到相同内容。$`p(f,i)`$ 是剩余特征的上一帧父节点，只有相似度过阈值才连边，因父帧严格更早所以没有环。$`\mathcal T`$ 是一棵得到的树，$`c_{\mathcal T}`$ 是树内平均。**本文手算**若已有代表 A，B 的距离、注意力、事件权重为 0.8、0.5、1，C 为 0.6、0.9、1，则 B 为 0.40、C 为 0.54，先留 C。另一条跨帧链上三个标量分量为 1、2、6，根上取 3。三叉树也需要同时聚合计数以免把整个子树当一个样本。

### 接到原模型与读实验

```text
uniformly sample video frames; encode visual features and attention
find scene segments from adjacent frame similarity
for each segment:
    select protected tokens using attention and diversity
    merge remaining adjacent-frame matches from last frame backwards
    fill the visual token budget with within-frame clustering if needed
restore original indices; run prefill; prune visual tokens at layer 20
decode the answer from the compressed context
```

作者实现先通过注意力与多样性分配名额，TSTM 用批量余弦、掩码和逆帧序 scatter 累积，保留全局位置索引。配置含段边界、合并阈值、预算扩张和选择模式。正式表的合并阈值默认 0.8，对照附录同时有树深、树宽和阈值消融。$`\alpha=0.7`$ 指进入视觉压缩预算中 ADTS 名额的比例，余下给 TSTM。预算先扩张 1.25 倍，层内再剪。若 $`M`$ 个视觉 token 经过前 $`K`$ 层，$`R`$ 个经过其余 $`L-K`$ 层，层平均是 $`(MK+R(L-K))/L`$。相同平均数并不保证二次注意力项和预处理开销相同。

![FlashVID 固定预算结果](assets/flash-table3.png)

图 表 3，ICLR 正式 PDF 物理第 9 页。Qwen2.5-VL 原版 16 帧平均 52.6，FlashVID 160 帧、10% 保留，均分 57.1、相对指标 108.6。对比同为 160 帧的 VisionZip 55.8、FastVID 55.7。固定的是设定的语言模型 token 预算口径，解码更多原始帧和视觉编码仍有开销。

![FlashVID 原论文延迟表](assets/flash-table6.png)

图 表 6，ICLR 正式 PDF 物理第 10 页。单张 A100，VideoMME 上的 LLaVA-OneVision。FlashVID 相对原版 prefill 从 1220.8 到 193.3 毫秒，首词 2005.8 到 978.3 毫秒。视觉编码仍为 785.0 毫秒。FastVID 用 25% 而 FlashVID 用 10%，适合读相近质量的速度比较。固定保留率下读表 1 的准确率。

### 复现边界

论文在 LLaVA-OneVision、LLaVA-Video 和 Qwen2.5-VL 上评估，作者运行脚本使用 7B 级模型。LLaVA 两组分别均匀取 32 帧、64 帧，LLaVA-Video 使用 frame token 布局。全量评测注明 A800 80GB，单卡效率用 A100。以 LLaVA-OneVision 的 10% 设置为例，单用注意力选取的相对准确为 96.9%，只按多样性为 97.1%，联合校准为 99.1%。LLaVA-Video 的同档位为 95.9%，跨主干不能共用一个保真数字。五个评测包含 VideoMME、EgoSchema、LongVideoBench、MVBench、MLVU，表 3 用其中四项。方法冻结模型，无训练数据构建、loss、奖励、训练步数或 GPU-hours。论文未给本方法峰值显存、端到端评测总时长和费用。附录失败图可见高速移动、微小物体或遮挡会连错树，复现应同时量视觉编码、压缩、prefill 和首词延迟。 [实现入口](https://github.com/Fanziyang-v/FlashVID/blob/main/flashvid/utils.py)

<a name="paper-lpd"></a>
<a name="user-content-paper-lpd"></a>

## 2. LPD：按空间关系并行画图

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/02687e7b22abc64e651be8da74ec610e-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10008096) · [作者代码](https://github.com/chunyu0208/lpd)

### 为什么要分开上下文和查询

图像 tokenizer 把每个区域编码成离散编号。普通自回归图像模型每步预测一个位置。分组后可以一轮产生多个编号，但若同组像素信息高度相关，各自采样容易在边缘或纹理处接错。LPD 让真实图像 token 负责提供历史信息，位置 query 负责提问。其输入为共享可学习向量加该点位置嵌入。同组 query 可以互看，但尚未产生的真实图像 token 不可见。过去 query 的键值不写入长期缓存。

![LPD 逐格与分组建模](assets/lpd-fig3.png)

图 3，ICLR 正式 PDF 物理第 3 页。左侧光栅顺序一轮一格。右侧 P3、P5 可以同一轮出预测，数字 3、5 在下一轮才成为图像上下文。编码缓存和位置查询合并进一次前向，掩码将同组 query 和旧内容分开处理。

设 $`\mathcal I_g`$ 为第 $`g`$ 组的格子索引。$`X_g`$ 是第 $`g`$ 组的真实图像 token，$`G`$ 是步数，$`c`$ 是类标或文本条件，$`q_i`$ 是位置 $`i`$ 的 query。对联合分布，两次使用条件乘法就能得到分组链式分解。实际网络只返回每个位置的分类 logits，组内共享计算上下文并分别采样。

```math
\begin{aligned}
p(x\mid c)&=\prod_{g=1}^{G}p(X_g\mid X_{\lt g},c),\\
\mathcal L(\theta)&=-\sum_{g=1}^{G}\sum_{i\in\mathcal I_g}
 \log p_\theta(x_i\mid X_{\lt g},c,q_{\mathcal I_g}).
\end{aligned}
```

公式第一行是论文式 2。第二行记号中内层的 $`i\in\mathcal I_g`$ 表示遍历该组位置，$`q_{\mathcal I_g}`$ 是整组位置 query，$`x_i`$ 是位置真实码。$`\theta`$ 为网络参数，训练用交叉熵和 teacher forcing，无奖励。实现同组 query 彼此可见，但训练时同组的真实目标不进入条件。**本文手算**同组两格的真实码概率分别是 0.8、0.5，则这组 loss 和为 $`-\log(0.8)-\log(0.5)\approx0.916`$。仅以两格为例，一次前向可出两个分类分布。

### 空间顺序如何决定

![LPD 的四种并行顺序](assets/lpd-fig8.png)

图 8，ICLR 正式 PDF 物理第 7 页。每行是一种顺序，横向展示 20 轮内的位置增量。同一轮要贴近已有位置，同时别在一个小区域拥挤。随机和 Halton 作为空间分布参照，不代表和本文所有训练设置一致。

先按余弦调度规划每组大小，早期上下文少时组小。然后按到已填点的空间近邻程度筛候选，超过阈值 $`\tau`$ 的优先。挑到一点就暂时排斥离它过近的候选，阈值 $`\rho`$ 控制间隔，名额不足再用最远点采样。以代码为准，近邻在相邻小窗口内把逆欧氏距离相加，排斥用横纵坐标差。纸面算法是高层概括。附录 B.3 对两阈值的文字释义和主文对调，复现以代码里的 proximity 和 repulsion 参数名为准。比如在 3×3 网格中先填中间点，上下两格都离中间一步且彼此相距两步，适合同一组。若选了上格，相邻的右上格就可能被推迟。

```text
train: tokenize image; sample group sizes and positions
train: apply causal content mask and same-step query mask
train: update model from cross entropy at position queries
infer: load precomputed grid order and conditions
for group in schedule:
    encode the previous group's sampled content into KV cache
    in the same forward, query current positions without caching queries
    sample image codes from logits
decode the completed code grid with the image tokenizer's decoder
```

### 模型、比较与可复现性

ImageNet 256 使用 LlamaGen tokenizer，降采样 16 倍，词表 16,384。正文规模 337M、752M、1.4B，附录表 4 对 L、XL 标成 111M、775M，与正文表 1 不一致。256 训练 450 epoch，50 预热、350 恒定、50 余弦退火，附录示例为 32 张 GPU、总批量 2048、BF16、AdamW。512 从 256 插值位置后继续 50 epoch。文字生图用约 1000 万内部合成图、Qwen2.5-VL-32B 长短重标注、Gemma-2-2B 文本编码及 256／512／1024 三阶段 40／5／2 epoch。论文未给统一训练 GPU 型号、实测训练时长、总更新步数、峰值显存、GPU-hours 或费用。内部训练集也限制精确复现。

![LPD 原论文消融曲线](assets/lpd-fig9.png)

图 9，ICLR 正式 PDF 物理第 9 页。三个面板为 XL、ImageNet 256，左在随机顺序下比较结构，中间比较生成顺序，右分拆贴近上下文和同组远离。32 步的随机 2.11，单用两项分别 2.00 和 2.06，联合 1.92。纵轴 FID 越低越好，轮数减少通常更难。

表 1 在单张 A100、BF16、CFG 下测量，延迟批量 1，吞吐批量 64。LPD-XL 20 步为 0.41 秒、FID 2.10，同规模光栅版 256 步为 5.29 秒、2.12。LPD-XL 32 步为 0.66 秒、1.92，ARPG-XXL 64 步为 2.24 秒、1.94。前一对同骨干更能看出并行影响，后一对包含规模和实现差异。VAR-d30 在该表更快，为 0.26 秒、1.92，但使用多尺度表示，不能把 LPD 对已有并行 AR 的速度结论扩展到全体模型。正式代码含缓存与掩码实现，复现需分别检查全图 FID、每步批量影响和预计算顺序。 [掩码与模型代码](https://github.com/chunyu0208/lpd/tree/main/models)


<a name="paper-sana"></a>
<a name="user-content-paper-sana"></a>

## 3. SANA-Video：用定长统计记住已完成视频块

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/41b93c59da0d0f835907fd661d419db2-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10007521) · [作者项目](https://nvlabs.github.io/Sana/Video/) · [代码](https://github.com/NVlabs/Sana/blob/main/asset/docs/sana_video.md)

### 为什么可以只保存两个和

传统注意力要用查询逐一看历史位置的键和值。SANA-Video 把视频分块，在块内去噪，块间使用因果线性注意力。线性核可以把旧键和值的乘积先加起来，新查询只同两个累计量做运算。直觉上像记账，为了算总平均只需持续记住总和与计数。空间、时间局部性则由三维 RoPE 和时空卷积补充。

![SANA-Video 原论文架构](assets/sana-fig2.png)

图 2，ICLR 正式 PDF 物理第 4 页。上左给不同视频块的噪声时间，下左由自编码器和文本编码器把条件送给 Linear DiT，右侧展开 ReLU、三维 RoPE、线性注意力、空间和时间卷积。训练流水线在不同块使用不同噪声，推理时旧块在去噪完成后进入缓存。

设 $`q_i,k_j,v_j`$ 是查询、键和值行向量，$`\phi`$ 是逐元素 ReLU，$`\widetilde q_i,\widetilde k_j`$ 为对 $`\phi(q_i),\phi(k_j)`$ 施加对应位置的三维 RoPE。$`\mathcal B_b`$ 是完成的第 $`b`$ 块，$`S_b,z_b`$ 为视频所有已提交块的累计矩阵与键向量。下面把论文式 2–3 放在同一记号中。对当前块的查询，读旧累计量并临时加入当前块的贡献。分母按原文式 2 写成未经旋转的非负量，避免有符号旋转抵消使归一化接近零。

```math
\begin{aligned}
S_b&=S_{b-1}+\sum_{j\in\mathcal B_b}\widetilde k_j^\top v_j,\qquad
z_b=z_{b-1}+\sum_{j\in\mathcal B_b}\phi(k_j)^\top,\\
o_i&=\frac{\widetilde q_i S_b}{\phi(q_i)z_b},\\
\mathcal L_{\rm RF}&=\mathbb E_{x^0,t,c}
 \left\|u_\theta(x^t\mid t,c)-v(x)\right\|_2^2 .
\end{aligned}
```

第一行来自将线性核乘积按历史块与当前块拆开，矩阵与向量大小只随 head 维度变化。输出 $`o_i`$ 为归一后的向量。第三行是论文式 1，$`x^0`$ 是干净 latent，$`x^t`$ 是噪声时刻 $`t`$ 的版本，$`c`$ 为文本或首帧条件，$`u_\theta`$ 预测流速，$`v(x)`$ 是目标速度。测试从噪声沿已学速度去噪。**本文手算**暂时省略 RoPE，用正标量键 1、2，值 2、5，旧状态 $`S=12,z=3`$。加入键 1、值 8 的新 token 后得 $`S=20,z=4`$。查询取 2 时，输出 $`40/8=5`$，与展开对三个历史值做加权平均一致。真实计算的状态是矩阵，恒定的是单层此类缓存大小。

![SANA-Video 原论文块因果缓存](assets/sana-fig4.png)

图 4，ICLR 正式 PDF 物理第 6 页。左边对照普通注意力、线性注意力和块因果线性注意力的计算结构，右侧卷积借用上一块最后 latent 帧且在当前块末端补零。注意力缓存和卷积尾帧在各自维度固定，整段输出与解码器仍需内存。

### 训练、数据、推理

短视频版从 SANA 图像模型续训。480p 使用 Wan2.1-VAE，720p 用空间压缩 32、时间压缩 4 的 DCAE-V。2B 主干表 7 为 2056M、20 层、20 头。附录 C 给 VAE 适配阶段约 1000 万内部图、20K 步、批量 512，随后约 1000 万过滤视频文本对、200K 步、批量 128。第 3 节另有 5–10K 步适配收敛描述，具体复现实验需要按配置区分适配阶段和收敛统计。视频来自公开数据与内部集，按镜头切成短段，光流和运动分过滤，DOVER 和饱和度筛质量，Qwen2.5-VL 重写描述，约 5000 条人筛视频补高质微调。附录列出 AdamW、学习率 5e−5、权重衰减 0.03、FSDP。图生视频把首帧噪声设为零。

LongSANA 约用 100 万短片做 10K 步块训练。随机选中一块按 SNR 取噪声时间，其余用传播概率构造单调时间，后块更接近噪声。随后用自己生成的块作上下文，采用少步 DMD 蒸馏再训 9K 步，提示来自 VidProM 约 20 万条。这里的监督含流匹配及后期蒸馏，无人工偏好 RL 奖励。论文约 64 张 H100 训练 12 天，若全部持续占用相当于 18,432 GPU-hours，此为本文换算。硬件单价和独立阶段峰值显存未披露。

```text
adapt image DiT to video latent format; train flow velocity on clips
continue with causal blocks and later blocks carrying stronger noise
self-rollout completed blocks; distill the few-step denoising model
state = empty accumulated attention plus previous-convolution frame
for block in video:
    sample noisy latent; denoise using fixed completed-block state
    append the clean block; encode it to update state once
decode video latents with the matching video VAE
```

### 核心效率和限制

![SANA-Video 原论文基准表](assets/sana-table4.png)

图 表 4，ICLR 正式 PDF 物理第 8 页。单 H100、BF16、批量 1、480×832×81、各自默认去噪步数。SANA-Video 用 60 秒、文生视频 VBench 总分 83.71，Wan2.1-1.3B 用 103 秒、83.31，14B 用 484 秒、83.69。右侧总分、画质和语义是不同口径。速度包含模型规模、VAE 和各家默认步数影响。

图 5 的对照显示 RoPE 和时序卷积可降低训练损失，表 9 的 30 秒 VBench-Long 中，LongSANA 82.29、27.50 FPS，Self-Forcing 81.59、17 FPS，语义占优但画质小项低于该基线。RTX 5090 的 720p 五秒片段从 71 到 29 秒是 NVFP4 的另一个配置。作者工程仓同时有后续版本，本文静态阅读初版文档、480p chunk 配置和共享缓存推理入口。复现应固定原始 2B 权重、VAE、精度、步数和 clip 长度。长期记忆是累积统计，细节会被聚合，生成更长也仍需更多时间。内部训练数据和筛选阈值限制训练精确复现。 [作者实现说明](https://github.com/NVlabs/Sana/blob/main/asset/docs/sana_video.md)

<a name="paper-es"></a>
<a name="user-content-paper-es"></a>

## 4. ES-dLLM：对变化较小的位置少算几层

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6fc63067ef32cfda806afbd8328ab27e-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10009817) · [作者代码](https://github.com/zhuzj19/ES-dLLM)

### 双向扩散为什么会有重复计算

自回归语言模型用以前缀为条件的因果注意力。扩散语言模型则会在输出区反复把掩码填掉。一处刚填的词能改变其他位置的双向上下文，直接把上轮全量缓存当真会产生误差。ES-dLLM 把工作量限制在当前生成块，并用估计出的位置重要性排序决定每一轮哪些位置继续下一层。这里的重要性分数来自上轮置信度和两轮内部表示变化，未给模型增加训练。

![ES-dLLM 原论文计算位置](assets/es-fig3.png)

图 3，ICLR 正式 PDF 物理第 5 页。左侧 vanilla 每轮全算，中间 DualCache 重用块外缓存，右侧 ES-dLLM 在块内指定层后继续缩小活动位置。颜色分已算、缓存、重用与跳过，示意图只画每块四个位置。

对迭代 $`t`$、层 $`l`$、位置 $`i`$，论文式 1 用 $`c_i^{(t-1)}`$ 表示上轮该位置置信度，$`H_{l,i}^{(t)}`$ 是当前的指标向量，默认用 FFN 后的 hidden state。$`d`$ 是向量维度，$`\alpha`$ 混合置信和变化，$`r_l`$ 是该层跳过比例。L1 取逐分量绝对差求和，旧向量 L2 是尺度。由柯西不等式，L1 至多为 L2 的 $`\sqrt d`$ 倍，因此用 $`\sqrt d`$ 限制跨维度尺度，而比值不保证小于 1。

```math
\begin{aligned}
I_{l,i}^{(t)}&=\alpha c_i^{(t-1)}
 +(1-\alpha)\frac{\|H_{l,i}^{(t)}-H_{l,i}^{(t-1)}\|_1}
 {\sqrt d\,\|H_{l,i}^{(t-1)}\|_2},\\
\mathcal S'&=\mathrm{TopK}_{i\in\mathcal S}(I_{l,i}^{(t)},k),
\qquad k=(1-r_l)|\mathcal S|.
\end{aligned}
```

$`\mathcal S`$ 是进该层的活动位置集，$`\mathcal S'`$ 是下一层的位置，实际实现需取整及处理批量索引。**本文手算**旧向量为 $`(3,4)`$、新向量 $`(4,4)`$，变化项是 $`1/(5\sqrt 2)\approx0.141`$。置信度 0.6、$`\alpha=0.5`$ 时得分约 0.371。另一个位置几乎没变、置信度 0.8，则得 0.4，排序反而更靠前，说明算法保留「即将填」或「最近变化」两类位置。若旧向量为零，工程实现要核验归一化的数值保护。先取旧隐藏态做比较再覆盖缓存，避免把当前向量同自己相比。

### 实际代码、实验和精度代价

```text
run a full forward to initialize K, V, confidence and hidden caches
for each output block and denoising iteration:
    if refresh due: recompute the relevant positions without skipping
    otherwise: start with active block positions
    for each layer:
        update active-position K,V; attend to visible full cached K,V
        compute FFN; compare new and old hidden at active positions
        keep top ranked positions at configured layers; update caches
    apply model's unmasking rule; store confidence for next iteration
```

作者代码单独缓存真实位置用于 RoPE，并提供 hidden、key、query、value 多种打分模式。论文用 NVIDIA H200、批量 8 的 LLaDA-8B 和 Dream-7B，采用 $`\alpha=0.5`$。LLaDA 为第 4、8 层各跳一半，Dream 为 4、7 层。GSM8K、BBH 的生成长度 256、块 64，MATH 为 256／256，HumanEval、MBPP 为 512／64。Dream 也用这组半自回归分块，不能把其吞吐直接与无分块实现的其他论文比较。缓存刷新按任务调，LLaDA 的 GSM8K 例如 prompt 64、block 16，BBH 分别 64、4。方法无新训练数据、loss、奖励或耗卡时。论文对 LLaDA 和 Dream 分别给每输出位置缓存开销 528 KB、70 KB，并给 1024＋256 样本开销 644 MB、73.5 MB，未给实测峰值、总 GPU-hours 和费用。

![ES-dLLM 原论文 LLaDA 吞吐与质量](assets/es-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。相同 LLaDA-8B-Instruct 测试的原实现、DualCache、ES-dLLM。GSM8K 吞吐 8.56、112.15、143.93 TPS，分别配 76.72、76.35、76.95 分。16.8 倍相对原实现，较 DualCache 约 1.28 倍。BBH 的星号是提高刷新频率的变体，吞吐降到 133.48，质量从 54.51 回到 56.66。

![ES-dLLM 原论文打分消融](assets/es-fig4.png)

图 4，ICLR 正式 PDF 物理第 9 页。左右分开扫置信权重与表示类型。五个任务的柱必须在同一基准内比，单用置信度整体较差，单用变化在 MATH 有优势。键值可少存额外 hidden，但精度略有取舍。

Dream 的最高 308.51 TPS 来自 HumanEval，原版得分 46.95，ES-dLLM、DualCache 都为 45.12。附录报告与并行解码、稀疏注意力可组合，用的刷新和解码条件要分开记录。需要完整刷新的长上下文、刚出现重要上下文或内存吃紧时，跳算收益会变。应核验有效生成 token 数、batch、稀疏注意力、吞吐和准确率，并区分冒用旧缓存带来的误差与跳层本身的误差。 [作者代码入口](https://github.com/zhuzj19/ES-dLLM/blob/main/generate.py)

<a name="paper-beyond"></a>
<a name="user-content-paper-beyond"></a>

## 5. Beyond：用下一个词的损失学习缓存量化

[正式论文](https://aclanthology.org/2026.emnlp-main.526/) · [EMNLP 海报程序](https://2026.emnlp.org/program/) · [作者代码](https://github.com/wsxhjnb1/Beyond-KV-Cache)

### 为什么最低的数值误差未必最好

逐词解码会反复读过去 token 的 K 与 V。量化把浮点数转成几个可存的小整数。传统方法常使数值重建误差尽可能小，真正影响预测的是 K、V 扰动通过注意力和后续网络后如何改变正确词概率。Beyond 冻结模型，只学每层、每个 K/V 投影、每个 KV 头、每组通道的区间边界和代表值。前向从第一步就用部署时相同的硬分箱，反向在阈值附近用替代梯度。

![Beyond 原论文量化方法比较](assets/beyond-fig1.png)

图 1，EMNLP 正式 PDF 物理第 1 页。左边局部重建误差，右边用下一个词的负对数似然通过下游模型更新代表值和阈值。图中回答为作者示意。真实比较读表 3 和部署图 7。

### 公式和手算

一组激活用最小值 $`m`$、范围 $`s`$ 归一化。$`x`$ 是归一后标量。$`K=2^b`$，$`b`$ 为码位数。分箱 $`B_k(T)=[t_k,t_{k+1})`$，末箱包含右端点 $`t_K=1`$。指示函数在命中时为 1。$`t_k`$ 为第 $`k`$ 个阈值，$`r_k`$ 为区间代表。$`Q(x;R,T)`$ 硬分箱，$`R,T`$ 为全体代表和阈值，$`\hat x`$ 为重建的归一值，实际解码回 $`m+s\hat x`$。正文式 5 用训练序列流 $`\mathcal X`$、冻结参数 $`\theta`$ 和下一真实 token $`x_{t+1}`$ 定义目标。这里 $`t`$ 表示序列位置，和阈值下标含义不同。$`\ell`$ 为 token NLL，$`W_L,W_R`$ 是阈值左右窄窗口的样本。令 $`\Delta r_k=r_k-r_{k-1}`$。

```math
\begin{aligned}
Q(x;R,T)&=\sum_{k=0}^{K-1}r_k\,\mathbf 1\{x\in B_k(T)\},\\
\mathcal L(R,T)&=-\sum_{X\in\mathcal X}\sum_{t\lt |X|}
 \log p_\theta(x_{t+1}\mid x_{\le t};Q_{R,T}),\\
G_L&=-\Delta r_k\sum_{x\in W_L}\frac{\partial\ell}{\partial\hat x},
\qquad
G_R=-\Delta r_k\sum_{x\in W_R}\frac{\partial\ell}{\partial\hat x},\\
\widehat \nabla_{t_k}\mathcal L&=\max(G_L,0)+\min(G_R,0).
\end{aligned}
```

导出阈值方向时，可把分箱近似为 $`r_{k-1}+\Delta r_k H(x-t_k)`$，其中 $`H`$ 是阶跃。提高阈值让一部分右边样本换到低码，下降使左边样本换到高码，梯度由 $`-\Delta r_k`$ 与下游梯度的乘积决定。半波只留下约能降低损失的方向，代表值梯度来自同箱的样本和，输入走 STE，把硬前向的反向近似为恒等。**本文手算**边界 0.5、代表 0.2 和 0.8，左侧样本 0.497 的损失梯度为 −0.3、右侧样本 0.503 的为 −0.1，则 $`G_L=0.18,G_R=0.06`$。半波留下 0.18，梯度下降推阈值向左，能让左样本换到 0.8。走右侧会把另一梯度为负的样本换小，局部线性近似下损失升高。

论文命题 3.1 的展开把缓存扰动 $`\delta=Q(z)-z`$ 对损失的影响分成线性梯度内积、Hessian 加权二次矩和三阶余项。即使两个扰动大小一样，若一维损失梯度为 2，$`\delta=\pm0.1`$ 的一阶损失变化分别为 ±0.2。方向可以比重建误差更重要。命题的光滑性和局部条件限制它的适用范围。任意低比特量化仍可能伤害模型。

### 数据、训练和实际读缓存

```text
wrap a Pile document as the assistant continuation; mask prefix labels
freeze LLM and insert per-group hard K and V quantizers
optimize next-token NLL using assigned-bin level gradients and STE
project decision thresholds back into increasing order after updates
prefill with model-dtype quantize/dequantize; store packed codes
decode: unpack in registers, dequantize with group stats, fuse attention
```

训练 K 放在 RoPE 后、V 放投影后。4-bit、32 通道一组，16 位最小值与尺度各一个。每标量 $`4+(16+16)/32=5`$ bit，相对 16 位压缩 3.2 倍，单列码表开销与完整服务常驻量分开。前向的重建与 packed decode 语义一致，prefill 仍走 dense attention。B300 kernel 在寄存器展开码并在 Tensor Memory 放操作数块，避免先把完整 K/V 写回 HBM。作者源码包含硬分箱、Triton STE 与 SM100 fused decode。基于 The Pile，8192 token、全局 batch 32、150 验证和 150 独立评估块，提示上下文掩掉标签。Adam 初始学习率 7e−4、余弦衰减、阈值窗口 0.009、最多 500 步，每 10 步验证、耐心 3，种子 42。训练使用两张 B300，主干 Llama-3.1-8B、Ministral-3-14B、Qwen3-30B-A3B（活跃 3B），均为 instruct。只用 NLL，无 RL 奖励。

![Beyond 原论文 Pile 困惑度和训练预算](assets/beyond-table3.png)

图 表 3，EMNLP 正式 PDF 物理第 8 页。比较同骨干的 Native、未训练硬量化与训练量化，PPL 越低越好。三组 Native 到 Trained 分别为 5.50 到 5.38、6.77 到 6.58、5.31 到 4.94。训练至最终评估的步数与时长为 300／43 分、210／47 分、220／3 小时 44 分。按两卡全时占用粗算为 1.43、1.57、7.47 GPU-hours。实测训练峰值显存和费用未披露。

![Beyond 原论文解码算子与服务吞吐](assets/beyond-fig7.png)

图 7，EMNLP 正式 PDF 物理第 9 页。B300 上图为 FlashAttention-4 除以 Beyond 的解码算子延迟，比较批量 1 和 16，峰值 1.50 倍。下图为同 BF16 主干、冷输入 1024、输出 128、调度预算 8192、关闭前缀缓存的 vLLM 离线吞吐。批量 1536 时 1.17 倍，虚线 OOM 反映该次已测容量边界。两张子图的加速倍率不应混读。

### 什么条件下能复现提升

LongBench 21 项平均对 Native 分别提高 1.5、2.0、1.7 分，但 Llama 的精确计数和中文检索可下降。KV-FP8 8 位、TurboQuant 约 4.19 有效位，不能把三者看作同缓存预算。作者另给近 5 位的 KIVI-R32 与 KVQuant 参照。表 4 同冻结主干、同 4-bit／32 组时，联合学习在 PPL、平均 LongBench 等 6 项领先，但只训代表或只训阈值可在某些 MATH 项更好。参数量相配的连续适配器还能取得更低 PPL，所以作为隐式正则化的解释有实验证据，也有别的适配机制能达到类似效果。跨语料与跨 GPU 应分别核验准确率和实际缓存容量。硬件算子证据来自 B300，不能直接外推到其他架构或在线服务延迟。 [训练与算子代码](https://github.com/wsxhjnb1/Beyond-KV-Cache)

## 基础材料与检查记录

- 入门可先从生成模型为什么保留旧键值看起，再分清 FlashVID 改输入数目、ES-dLLM 改活跃位置、Beyond 改单值位宽。 [缓存基础](https://huggingface.co/docs/transformers/kv_cache)
- 想手推 SANA-Video 的定长状态，可以先读线性注意力的累加推导。去噪速度怎么训练可接着读 Flow Matching。 [线性注意力](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [Flow Matching](https://arxiv.org/abs/2210.02747)
- 原图、论文版本与逐页检查见随文记录。 [原图来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-12/assets/SOURCES.md) · [PDF 核验](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-12/assets/QA.md)
