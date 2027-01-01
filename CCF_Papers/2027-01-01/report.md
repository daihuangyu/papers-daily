# CCF-A/B 论文精读 · 2027-01-01

## 快速导读

### 1. BEE：让看图模型学会何时值得放大细节

图像题常需要临时放大文字或查看局部，但每次真的裁图、重新编码都比较慢，简单题也可能白跑一遍。作者先让模型模仿做过这些操作的解题过程，把工具的结果压缩成一串内部词元。然后用同一题的多次答题表现判断当前能力，奖励对困难题有帮助的调用，压低简单题上的多余调用。 [查看精读](#user-content-paper-eye)

### 2. LMR：先生成动作计划，再补出每一帧

文字生成动作时，低频的任务意图和高频的肢体细节很容易混在一起。作者把两者编码成两条序列，用文字对齐和遮词练习训练粗粒度计划。生成器先预测计划，再在能回看计划的条件下生成动作细节。这套顺序兼容离散码本和连续动作特征。 [查看精读](#user-content-paper-think)

### 3. MotionRFT：给动作去噪过程提供逐步反馈

如果等到最后才为生成的整段动作打分，反馈要穿过许多去噪步骤，训练容易占用大量显存。作者先训练一个能评价多种动作表示的奖励模型，再让它评价去噪中间状态。更新时只反传当前一步，并逐渐把训练重点从粗略动作转向细节。 [查看精读](#user-content-paper-motion)

### 4. TraceRouter++：沿模型内部信号做防御性校准

安全干预若大面积改动模型内部状态，可能连普通请求也一起受影响。作者先比较安全参考和危险输入下的模型激活，查找与错误响应有关的路径。随后只在选定位置把激活分布拉向安全参考，再一起检查防御成功率和正常任务表现。 [查看精读](#user-content-paper-trace)

### 5. TAMTRL：长文分段阅读时，判断哪一轮记对了证据

模型分段读长文，每轮只能写短笔记给下一轮。只看末尾答案，很难知道哪轮保留了关键证据。作者用带相关性标签的训练材料，让同一个模型在看过过滤版文本后给学生的笔记打分。终答正确时才按这个分数给各轮奖励，推理时只用原文和滚动笔记。 [查看精读](#user-content-paper-tam)

## 篇目与核验

| 论文 | CCF／刊物 | arXiv v1 | 引用 |
| --- | --- | --- | ---: |
| [Beyond the Eye: Efficient Multimodal Reasoning via Self-Regulated Implicit Visual Tools](#user-content-paper-eye) | A · IEEE TPAMI | 2026-07-13 | 2 |
| [Think Before You Move: Latent Motion Reasoning for Text-to-Motion Generation](#user-content-paper-think) | A · IEEE TPAMI | 2025-12-30 | 10 |
| [MotionRFT: Unified Reinforcement Fine-Tuning for Text-to-Motion Generation](#user-content-paper-motion) | A · IEEE TPAMI | 2026-03-28 | 4 |
| [TraceRouter++: Causal Semantic Routing Realignment via Optimal Transport](#user-content-paper-trace) | A · IEEE TPAMI | 2026-11-03 | 7 |
| [TAMTRL: Teacher-aligned reward reshaping for multi-turn reinforcement learning in long-context compression](#user-content-paper-tam) | B · Neural Networks | 2026-03-23 | 1 |

本期按出版社正式卷期归入 2027 年。4 篇 CCF-A 均为 IEEE TPAMI 第 49 卷第 1 期，1 篇 CCF-B 为 Neural Networks 第 205 卷 B 部分。全部是期刊常规论文，Oral、Poster、Spotlight 均为 0，展示分类不适用。卷期年份与首次预印本公开日期、编辑部通知日期分开记录。正式卷期核对出版社存入 Crossref 的记录及 Europe PMC。方法与原图按逐篇注明的公开作者 PDF 读，版本可能与出版社排版版有差异。引用取 2027-01-01 北京时间的 OpenAlex 快照。 [CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [原图与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2027-01-01/assets/SOURCES.md)

<a name="paper-eye"></a>
<a name="user-content-paper-eye"></a>

## 1. Beyond the Eye: Efficient Multimodal Reasoning via Self-Regulated Implicit Visual Tools

### 把视觉工具变成模型内操作

**原文事实。** 常规显式工具需要模型输出程序、执行视觉变换，再编码新图。BEE 先学习模仿局部视觉操作的语义结果。作者用工具语义分词器把显式轨迹中的辅助图变成 Tool pad，再用 Qwen3-VL-30B 改写周边文字。六类视觉操作中包括缩放、裁切和旋转。SFT 的 320K 训练集还含不需要工具的样本，以及从隐式词元预测描述的语义对齐任务。推理时，一段结构化工具槽触发内部词元生成，解码可继续利用它们。

```math
\begin{aligned}
p &= \frac{1}{G}\sum_{k=1}^{G}\mathbf 1\{\text{correct}(y^{(k)},x)\},\\
R(o_i) &= r_{\mathrm{acc}}+r_{\mathrm{cons}}+r_{\mathrm{fmt}}+r_{\mathrm{mc}},\\
r_{\mathrm{mc}} &= I_{\mathrm{tool}} F(p,I_{\mathrm{acc}})
 +(1-I_{\mathrm{tool}}) H(p,I_{\mathrm{acc}}),\\
\mathrm{NTG}&=\frac{|S_{\mathrm{gain}}|-|S_{\mathrm{loss}}|}{|C_{\mathrm{tool}}|}.
\end{aligned}
```

$`G`$ 是同题采样条数，$`x`$ 是题目，$`y^{(k)}`$ 是第 $`k`$ 条回答，$`p`$ 是同组答对比例。计算它需要训练时的采样与判定。$`o_i`$ 是待更新的轨迹，四项分别奖励终答、推理与答案一致性、输出格式和难度相关的工具使用。$`I_{\mathrm{tool}}`$ 和 $`I_{\mathrm{acc}}`$ 表示是否调用和答对，取 0 或 1。$`F`$ 是调用分支，加平滑余弦缓冲项。$`H`$ 是不调用分支，取相应对错的线性基础奖励。同一对错结果下两分支相减，基础项抵消，只剩调用附加项。$`C_{\mathrm{tool}}`$ 是发生调用的样本。$`S_{\mathrm{gain}},S_{\mathrm{loss}}`$ 分别是其中由错变对和由对变错的集合，用两者之差除调用总数得到净工具收益。

**手算。** 8 条回答中只有 2 条答对，则 $`p=0.25`$。另在一个离线验证组里，工具调用了 20 次，其中 7 次由错转对、3 次由对转错，NTG 是 20%。这只是配对差值。基础模式和工具模式可能来自不同策略，对照仍可能包含训练变化。

```text
把显式视觉示范结果编码为工具词元，保留无工具和描述任务
用参考目标做监督微调，再给同题采样多条轨迹
匹配答案与格式，计算一致性与难度相关的调用奖励
用 DAPO 的组内优势和非对称裁剪更新
推理时按输出控制标记进入工具模式或继续普通解码
```

### 实验、资源与复现

主实验用 Qwen2.5-VL-7B、Qwen3-VL-4B/8B，320K SFT 加 55K RL。附录 RL 用 8 张卡、每题 8 次采样、AdamW 2e-6、BF16，表 3 的 7B 训练报告 SFT 约 4 小时、RL 约 49 小时。按 RL 8 卡持续占用估算约 392 GPU-hours，原文未给训练账单或跨全流程可对齐的实测峰值显存与总步数。推理速度对照用单张 NVIDIA H800、batch 1 和 BF16。表 4 另列系统口径下 BEE-7B 平均 1.37 s，DeepEyes 8.82 s。每千样本成本估算 0.72 对 6.40 美元，使用文中的节点时价，不能外推为训练成本。消融中，把隐式词元换成等长无语义词元会使多个结果下降。

![BEE 的工具词元与训练流程](assets/eye-fig2.png)

图 1 · 作者 PDF arXiv v1，Figure 2，物理第 4 页。读左边工具触发路径，再看右边 SFT 与奖励校准两阶段。架构示意中的操作流程不是速度测量。

![BEE 与多模态基线同表对比](assets/eye-table1.png)

图 2 · 作者 PDF arXiv v1，Table 1，物理第 8 页。按同尺寸底座纵向读。同为 Qwen3-VL 8B，RW-Avg 从 69.1 到 75.3，POPE 从 87.6 到 87.7。闭源及大模型行的大小和评测来源不同，不能用来隔离训练收益。

**边界。** 同组正确率会受采样噪声和判断器影响。隐式工具结果缺少显式裁图那样直观的审计入口。静态检查了作者 SFT 配置与自适应奖励模块，代码接口接收训练器按分组缓存的正确率，并对格式、一致性和长度分别做加权。本文未跑训练。 [期刊记录](https://doi.org/10.1109/tpami.2026.3745877) · [作者项目](https://self-improvement-tool.github.io/bee.github.io/) · [代码](https://github.com/chen-xw/BEE-Official-Code) · [DAPO](https://arxiv.org/abs/2503.14476)

<a name="paper-think"></a>
<a name="user-content-paper-think"></a>

## 2. Think Before You Move: Latent Motion Reasoning for Text-to-Motion Generation

### 双粒度编码加一个生成顺序

**原文事实。** LMR 用一条高分辨率执行流保留帧间关节变化，另用因果编码加四倍时间降采样得到计划流。先训练动作重建分支，再冻结其编码器训练计划分支，把粗动作与文本 BERT 表征对齐，并让计划特征预测遮掉的动作词。两个表示最后由一个因果生成器建模，先输出计划，再输出动作。

```math
\begin{aligned}
L_{\mathrm{tok}} &= L_{\mathrm{rec}}+\lambda_a\bigl(1-\cos(\bar u,w)\bigr)
                  +\lambda_m L_{\mathrm{mask}}+L_{\mathrm{reg}},\\
p_\theta(q_r,q_e\mid c)&=p_\theta(q_r\mid c)\,
                           p_\theta(q_e\mid q_r,c).
\end{aligned}
```

$`L_{\mathrm{rec}}`$ 约束动作重建，$`\bar u`$ 是计划特征池化所得向量，$`w`$ 是文本嵌入，$`\cos`$ 测量两向量夹角。$`L_{\mathrm{mask}}`$ 是预测缺失词的交叉熵，$`\lambda_a,\lambda_m`$ 是权重，$`L_{\mathrm{reg}}`$ 表示量化或 KL 正则。$`c`$ 为文本条件，$`q_r,q_e`$ 分别为粗计划和执行序列，$`\theta`$ 是生成器参数。因果分解来自联合概率链式法则，两项内部再按词元拆开。离散方案切换两个 softmax 输出头，连续方案在该顺序下用扩散头预测连续动作特征。没有 RL 奖励。

**手算。** 8 个执行位置经四倍降采样得 2 个计划位置，序列长度为 10。设某两种计划被预测的概率是 0.7、0.3，两个计划下同一指定动作的概率分别是 0.8、0.1。对计划求和，该动作的边缘概率为 $`0.7\times0.8+0.3\times0.1=0.59`$。动作受计划条件影响，本例忽略实际序列的逐词采样。

```text
将动作编码为高频执行序列，训练重建后冻结执行编码器
从执行表征得到低频计划，做文本对齐和掩码词预测
把计划放在执行序列前，训练因果生成器
推理时先采样计划，再条件生成动作序列并解码为帧
```

### 实验、资源与复现

HumanML3D 含 14,616 段动作和 44,970 条文本，KIT-ML 含 3,911 段与 6,278 条。作者报告 H200。离散用 512 项码本、18 层宽 1,024 的生成器，连续用 272 维旋转输入、12 层宽 768 的生成器与 9 层扩散头。计划训练 200K 次，生成训练 300K 次、batch 256。连续的执行编码器先训 2M 次。推理引导尺度离散 2.0、连续 5.0。论文未给总参数量、卡数、峰值显存、用时、GPU-hours 或费用。移除计划、编码方式和遮词任务的消融分别探查语义约束及重建权衡。公开仓库可核对生成入口、VQ-VAE 和缓存 Transformer，训练全链条仍需对照附录。

![LMR 双粒度分词与计划先行](assets/think-fig4.png)

图 3 · 作者 PDF arXiv v2，Figure 4，物理第 8 页。黄色是粗计划，蓝色是动作执行。图中异质潜空间是架构示意，分布可视化见原文 Figure 2。

![离散动作表示主结果](assets/think-table1.png)

图 4 · 作者 PDF arXiv v2，Table 1，物理第 9 页。同一数据集分组比较 R-Precision、FID 和多样性。KIT-ML 的 LMR Top-1 是 0.483，T2M-GPT 为 0.416。FID 0.181 对 0.514，仍高于另一基线 Motion Anything 的 0.131。表中多数区间为 95% 置信区间。

**边界。** 粗计划压缩会丢细节，如果先采错计划，执行层可能持续沿错误方向生成。动作检索接近文本只覆盖一部分质量，不能直接判断接触动力学或长时间可部署性。本文未跑模型。 [期刊记录](https://doi.org/10.1109/tpami.2026.3737484) · [作者项目](https://chenhaoqcdyq.github.io/LMR/) · [代码](https://github.com/chenhaoqcdyq/lmr-codes) · [注意力基础](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html)

<a name="paper-motion"></a>
<a name="user-content-paper-motion"></a>

## 3. MotionRFT: Unified Reinforcement Fine-Tuning for Text-to-Motion Generation

### 多种动作表示共享奖励，优化只反传一步

**原文事实。** 关节位置、关节旋转和运动学特征都可描述动作，同一奖励直接跨表示使用效果可能下降。MotionReward 先将各种表示投影到以文本为锚的共享空间，再训练文本匹配、偏好和真实性三个方向。语义阶段用 HumanML3D，偏好用 MotionPercept。真实性数据将生成动作和真实动作配对。自我细化用模型对表示边界的匹配结果加强语义。EasyTune 再用有梯度的奖励给每一步去噪提供反馈，并切断上一步状态所携带的计算图。

```math
\begin{aligned}
x_{t-1}&=f_\theta(x_t,t,c),\\
\frac{\mathrm d x_{t-1}}{\mathrm d\theta}
 &=\frac{\partial f_\theta}{\partial\theta}
   +\frac{\partial f_\theta}{\partial x_t}\frac{\mathrm d x_t}{\mathrm d\theta},\\
L_{\mathrm{step}}
 &=-\mathbb E_{c,t,x_t}\bigl[R_\phi(f_\theta(\mathrm{sg}(x_t),t,c),t,c)\bigr].
\end{aligned}
```

$`x_t`$ 是第 $`t`$ 步带噪动作，$`f_\theta`$ 是以文本 $`c`$ 为条件的去噪一步，$`\theta`$ 是其权重。$`R_\phi`$ 是参数为 $`\phi`$ 的奖励模型，$`\mathbb E`$ 对训练文本、噪声状态和课程所选时间步求期望。$`\mathrm{sg}`$ 前向保持数值，反向令其导数为零。第二行是全梯度链式法则。第三行以该步输出表示作者的逐步优化思想，且不再沿输入状态追溯先前步骤。论文以默认 50 步、10 步宽的窗口从高噪声移动至低噪声，前 40% 的训练扫窗，之后集中细化。负号将最大化奖励写成最小化损失。

**手算。** 假设某步直接梯度 0.3，状态导数 0.5，上一状态对参数的导数 0.4。全梯度是 0.50，截断后是 0.30。省去的梯度也可能包含有用信号。逐步目标的收敛和全链路目标的收敛需要分别观察。

```text
收集多种动作表示和配对文字，训练统一奖励网络
通过匹配、质量偏好及真实性任务校准奖励
冻结奖励网络，对文本生成逐步去噪状态
对输入状态做 stop-gradient，按窗口选定的步给奖励并更新
推理时运行微调后的动作去噪器
```

### 实验、资源与复现

论文在 HumanML3D 与 KIT-ML 等上测多个母模型，包括 MLD、ACMDM、HY-Motion-lite。奖励跨表示评估时报告语义检索、偏好判别和真实性预测。MLD 同一实验表中，EasyTune 步优化峰值 22.10 GB，DRaFT-50 为 37.32 GB，差值 15.22 GB。HY-Motion-lite 的旋转表示对照中，R-Precision Top-1 提升 12.1%，FID 改善 21.7%。公开配置和微调入口可查看优化步设置，作者没有统一给出各模型规模、每项实验的卡数、实测总用时、GPU-hours 和总费用。文中部分奖励消融还测试选择哪种偏好信号、是否启用自我细化。

![EasyTune 与链路反传的差别](assets/motion-fig3.png)

图 5 · 作者 PDF arXiv v2，Figure 3，物理第 5 页。对照两边有梯度的去噪节点与计算图。右侧以单步反馈替代整段链式反传，图本身没有实验数轴。

![MLD 的 FID、奖励对照与训练峰值显存](assets/motion-table6.png)

图 6 · 作者 PDF arXiv v2，Table 6，物理第 12 页。HumanML3D 同一 MLD 起点，按 FID 读步优化 0.132、链优化 0.172、DRaFT-50 0.197，方向是越低越好。读显存时看绝对量，数值旁的下标是对基础模型的变化。步优化显存与两条 ReFL 对照同为 22.10 GB。

**边界。** 阶段性奖励能否代表最终动作质量依赖奖励模型和噪声覆盖。显存随去噪链长度的比较针对反传计算图，训练仍要做前向去噪。正式稿扩展了早期 EasyTune，本文将旧方法当作相关工作，收录标识以 MotionRFT 的 DOI 和 arXiv 为准。 [期刊记录](https://doi.org/10.1109/tpami.2026.3741371) · [项目](https://xiaofeng-tan.github.io/projects/MotionRFT/) · [代码](https://github.com/Xiaofeng-Tan/MotionRFT) · [扩散基础](https://arxiv.org/abs/2006.11239)

<a name="paper-trace"></a>
<a name="user-content-paper-trace"></a>

## 4. TraceRouter++: Causal Semantic Routing Realignment via Optimal Transport

### 防御干预中的分布对齐

**原文事实。** 稀疏自编码器（SAE）把模型中间激活拆成少数活跃特征。作者比较安全参考与风险样本，寻找分布开始分开的层，用激活频率和幅度筛特征，在小范围消融中观察对下游激活的影响。最终以分位数映射把选定坐标拉向安全参考。基础模型权重冻结，SAE 训练使用均方重建损失。这是对中间状态的防御干预，没有策略奖励或新的生成损失。

```math
\begin{aligned}
\mathrm{WFS}(j)&=f_j\mu_j,\\
T_k(v)&=F_{Y,k}^{-1}(F_{X,k}(v)),\\
\widetilde h&=h+M\odot(T(h)-h).
\end{aligned}
```

$`j`$ 是候选特征，$`f_j`$ 为激活率，$`\mu_j`$ 为激活时的平均幅度。$`v`$ 是第 $`k`$ 坐标的标量，$`F_{X,k}`$ 是该坐标风险参考的经验累积分布，$`F_{Y,k}^{-1}`$ 是安全参考的经验分位函数。第一步求原分布中的百分位，第二步在目标分布取相同百分位。在一维单调传输中，该变换对齐边缘分布。$`h`$ 是原激活，$`M`$ 为二值路径掩码，$`\odot`$ 是元素乘法。掩码为 1 时 $`\widetilde h_k=T_k(h_k)`$，为 0 时保留原值。逐坐标计算通常不能恢复联合相关结构。

**手算。** 若坐标值 0.8 位于风险参考的第 75 百分位，安全参考在该百分位为 0.4，则选中位置输出 0.4。另一未选中的 1.2 原样通过。该例只演示分位数变换，未对应任何实际模型或输入。

```text
在安全评测条件内采集冻结模型的中间激活
训练稀疏自编码器，比较参考组并确认相关路径
在选中的坐标上拟合安全参考分位数映射
在推理前向中应用掩码约束下的映射
同时报告防御指标、正常任务与推理开销
```

### 实验、资源与复现

模型含 Llama3-8B-Instruct、Mistral-7B-Instruct 和多类视觉模型。作者单张 A6000，SAE 扩张 4 倍，Adam 4e-4、batch 4,096。主表及消融报告五个种子的均值和样本标准差。论文的额外开销表给出某一设置的请求时延从 874.25 ms 升到 1,125.81 ms，吞吐从 36.32 降至 28.42 输出词元/秒，峰值显存从 15,357.24 变为 15,357.31 MiB。离线 SAE 与寻径约 7.34 秒是该表中的测量项。论文未披露每模型总步数、全流程 GPU-hours 和费用。

![TraceRouter++ 防御流程](assets/trace-fig2.png)

图 7 · 作者 PDF arXiv v2，Figure 2，物理第 3 页。上半部定位敏感层和特征，下半部追踪路径并按安全参考做分位数对齐。示意图的激活动线不表示普遍有效的单一路径。

![同模型安全防御成功率](assets/trace-table2.png)

图 8 · 作者 PDF arXiv v2，Table II，物理第 8 页。各列是不同风险评测分组的防御成功率。Llama3-8B-Instruct 平均 99.5±0.3%，前一版本 TraceRouter 为 99.2±0.6%。Mistral-7B-Instruct 为 98.8±0.3%，对应 TraceRouter 97.8±0.9%。相邻结果与波动需一起看，正常任务效用另见原文表 V 和附录。

**边界。** 路径和分位数依赖模型及参考样本。边缘对齐的防御效果不能推出任意新分布下的安全性，作者也报告了延迟和正常任务权衡。未查到论文专用代码，本文没有实施对照。 [期刊记录](https://doi.org/10.1109/tpami.2026.3747849) · [最优传输入门](https://optimaltransport.github.io/book/)

<a name="paper-tam"></a>
<a name="user-content-paper-tam"></a>

## 5. TAMTRL: Teacher-aligned reward reshaping for multi-turn reinforcement learning in long-context compression

### 让每次更新笔记拿到自己的反馈

**原文事实。** 长文被切成块，每轮模型根据题目、本块原文和上一轮笔记生成新笔记。训练样本由 HotpotQA 混入干扰段落。教师与学生共享同一模型，教师看经过相关段落过滤的同一块，对学生已生成笔记逐词打分。归一化得分用于给最终答对的轨迹细分奖励。作者另给了含 KL 项的理论模型，训练用实际概率而非直接把理论的对数似然当奖励。

```math
\begin{aligned}
p_{tj} &=\frac{1}{|m_{tj}|}\sum_{\ell=1}^{|m_{tj}|}
          \pi_\theta(m_{tj,\ell}\mid q,C_t,M_t,m_{tj,\lt\ell}),\\
\widehat p_{tj}&=\frac{p_{tj}-p_{\min}}{p_{\max}-p_{\min}},
\qquad R_{tj}=r_j\widehat p_{tj},\\
A_{tj}&=\frac{R_{tj}-\bar R}{s_R}.
\end{aligned}
```

$`t`$ 为轮，$`j`$ 为同题采样的轨迹，$`m_{tj}`$ 是更新笔记，$`|m_{tj}|`$ 是词元数，$`\ell`$ 是词元位置。$`\pi_\theta`$ 是共享策略，$`q,C_t,M_t`$ 分别为题目、教师所见相关原文、旧笔记，$`m_{tj,\lt\ell}`$ 为新笔记中已评估的词元。$`p_{\min},p_{\max}`$ 是归一化集合的极值，$`r_j`$ 是终答 exact match 对错给出的 0 或 1，$`R_{tj}`$ 是逐轮奖励。$`\bar R,s_R`$ 是同题组内跨轮奖励的均值、标准差，优势 $`A_{tj}`$ 用于 DAPO 更新。原文公式当极差或标准差为零时未列出明确的数值处理分支。

**手算。** 若三轮得分 0.10、0.30、0.50 正好覆盖本次归一化极值，则转换为 0、0.5、1。终答正确时逐轮奖励保留这三个值。若另一条轨迹终答错，它的各轮奖励为 0。组内中心化后，这些零奖励仍可能形成负优势。

```text
将有相关段落标注的长样本切块，交替插入干扰段
学生按块更新短记忆，最后输出答案
同模型看过滤后的对应块，给学生笔记逐词评分
长度平均、极值归一化，再乘终答奖励
同题跨轮计算优势，用 DAPO 更新学生策略
推理只使用完整原文的块与滚动记忆
```

### 实验、资源与复现

合成 HotpotQA 训练 25,600 条，每例总计 100 段。Qwen3-0.6B 与 1.7B 关闭思考模式，按 8K 总窗口配置，原文块 5,000、记忆与输出各 1,024。所有 RL 方法同条件训练 800 步，组大小 8、batch 32、学习率 1e-6，8 张 80 GB A100。测试用温度 1、top-p 0.7、average@4，指标为 EM 和多答案覆盖。0.6B 附录总用时估算 33.79 小时，MemAgent 为 37.75 小时。若 8 卡全程占用，TAMTRL 估算约 270.3 GPU-hours。附录对这组成本的显存单位表述有歧义，无法确定实测峰值，费用未披露。去掉长度归一化后，1.7B 平均从 43.21 降到 38.36。极值归一化移除时几乎无法学习。

![TAMTRL 的分块教师奖励及逐轮优势](assets/tam-fig2.png)

图 9 · 作者 PDF arXiv v1，Figure 2，物理第 8 页。左侧是切块和筛文，右上是教师评分，右下是终答约束下逐轮奖励。教师输入与学生时间位置对齐，缩短的是教师所见块。

![两个 Qwen3 规模的七项评测](assets/tam-table1.png)

图 10 · 作者 PDF arXiv v1，Table 1，物理第 14 页。对照同一模型的七测平均，1.7B TAMTRL 43.21、MemAgent 40.23、PRM 41.19。MuSiQue 单项是 29.00，低于 MemAgent 的 31.37。不同尺寸之间的变化同时含模型规模因素。

**边界。** 训练依赖局部相关性标签，教师自己也可能漏看证据。终答门控会让错误轨迹中有用的中间笔记拿不到正奖励。论文的匿名代码链接查询返回 401，因此只核对了全文与伪代码。 [期刊记录](https://www.sciencedirect.com/science/article/pii/S0893608026009500) · [作者给出的代码入口](https://anonymous.4open.science/r/TAMTRL-F1F8) · [DAPO 背景](https://arxiv.org/abs/2503.14476)

## 核验记录

本期静态阅读了五篇公开作者全文及三个可访问的论文实现。方法、数字和图注均标注来源版本。录用搜索查过 AAAI-27 官方日程、OpenReview 公开配置及 WSDM 2027 官网。它们尚不足以逐篇支持本期要求的主会展示判定。本期以期刊卷期完成 4A+1B，Oral 和 Poster 的配比没有达到。未运行模型或复现实验。 [原图与来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2027-01-01/assets/SOURCES.md) · [PDF 检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2027-01-01/assets/pdf-check.json)
