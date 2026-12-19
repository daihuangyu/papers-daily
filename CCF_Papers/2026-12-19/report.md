# CCF-A/B 论文日报 2026-12-19 | 训练配方、特征学习与低精度优化

## 快速导读

**1. HTI 想少训练几个模型，就能估计调参后的输出。** 作者先在少数设置下收集模型的样本输出，再学习不同设置之间的变化路径。路径倾向经过数据常出现的位置，同时避免过于剧烈的变化。测试时沿这条路径走到目标设置，就能得到插值结果。[查看精读](#user-content-paper-clot)

**2. 浅层网络的谱与缩放律研究样本增加会让模型学到哪些方向。** 作者把两个可解析的网络训练问题改写成稀疏估计，推导数据量和权重衰减如何改变误差及权重谱，再用合成数据核对不同阶段的预测。[查看精读](#user-content-paper-spec)

**3. Learning to See Before Seeing 检验只读文字能培养哪些视觉能力。** 作者先改变语言训练中代码、数学和视觉描述的比例，再给各组模型接上同样的视觉模块，并用相同方法训练。最后分别测辨认和推理，并通过更换视觉组件和移除指令数据定位各阶段的贡献。[查看精读](#user-content-paper-prior)

**4. 权重衰减与学习率迁移研究为何小模型调好的学习率有时无法搬到大模型。** 作者先测量一次权重更新如何改变同一批输入的表示，再改变模型宽度和衰减规则。观察到的早期变化促使他们单独调节预热，并与按宽度缩放学习率的做法比较。[查看精读](#user-content-paper-decay)

**5. 优化器状态量化研究低精度下为何更新会失效。** 保存梯度统计时，微小变化可能被舍入回旧值。作者估计这种停滞何时累积，再用随机舍入和定期重置恢复响应，在多种参数规模和存储精度下核对损失。[查看精读](#user-content-paper-quant)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Hyperparameter Trajectory Inference with Conditional Lagrangian Optimal Transport](#user-content-paper-clot) | A · Oral | 2026-03-02（arXiv v1） | 0 |
| [Scaling Laws and Spectra of Shallow Neural Networks in the Feature Learning Regime](#user-content-paper-spec) | A · Oral | 2025-09-29（arXiv v1） | 32 |
| [Learning to See Before Seeing: Demystifying LLM Visual Priors from Language Pre-training](#user-content-paper-prior) | A · Oral | 2025-09-30（arXiv v1） | 30 |
| [Weight Decay may matter more than µP for Learning Rate Transfer in Practice](#user-content-paper-decay) | A · Poster | 2025-10-21（arXiv v1） | 23 |
| [Understanding Quantization of Optimizer States in LLM Pre-training: Dynamics of State Staleness and Effectiveness of State Resets](#user-content-paper-quant) | B · Poster | 2026-03-17（arXiv v1） | 8 |

5 篇均为 2026 年正式主会论文。4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用为北京时间 2026-12-19 的 OpenAlex 快照。手算示例由本期推演。公开代码仅静态阅读。

[CCF 第七版](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

<a name="paper-clot"></a>
<a name="user-content-paper-clot"></a>

## 1. HTI 在超参数之间插值输出分布

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f778e9efdb4392e56332d25647b87c09-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10009713) · [作者代码](https://github.com/harrya32/hyperparameter-trajectory-inference)

代理模型能学习每种输入条件下的整条输出分布，而不用重训每个新超参数。作者用 $`t`$ 表示控制量的位置，$`x`$ 表示固定输入，$`q(t)`$ 是输出空间路径，$`\dot q`$ 是其速度。观测是若干位置的条件边缘分布，通常缺少跨位置的样本对应。论文用条件最优传输挑选这些对应，并以样条近似连接路径。

```math
\begin{aligned}
\widehat U(q\mid x)&=\alpha\log(\widehat p(q\mid x)+\epsilon),\\
S(q\mid x)&=\int_0^1
 \left(\tfrac12\dot q^\top G(q\mid x)\dot q-\widehat U(q\mid x)\right)dt .
\end{aligned}
```

$`\widehat p`$ 用条件核密度估计，从与输入相近的样本获得较高权重。$`\alpha`$ 控制偏向高密度区域的程度，$`\epsilon`$ 让对数稳定。$`G`$ 是正定度量矩阵，大的方向权重会惩罚沿该方向快速移动。给定首尾下，对动作积分求最小。内层优化各相邻锚点的对偶势，外层训练度量降低估计传输成本。网络预测端点映射和样条参数，L-BFGS 精修端点作为监督目标。

**手算。** 关闭密度项并设一维 $`G=1`$，端点 0 和 2、时间长度 1。匀速的动能积分为 2，若前半段静止、后半段以速度 4 移动，则积分为 4。因此中点预测取 1。这个示例只说明最小动能，真实路径受密度与度量共同影响。

![条件半圆的插值](assets/clot-fig1.png)

图 1-1（原 Fig. 1，物理第 7 页）。合成条件路径中，比较真样本点与插值得到的曲线。各面板改变度量或密度项，曲线贴合反映能否恢复非直线轨迹。正式稿把训练流程写成 Algorithm 1，未单列架构图。

```text
收集多个超参数位置的条件输出，拟合固定密度项
在每对锚点间更新对偶势、端点映射与路径样条
更新条件度量，再交替优化
推理时从已知分布采样，取路径上指定位置的输出
```

预测实验在 ETTm2 用 12 步历史预测未来 3 步，端点 MLP 的分位数是 0.01 和 0.99，用 pinball loss。$`\tau`$ 分位数对正残差给权重 $`\tau`$、负残差的绝对值给权重 $`1-\tau`$。两个端点共生成 1,200 条预测作为代理数据。附录报告单张 Azure A100。半圆每次约 5–10 分钟，分位数代理约 2–15 分钟，所有最终实验约 120 GPU-hours。未给统一参数量、峰值显存或账单。

![分位数预测区间](assets/clot-fig3.png)

图 1-2（原 Fig. 3，物理第 9 页）。同一历史窗看真实模型与代理的中央 80% 区间形状。区间贴近比较对象，尚未检验对真实未来值的覆盖率。

![ETTm2 的代理误差](assets/clot-table5.png)

图 1-3（原 Table 5，物理第 9 页）。待预测分位数为 0.1、0.25、0.5、0.75、0.9，完整模型的 MSE 0.608，直接代理 1.845，边缘流匹配 1.387。去势能为 0.620，此任务中密度项的增益小于整体模型差异。

RL 部分另在 Reacher 用两组力矩惩罚权重学习，测试三处中间权重并按原环境奖励比较。计入锚点策略训练，Fig. 2 的 11 个 PPO 策略约 38 GPU-hours，三个 PPO 策略加代理约 11 GPU-hours。双月形生成用三个 dropout 锚点、每个抽 1,000 点，八个未见设置的 Wasserstein 距离以欧氏度量加密度项最好（0.060），直接代理为 0.450。作者分别放出求解器、端点精修和采样。过少锚点会遗漏行为突变，论文的主要实验仅覆盖单个连续控制量。

<a name="paper-spec"></a>
<a name="user-content-paper-spec"></a>

## 2. 浅层网络的误差与参数谱随样本如何变化

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b117cd5a0af6f5ecfdac7b47b893b96f-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10009625) · [作者代码](https://github.com/SPOC-group/QuadraticNetPowerlaw)

两层网络的有效参数由两组权重共同决定。对角线性模型中，若令某个输出系数为 $`u=aw`$，则 $`a^2+w^2\ge 2|aw|`$；把两个权重的绝对值选成相同即可取等。于是原来的二次权重罚在有效系数上变成 LASSO 的绝对值罚，常数吸收到 $`\lambda`$。平方激活网络，令第二层权重均为 1，有效矩阵 $`S`$ 为平方权重的和，满足半正定，权重罚变成谱的核范数。

```math
\begin{aligned}
Z_\mu&=(x_\mu x_\mu^\top-I)/\sqrt d,\\
\widehat S&=\arg\min_{S\succeq0}\left[
 \sum_{\mu=1}^{n}(y_\mu-\mathrm{Tr}(S Z_\mu))^2+\lambda\|S\|_*
 \right].
\end{aligned}
```

$`x_\mu`$ 和 $`y_\mu`$ 为输入、标签，$`d`$ 是维度，$`I`$ 负责中心化，$`\mathrm{Tr}`$ 是迹，$`n`$ 是样本数。$`S`$ 要拟合老师的方向，$`\|S\|_*`$ 是奇异值之和。平方误差是训练目标，无奖励。老师使用特征值按秩次的幂律衰减，学生在有限样本和标签噪声下只能稳定恢复部分方向。对角情形的软阈值规则为 $`\mathrm{sign}(u)\max(|u|-\lambda,0)`$。**手算。** 观测 1.2、0.3、−0.6，取阈值 0.4，得到 0.8、0、−0.2。二次网络的谱还叠加矩阵噪声，图中的零点质量对应被压为零的方向。

![有效样本数和正则系数的误差相图](assets/spec-fig1.png)

图 2-1（原 Fig. 1，物理第 6 页）。横轴为有效样本数，对角情形等于样本数，二次情形为样本数除以维度。纵轴是正则强度，不同区域的误差指数来自相应的理论条件。

![不同区间的理论谱与模拟](assets/spec-fig2.png)

图 2-2（原 Fig. 2，物理第 7 页）。比较同一训练区间的理论曲线、模拟谱及理论尖峰，注意每个子图的坐标和零点质量。它描述求解经验风险后的谱。

```text
按指定谱生成目标并采样带噪标签
求解对角稀疏回归或凸半正定目标
对同一实验条件计算状态演化的预测
以不同样本数、维度与正则比较风险和谱
```

![有限维模拟与理论误差](assets/spec-fig3.png)

图 2-3（原 Fig. 3，物理第 10 页）。点是不同维度的模拟，曲线是非渐近状态演化。按同组正则、噪声和有效样本数比较，避免把出现的幂律段当成所有区间的统一指数。

PyTorch L-BFGS 解凸目标通常几百次迭代达到约 1e-8 精度。附录单跑用双 Xeon 8360Y 节点，内存最多 1,800 GB，总预算含探索约 250,000 CPU-hours。参数维度在图中按 100、200、400、800 展开，齐次模型和有限样本老师谱均有指定假设。实际墙钟、费用和通用深网 GPU 开销未披露。公开实现的凸求解器、状态演化和图表数据可逐项比对。结论依赖任务谱与浅层结构，无法直接外推任意深度的 Transformer。

<a name="paper-prior"></a>
<a name="user-content-paper-prior"></a>

## 3. 文本预训练的数据比例怎样影响视觉能力

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/637b275a6e65924719198188fc939632-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10007312) · [作者项目](https://junlinhan.github.io/projects/lsbs/)

作者先训练纯文本 Llama-3 风格的解码器，再接视觉编码器和投影器，在受控流程下适配多模态输入。预训练语料按推理类与视觉世界类细分，从约 300B token 池用 32B 分类模型标注。固定训练总量扫目标类别比例，剩余部分按其他类别配比抽取。下游把视觉感知、知识、OCR 与图表、视觉推理分开测，再更换编码器及移除相应的指令数据，观察各项对训练阶段的敏感性。

用 $`p`$ 表示目标类别比例，把训练分布写成 $`pP_{\rm target}+(1-p)P_{\rm other}`$。在这个口径下，期望下一词交叉熵也按同样权重组合。

```math
L(\theta;p)=p\,\mathbb E_{P_{\rm target}}[-\log \pi_\theta(y\mid x)]
 +(1-p)\,\mathbb E_{P_{\rm other}}[-\log \pi_\theta(y\mid x)] .
```

$`x`$ 是前文，$`y`$ 是下一个 token，$`\pi_\theta`$ 是语言模型。这个等式来自混合分布上期望的线性性，说明采样如何改变梯度的平均组成。**手算。** 30B token 的 75% 为 22.5B，另 7.5B 保留其他来源。若在同一检查点，两类平均损失为 2 和 4，采样混合的期望损失为 2.5；换比例再训练后的终点评分仍需实验。

![模型规模和文本量的分组分析](assets/prior-fig2.png)

图 3-1（原 Fig. 2，物理第 3 页）。分测不同视觉能力，对照训练 token 数和参数规模。适配流程固定时，可观察文本预训练的量效关系。

![语料类别及训练占比](assets/prior-fig4.png)

图 3-2（原 Fig. 4，物理第 5 页）。固定 3B 和 30B token，改变各语料类别占比。推理类的收益在一些设置持续到 75%，视觉描述的多数收益较早出现。

```text
分类并按目标比例抽取固定数量的纯文本训练 token
预训练语言模型；冻结语言和视觉主干拟合投影器
用统一视觉与文本指令微调，再按能力子集评估
只改变视图编码器、语料类别或指令构成，核对影响
```

训练比较 340M 至 13B，多数混合实验为 3B。默认 30B token，AdamW 峰值学习率 0.0003、预热 1,024 步、上下文 2,048、全局批量 1,024。两阶段视觉适配各一轮，投影用 1M 图文，指令微调用 3.5M 条（约 1.5M 纯文本与 2M 图文）。论文报告全项目约 500,000 GPU-hours；单个变体的卡型、峰值、墙钟或费用未统一披露。

![移除视觉指令数据的消融](assets/prior-fig7.png)

图 3-3（原 Fig. 7，物理第 9 页）。分别减少感知和推理类视觉指令，对照感知基准与推理基准对应的柱。改变视觉编码器也会挪动感知成绩。

50B token 的配方试验中，mix0 文本准确率 53.0%、视觉 32.4%，mix6 为 52.7%、33.3%，mix10 为 52.1%、33.4%。指标来自特定任务及适配方法，数据分类有噪声，相关性也不能完全证明训练阶段的因果贡献。作者另用 7B、1T token 的一对模型检验趋势。项目给出 MLE-Bench 资源和评测接口，完整训练实现未找到。[评测工具](https://github.com/EvolvingLMMs-Lab/lmms-eval) · [基准数据](https://huggingface.co/datasets/JunlinHan/Multi-Level_Existence_Bench)

<a name="paper-decay"></a>
<a name="user-content-paper-decay"></a>

## 4. 权重衰减如何影响学习率迁移

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6dc63b4063c978cf195bc15178e8152a-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10009637) · [Lingua 上游](https://github.com/facebookresearch/lingua)

给小模型扫一遍学习率通常更省算力。扩大网络后，相同的学习率却可能对应不同幅度的表征变化，尤其在训练初期。论文用相对表示变化衡量这件事，记输入为 $`X`$、权重为 $`W`$、更新为 $`\Delta W`$，以 Frobenius 范数计算。

```math
\begin{aligned}
Y&=WX,\qquad \Delta Y=\Delta W X,\\
\alpha_A&=\frac{\lVert AX\rVert_F}{\lVert A\rVert_F\lVert X\rVert_F},\qquad
\frac{\lVert\Delta Y\rVert_F}{\lVert Y\rVert_F}
=\frac{\alpha_{\Delta W}}{\alpha_W}\frac{\lVert\Delta W\rVert_F}{\lVert W\rVert_F}.
\end{aligned}
```

$`\alpha_A`$ 表示矩阵 $`A`$ 和当前输入的对齐因子。用 $`\lVert AX\rVert_F=\alpha_A\lVert A\rVert_F\lVert X\rVert_F`$ 分别改写分子和分母，消去输入范数就得到等式。若初始化权重与输入近似独立，宽度扩大 $`m`$ 倍时 $`\alpha_W`$ 约缩小到原来的 $`1/\sqrt{m}`$，更新的对齐因子可以保持同阶。此时要维持表示变化，权重的相对更新量约要缩小到 $`1/\sqrt m`$。在文中的初始化与 Adam 更新尺度假设下，这对应学习率除以 $`m`$。训练较久后，当前权重积累了对齐的梯度更新，这个早期近似会改变。

```math
W_{t+1}=(1-\eta_t\lambda)W_t+\Delta W_t,\qquad
\eta'_t=\frac{\eta_t}{m},\qquad \lambda'=m\lambda.
```

$`\eta_t`$ 是第 $`t`$ 步学习率，$`\lambda`$ 是解耦衰减系数，$`\Delta W_t`$ 是 Adam 的梯度步。独立缩放固定每步乘积 $`\eta_t\lambda`$，因此小模型和大模型每步忘掉同样比例的旧权重。论文的统计近似下，后期相对更新量受 $`\sqrt{\eta_t\lambda}`$ 调节。该近似依赖更新相关性和近似平衡，迁移经验还要用训练曲线验证。

**手算。** 取学习率 0.008、衰减 0.1、宽度放大四倍。只缩学习率时每步衰减率变成 0.0002，约为原来的四分之一。两者一起缩放后衰减率仍为 0.0008。按上述近似，前者后期相对更新量约减半，后者大致维持原尺度。

![LLaMA 学习率迁移实测](assets/decay-fig1.png)

图 4-1（原 Fig. 1，物理第 1 页）。横轴为基准学习率，纵轴为最终损失。比较不同宽度曲线最低处的横向位置。独立缩放的谷底更接近，较宽模型的最低损失仍由数据和宽度决定。

![相对表示变化的两项](assets/decay-fig2.png)

图 4-2（原 Fig. 2，物理第 3 页）。三例分别利用归一化层、反向补偿增益和 ReLU 的正齐次性。沿数据从左往右看，按相反比例缩放的权重可以维持同一输出，绝对更新量的效果却会变。

```text
对同一 token 流固定模型深度、批量和总训练步数
逐宽度扫基准学习率，分别施加两种衰减规则
按训练阶段记录相对权重更新、对齐因子与表示变化
比较各宽度损失谷底，并用不同的显式预热复核
```

原文在 DCLM 首个全局分片上训练，LLaMA 模型深度 20，嵌入维度 128–2048。语言模型目标是下一词元交叉熵。序列长 4096，全局批量 256，20,000 步共约 20.97B token。AdamW 的一、二阶动量系数为 0.9 和 0.95，基础预热占 10%，默认衰减 0.1。最大模型非嵌入参数约 1.1B，单次约 8 张 H200 运行 14 小时。按卡数乘时长得约 112 GPU-hours。峰值显存和费用未披露。实验基于修改的 Lingua，精确分支未找到。

表 1 在宽度 128 和 2048 的独立缩放扫描中，最优基准学习率都是 0.008，最低损失分别约 4.030 和 2.801。常规缩放下对应的最优基准学习率为 0.008 和 0.064，最低损失约 4.032 和 2.798。这说明迁移收益可体现在减少重新调参的成本，其表现需与每个宽度单独优化后的最终损失分别衡量。

![强化预热的对照扫描](assets/decay-fig6.png)

图 4-3（原 Fig. 6，物理第 8 页）。左侧为独立缩放，中间为普通 10% 和 50% 线性预热，右侧为引入宽度因子的指数或衰减式预热。右侧可在若干设置对齐谷底，高学习率端更不稳定。结论受所测数据、模型和预算约束。

<a name="paper-quant"></a>
<a name="user-content-paper-quant"></a>

## 5. 低精度 AdamW 的状态停滞与重置

[正式论文](https://aclanthology.org/2026.emnlp-main.2526/) · [EMNLP 官方节目表](https://2026.emnlp.org/program/)

AdamW 用指数移动平均记住过去的梯度和梯度平方。精度降低后，二阶统计的记忆系数接近 1，单步增量往往比相邻可表示数的间距小，舍入时就会回到原值。一旦积累了过时的统计量，分母会持续错误缩放下一次参数更新的幅度。

```math
\begin{aligned}
v^*_t&=\beta_2 v^q_{t-1}+(1-\beta_2)g_t^2,\qquad v^q_t=Q(v^*_t),\\
\Delta v_t&=(1-\beta_2)(g_t^2-v^q_{t-1}),\\
|\Delta v_t|&\lt \tfrac12 u \quad\Longrightarrow\quad v^q_t=v^q_{t-1}.
\end{aligned}
```

$`g_t`$ 是一个坐标的梯度，$`\beta_2`$ 是二阶记忆系数，$`v^*_t`$ 是舍入前的统计，$`v^q_t`$ 是量化后保存的值，$`u`$ 是局部格点间距。最后一行假设格点局部等距、按最近值舍入。若近似梯度为零均值高斯、二阶状态已接近梯度方差 $`\bar m`$，则 $`Z=g_t^2/\bar m`$ 约服从一个自由度的卡方分布。停滞条件移项后为 $`|Z-1|\lt\rho`$，其中 $`\rho=u/[2(1-\beta_2)\bar m]`$。于是停滞率近似为卡方累积分布 $`F(1+\rho)-F(\max(0,1-\rho))`$。实际梯度可能相关、厚尾或有漂移，需用观测核对。

**手算。** 当前二阶值为 1，梯度平方为 4，记忆系数为 0.999。更新后的 1.003 位于 1 和 1.01 之间。最近舍入仍存 1；随机舍入以 0.3 的概率存 1.01、以 0.7 的概率存 1，其期望回到 1.003。随机舍入降低系统性停滞，单坐标的一次跳变仍可能超过原步长。

![状态停滞与标量模拟](assets/quant-fig1.png)

图 5-1（原 Fig. 1，物理第 2 页）。上图依次看高精度候选值、舍入后的状态以及重置后对新尺度的追踪。下图显示停滞概率怎样随状态年龄上升，重置后再下降。这是最近舍入的机制示意。

作者用一轮内超出地板的平均停滞比例选择周期。$`K`$ 是步数，$`P_{\mathrm{stall}}(j)`$ 是重置后第 $`j`$ 步的预计停滞率，$`s_0`$ 是地板，$`[x]_+=\max(x,0)`$。首次达到右边的周期用于衡量何时周期内停滞的影响达到重置后残留偏差的尺度。

```math
\frac1K \sum_{j=1}^K
 \left[\frac{P_{\mathrm{stall}}(j)-s_0}{1-s_0}\right]_+
 \ge \frac{2\beta_2^K}{1+\beta_2^K}.
```

```text
读入量化的一阶、二阶状态，在较高精度计算下一步 EMA
更新参数时使用 AdamW 的偏差修正和解耦权重衰减
把状态随机舍入后写回，跟踪每种精度的停滞率
达到周期时重置状态并重新计偏差修正所用步数
```

C4 上预训练 60M、100M、350M 的 LLaMA 类模型，分别走 10K、20K、60K 步，约用 1.3B、2.6B、7.8B token。序列长 256，全局批量约 131K token，模型权重用 BF16，目标是自回归交叉熵。AdamW 的两阶系数为 0.9、0.999，峰值学习率依次为 0.001、0.001、0.0004。周期选 1000、300、200 步，略短于论文模型的约 1116、320、224。作者另用已发布模型的优化器状态检查预测。未找到作者的完整实验代码，附录有算法和配置。整轮墙钟、卡时和费用未统一披露。

![三个尺度的验证损失](assets/quant-fig5.png)

图 5-2（原 Fig. 5，物理第 8 页）。列对应 60M、100M、350M，行对应 BF16 与 FP8 状态。对比同一面板中低精度原始 AdamW 与随机舍入加重置后的曲线。

![各参数规模的最终验证损失](assets/quant-table4.png)

图 5-3（原 Table 4，物理第 8 页）。350M 下 BF16 状态的损失从 2.99 到 2.92，FP8 从 3.02 到 2.92。附录与表 5 继续做组件消融。固定其余训练为 FP32 并只量化状态的实验中，FP8 最近舍入的损失 3.193，单用随机舍入 3.160，单用重置 3.159，合用 3.155。同一消融中的 FP32 原始基线为 3.155，加重置后为 3.161。

表 18 的 100K token 批量实测中，原生 FP32 和 BF16 的优化器状态分别占 0.746、0.373 GiB，单步分别 3.888、3.862 秒；原生 BF16 加重置为 3.859 秒。模拟随机舍入和重置为 4.068 秒。这里量的是优化器状态，模型权重、激活、量化元数据和框架开销另计。FP8、FP4 的仿真效果需要在具体原生内核和硬件上重新测量。

## 基础材料

条件传输与耦合的基础见 [Computational Optimal Transport](https://optimaltransport.github.io/book/)。
优化器动量和偏差修正见 [Adam](https://arxiv.org/abs/1412.6980)，解耦衰减见 [AdamW](https://arxiv.org/abs/1711.05101)。
图源、程序与引用快照见 [来源清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-19/assets/SOURCES.md)。逐页检查见 [PDF 检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-19/assets/QA.md)。
