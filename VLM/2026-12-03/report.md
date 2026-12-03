# VLM 论文精读｜2026-12-03

本期 5 篇。核验窗口为 2026-11-03 至 2026-12-03，按 arXiv 首发日期筛选。训练方法以 3B–9B 视觉语言模型为主，部分对照使用更大模型。本期由 macOS 本机补位。

## 论文速读

### 1. RAVO｜老师拿到清晰裁图，也要答得够可靠

同一个小模型分别读清晰裁图、全图和遮挡裁图，各答几次。只有清晰图最有帮助、全图居中，才让学生跟着清晰图老师学。老师越可靠，监督分量越大。

清晰图一支也靠实际答题练习；全图学生始终能从自己的正误中学习。这样遇到裁图遮住线索或老师猜错时，仍有训练信号。[读精读](#paper-ravo)

### 2. TAR｜答对以后再问，刚才的搜索究竟有没有帮忙

模型搜完并作答，训练时把原回答固定下来打两遍分。一遍看全部搜索历史，另一遍只看原问题和图。如果删历史后它还很容易写出同一个答案，这次搜索可能可省。

只对答对且依赖较低的搜索扣分。9B 对照里，搜索率从接近每题都搜降到约八成，准确率几乎一样。上线时照常回答，不再打两遍分。[读精读](#paper-tar)

### 3. TRoD｜同一视频正放倒放，教模型分清动作方向

有些模型看见桌子和杯子就会说「放下」，即使倒放后其实是「拿起」。训练时保留同一组画面，只把顺序反过来，对比老师在两种顺序下对各词的偏好。

两遍都支持的对象和背景继续保留；跟顺序一起变的词得到更强信号。原视频无需人工添动作方向标签。[读精读](#paper-trod)

### 4. TRIPO｜给偏好训练加一层容错

哪条回答更好的标注可能被弄反。作者先学一个小表，估计真实偏好可能怎样变成观测偏好，再减少模型强烈不认同的对比样本的更新幅度。

在 LLaVA-7B 的人为翻标签试验里，这招能减少噪声带来的幻觉。精读也会讲什么时候强烈不认同反而可能是模型自身的问题。[读精读](#paper-tripo)

### 5. δ-APO｜目标数据没答案，也能检查回答是否贴图

先用有答案的源域建两个参照库：与问题匹配的回答、看起来合理却配错图或问题的回答。目标域只给图和问题，模型给出几条候选答案。

奖励一部分看候选是否带来了目标域欠缺的正确答题习惯，另一部分看它是否贴合当前图。两种信号一起训练，适合分析拍摄条件或文字版式变化后的迁移。[读精读](#paper-delta)

## 技术精读

<a name="paper-ravo"></a>
### 1. RAVO｜以独立答题验证控制裁图指导

Weiye Zhu、Weifu Fu、Zekai Zhang 等，2026-12-01。以 Qwen3.5-4B 为主。Vision-OPD 式训练把更高清的局部区域给老师、全图给学生；但裁图有时裁掉全局线索，老师有时靠语言先验答题。RAVO 先问这道题的裁图指导值不值得学，再做学生生成前缀上的分布对齐。[原文 v1](https://arxiv.org/pdf/2612.00724v1) · [首发](https://arxiv.org/abs/2612.00724)

![RAVO 独立验证、门控和学生目标](assets/ravo-method.png)

图源：[RAVO v1，Figure 3，第 4 页](https://arxiv.org/pdf/2612.00724v1#page=4)。从左侧「独立采样→验答案」走到右侧排序门控，右上是同一个参数下的优图强化，下面还有全图学生分支。图里的正老师有两种身份：估计能力用当前学生快照，给逐词目标用平滑过的老师。

#### 三种视图，一道题三个成功率

输入 $`x=(I,q)`$ 是原图与问题。正视图 $`x^+`$ 替换成数据中与问题相关的区域，负视图 $`x^-`$ 从该区域随机遮一个矩形。三路均以同一份更新前策略 $`\pi_{\rm old}`$ 独立生成 $`G=8`$ 条，终答核对后每条给 $`R^{+}_i,R^{S}_i,R^{-}_i\in\{0,1\}`$。$`p_x,s_x,n_x`$ 是分别答对的比例。$`h_x`$ 为入选门，允许持平。

```math
(p_x,s_x,n_x)=\frac1G\sum_{i=1}^{G}(R_i^+,R_i^S,R_i^-),\qquad
h_x=\mathbf1[p_x\geq s_x\geq n_x]
```

前一个不等式检查学生有没有更强的可学目标；第二个检查破坏局部证据以后是否真更难。组内成功率从 0 到 1 一档差 1/8，抽样误差不小。随机遮挡也可能使图更易看。门是训练选择规则，不能当作严格因果鉴定。

两类原始权重分别 $`w_D=p_x`$（蒸馏）和 $`w_R=4s_x(1-s_x)`$（学生 RL）。后者是二值奖励方差的四倍：中间态最可能同时有好和坏的轨迹，组差异有用；全对或全错时，优势本身仍为零。实现分别在小批内做 $`\bar w=|\mathcal B|\,\mathrm{softmax}_{x\in\mathcal B}(w)`$ 并停止梯度。softmax 后零原权重可以变正，因此真正把蒸馏排除的是 $`h_x`$，学生无优势组靠其零优势禁用。教学例：三路 7/8、4/8、2/8，门通过、原蒸馏权重 .875、原 RL 权重 1。若负图为 5/8，门关闭，全图 RL 仍可做。

#### 三路损失与学生前缀蒸馏

令 $`S_t=\pi_\theta(\cdot\mid x,y_{\lt t})`$、$`T_t=\pi_\phi(\cdot\mid x^+,y_{\lt t})`$，前缀 $`y_{\lt t}`$ 来自全图学生。$`\theta`$ 是待更新模型，$`\phi`$ 是它的 EMA，更新率 .05，教师输出停止梯度。$`M_t=(S_t+T_t)/2`$。JSD 令学生和教师都向二者中点比较，目标不需要跟随教师自己生成的后续词。原文答题三路和分布这一路不要混作四个不同模型。

```math
\begin{aligned}
D_{\mathrm{JS}}(S_t,T_t)&=\tfrac12 D_{\mathrm{KL}}(S_t\Vert M_t)+\tfrac12 D_{\mathrm{KL}}(T_t\Vert M_t),\\
L_D&=\mathbb E_{x,i,t}[h_x\bar w_{D,x}D_{\mathrm{JS}}(S_t,T_t)],\\
L&=\lambda_T L_T+\lambda_D L_D+\lambda_R L_S,\qquad
\phi\leftarrow .95\phi+.05\theta .
\end{aligned}
```

$`L_T`$ 在优图输入按正确答案做 GRPO，$`L_S`$ 在原图输入按相同任务信号做加权 GRPO。每支利用新旧策略词概率比 $`\rho_t`$ 和该视图自己的组归一化优势 $`A`$，负损失为 $`-\min(\rho_t A,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A)`$，学生项再乘 $`\bar w_{R,x}`$。三路直接更新同一个 $`\theta`$，三个 $`\lambda`$ 默认都是 1。负视图的模型分布不做反向传播，也不作为对比 logits 项。实际蒸馏候选集 top 100，不能将其计算范围外推到全词表。[算法及训练配置](https://arxiv.org/pdf/2612.00724v1#page=12)

```text
for each question:
    sample 8 rollout answers per visual condition with same snapshot
    verify final answers and compute gate and raw weights
    score full-image student prefixes with ROI EMA teacher
renormalize weights across batch
update one model with ROI GRPO, gated JSD and full-image GRPO
update EMA teacher after the optimizer step
```

#### 实验、消融、算力和复现

![RAVO 六个 VQA 基准主表](assets/ravo-results.png)

图源：[RAVO v1，Table 1，第 5 页](https://arxiv.org/pdf/2612.00724v1#page=5)。先看下半同基座。4B 六项简单平均，基座 64.30，重跑 Vision-OPD 74.64、OPD-V 74.68、RAVO 76.30。ZoomBench 59.29/59.76→62.72，V* 为 91.10，中文 MME-RealWorld 69.27 未超过两条匹配蒸馏基线。上半跨模型表继承各报告条件。同口径复跑使用确定性匹配加 Qwen3.8-27B 裁判。

![RAVO 组件、排序门与学生 RL 消融](assets/ravo-ablate.png)

图源：[RAVO v1，Tables 2–4，第 7 页](https://arxiv.org/pdf/2612.00724v1#page=7)。这是四项平均，完整方法 79.33，无门 77.66，无优图强化 78.31，无自适应蒸馏权重 77.76。只要求老师优于学生得 77.21，加强到三者排序得 79.33。学生固定 RL 权重 0.2、1 得 75.44、76.52，自适应只用于拒绝题得 78.14。去掉学生 RL 虽降低平均，ZoomBench 反而为 64.26。

![RAVO 与 OPD-V 的每步用时](assets/ravo-cost.png)

图源：[RAVO v1，Figure 6，第 8 页](https://arxiv.org/pdf/2612.00724v1#page=8)。同硬件下 457.8→480.1 秒，+4.87%，只反映原文环境。6.2k Vision-OPD 样本、单节点四卡、1 epoch 共 130 步，批 48、学习率 $`2\times10^{-6}`$、热身 10、回答上限 1,024。图中全程约 17.3 小时对 16.5 小时。按四卡同时占用折算约 69 卡时，属于本文估算，未含标注或评测成本。区域框可用性和难题裁判错误会影响迁移，尤其缺标注或全局空间关系题。官方仓含数据准备和训练命令，链接 4B／9B 权重。本期核了 README 及 4B 启动脚本，未复跑训练。[作者代码](https://github.com/waynechu1021/RAVO) · [作者权重集合](https://huggingface.co/collections/waynechu/ravo) · [Vision-OPD](https://github.com/VisionOPD/Vision-OPD) · [OPD 入门](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-tar"></a>
### 2. TAR｜保留有证据收益的搜索

Yang Xu、Shaohang Wei 等，2026-11-30。基座 Qwen3.5-9B 与 35B-A3B，训练使用图像、问题和网页/以图搜索工具。普通 GRPO 只打终答分，容易习惯先搜一遍；统一按搜索次数扣分，又会阻碍真的需要检索的回答。TAR 用同一个答案、同一图文题两次打分，估计搜索轨迹支持是否足够。[原文 v1](https://arxiv.org/pdf/2611.40947v1) · [首发](https://arxiv.org/abs/2611.40947)

![TAR 同一答案在保留和去除搜索轨迹时的评分](assets/tar-method.png)

图源：[TAR v1，Figure 2，第 4 页](https://arxiv.org/pdf/2611.40947v1#page=4)。先看采到的整条互动，右侧分保留/擦除轨迹两支，尾答案相同。最下奖励回写同一轨迹。观察来自工具服务，强化损失只打助理生成 token。

#### 量搜索贡献、调奖励和更新策略

$`x`$ 是原题和图片，$`h_i`$ 是第 $`i`$ 条轨迹在最后一次回答前的推理、工具调用及返回，$`a_i`$ 是实际已写完的回答段。上下文 $`C^r=x\oplus h_i`$、$`C^c=x`$，反事实删除完整历史并重建位置，保留图片。冻结梯度的当前 actor $`\bar\pi`$ 评价固定 $`a_{ij}`$，$`L_i`$ 是词数。对数概率差先按词平均再映射到 0–1；$`b`$ 代表 real/CF。

```math
\ell_i^b=\frac1{L_i}\sum_{j=1}^{L_i}\log\bar\pi(a_{ij}\mid C^b,a_{i,\lt j}),\qquad
D_i=\mathrm{clip}\bigl(1-\exp[-(\ell_i^r-\ell_i^c)],0,1\bigr)
```

因为 $`\exp(\ell^c-\ell^r)=\mathrm{GM}_c/\mathrm{GM}_r`$，未截断的分数是「擦除后几何平均词概率相对减少比例」。这个打分只条件化在学生已写好的回答，保留实际措辞，可减少用真值参考文本代替的偏差。它删了工具输出也删了中间推理，因此量的是整个中间轨迹对该段写法的支持，不能据此归因到单次调用。

$`r_i\in\{0,1\}`$ 终答对不对，$`m_i=1`$ 代表有效搜索并可评分，$`[z]_+=\max(z,0)`$，$`\vartheta=.15`$、$`\beta=1`$ 为主设定。只有正确且搜索的轨迹会被扣。下式最后一项是 GRPO 优势；$`G`$ 是同问题的采样组，$`\varepsilon`$ 防止分母为零。

```math
\tilde r_i=r_i-\beta r_i m_i[\vartheta-D_i]_+,\qquad
\hat A_i=\frac{\tilde r_i-\mathrm{mean}_{G}\tilde r}
{\mathrm{std}_{G}\tilde r+\varepsilon}
```

教学算例：完整轨迹该回答几何平均概率 .40，删轨迹后 .36，$`D=.10`$，正确仅得 .95。另条 .40→.28，对应 $`D=.30`$，得满分 1；直接答对也得 1，答错得 0。在全组只有搜才会答对的题上，即便低分正确的下界仍为 .85，高于失败。GRPO 裁剪逐 token 新旧概率比，用 $`\hat A_i`$ 训练整条生成轨迹，并带参考 KL。若某组全答对且只有统一成本差，组中心化后的奖励与组标准差都近似同比缩放，单纯把全组罚系数调小，归一化优势可能基本没变。因此改变罚谁比只调系数更直接。默认 PPO clip .2、KL 系数 .001，另报告不把重复搜索段计为额外正奖励。

```text
sample multiple live search/direct trajectories for each question
grade every final answer
for each correct trajectory with an eligible tool response:
    teacher-force its final segment on full and erased contexts
    subtract the support-deficit penalty
standardize modified rewards within the group
run GRPO with generation-only masks
```

#### 数据、计算和结果

SFT 由 Qwen3.5-397B-A17B 生成 InfoSeek 与 LiveVQA 15,802 条，三轮训练取第二轮作 RL 起点。学习率 $`10^{-5}`$、batch 64、视觉编码器冻结。RL 4,856 条 FVQA，50 步，每步 512 题×8 轨迹、PPO mini-batch 128、学习率 $`2\times10^{-6}`$，需对合格完成增加两路无梯度打分。推理复用政策本身，上限两轮搜索加最终回答，没有额外评分调用。原文没有可核实的总 GPU 小时、预算折现和整链路时延测算。[训练附录](https://arxiv.org/pdf/2611.40947v1#page=18)

![TAR 的准确率、搜索率和轮数主表](assets/tar-results.png)

图源：[TAR v1，Table 1，第 8 页](https://arxiv.org/pdf/2611.40947v1#page=8)。同一评测 4,236 例，GPT-5.5 裁判，平均按样本量加权。9B 从普通 GRPO 53.28 准确率、98.70 搜索率变为 53.23、78.97，少搜索 19.73 个百分点；35B-A3B 为 55.22/95.54→55.62/75.92。9B 的 MMSearch 40.63→41.78，搜索率 99.26→77.29；少搜集中在提示已经给候选或网页内容的子任务。直接成本罚可更低搜索率，默认强度下常牺牲更多准确率。MMSearch-R1 等用同一骨干和工具环境重训，应看对应行。

![TAR 不搜索子集的配对对照](assets/tar-omit.png)

图源：[TAR v1，Table 2，第 10 页](https://arxiv.org/pdf/2611.40947v1#page=10)。每行挑「普通 GRPO 搜而本法不搜」的题，TAR 的 9B 子集 836 题，分母总样本 4,236。每种方法自己的子集不同，可行内看损益，不能拿两行的柱长直接定优劣。柱从 20% 起。

![TAR 9B 的惩罚系数敏感性](assets/tar-sweep.png)

图源：[TAR v1，Figure 4，第 11 页](https://arxiv.org/pdf/2611.40947v1#page=11)。逐列看三个数据集，左为准确率、右为搜索率。惩罚强度调节取舍，有实时知识需求的 DynVQA 仍高搜索。图里搜索率是「至少搜一次」的样本比例，和检索 API 次数、页面加载费用是不同量。内在评分也可能高估照抄或低估改变写法后仍正确的轨迹。原文提供伪代码、评测提示及工具条件，本期未核到公开 TAR 专用训练代码或独立作者博客。[veRL 基础](https://verl.readthedocs.io/en/latest/) · [GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-trod"></a>
### 3. TRoD｜只放大随时间反转的生成信号

Samyak Jha、Harshvardhan Saini、Junho Kim 和 James M. Rehg，2026-12-01。作者发现线性探针能从 Qwen2.5-VL-7B 的中间表示读出时间方向，本身的输出头却较弱。训练想把方向写进「拿起／放下」之类的词，同时保留杯子、桌面等与方向无关的信息。反放同一批帧构成自监督反事实。[原文 v1](https://arxiv.org/pdf/2612.01875v1) · [首发](https://arxiv.org/abs/2612.01875)

![基座隐藏状态与原输出头的时序辨识](assets/trod-probe.png)

图源：[TRoD v1，Figure 2，第 2 页](https://arxiv.org/pdf/2612.01875v1#page=2)。横轴是层号，读两条曲线时留意一个头另训、另一头是模型原读出。538 个 RTime 训练片段用于探针，396 个测试片段及其倒放用于图中诊断，随机准确率 50%。可线性读出不等于模型当前用过该表示。

![TRoD 并行处理正放和倒放的学生轨迹](assets/trod-method.png)

图源：[TRoD v1，Figure 3，第 4 页](https://arxiv.org/pdf/2612.01875v1#page=4)。两条学生轨迹各有自己的生成前缀；同一个前缀同时给老师看正和反。蓝色相吸与橙色相斥分别对应该轨迹正确顺序、相反顺序；反放也有独立学生轨迹。

#### 损失把共同信息留住，让方向词更易翻转

$`V=(v_1,\ldots,v_n)`$，$`R(V)=(v_n,\ldots,v_1)`$。给题 $`q`$，学生分别在两种画面采新答案 $`y,\tilde y`$，每次只用自己看到的顺序。对正放轨迹任一步的固定 $`y_{\lt t}`$，$`s`$ 是当前学生在正放的全词表分布，$`T_+`$ 是冻结老师看正放时的分布，$`T_-`$ 是同老师看倒放的分布。反放轨迹交换正负角色。$`D_{\mathrm{KL}}(s\Vert T)=\sum_w s(w)\log[s(w)/T(w)]`$。

```math
\ell(s)=D_{\mathrm{KL}}(s\Vert T_+)-\lambda D_{\mathrm{KL}}(s\Vert T_-),\qquad 0\leq\lambda\lt1
```

对每条回答的词平均，再平均正、反两支。$`\lambda=.5`$ 为默认。没有人定方向标签、外部奖励或新视觉编码器。老师是学生初始模型的冻结副本，也可来自先前的 SFT 或 ArrowRL；对两种上下文只重算老师当前词分布，避免直接拿另一个回答做负监督。

原文理论局限在固定前缀，假设教师对每词有非零概率且两方向分布能独立选择。展开两项，$`\sum s\log s`$ 的系数为 $`1-\lambda`$，而两边老师的对数项分别乘 1 和 $`-\lambda`$。用归一约束求最小，可得到下式。$`f_{\rm inv}=(\log T_++\log T_-)/2`$ 是共同部分，$`f_{\rm dir}=(\log T_+-\log T_-)/2`$ 是方向部分，$`C`$ 是归一常数。

```math
\log s^\star(w)=f_{\rm inv}(w)+
\frac{1+\lambda}{1-\lambda}f_{\rm dir}(w)+C
```

教学算例：仅比较「拿起／放下」。正放老师给拿起 .7、倒放给拿起 .4，正放拿起的最优比值 $`.7^2/.4=1.225`$，放下 $`.3^2/.6=.15`$，归一后拿起约 .891。同向共同信息如果两个老师完全一致，最优值保持老师分布。默认 $`\lambda=.5`$ 把方向分量放大三倍；如果倒放产生违背常识的画面且老师方向判断相反，也会放大偏差。小损失理论不保证共享参数的真实模型能达到这个最小值。

```text
sample 16 frames and construct the exact reversed frame sequence
for view in forward and reverse:
    sample current student response for view
    at each generated prefix:
        compute student logits and frozen teacher logits on both views
        minimize same-view reverse KL minus 0.5 * other-view reverse KL
average tokens within sequence, then average both rollouts
```

#### 训练、基线和能力边界

作者重构 ArrowRL 数据混合，来自 UCF101、LLaVA-Video-178K 与 RTime，共 24,204 项，去掉评测视频，蒸馏不读标签。四张 RTX PRO 6000 Blackwell、约 18 小时 1,512 步，折约 72 GPU 小时。训练 16 组视频×两种播放顺序每步，冻结视觉编码器，训练语言解码器。8-bit AdamW、学习率 $`10^{-6}`$、余弦与 3% 热身、16 帧等距取样，模型生成温度 1/top-p .95。Qwen3.5 关思考模式，报告口径相应受限。[训练配置](https://arxiv.org/pdf/2612.01875v1#page=14)

![TRoD 五个模型的主指标](assets/trod-results.png)

图源：[TRoD v1，Table 1，第 6 页](https://arxiv.org/pdf/2612.01875v1#page=6)。每两行是相同起点与该起点作教师的训练模型。Qwen2.5-VL-7B 八项平均 47.8→51.7，AoT-VQA 48.9→56.0；Qwen3.5-9B 56.9→59.7。ArrowRL 52.1→54.5，另有一项 Vinoground Video 40.0→39.4，读平均时要看列。用同 7B 的重训练比较，SFT 49.9、CRPO 45.6、Temple 48.4、TC-GRPO 43.7；SFT 接 TRoD 52.5。[同骨干表](https://arxiv.org/pdf/2612.01875v1#page=7)

![拉近、推远与训练倒放轨迹的消融](assets/trod-ablate.png)

图源：[TRoD v1，Table 3，第 8 页](https://arxiv.org/pdf/2612.01875v1#page=8)。用 SFT 老师时，仅拉近 50.1，加推远但只生成正放轨迹 51.8，两方向都生成 52.5。等数据和步数，不代表每步实际教师 FLOPs 一致。附表通用视频的分数基本维持。600 步扫参的 $`\lambda=.9`$ 时序得分 52.3 高于 .5 的 51.0，但采样困惑度 11.02 对 7.03，且输出语言混杂变多。对于时间对称视频两个老师本来接近，增益信号小；不可逆动作的倒放还会触发语言先验。未核到官方代码或作者教程，原文训练表足以搭最小实验。可以先把正反帧打哈希检验镜像，并用不同提示测试流畅性。[方向权重消融](https://arxiv.org/pdf/2612.01875v1#page=13) · [lmms-eval 评测](https://github.com/EvolvingLMMs-Lab/lmms-eval) · [OPD 入门](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-tripo"></a>
### 4. TRIPO｜在 DPO 和真实偏好之间显式建一个噪声层

Faizul Rakib Sayem、Shahana Ibrahim，2026-11-30（arXiv v1 UTC，编号为 2612）。LLaVA-v1.5-7B 从 RLAIF-V 图像问题偏好对继续训。图文问答的偏好源可能把更会说的错答选作优，或在边界图像上不一致。TRIPO 一步估计怎么翻，另一步防止对噪声表过度自信。[原文 v1](https://arxiv.org/pdf/2612.00564v1) · [首发](https://arxiv.org/abs/2612.00564)

![TRIPO 关于视觉偏好噪声的论文示意](assets/tripo-method.png)

图源：[TRIPO v1，Figure 1，第 1 页](https://arxiv.org/pdf/2612.00564v1#page=1)。左边是标注人对详尽度的合理差异，右边是苹果和香蕉的事实误判。两种情况都能影响偏好标签，图片无法由简单翻转通道完整描述。论文没有单独的训练架构图，具体更新见下式与伪代码。

#### 从参考相对偏好到带噪概率

令 $`x=(I,q)`$，$`y_1,y_2`$ 为两条回答。$`r_\theta(x,y)=\beta\log[\pi_\theta(y\mid x)/\pi_{\rm ref}(y\mid x)]`$ 是相对原策略的隐式奖励（共同偏置在作差时抵消）。$`\delta=r_\theta(x,y_1)-r_\theta(x,y_2)`$，$`p=\sigma(\delta)`$ 是 $`y_1`$ 真实获胜的模型概率，其中 $`\sigma(z)=1/(1+e^{-z})`$。特征和答案仍来自 VLM，只变优化对偏好标签的处理。用列随机矩阵 $`T_{ab}=P(\tilde s=a\mid s=b)`$；$`s`$ 表示真实胜者、$`\tilde s`$ 是观测标签。这沿原文式 (5)、(8) 的列索引，避免文字中条件方向写反。

```math
\mathbf p=(1-p,p)^\top,\qquad \mathbf g=T\mathbf p,\qquad g_i=\mathbf g_{\tilde s_i}
```

$`g_i`$ 是样本 $`i`$ 上观测到的标签概率，两个真实偏好通过全概率公式边缘化。初始化 $`T`$ 的对角 .7、非对角 .3，并与 VLM 一起优化。若模型认为第一答赢的真实概率 .1，观测标签却说它赢，在初始噪声下 $`g_i=.7(.1)+.3(.9)=.34`$。直接对带噪标签做 DPO 会按 .1 计算惩罚；校正后用 .34 匹配观测。

#### GCE 与下权，什么时候可能该信标注

令 $`m_i=(2\tilde s_i-1)\delta_i/\beta`$，符号表示是否和观测偏好一致，$`\alpha`$ 调节斜率。$`\gamma_i`$ 越大越弱化低概率标注，在求梯度时当常数。$`\ell_{\rm TM}=-\log g_i`$ 是只做转移矩阵校正的损失。

```math
\gamma_i=1-\sigma(\alpha m_i),\qquad
\ell_i=\frac{1-g_i^{\gamma_i}}{\gamma_i},\qquad
\nabla_\theta\ell_i=g_i^{\gamma_i}\nabla_\theta(-\log g_i)
```

推导：$`\partial\ell/\partial g=-g^{\gamma-1}`$，而负对数的导数为 $`-1/g`$，两者相差 $`g^\gamma`$；由 $`g^\gamma=\exp(\gamma\log g)`$ 在 $`\gamma=0`$ 展开可得负对数极限。上例若 $`\gamma=.8`$，梯度约是校正负对数的 .42 倍。明确正确但模型一开始不信的罕见现象，也可能被当成噪声下权，因此不能把模型置信当作审核标签。常数噪声矩阵加自适应权重缓解错配，单靠观测偏好不能唯一辨识真实排序与噪声来源。

```text
construct image prompt, two responses and observed winner
score both responses with actor and frozen reference
obtain clean DPO probability, multiply by column-stochastic T
compute disagreement-adapted robustness exponent and detach it
optimize policy and T using generalized cross-entropy
```

#### 噪声实验和幻觉／覆盖取舍

7B 主实验使用 LLaVA-v1.5、RLAIF-V 一轮，batch 4，策略学习率 $`5\times10^{-7}`$，噪声矩阵 $`10^{-3}`$，$`\beta=.1`$；附录还测 LLaVA-13B。对 10%–50% 人为随机翻转，也以参考模型低间隔为主加入实例相关翻转。Clean 是使用原标签，无额外注入，不能保证每条已被核成无噪。无 rollout、外部奖励模型或在线 RL。作者未提供可验证的训练 GPU 型号、墙钟或独立仓库。

![TRIPO 对称翻标签的稳健性](assets/tripo-results.png)

图源：[TRIPO v1，Table 2，第 5 页](https://arxiv.org/pdf/2612.00564v1#page=5)。Object HalBench 句级 CHAIR 越低越好。30% 翻转时标准 DPO 44.2、GCE-DPO 12.9、TRIPO 9.3；干净标签分别 25.3、9.8、7.6。仅加转移矩阵的 TM-DPO 在 30% 翻转时为 41.8，说明只有显式校正还不足。AMBER 同时看覆盖率，30% 时 43.1 低于标准 DPO 48.7。MMHal 50% 噪声下答复分数 2.69 略低于 GCE-DPO 的 2.70；别只摘幻觉率排名。

![TRIPO 训练过程中的偏好间隔和幻觉变化](assets/tripo-train.png)

图源：[TRIPO v1，Figure 2，第 7 页](https://arxiv.org/pdf/2612.00564v1#page=7)。训练负对数低可能来自拟合错标签，因此看同数据下间隔变化和外部幻觉指标。比较要匹配头部和尾部输出，不能仅看平均间隔。

![TRIPO 的实例相关偏好噪声对照](assets/tripo-instance.png)

图源：[TRIPO v1，Table 4，第 13 页](https://arxiv.org/pdf/2612.00564v1#page=13)。低参考间隔的样本更可能被翻，比均匀翻转更接近模糊标注的一个模型，仍是人工控制的机制。报告区分视觉事实覆盖和不乱编，拒答或写得更短会改善某些幻觉分数。复现可以先锁同一拆分、加入已知翻转的少量留出题，比较 DPO、只用矩阵、只用 GCE 和全法，再审标注人之间的一致性。[DPO 官方文档](https://huggingface.co/docs/trl/en/dpo_trainer) · [RLAIF-V 官方项目](https://github.com/RLHF-V/RLAIF-V)

<a name="paper-delta"></a>
### 5. δ-APO｜在无标注目标域用 MMD 构造两种反馈

Thanh-Dat Truong、Huu-Thien Tran 等，2026-12-01。Qwen2.5-VL-3B、Qwen3-VL-4B/8B 进行无监督域适应。源域有图、题、答案，目标域只有图和题。目标响应可长可短，分类任务上的标签分布对齐难直接用。作者把「已有正确行为迁到新域」和「回答具体匹配这道题」分开估计。[原文 v1](https://arxiv.org/pdf/2612.02008v1) · [首发](https://arxiv.org/abs/2612.02008)

![δ-APO 的源域库、目标候选、冻结编码和双奖励](assets/delta-method.png)

图源：[δ-APO v1，Figure 2，第 4 页](https://arxiv.org/pdf/2612.02008v1#page=4)。原图左上是源正确／错误关系库，左下 SFT 仍使用有标签源域。中间同一个冻结参考编码行为。右侧双奖励更新目标域策略；训练没有读取目标答案。

#### 把变长回答变成两类核特征

先在源上监督得到一个冻结的参考编码器，做 teacher forcing 提取固定解码层。$`\bar h_x`$ 和 $`\bar h_y`$ 是输入、响应 token 状态的均值，响应状态已条件化图和题。$`B_D=\mathrm{Norm}(\bar h_y)`$ 表示要迁移的答题行为。$`B_C=\mathrm{Norm}([\bar h_x;\bar h_y;\bar h_x\odot\bar h_y;|\bar h_x-\bar h_y|])`$ 表示贴图兼容性，$`\odot`$ 是逐元素乘积，方括号并列为拼接，$`\mathrm{Norm}`$ 是 L2 归一。源不兼容库用其他题答案代入当前图与问题，或找相似题、不同答案的配对，排除等价于真值的答案并尽量匹配答案类型和长度。目标缓存与本次更新组独立采样。

核函数 $`k(u,z)=\langle\phi(u),\phi(z)\rangle`$ 衡量两个行为向量相似度。论文以 RBF 为主，由源校准带宽。$`\phi`$ 是隐式特征，$`\mu=\mathbb E[\phi(z)]`$ 是分布的核均值，MMD 平方是两个核均值的距离平方。$`+,-`$ 表示正确与不兼容的源，$`t`$ 是当前目标。分别在 D 和 C 两个空间计算。

```math
D_D=\|\mu_{D,t}-\mu_{D,+}\|^2,\qquad
D_C=\|\mu_{C,t}-\mu_{C,+}\|^2-\|\mu_{C,t}-\mu_{C,-}\|^2
```

$`D_D`$ 衡量源正确行为仍缺多少，$`D_C`$ 衡量目标与正确搭配相比，是否更靠近错误搭配。将第二个式子展开，两项的目标平方范数恰好消掉，剩下 $`-2\langle\mu_{C,+}-\mu_{C,-},\mu_{C,t}\rangle`$ 加只依赖源的常数。对 $`-\tfrac12 D_D`$ 求关于目标均值的导数得到 $`\mu_{D,+}-\mu_{D,t}`$，对 $`-\tfrac12 D_C`$ 得 $`\mu_{C,+}-\mu_{C,-}`$。将候选 $`z`$ 的 $`\phi`$ 投影到各自方向，就得到两个可用的标量奖励。样本实现等价于以下平均核相似度差。

```math
\begin{aligned}
r_D(z)&=\mathbb E_{u\sim D,+}k_D(u,z)-\mathbb E_{u\sim D,t}k_D(u,z),\\
r_C(z)&=\mathbb E_{u\sim C,+}k_C(u,z)-\mathbb E_{u\sim C,-}k_C(u,z).
\end{aligned}
```

教学算例：候选 A 和 B 都与源正确行为相似 .70。目标已生成的历史行为与 A 相似 .65、B 仅 .30，于是 $`r_D`$ 为 .05、.40。若兼容性特征下 A/B 对正、负库相似度分别 .6/.2 和 .4/.7，$`r_C`$ 是 .40、−.30。等权合计 A=.45、B=.10。域差会喜欢少见但像源的 B，贴图奖励可以拉回判断。真实算法向量是分开的，可能受冻结编码器的跨域缺陷影响。

#### 源监督加目标 GRPO，理论成立的条件

固定每一轮缓存，给目标问题采 $`K=8`$ 条回答，对 $`r=\lambda_D r_D+\lambda_C r_C`$ 做组归一化。$`G(\theta)`$ 是带裁剪概率比、参考 KL 的 GRPO 代理目标，论文最终最小化 $`L_{\rm SFT}-\eta G(\theta)`$，$`L_{\rm SFT}`$ 为源真值响应的交叉熵。$`\lambda_D,\lambda_C,\eta`$ 默认均 1，$`\beta=.01`$ 参考 KL、裁剪宽度 .2。域梯度理论用期望的固定特征、精确分布和冻结奖励处的一阶梯度，实际有限缓存、标准差缩放和 clipping 会改变更新。原文中同组均值中心化、独立采样且奖励与组独立时，期望梯度缩放 $`(K-1)/K`$；不能直接推广到带随机组标准差的实际优化。目标风险界还要求表示在域间保留任务损失，源目标答案概念或正确规则不同会破坏假设。[理论条件](https://arxiv.org/pdf/2612.02008v1#page=6)

```text
source_sft initialize actor and freeze a feature reference
build positive banks and a mismatched-pair compatibility bank
at each training round:
    sample independent target inputs to refresh its behavior bank
    for each unlabeled target input sample K=8 responses
    embed candidates, compute both differences of kernel means
    combine the rewards and normalize within each prompt
    update adapters with clipped target GRPO and labeled source SFT
```

#### 数据协议和实验

![δ-APO 三个基座和八种域偏移主表](assets/delta-results.png)

图源：[δ-APO v1，Table 1，第 8 页](https://arxiv.org/pdf/2612.02008v1#page=8)。左三列自然图到视障者拍照、书封 OCR 到场景文本、场景文本到文件。右五列每次留一个领域作无标注目标，其他四领域提供答案。4B 的 VizWiz 68.77 对同基座最强对照自训练 64.46；TextVQA 73.08 对熵最小化 68.86。DocVQA 4B 94.09 属于 dev-only，8B 95.51 对原基座 92.99。三基座均比较 pretrain、源 SFT、自训练、熵最小化、直接特征 MMD 和对抗对齐，比较资格依赖是否统一使用目标输入。

![δ-APO 单奖励与双奖励](assets/delta-ablate.png)

图源：[δ-APO v1，Table 2，第 8 页](https://arxiv.org/pdf/2612.02008v1#page=8)。4B 三任务中，域奖励单用 67.38/71.00/91.82，兼容性单用 65.44/69.75/90.53，两者合计 68.77/73.08/94.09。源上常见行为和对当前图的兼容性各有增量。

![δ-APO 核函数和组采样数量消融](assets/delta-groups.png)

图源：[δ-APO v1，Tables 4–5，第 8 页](https://arxiv.org/pdf/2612.02008v1#page=8)。VizWiz 上线性核 67.49、Gaussian RBF 68.77；采样 2/4/8/16 时对应 65.66/67.00/68.77/68.96。加倍候选的边际收益有限。源正确、源错误与对照库报告大小 512，LoRA rank 32、AdamW 学习率 $`2\times10^{-5}`$、有效 batch 192、12 张 NVIDIA L40S。未披露统一整体 GPU 时数。复现首轮可用 VizWiz 20,523 条无答案训练问题、8,000 测试问题，OCR hints 确保从 TextVQA 目标输入中移除。Table 8 还给其他拆分，DocVQA dev-only 需保留标签隔离。域内负例若偏成「答案太短」等捷径，第二信号可能加剧偏差。论文自带项目页指针，核验时页面未读到，没有独立训练仓或适配器能确认。[算法与拆分](https://arxiv.org/pdf/2612.02008v1#page=13) · [论文给出的项目页](https://uark-cviu.github.io/projects/DAPO) · [LoRA 基础](https://huggingface.co/docs/peft/en/conceptual_guides/lora) · [MMD 原论文](https://www.jmlr.org/papers/v13/gretton12a.html)

## 按训练瓶颈选精读

| 当前问题 | 精读 | 建议先看哪项对照 |
| --- | --- | --- |
| 优图老师有时会答错或忽略全局 | [RAVO](#paper-ravo) | 三种视图的排序门和去门消融 |
| 搜索调用太多，但有些题确实要搜 | [TAR](#paper-tar) | 同工具 GRPO 与配对省搜子集 |
| 正倒放写成同一动作 | [TRoD](#paper-trod) | 推拉两项的导出以及同数据匹配消融 |
| 偏好标签夹杂错误 | [TRIPO](#paper-tripo) | DPO、GCE 与完整方法在等噪声下的幻觉／覆盖 |
| 目标域没真值答案 | [δ-APO](#paper-delta) | 两种核奖励各自与合并 |

图表均从列明版本的原 PDF 裁录，原编号、物理页码和校验见 [图源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-03/assets/SOURCES.md)。结果为论文报告，教学计算单列。未复跑原文训练。
