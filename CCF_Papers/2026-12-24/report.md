# CCF-A/B 年度论文精读 · 2026-12-24

## 快速导读

**DTO-KD｜学生该听老师，还是该听标准答案？** 两套监督有时要求模型朝相反方向调整，固定权重也容易让强信号压过弱信号。作者先分别计算任务与模仿教师给出的更新方向，再在两条方向之间找出兼顾双方的一步。为了减少计算，还用连续两次更新后的损失变化近似调整权重。[查看精读](#user-content-paper-dto)

**TD-JEPA｜只看过去的行动记录，学会接新任务。** 记录里没有任务得分，单步预测又容易忽略一串动作后的影响。训练时，一套编码保留当前状态，另一套概括未来任务要用的特征；模型从单步记录和自己的后续预测学习长期结果。拿到新任务时，把目标转换成这些特征的权重，就能调用事先学好的策略。[查看精读](#user-content-paper-td)

**ExDM｜让智能体在没有分数的迷宫里主动找新路。** 作者用扩散模型记住已经获取的状态，对模型难以解释的位置给更多探索奖励。同时让轻量策略负责走路，避免每步都反复去噪。遇到真正的任务后，再从先前学到的动作分布出发，偏向能拿高分的动作并限制偏离幅度。[查看精读](#user-content-paper-ex)

**LET｜让训练好的小模型在大模型起步时搭把手。** 作者先把小模型末层和大模型浅层的表示对到同一宽度，让浅层学习小模型已有的规律。同时，大模型继续练习预测下一个词。随着训练推进，老师的影响逐步减弱，最后由大模型自行学习。[查看精读](#user-content-paper-let)

**DearICL｜给每道题找一组示例，减少试错调用。** 示例单独有用，放在一起可能重复。作者先把每组示例当成一个候选，优先试入围边缘、胜负还不确定的组合，用实际答题结果训练一个轻量排序器。遇到新问题时，排序器直接选组合，省去逐组调用大模型比较的开销。[查看精读](#user-content-paper-dear)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [DTO-KD: Dynamic Trade-off Optimization for Effective Knowledge Distillation](#user-content-paper-dto) | A · Oral | 2026-02-06（会议页面） | 7 |
| [TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning](#user-content-paper-td) | A · Oral | 2025-10-01（arXiv v1） | 51 |
| [Exploratory Diffusion Model for Unsupervised Reinforcement Learning](#user-content-paper-ex) | A · Oral | 2025-02-11（arXiv v1） | 9 |
| [Late-to-Early Training: LET LLMs Learn Earlier, So Faster and Better](#user-content-paper-let) | A · Poster | 2026-02-05（arXiv v1） | 3 |
| [Data Efficient Sample Selection for In-Context Learning](#user-content-paper-dear) | B · Poster | 2026-09-06（arXiv v1） | 0 |

本期按 2026 年主会录用统计，4 篇 CCF-A、1 篇 CCF-B，3 oral、2 poster。口头报告同时安排配套海报的论文按 oral 计一次。引用为北京时间当日 OpenAlex 快照，两篇控制任务论文的引用量只作同类比较参考。DTO-KD 的日期为最早核验到的官方议程页面日期，初稿公开日尚待确认。[CCF 第七版](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 口头议程](https://iclr.cc/virtual/2026/events/oral) · [ICLR 海报议程](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 议程](https://2026.emnlp.org/program/)

<a name="paper-dto"></a>
<a name="user-content-paper-dto"></a>
## 1. DTO-KD: Dynamic Trade-off Optimization for Effective Knowledge Distillation

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e546ce4230c15bc422a500bb47b341ea-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10009598) · [正式补充材料](https://proceedings.iclr.cc/paper_files/paper/2026/file/e546ce4230c15bc422a500bb47b341ea-Supplemental-Conference.pdf)

**问题。** 知识蒸馏要求学生同时降低任务损失和模仿教师的损失。前者来自分类或定位监督，后者来自教师输出或多尺度特征对齐。梯度内积为负表示两条目标各自的下降方向有冲突，范数差距大则固定加权容易让较大的梯度占主导。论文在 ImageNet-1K、CIFAR-100 和 COCO 验证，适合借鉴多目标优化思路。语言模型场景未在本文实验。

**推导。** 学生参数为 $`\theta`$，对正的蒸馏损失与任务损失取对数梯度 $`u=\nabla_\theta\log L_{\mathrm{dist}}`$、$`v=\nabla_\theta\log L_{\mathrm{task}}`$。小步更新 $`-\eta g`$ 时，损失相对下降率一阶近似为 $`\eta u^\top g`$ 和 $`\eta v^\top g`$。原文用最差相对下降率和步长惩罚写目标，对偶等价于寻找两个对数梯度之间离原点最近的一点。令 $`g=\pi u+(1-\pi)v`$，对半平方范数求导得到 $`(u-v)^\top(v+\pi(u-v))=0`$。式 (11) 给出直线上的解。若要求 $`\pi\in[0,1]`$，本文补充边界投影。

```math
\pi^*=\mathrm{clip}\left(
\frac{v^\top v-u^\top v}{\|u-v\|_2^2},0,1\right),
\qquad g^*=\pi^*u+(1-\pi^*)v.
```

若 $`u=v`$，任意权重等价。本文手算，$`u=(2,0)`$、$`v=(-1,2)`$，得 $`\pi^*=7/13`$、$`g^*=(8/13,12/13)`$。和两原梯度内积均为 $`16/13`$，小步朝 $`-g^*`$ 走，两者一阶改善相同。反向共线时近点可能为零。该推导说明的是局部、归一化的一阶更新，有限步和摊销实现应按各自设置检验。

![DTO-KD 论文图 2](assets/dto-fig2.png)

图 1 · 图 2，正式 PDF 物理第 4 页。左看检测教师、学生及多尺度投影，右看两损失及折中更新方向。下方箭头用于说明梯度取舍。

```text
冻结教师，同一批图像经教师和学生前向
算学生任务损失、蒸馏损失及可选投影
精确模式求两对数梯度和混合权重，再更新学生
摊销模式合并反传，用相邻损失估计更新权重后归一化
部署只运行学生
```

分类教师 RegNetY-160 有 ImageNet-21K 预训练，学生 DeiT-Tiny/Small，后者 22M 参数。检测教师 ViDT-Base，学生 Nano、Tiny、Small；同类增广沿用相应基线。分类常规 300 epoch，检测表列 50 epoch，论文用 4 张 H100。精确解需两次反传。作者报告摊销方法在 240 epoch 达到某基线 300 epoch 的结果，这个对照口径是训练轮数。总步数、绝对用时、峰值显存、GPU-hours 和费用未披露。未找到可审阅的官方实现，流程核对依据正式算法 1 和单独发布的证明。

![DTO-KD 论文表 3](assets/dto-table3.png)

图 2 · 表 3，正式 PDF 物理第 9 页。把 COCO 50 epoch 的同容量模型横比，Nano AP 43.7、VkD Nano 43.0；Tiny 为 47.4、46.9。表 4 从 Nano 的 41.0 AP 出发，仅加投影 41.8，仅加优化 43.1，两者合用 43.6，再加梯度裁剪 43.7。ImageNet DeiT-Small 83.1 对同规模 VkD 82.3，注意教师预训练及个别基线用 1,000 epoch。真实数据依赖、两目标扩展及摊销与精确模式的时间差值得单独复核。[基础：PyTorch 蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)

<a name="paper-td"></a>
<a name="user-content-paper-td"></a>
## 2. TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d158f054ff0cb83397367234899db07-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10009367) · [作者代码](https://github.com/facebookresearch/td_jepa)

**直觉。** 若想知道一个按钮对未来有何影响，只预测下一帧常常不够。TD-JEPA 利用离线转移 $`(s,a,s')`$，即当前状态、采取的动作及下一状态，不需要采集时的目标奖励。状态编码 $`\phi`$ 保留做控制决策需要的信息，任务编码 $`\psi`$ 定义将来能表达的奖励。给定任务向量 $`z`$，策略 $`\pi_z`$ 产生下一动作 $`a'`$。预测器 $`T_\phi`$ 要预测沿该策略积累的未来任务特征。交换两编码角色，用另一预测器反向监督两套表示，但两个目标都从当前走向未来。

**从展开到训练目标。** 将从下一时刻开始的折扣和拆成第一项加后续项，得 TD 目标。上标负号是停止直接反传、慢速更新的目标网络，$`\gamma`$ 是远期折扣。对预测与该目标取平方误差，同时用正交性约束抑制编码塌缩。策略采样和估值依赖当前任务向量，训练转移可由其他策略收集。给新奖励 $`r`$ 时，在少量带奖励状态上拟合 $`z_r`$ 使 $`r(s)\approx\psi(s)^\top z_r`$，随即使用策略。

```math
\begin{aligned}
y&=\psi^-(s')+\gamma T_\phi^-(\phi^-(s'),a',z),
    \qquad a'\sim\pi_z(\cdot\mid s'),\\
L_\phi&=\mathbb E\!\left[\|T_\phi(\phi(s),a,z)-y\|_2^2\right],\\
Q_r^{\pi_z}(s,a)&\approx T_\phi(\phi(s),a,z)^\top z_r .
\end{aligned}
```

最后一式由折扣求和及期望的线性性得到。本文手算，若两维的下一状态特征为 $`(1,0)`$、后续预测 $`(0.5,1)`$，取 $`\gamma=0.9`$ 得目标 $`(1.45,0.9)`$。对 $`z_r=(0,2)`$ 的任务，目标价值为 1.8。拟合空间表达不了的奖励会留下误差。理论的容量与初始化条件不能直接推广到任意深网络或数据覆盖。

![TD-JEPA 论文图 1](assets/td-fig1.png)

图 3 · 图 1，正式 PDF 物理第 2 页。左看停止梯度后的长期预测。右侧不同策略的轨迹点和加权中心说明长期特征如何随策略而变，属于原理示意。

```text
从离线缓冲取状态、动作、下一状态，并采样任务向量
用目标策略生成下一动作，计算两个编码方向的 TD 目标
更新编码器和预测器，加正交约束，再更新策略及目标网络
新奖励到来时拟合任务向量，冻结网络执行对应策略
```

ExoRL/DMC 四域与 OGBench 九域，共 13 个离线数据设置。RGB 堆叠 3 张 64×64 帧，随机平移增强；状态向量 256 维、任务向量 50 维。DMC 两类为 200 万更新，OGBench 两类为 100 万，学习率 $`10^{-4}`$。作者用单卡 V100 测各方法吞吐，TD-JEPA 为 19、52、35、132 步/秒（DMC RGB、DMC、OGBench RGB、OGBench）。本文据此粗估单次 DMC RGB 训练约 29.2 GPU-hours，未计准备、评估和停顿。峰值显存、总账单和精确总参数量未披露。代码核对了不对称 TD 损失、目标更新与 RGB 启动配置。

![TD-JEPA 论文表 1](assets/td-table1.png)

图 4 · 表 1，正式 PDF 物理第 8 页。DMC 用平均回报，OGBench 用成功率，先分观测类型再看同列。DMC RGB 平均 628.8，BYOL-γ 为 582.4；OGBench RGB 为 41.34、41.58。非 RGB OGBench 为 37.98，低于 FB 的 39.04。表中列均值及种子标准误；图 3 用 BYOL 系消融政策条件与多步预测。双编码增加计算，表 4 的 DMC RGB 吞吐低于对称版。低覆盖状态、部分可观测性和测试任务的奖励拟合影响泛化。[基础：Sutton 与 Barto 强化学习教材](http://incompleteideas.net/book/the-book-2nd.html)

<a name="paper-ex"></a>
<a name="user-content-paper-ex"></a>
## 3. Exploratory Diffusion Model for Unsupervised Reinforcement Learning

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04b943ec09ae71cc0fac482fb3edf8d8-Abstract-Conference.html) · [口头议程](https://iclr.cc/virtual/2026/oral/10007832) · [作者项目](https://yingchengyang.github.io/exdm) · [作者代码](https://github.com/yingchengyang/ExDM)

**探索阶段。** 没有外部奖赏时，作者希望多访问罕见状态，理想量是状态分布的负对数密度。ExDM 从回放缓冲训练两个扩散模型：状态模型拟合已见位置，动作模型在给定状态时拟合历史动作。每次在噪声时间 $`t`$ 加入标准高斯噪声 $`\varepsilon`$，$`s_t=\alpha_t s+\sigma_t\varepsilon`$。状态噪声预测 $`\hat\varepsilon_\theta`$ 对陌生状态往往误差较大，用它的均方误差作为探索奖。论文把扩散似然上界的时间权重简化为等权，因此高误差是罕见度代理，模型没有直接给出精确访问概率。

```math
R_{\mathrm{score}}(s)=
\mathbb E_{t,\varepsilon}\!\left[
\|\hat\varepsilon_\theta(s_t,t)-\varepsilon\|_2^2\right].
```

本文手算，一维用两次噪声样本。熟悉位置的残差 0.1、0.3，均方 0.05；另一位置残差 0.6、0.8，均方 0.50。探索策略更愿意访问后者。作者实现用状态 score 乘噪声尺度再与真噪声相加计算等价去噪残差，随后按运行方差缩放奖励。高斯行为策略负责高频交互，扩散动作策略在后台学习分布。

![ExDM 论文图 1](assets/ex-fig1.png)

图 5 · 图 1，正式 PDF 物理第 2 页。左是探索直觉，中间是高斯策略收集与模型拟合，右边同时画高斯微调与扩散策略微调。分辨哪条路径需要在推断时多次去噪。

**微调阶段。** 外部任务出现后，令 $`\pi_d`$ 是预训练动作分布，$`Q_{n-1}`$ 是上轮价值，$`\beta`$ 控制保留旧策略的强度。固定 $`Q_{n-1}`$，最大化期望价值减去 $`\beta\,\mathrm{KL}(\pi\Vert\pi_d)`$。加概率和为 1 的约束，逐动作求导再归一化得到以下重加权。$`Z(s)`$ 是各动作权重的积分或离散求和。若原先两动作各半、价值分别 1 和 0，令 $`\beta=1`$，首个动作权重变成约 0.731。实践用隐式 Q 学习与对比能量预测近似，并将引导 score 蒸馏进扩散策略免去每次重新训练引导。

```math
\pi_n(a\mid s)=
\frac{\pi_d(a\mid s)\exp[Q_{n-1}(s,a)/\beta]}{Z(s)}.
```

```text
探索：高斯策略收集转移，更新状态与条件动作扩散模型
将状态去噪误差送入行为策略的离策略更新
微调：任务奖励进入回放，拟合价值和带噪动作引导
蒸馏有引导的去噪方向，用更新后的策略交互
```

附录设置 Maze2d 预训练 100k 帧，URLB 预训练 2M、微调 100k，10 个种子。DDPG 特征及隐藏维 1024、批量 1024，扩散模型为 3 个 MLP 残差块、宽 256、DPM-Solver 15 步。报告在 Square-large 约 1,000 秒时，RND 100k 步获得 0.33，ExDM 约 16.6k 步获得 0.40。总参数、硬件型号、峰值显存、全流程 GPU-hours 和费用未查到；秒数限该实验条件。

![ExDM 论文表 1](assets/ex-table1.png)

图 6 · 表 1，正式 PDF 物理第 7 页。覆盖率按访问 0.01×0.01 网格比例，均值与标准差来自 10 个种子。Square-large 的 ExDM 0.71±0.07、MEPOL 0.59±0.04；Square-b 两者均 0.99。URLB 高斯微调并排比较时多数基线用 DDPG，CeSD 用集成 DDPG。图 4 改采样策略及正则系数，图 3 扩散微调比较 QSM、DIPO、IDQL 等。难拟合的区域也可能来自噪声而非可用技能；实验在模拟控制环境。复现应分别锁定交互帧数、去噪步数及测试训练种子。[基础：DDPM](https://arxiv.org/abs/2006.11239)

<a name="paper-let"></a>
<a name="user-content-paper-let"></a>
## 4. Late-to-Early Training: LET LLMs Learn Earlier, So Faster and Better

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a0251e494a7e75d59e06d37e646f46b7-Abstract-Conference.html) · [海报议程](https://iclr.cc/virtual/2026/poster/10010670) · [预印本](https://arxiv.org/abs/2602.05393)

**为什么小教师有用。** 早期大模型尚未形成好表示，成熟小模型的深层可以当作临时监督。LET 保留大模型的自回归预测，让大模型早层 $`k`$ 学已预训练小模型最后层。若宽度或切词不同，按附录 G 对齐表示，再比较方向。$`\tilde h_M^{(k)}`$ 是投影并单位化的学生表示，$`\tilde h_T^{(L_T)}`$ 是单位化教师最后层。$`L_{\mathrm{NLL}}`$ 是真实下一 token 的负对数概率之和，$`s`$ 是训练步，$`S_{\mathrm{stop}}`$ 是对齐结束点。

```math
\begin{aligned}
L &= L_{\mathrm{NLL}}-\lambda(s)
  (\tilde h_M^{(k)})^\top\tilde h_T^{(L_T)},\\
\lambda(s)&=\lambda_0\max(0,1-s/S_{\mathrm{stop}}).
\end{aligned}
```

对两个单位向量，平方距离等于 2 减两倍点积。因此最大化点积等价于降低单位方向间距，保留主任务继续建模。本文手算，$`\lambda_0=0.1`$、$`S_{\mathrm{stop}}=1500`$，第 750 步权重 0.05。若学生、教师方向为 $`(0.6,0.8)`$、$`(1,0)`$，NLL 2.10，总损失 2.07；到了 1,500 步该辅助项为零。绝对损失的降低含负余弦常数偏移，比训练配方应读测试困惑度及下游指标。

![LET 论文算法 1](assets/let-algo1.png)

图 7 · 算法 1，正式 PDF 物理第 4 页。读取教师末层和学生浅层后投影、归一化，再随步数衰减权重。原文主方法用该算法框说明流程。

```text
小教师冻结，读同一批文本并取其深层表示
大模型前向计算真实 token 损失和选定浅层表示
前期对齐表示并加权反传给大模型
权重降到零后仅做标准语言建模，推断用大模型
```

学生为 1.4B 与 7B LLaMA 式模型，训练用 The Pile 约 20B token、全局 batch 2048、序列长 1280、BF16；小教师包括 125M、135M、160M 和约 1B 的设置。32 张 A100 80GB，预热 10%，峰值学习率分别 $`4\times10^{-4}`$ 和 $`3\times10^{-4}`$。按总 token 和满批估约 7,630 步，和原文选取的对齐结束点 1,500 步属于不同口径。表 4 的 1.4B 吞吐 220.8k token/s，标准训练 224.2k，完整相同 token 预算的相对墙钟为 1.0154，显存比为 1.1544。根据吞吐估算 20B 约 25.2 小时、805 GPU-hours，未计开销；总实测小时、绝对峰值与费用未披露。未找到作者专属代码。

![LET 论文图 1](assets/let-fig1.png)

图 8 · 图 1，正式 PDF 物理第 1 页。横轴已见 token、纵轴九任务平均单样本提示准确率。横向读达到同精度所需 token，纵向读同 token 预算的分数。表 1 的 1.4B 标准训练 41.6、LET 在 67% 步数 42.5、完整 43.6；7B 分别 43.3、43.9、45.5。对照还包括反向蒸馏和未加数据筛选的 SALT。1.6 倍对应图中的阈值比较；相同 token 下有少量时间成本。图 3、4 比较不同层位，附录比较 1,500 与 3,000 步停止。配方仍依赖教师质量、层位和分词对齐，读表也要核对不同底座的语料和资源。[基础：The Pile 论文](https://arxiv.org/abs/2101.00027)

<a name="paper-dear"></a>
<a name="user-content-paper-dear"></a>
## 5. Data Efficient Sample Selection for In-Context Learning

[正式论文](https://aclanthology.org/2026.emnlp-main.1460/) · [EMNLP 主会名单](https://2026.emnlp.org/program/main_papers/) · [展示议程，查 4330-MAIN](https://2026.emnlp.org/program/) · [作者代码与数据](https://github.com/VenkteshV/DearICL)

**选一组示例。** 给定新问题 $`x`$，上下文学习让 LLM 先读几个带答案示例再答题。DearICL 将一个 $`k`$ 示例组合 $`a`$ 视作一只候选臂。训练时调用 LLM 得到组合在验证题上的反馈，按其输出和参考理由、答案或译文的 BERTScore 构造奖励。组合里每条例子经编码器 $`H`$ 得向量后求均值，与验证题向量拼接，给非线性排序器 $`F_\theta`$。把一组验证题 $`V`$ 上预测求平均，得到静态估计。动态推断时仅对当前题打分。

```math
\begin{aligned}
f_\theta(x,a)&=
 F_\theta\!\left([H(x),\,k^{-1}\sum_{j\in a}H(v_j,w_j)]\right),\\
\hat\rho_t(a)&=|V|^{-1}\sum_{x\in V}f_{\theta_t}(x,a),\\
B_t(i,j)&=\hat\rho_t(i)-\hat\rho_t(j)+W_t(i,j).
\end{aligned}
```

$`v_j,w_j`$ 是第 $`j`$ 条示例问答，$`i,j`$ 在末式指两只候选臂。$`W_t`$ 将多次 dropout 的成对分数差方差、有限采样误差、训练稳定性和模型近似偏差合入置信宽度。将挑战者和入围者的分数差上界压到阈值以内，当前候选池的边界才足够清楚。本文手算，挑战者 0.69、入围者 0.73，宽度 0.12，则上界 0.08，满足阈值 0.10。若宽度 0.18，上界为 0.14，仍需采样。可微排序以负的平滑 NDCG 作损失，使高奖励组合排在前面。理论样本界依赖误差假设及被维护的候选池，不能保证所有组合里找到最优。

![DearICL 论文算法 1](assets/dear-algo1.png)

图 9 · 算法 1，正式 PDF 物理第 4 页。先对入围集合与挑战者作交换和扩展，再挑边界最模糊的一对，补充真实反馈后训练排序器。正文给置信宽度和停止规则。

```text
训练集聚 5 簇，每簇抽一条组成 5-shot 候选
用排序器更新前 10 候选和 5 个挑战者
边界不确定时调用 LLM 打分，补样本再更新排序器
测试只对离线保留的组合评分，拼入最优组合后一次生成
```

主实验 Llama 3.2 3B，另有 DeepSeek-R1-Distill-Qwen-7B、GPT-4o-mini。生成上限 1,000 token、温度 0.25。论文排序配置 Adam $`10^{-4}`$、批大小 16、100 epoch，带式算法在循环中重训。GSM8K、AquaRAT 看 Exact Match，WMT19 看 BERTScore；阈值 0.1、置信参数 0.05。公开代码核对了排序循环、反馈与 WMT 推断及评估入口，本次仓库快照未找到离线入口所导入的 `ltr` 模块。绝对训练步数、硬件、峰值显存、GPU-hours 与账单未披露。

![DearICL 论文表 1](assets/dear-table1.png)

图 10 · 表 1，正式 PDF 物理第 6 页。Llama 3.2 3B 下动态方法 GSM8K 为 75.66 对 CASE 70.00，AquaRAT 为 55.11 对 47.51，WMT19 的 BERTScore 为 78.89 对 71.70。表中的 8.08%、15.99%、10.03% 是相对增幅，最后一个指标也不同于准确率。去边界探索后的 AquaRAT 只得 37.00，替换随机探索得 49.21。表 3 的离线 GSM8K 调用为 2,600 对 10,200，含反馈采集；测试延时另见表 2。不同域的示例可迁移性、候选截断、示例顺序和反馈模型差异均影响结论。[进阶：可微排序](https://arxiv.org/abs/2002.08871)

## 阅读证据与制品

正文和附录均以正式 PDF 核对，另阅读 DTO-KD 独立补充材料。手算与吞吐折算为本文推演，未运行复现实验。原图按正式 PDF 裁切，图号、物理页、实验条件和哈希见资产。[原图与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-24/assets/SOURCES.md) · [全文 PDF 检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-24/assets/QA.md)
