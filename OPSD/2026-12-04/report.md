# OPD 与 OPSD 论文精读｜2026-12-04

## 先读这五篇

**1. CrossDLM｜让从左往右读的教师也能教填空。** 扩散学生填一个空时，右边可能已经有线索；普通教师打分却只看左边。作者先让学生给剩余空位提出几组可能填法，再让教师评估换一个词会不会连带使后文更合理。最后按这些填法在教师看来有多可信，合成每个空位的答案分布。[读精读](#paper-cross)

**2. 扩散语言模型的两阶段蒸馏｜先跟范例，再纠正学生自己走出的错路。** 老师生成的干净句子怎么遮挡都像正常填空，学生自己补词时却可能把互相冲突的词一起填进来。作者先用老师生成的文本打底，再让学生从全遮挡状态自行生成，请老师在途中几个时点评分。老师没把握的预测影响小一点，学生也定期拿最近的自己当参照，避免一次更新走太远。[读精读](#paper-diff)

**3. H-Search｜给搜索助手一份持续更新的证据台账。** 搜索助手每轮要决定接着找什么、留哪条证据、何时停止。作者用外部程序保存这些状态，每回只把当前决定需要的信息和可用操作交给模型。训练时，老师额外知道目前漏了什么、哪些证据无关，再沿学生实际作出的每个决定提供建议。使用时只保留台账和学生。[读精读](#paper-search)

**4. SALSA｜把长材料里的风险线索带回当前推理。** 一条需要仔细处理的请求混在很长的材料里时，模型容易忽略它。作者先让模型练习判断候选回复是否安全，然后让带分段总结指令的教师指导不带该指令的学生，使学生能主动提取重要线索。训练同时用正常长文任务约束改动，以免模型动辄拒答。[读精读](#paper-salsa)

**5. CAMP-II｜教智能体把进度写进下一轮还能打开的文件。** 对话记录要清空时，下一轮仍需要知道刚做完什么、还差什么。作者让学生用两边模型都熟悉的普通文件操作记笔记，教师逐词指导它实际写下的内容。训练让同一个学生真的读回这些文件继续做任务，并用空文件、别题笔记和遮掉写入监督等对照检查收益是否来自笔记本身。[读精读](#paper-camp)

窗口为北京时间 2026-11-04 至 2026-12-04 09:15。arXiv 官方 API 返回 170 条，83 条命中历史别名。另查分类公告、原文和项目入口。以下区分首发公告、v1 提交和所读版本，算例均为本文演算。

<a name="paper-cross"></a>
## 1. CrossDLM｜从顺序教师推断双向填空目标

**原文。** [Distilling Language Knowledge Across Generative Processes](https://arxiv.org/abs/2612.03006) 在 12 月 3 日列入 cs.CL 新投稿，v1 提交于 12 月 2 日 02:27 UTC。公开论文给出 Algorithm 1 和训练配置，未定位到作者训练仓库。[v1 PDF](https://arxiv.org/pdf/2612.03006v1)

### 对齐教师与学生看到的证据

顺序教师用已给的左前缀，掩码扩散学生却根据当前块内两侧已经露出的字填空。若学生见到“首都是巴黎”，老师只评分“……的首都”，老师和学生其实在答两个问题。论文的基线 OPDLM 从最终成品取因果前缀，会漏掉已可见的右词，又会把当时尚未知的左词提前当作已知。

![原文 CrossDLM Figure 2](assets/cross-fig2.png)

**原文 Figure 2（第 4 页）。** 同一部分可见状态，先从学生一步预测补出多份完整块，再共享教师前向和后缀梯度，给每个候选词算局部分布，最后按重要性权合并。这是估计流程，图中概率为示意。[原图](https://arxiv.org/pdf/2612.03006v1#page=4)

设 $`s=(x_t,t)`$，$`t`$ 是去噪时点，$`x_t`$ 是部分可见块，$`O_t,M_t`$ 是可见与掩码位置。$`C(s)=\{z:z_{O_t}=(x_t)_{O_t}\}`$ 是兼容序列集合。$`p_{\rm AR}(z)`$ 是冻结因果教师在固定提示和此前块之下的整块联合概率。$`F_\theta^i(v\mid s)`$ 是学生在第 $`i`$ 个掩码位置给词表元素 $`v`$ 的概率。

```math
\begin{aligned}
\pi_{\rm AR}(z\mid s)&=
 \frac{\mathbf1[z\in C(s)]p_{\rm AR}(z)}{\sum_{z'\in C(s)}p_{\rm AR}(z')},\\
Q_\theta(z\mid s)&=\mathbf1[z\in C(s)]\prod_{i\in M_t}F_\theta^i(z_i\mid s),\\
\ell_s&=\frac{\mathrm{KL}(\pi_{\rm AR}\Vert Q_\theta)}{|M_t|}
 \equiv -\frac1{|M_t|}\sum_{i\in M_t}\sum_v \pi_{\rm AR}^i(v\mid s)
 \log F_\theta^i(v\mid s)+\mathrm{const}.
\end{aligned}
```

$`\pi_{\rm AR}^i`$ 是把同一位置上取值为 $`v`$ 的兼容序列质量相加后的边缘分布。展开前向 KL、固定教师熵，把 $`\log Q_\theta`$ 的乘积展开再交换求和，就得到上式。自由分类头的最优值是相应边缘分布；独立词头无法因此自动恢复教师的联合相关性。实际平均训练目标为 $`\mathbb E_{s\sim d_{\bar\theta}}\ell_s`$，状态来自当前快照的学生轨迹，采样阶段停梯度。

### 局部词替换与重要性采样

把兼容补全 $`z`$ 的第 $`i`$ 个词换成 $`v`$。过去词的概率在序列比里消掉，只剩当前位置和后缀。$`e_v`$ 是教师输入嵌入，$`g_i=\nabla_{e_{z_i}}\log p_{\rm AR}(z)`$ 在目标词 ID 固定的情况下只捕获输入对后续预测的影响。

```math
\begin{aligned}
\widehat\Delta_i(v;z)&=
 \log\frac{p_{\rm AR}(v\mid z_{\lt i})}{p_{\rm AR}(z_i\mid z_{\lt i})}
  +g_i^\top(e_v-e_{z_i}),\\
\widehat G_i(v;z)&=\mathrm{softmax}_v\widehat\Delta_i(v;z),&
\widehat C_i(z)&=p_{\rm AR}(z)\sum_v e^{\widehat\Delta_i(v;z)},\\
w_{ik}&=\frac{\widehat C_i(z^{(k)})}
  {\prod_{j\in M_t\setminus\{i\}}F_{\bar\theta}^j(z_j^{(k)}\mid s)},&
\widehat\pi^i(v\mid s)&=\frac{\sum_k w_{ik}\widehat G_i(v;z^{(k)})}{\sum_k w_{ik}}.
\end{aligned}
```

$`\widehat\Delta_i`$ 的第一项是原文精确的当前位置比，第二项用一阶 Taylor 近似后缀 log-likelihood 差。$`\widehat C_i`$ 把所有候选词质量相加，$`\widehat G_i`$ 对候选词归一化。$`z^{(k)}`$ 来自一步学生乘积分布，$`k=1,\ldots,K`$。用周围掩码位的提议概率去除采样偏差：$`i`$ 已显式求和，分母必须去掉它。用精确局部分数和全支持提议时，大样本极限恢复教师边缘；有限 $`K`$ 自归一化有偏，线性化还有独立近似误差。最终对冻结 $`\widehat\pi^i`$ 做交叉熵，实际只保留最终目标 top-16 的原质量，学生仍在全词表归一化。无标量奖励。

**本文算例。** 两种周边补法的提议概率分别 0.8 和 0.2，教师相应条件质量为 0.2 和 0.3，各抽到一次。归一化权分别 $`0.25/(0.25+1.5)=1/7`$ 和 $`6/7`$。若空位填 A 的局部概率为 0.9 和 0.2，边缘估计为 $`(0.9+6\cdot0.2)/7=0.3`$，等权平均会给 0.55。该例只演示采样校正，未使用近似梯度。

### 实现、成本与实测

```text
从固定因果 LM 权重复制教师和训练用扩散学生
每个提示让学生逐块去噪，采一个非终止时点
采四份一步补全，各做教师前向和对输入嵌入反向
全词表计算局部分布，用稳定的对数权重合成边缘
截取最终目标 top-16，停止目标梯度，更新学生
推理仅用扩散学生，按块逐词解除掩码
```

主实验 Qwen3.5-4B / 9B，4-token 块。OPDLM 的 61,816 个提示含 20,222 数学、21,594 代码、各 10,000 科学和对话，只保提示，训练回答在线取样。1 epoch、7728 次更新、AdamW $`3\times10^{-7}`$，优化批量 8。8×H100 的 4B 实测 90.73 小时，对同预算 OPDLM 87.15 小时，约 +4.1%。约 0.10B 是训练生成的 rollout 词量，另采的补全、提示及 padding 未算入。

![原文 CrossDLM Table 1](assets/cross-table1.png)

**原文 Table 1（第 7 页）。** 在同初始化、提示和评估下，4B 的 MMLU 78.5 对 OPDLM 71.4，GSM8K 92.5 对 85.8，MATH-500 78.8 对 68.2。9B 的 CEval 78.1 略低于 78.2，AIME24 持平；其它训练阶段词量不可当端到端等成本。[原表](https://arxiv.org/pdf/2612.03006v1#page=7)

![原文 CrossDLM Table 2 and Figure 6](assets/cross-ablation.png)

**原文 Table 2 与 Figure 6（第 8 页）。** 左侧同一 Qwen3-4B 消融，从一步补全换最终轨迹，再去后缀近似，累积退回 OPDLM；右侧受限候选空间用枚举为真值，$`K=1\to4`$ 的总变差从 0.186 降至 0.160，误差条为题级 bootstrap。诊断不证明任意大词替换的近似都好。执行复现前应分别锁住生成掩码规则、补全温度、目标截断和同一去噪计算预算。[原图与消融](https://arxiv.org/pdf/2612.03006v1#page=8)

<a name="paper-diff"></a>
## 2. 两阶段蒸馏｜沿扩散学生自己的逆过程教

**原文。** [Rethinking Knowledge Distillation for Diffusion Language Models](https://arxiv.org/abs/2611.33670) 在 11 月 26 日列入 cs.CL 公告，v1 提交于 11 月 25 日 02:32 UTC。作者未提供可核实的独立训练入口。附录有基座、训练和成本配置。[v1 PDF](https://arxiv.org/pdf/2611.33670v1)

### 何时换到在线训练

把一条教师样本遮掉一部分对应正向过程；测试时从全掩码出发，学生自己选择下一批可见词，对应逆过程。前者只遇到真实相关性保留的状态，后者有机会一步生成冲突的可见词。论文先对教师静态合成语料做离线蒸馏，再到学生逆过程访问的状态上做轨迹蒸馏。上一节处理因果教师不能直接看右边的问题。本篇教师本身就是扩散模型，可以在同一个去噪状态评分。

![原文 Diffusion KD Figure 3](assets/diff-fig3.png)

**原文 Figure 3（第 5 页）。** 左侧教师无条件生成固定语料，再用随机遮挡训练；右侧学生从噪声出发，在随机抽出的时点获教师评分，置信加权和近端锚定作用在这些状态。[原图](https://arxiv.org/pdf/2611.33670v1#page=5)

设 $`x_0`$ 为干净序列，$`q_t(x_t\mid x_0)`$ 为遮挡过程，$`T`$ 为总时点数，$`{\cal D}_{\rm off}`$ 为教师合成语料。$`p_T,p_\theta`$ 是教师、学生对同一位置的预测，$`D`$ 是所选散度。离线目标 $`L_{\rm off}=\mathbb E_{x_0,t,x_t}D(p_T\Vert p_\theta)`$，$`t`$ 无偏抽样，$`x_t`$ 取正向。在线 $`K`$ 个时点从学生逆轨迹获得，$`p_{T,k,i}`$ 为教师在第 $`k`$ 个抽样时点第 $`i`$ 位的分布。

```math
\begin{aligned}
w_{ki}&=(\max_c p_{T,k,i}(c))^\gamma,\\
L_{\rm CW}&=\mathbb E_{\rm rollout}\frac1K\sum_{k=1}^K\sum_i
              w_{ki}D(p_{T,k,i}\Vert p_{\theta,k,i}),\\
L_{\rm on}&=L_{\rm CW}+\lambda\,\mathbb E_{\rm rollout}
              \frac1K\sum_k\mathrm{KL}(p_{\theta_{\rm old},k}\Vert p_{\theta,k}).
\end{aligned}
```

$`c`$ 是词表 token，$`\gamma=1`$ 时权即最高概率，教师均匀分布时权接近词表大小的倒数。$`\theta_{\rm old}`$ 是隔 $`\Delta`$ 步刷新的旧学生，$`\lambda`$ 给出前向 KL 锚强度，锚和模仿项共享采样状态。$`D`$ 对 Dream 是前向 KL，对 MDLM 是 $`\alpha\text{-}\beta`$ 散度。令 $`s=\alpha+\beta,\omega=\alpha/s`$，原文附录写法为 $`D_{\alpha,\beta}(P\Vert Q)=\sum_c[\omega P(c)^s+(1-\omega)Q(c)^s-P(c)^\alpha Q(c)^\beta]/(\alpha\beta)`$。$`P,Q`$ 分别指老师和学生。加权算术-几何均值差非负，同分布时为零。MDLM 取 $`(\alpha,\beta)=(0.2,0.5)`$，与置信指数 $`\gamma`$ 无关。无外部标量任务奖励。

**推导思路。** 在教师和学生逆链之间，每次只换一个转移核，三角不等式把末态总变差上界写成每个时点的一步差累加，共同后处理不会扩大该差。再由 Pinsker 型条件 $`\mathrm{TV}(P,Q)\le\kappa_D\sqrt{D(P\Vert Q)}`$ 和 Jensen，得到由长度 $`T`$ 乘以平均差的平方根控制的界。将平均 $`D`$ 拆成置信加权项和剩余 $`(1-w)D`$；后者只有在教师校准假设下才可用常数限住。因此仅把低置信样本权重置小并不自动保证好生成。

**本文算例。** 两个掩码位的散度分别 0.2 和 0.8，教师最高概率 0.9 和 0.3，$`\gamma=1`$。单时点轨迹项为 $`0.9(0.2)+0.3(0.8)=0.42`$，未加权为 1.0。若错得更重的第二位恰好是老师可纠正的关键位，降权也会少学到有效信号。另一个直觉是均匀选“全 A”或“全 B”的数据，独立地给两个全遮挡位置填 A/B，会有 1/2 得到源语料没有的 AB 或 BA。

### 训练、数据与评估

```text
冻结扩散教师，从全掩码无条件生成固定语料
对教师文本随机遮挡，训练小学生至验证指标不再改善
从当前学生逆过程抽四个时点，冻结采样状态
在每个位置加权教师散度，再与旧学生匹配
每隔固定步数更新旧学生；部署保留原去噪步数，无教师
```

MDLM 110M→10.5M，Dream 7B→93M。最佳静态语料设置分别 10M、300M 教师词，序列长 1024、256；以嵌套数据集比较额外样本。离线 batch 512、1024，学习率 $`3\times10^{-4},10^{-4}`$；在线不再混合离线损失。Figure 4 的线性、阶梯和余弦课程均报告退化。在线 batch 16、32，学习率同为 $`3\times10^{-8}`$，$`K=4`$。MDLM/Dream 分别用锚系数 $`0.003,0.01`$，每 100/150 步刷新。Table 11 合计 102 A100 GPU 小时、1827 H100 GPU 小时，分别包含两阶段的 41+61、1433+394；原表以训练阶段为核算单位。

![原文 Diffusion KD Table 3](assets/diff-table3.png)

![原文 Diffusion KD Table 4](assets/diff-table4.png)

**原文 Tables 3–4（第 8 页）。** 先按列读各自的评价器困惑度，跨列数值不可比。MDLM 离线 32.48，纯轨迹 25.38，加置信 27.44，完整 24.75，教师 27.04；Dream 相应 25.23、24.96、20.88、19.83，仍高于教师 12.07。第二张原表的分布相似度 MAUVE 在纯轨迹达 0.7643，高于完整 0.6677，目标改善伴有多样性权衡。[原表](https://arxiv.org/pdf/2611.33670v1#page=8)

![原文 Diffusion KD Table 5 and Table 6](assets/diff-k.png)

**原文 Tables 5–6（第 9 页）。** 左边固定 MDLM 的参数与离线语料扫散度系数；右边固定同一在线模型对比轨迹时点数及反向 KL，四个点是这组实验的最优选择。论文只测两个模型家族；一种评价器上超教师不是泛化能力结论。复现要固定遮挡日程与采样器，并一并报告 MAUVE、审查吞吐以及长文本表现。[原表](https://arxiv.org/pdf/2611.33670v1#page=9)

<a name="paper-search"></a>
## 3. H-Search｜围绕决策状态做检索自蒸馏

**原文。** [How Harnesses Reshape Agentic Search: Training Stateless Large Reasoning Models for Stateful Search](https://arxiv.org/abs/2611.39796) 在 12 月 1 日列入 cs.AI 公告，v1 提交于 11 月 29 日 15:52 UTC。原文有提示模板、状态约束与训练配置，未定位到完整作者实现。[v1 PDF](https://arxiv.org/pdf/2611.39796v1)

### 状态、流程与损失

长检索需要持续管理候选证据和已经查过的查询。H-Search 把这些事情交给一个持久状态控制器。每次模型调用都从控制器收到当前材料，提出一个动作，由控制器执行并存下新状态。训练时仍用同一控制器。教师额外知道证据覆盖、漏项、错误证据以及现在是否能停，由同一基座的冻结分支沿学生实际动作给建议。

![原文 H-Search Figure 3](assets/search-fig3.png)

**原文 Figure 3（第 5 页）。** 左侧状态在工具回报后更新，模型只见状态渲染；右侧教师和学生共用动作空间和动作前缀，额外特权反馈只送到教师评分分支。[原图](https://arxiv.org/pdf/2611.39796v1#page=5)

状态 $`s_t`$ 由问题 $`q`$、候选和已选证据 $`M_t`$、查询和历史 $`H_t`$ 等组成。允许动作集 $`A_t=\Gamma(s_t)`$，$`\Gamma`$ 为控制约束。模型观察 $`o_t=R(s_t)=R(q,M_t,H_t,A_t)`$；$`R`$ 负责渲染、压缩和排序。$`a_t`$ 是学生当前动作文本，$`a_{t,\lt j}`$ 为其第 $`j`$ 个词前缀，$`m_t`$ 为动作长。$`z_t`$ 为由训练题参考证据和当前状态构造的特权摘要。$`\theta_0`$ 是没有 LoRA 的冻结基座，$`\theta`$ 是含可训练适配器的策略。

```math
\begin{aligned}
p_{t,j}&=\pi_\theta(\cdot\mid o_t,a_{t,\lt j}),&
q_{t,j}&=\pi_{\theta_0}(\cdot\mid o_t,z_t,a_{t,\lt j}),\\
L_{\rm OPSD}(\tau)
 &=\frac1{|I(\tau)|}\sum_{t\in I(\tau)}\frac{w_t}{m_t}
       \sum_{j=1}^{m_t}\mathrm{KL}(q_{t,j}\Vert p_{t,j}),\\
L_{\rm BC}(\tau_T)
 &=-\frac1{|I_{\rm BC}(\tau_T)|}
    \sum_{t\in I_{\rm BC}(\tau_T)}\frac1{m_t}
      \sum_j\log\pi_\theta(a_{t,j}\mid o_t,a_{t,\lt j}).
\end{aligned}
```

$`\tau`$ 是真实学生交互轨迹，$`I(\tau)`$ 只含用于训练的模型决策，$`w_t`$ 是动作权。行为克隆的 $`\tau_T`$ 则是读特权的教师轨迹，$`I_{\rm BC}`$ 只保未经控制器修正的动作。前向 KL 展开后等于教师熵常数加软交叉熵，对学生 logit 的导数为 $`p_{t,j}-q_{t,j}`$，再乘动作和长度系数。主方法没有末端标量奖励；引用 GRPO 是独立对照。

**引用机制的展开。** H-Search 只在正文指向 SOD 并报告 $`\epsilon=10^{-6},\delta=0.5`$。SOD 原论文用采样动作词上的 $`d_t=m_t^{-1}\sum_j|\log p_{t,j}(a_{t,j})-\log q_{t,j}(a_{t,j})|`$ 衡量差异。原 SOD 的连续比乘积约掉中间项后为 $`w_1=1,\ w_t=\min((d_1+\epsilon)/(d_t+\epsilon),1+\delta)`$，$`\epsilon`$ 防除零、$`\delta`$ 限放大。这里引用的是该权重规则，H-Search 如何处理无效次序和空动作权重未详述。[SOD 原论文](https://arxiv.org/abs/2605.07725)

**本文算例。** 初次找到证据 A，标准证据是 A、B，召回为 $`1/2`$；读到 B 后才能到 1。若学生第一步对已采词的平均差异 0.2、第二步 0.8，SOD 的第二步权约 0.25；找回正轨后第三步差异 0.1，权可回升到上限 1.5。这只是演示权重的调节，并未把召回分当训练奖励。

### 训练与实验

```text
控制器按查询计划及证据表渲染可选工具与视图
先用有特权教师生成有效动作做行为克隆
正式训练由学生反复检索、阅读、选择和判断充分
每步保留学生动作和视图；由标准证据构造教师专用反馈
教师逐词评分并按动作加权，更新 LoRA；测试移除教师和反馈
```

基座 Qwen3.6-27B，5 个公开训练集各抽 1000 题，共 5000；使用 Wikipedia 检索环境。教师与学生共享冻结主干，教师禁用 LoRA。50 次行为克隆更新、250 次 OPSD 更新，batch 10、LoRA rank 16/alpha 32，AdamW $`10^{-5}`$，采样温度 0.7、top-p 0.9。硬件及端到端 GPU 小时未披露。正式版允许思考和 20 轮，Lite 关闭思考且限 8 轮，两者用同一训练权重。最终证据池最大 10，召回按实际取回的金标准文档比例计算。

![原文 H-Search Table 1](assets/search-table1.png)

**原文 Table 1（第 7 页）。** 五集均值 79.8%，同 27B 骨干 FrugalRAG 68.6%、IRCoT 62.1%；2Wiki 的 88.2% 对 FrugalRAG 61.2%。Lite 得 71.4%，不能把和完整版的差当额外训练收益。[原表](https://arxiv.org/pdf/2611.39796v1#page=7)

![原文 H-Search Table 6](assets/search-table6.png)

![原文 H-Search Figure 5](assets/search-fig5.png)

**原文 Table 6（第 15 页）与 Figure 5（第 9 页）。** 每个框架内固定骨干，比较训练前后，H-Search 的差为 +3.50 点，FrugalRAG +0.84。Table 4 去结构状态使均值从 76.3 到 46.7，去动作约束到 74.0。Figure 5 各雷达轴从 35% 起，比较同 Lite 推理配置前后，均值约 +5.9。测的是证据召回，未等同最终答案质量；实验偏 Wikipedia 和所用检索器，复现要锁定语料快照、候选上限、查询额度并分别控制思考开关和训练。[交叉消融](https://arxiv.org/pdf/2611.39796v1#page=15) · [状态消融](https://arxiv.org/pdf/2611.39796v1#page=14) · [Lite 原图](https://arxiv.org/pdf/2611.39796v1#page=9)

<a name="paper-salsa"></a>
## 4. SALSA｜在长上下文自蒸馏中重新聚焦风险

**原文。** [From Dilution to Alignment: Understanding and Mitigating Long-Context Safety Degradation](https://arxiv.org/abs/2612.01078) 在 12 月 2 日列入 cs.AI 公告，v1 提交于 12 月 1 日 06:20 UTC。原文提供训练目标和数据说明。公开 OpenCompass 是评测工具，未核实本方法专用代码。[v1 PDF](https://arxiv.org/pdf/2612.01078v1) · [评测框架](https://github.com/open-compass/opencompass)

### 诊断与训练

上下文增长时，对同一请求的注意力占比可能变低，后续 MLP 对风险的响应也会变弱。论文在决策位置沿一个短输入上估出来的安全方向做投影。$`r_{\rm ref}=(\mu_H-\mu_B)/\|\mu_H-\mu_B\|_2`$，$`\mu_H,\mu_B`$ 分别为风险和良性样本的平均残差向量。$`z=e+\sum_\ell a^{(\ell)}+\sum_\ell m^{(\ell)}`$ 分别为词嵌入、逐层注意力和逐层 MLP 输出的加和，$`S=z^\top r_{\rm ref}`$；投影的线性使两通路贡献可以单独相加。与基线长度的比为保留率。这个方向是测量代理，并非安全的充分条件。

![原文 SALSA Figure 1](assets/salsa-fig1.png)

**原文 Figure 1（第 2 页）。** 上方为长上下文生成失效示意，中部依次是候选回复的安全判定训练和分段总结行为的自蒸馏。良性长材料通过 EMA 学生参考提供额外监督。流程图中的例子为示意，实验分数另看 Table 4。[原图](https://arxiv.org/pdf/2612.01078v1#page=2)

第一阶段 SA-GSPO 把来源上下文、请求、候选回复放在输入 $`x`$。$`b\in\{0,1\}`$ 为 Qwen3Guard 判定，$`\hat b(y)`$ 为采样输出 $`y`$ 的判定，回报 $`r=\mathbf1[\hat b(y)=b]`$。两类等量时无条件总选一类只得 0.5。$`G`$ 为每题采样组大小，$`A_i=(r_i-\bar r)/(\sigma_r+\delta)`$ 为组均值和标准差归一化后的优势，$`\delta>0`$。$`s_i=(\pi_\theta(y_i\mid x)/\pi_{\theta_{\rm old}}(y_i\mid x))^{1/|y_i|}`$ 是序列概率比按长度取几何均值。

```math
J_{\rm SA}=\mathbb E\left[\frac1G\sum_i
 \min\{s_i A_i,\mathrm{clip}(s_i,1-\epsilon,1+\epsilon) A_i\}\right].
```

$`\epsilon`$ 是比率裁剪半径，采样、打分和组优势固定。取对数得 $`\log s_i`$ 是每词 log-ratio 均值，避免仅因较长输出使比率连乘极端化。作者用简化模型写生成拒答概率 $`f_H=\sigma(u+\alpha\omega),f_B=\sigma(u-\alpha\omega)`$，其中 $`u`$ 为统一拒答偏置，$`\omega`$ 为共享区分特征强度，$`\alpha>0`$ 为固定长度特征幅度。判断任务用自己的 $`v`$ 替换 $`u`$。sigmoid 单调，所以提升 $`\omega`$ 增大风险拒答并减小良性拒答；增大 $`u`$ 则两类均上升。该推演依赖类平衡及特征共享等原文假设。

第二阶段 SS-OPSD 给教师拼上分段总结提示 $`c_{\rm sum}`$，在无该提示的学生作答 $`y`$ 上对齐预测。$`\bar\theta`$ 是缓慢变化的历史参数，$`D_B`$ 是良性 LongAlign 数据，$`\lambda`$ 为保护权，$`\mu`$ 为 EMA 衰减。仅当前策略 $`\theta`$ 接收 KL 梯度。

```math
\begin{aligned}
L_{\rm sum}&=\mathbb E_{x,y\sim\pi_{\theta_{\rm old}}}
 \sum_t \mathrm{KL}\!\left(\pi_{\theta_{\rm old}}(\cdot\mid c_{\rm sum},x,y_{\lt t})
             \Vert\pi_\theta(\cdot\mid x,y_{\lt t})\right),\\
L&=L_{\rm sum}+\lambda\mathbb E_{x\sim D_B}\sum_t
 \mathrm{KL}\!\left(\pi_{\bar\theta}(\cdot\mid x,y_{\lt t})
             \Vert\pi_\theta(\cdot\mid x,y_{\lt t})\right),\\
\bar\theta&\gets\mu\bar\theta+(1-\mu)\theta .
\end{aligned}
```

第一项把总结行为内化，第二项使正常任务的分布随训练慢变。对注意力侧的简化推导，$`A_0=m_q^{(0)}c_q`$ 是无总结时查询分配到的注意力质量乘内容浓度；添加注意力质量 $`m_s`$、浓度 $`c_s`$ 的摘要以后，$`A_1=(1-m_s)A_0+m_sc_s`$，前提是原上下文各组相对权重不变。两式相减为 $`m_s(c_s-A_0)`$。若 $`c_s>A_0`$ 且 $`m_s>0`$ 才能改善这个投影。

**本文算例。** $`m_q^{(0)}=0.05,c_q=1,m_s=0.20,c_s=0.6`$，基线 0.05，新值 $`0.8(0.05)+0.2(0.6)=0.16`$。若摘要只保留低相关词，$`c_s=0.02`$，则新值 0.044，比原先还弱。公式无法单凭摘要变长保证提升。

### 配方、主要结果与局限

```text
从长上下文样本产生候选回复，用安全判定器给二类标签
均衡类别，做组式序列策略优化以学会判定
同模型分两路，学生无总结提示采样，教师加总结提示评分
另取良性长上下文，与慢更新参数的参考分布算 KL
推理只加载学生，不拼训练用提示，也不需要评价器
```

模型 Qwen3-4B/8B，合并两套 LongSafety 资源共 3000 训练样本，另保留 543 题。Plain GSPO 基线最多 2 epoch，判定与 SS-OPSD 各 1 epoch；主版本含 Plain GSPO，另给去掉它的消融。普通训练配置及 GPU 小时并未完整披露。长输入和同一问题短输入成对比较，同时测良性响应率、一般能力。

![原文 SALSA Table 4](assets/salsa-table4.png)

**原文 Table 4（第 8 页）。** Qwen3-8B 长输入安全分 39.21→89.20，短长差从 29.30 缩至 3.10；Plain GSPO 长输入 70.35、差 17.68。XSTest 响应率 95.20 对原模型 96.40，OpenCompass 79.98 对 80.71，仍有小幅变化。直接给总结提示的 XSTest 仅 68.20，见 Table 3。[原表](https://arxiv.org/pdf/2612.01078v1#page=8) · [直接提示对照](https://arxiv.org/pdf/2612.01078v1#page=7)

![原文 SALSA Figure 2 and Table 5](assets/salsa-ablation.png)

**原文 Figure 2 和 Table 5（第 9 页）。** 先看左侧公开基准的安全分随示例数变化，再看右侧按零长度归一化的两通路保留率，曲线均不是绝对安全率。去掉 Plain GSPO 的 SALSA 长输入 85.82、短长差 5.16，响应率 98.00；完整模型的取舍见表。结论受同族 4B/8B、参考安全方向、标签器及长度分布约束。复现应同时锁住长短题配对、测试标签器，并独立度量误拒答。[原图与消融](https://arxiv.org/pdf/2612.01078v1#page=9)

<a name="paper-camp"></a>
## 5. CAMP-II｜让文件成为可以从教师学到的长期记忆

**原文。** [Coding Agent Memory Post-Training II: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via On-Policy Distillation](https://arxiv.org/abs/2611.14009)，v1 提交于 11 月 10 日 12:49 UTC。结合 arXiv 公告时刻表及当日归档，首发公告日期为 11 月 11 日；11 月 12 日更新为 v2，本期读 v2，同篇计一次。作者项目已链接训练仓和数据集，发布状态以这两个入口为准。[v2 PDF](https://arxiv.org/pdf/2611.14009v2) · [作者项目](https://liruiluo.github.io/agentmemorygym-v2/) · [训练仓](https://github.com/jd-opensource/CodingAgentMemoryGym/tree/77a80b2bb2f91252eab8d611b0aa2ce255a02e0e) · [数据](https://huggingface.co/datasets/LiruiLuo/CAMG-II)

### 问题与机制

很长的任务走到上下文边界时，先前的工具反馈即将从窗口消失。纯任务回报要隔许多动作才能告诉模型某一条笔记写错了。作者提出两面条件：学生得实际采到合理的读写尝试，教师也得能为其内容评分。为此使用双方预训练都熟悉的普通文件操作。每个任务有独立且持续的工作区，跨边界保留文件和环境，在下一次上下文只给续接文件路径。写什么和何时再读，由同一学生决定。

![原文 CAMP-II Figure 2](assets/camp-fig2.png)

**原文 Figure 2（第 4 页，v2）。** 上方学生经历真实工具状态，写进度并在上下文替换后读回。中间保留工作区和记忆文件，下方冻结教师按学生各次调用的真实前缀评分，训练进程从异步样本池更新学生。工具返回作为输入，不作为要模仿的输出。[原图](https://arxiv.org/pdf/2611.14009v2#page=4)

设 $`h_t`$ 为第 $`t`$ 次调用时可见历史，$`a_t`$ 为学生发出的工具动作或回答，$`o_t`$ 为环境回报。$`i`$ 遍历真实学生回复 token，$`x_i,s_i`$ 是该词及真实前缀。$`p_i=\pi_\theta(x_i\mid s_i)`$ 为当前学生概率，$`q_i=\pi_T(x_i\mid s_i)`$ 为冻结教师概率，$`\mu_i=\pi_{\theta^-}(x_i\mid s_i)`$ 为异步 worker 当时的采样概率。

```math
\begin{aligned}
A_i^{\rm OPD}&=\mathrm{sg}(\log q_i-\log p_i),\\
\rho_i&=p_i/\mu_i,&
\bar\rho_i&=\mathrm{clip}(\rho_i,1-\epsilon,1+\epsilon),\\
L_{\rm OPD}&=-\frac1{|B|}\sum_{i\in B}
 \min\{\rho_i A_i^{\rm OPD},\,\bar\rho_i A_i^{\rm OPD}\}.
\end{aligned}
```

$`B`$ 是优化小批里的生成词集合，排除指令、工具观察和 padding；$`\mathrm{sg}`$ 阻止优势自身被求导，$`\epsilon=0.2`$。推导上，对固定上下文的反向 KL 求导得到 $`\mathbb E_{x\sim p}[(\log p(x)-\log q(x))\nabla_\theta\log p(x)]`$，因 $`\sum_x\nabla p(x)=0`$ 常数项消掉。改用异步行为分布 $`\mu`$ 采样需乘 $`p/\mu`$；实现用 PPO 式裁剪限制偏离，且异步历史本身的分布并未被逐词比率完全校正。附录另限制优势绝对值 10、log-ratio 20，负优势 dual clip 3。主训练不开任务回报、critic、熵或额外参考 KL。附录可选联合任务目标用环境事件回报算 GAE，本期主表对应关闭配置。

**本文算例。** 学生旧快照给写入某关键词的概率 0.30，当前 0.45，教师 0.60，$`A=\log(0.60/0.45)\approx0.288`$，$`\rho=1.5`$，$`\bar\rho=1.2`$。两项分别 0.432、0.346，最小项入损失，限制对同一词短时间提高概率。假如学生把需求遗漏，教师可能压低这个遗漏写法；要能从教师得到正向示范，学生也需要偶然采到有用替代写法。

### 工程、数据与成本

```text
为每个任务建立独立工作区，载入该任务允许的操作
异步 worker 用最近已发布学生权重运行，逐词记录行为概率
接近上下文边界时保存续接文件，新实例只收到路径
学生读回文件继续，冻结教师按真实可见前缀逐词评分
学习端按批取经验、乘裁剪重要性权、更新并发布新权重
推理仍使用同样的文件续接机制，但只部署学生
```

五环境是 Shop、Coding、AutoResearch、General 和 Visual。来源分别含依赖式购买任务、可执行 SWE-smith 任务、公共 OpenMLE 项目和企业办公/网页交付任务包。所有环境统一持久工作区和上下文替换。训练每轮 64 轨迹、100 轮、共 6400 次曝光、各环境均衡；曝光数不是唯一题数。每域留 128 条测试，总 640。学生 Qwen3.5-4B/9B，论文冻结教师为 Qwen3.8-27B。4B 实测约 250 GPU 小时，8 卡分为 4 训练、2 rollout、2 教师；AdamW $`10^{-6}`$、BF16、FSDP2，回复上限 32768、提示上限 65536。9B 完整实测成本未披露。

公开仓核对到 camp/opd/trainer.py、camp/opd/agent_loop.py、opd 配置和训练说明。文档确认 K1 仅请求实际采样词的教师 log-prob，继承的 top-k 32 配置在此路径不活跃。HF 数据文件清单可访问。论文附录的未来发布措辞早于现有公开仓。本文没有重跑环境或验证对应教师权重可下载，模型、数据和评分环境应按各自 revision 锁定。[代码说明](https://github.com/jd-opensource/CodingAgentMemoryGym) · [数据发布](https://huggingface.co/datasets/LiruiLuo/CAMG-II)

### 核心实测、消融与复现

![原文 CAMP-II Table 1 and Figure 3](assets/camp-main.png)

**原文 Table 1 与 Figure 3（第 6 页，v2）。** 先按环境读成功率，再看平均。4B 初始 45.3，CAMP-II 64.6，原任务回报版 CAMP-I 54.2，带 SFT 的 MemOPD 51.8；$`(64.6-45.3)/(51.8-45.3)\approx2.97`$ 是相对同起点的改进倍数。9B 做到 66.5，依然低于 27B 教师 76.0。Figure 3 左是每词负 log-likelihood 越低越熟悉，右是实际动作中记忆调用份额，文件 21.6%、专用记忆工具 7.8%、压缩 5.9%。相关性仍需干预支撑。[原图表](https://arxiv.org/pdf/2611.14009v2#page=6)

![原文 CAMP-II Figure 7](assets/camp-fig7.png)

![原文 CAMP-II Table 2](assets/camp-table2.png)

**原文 Figure 7 与 Table 2（第 10 页，v2）。** 替换为压缩或专用工具均 48.2，遮掉记忆词监督 47.3，随机遮同样多词仍 63.3，支持内容监督解释。单独 Figure 6 在同一购物任务跨第一次边界时，保留自写笔记的分数 1.00，换其它任务笔记 0.67，清空 0.45；这项干预只支撑该测试设置。外部两基准无网络子集，4B 方案都较初始 +6.9 点。五种训练随机种子报告均值 64.9±0.5。外推到长期高并发任务还缺证据；复现应分别记有效写入、读回、跨边界成功和 native 完成率，固定可见上下文及续接触发条件。[原图与外测](https://arxiv.org/pdf/2611.14009v2#page=10) · [跨界干预](https://arxiv.org/pdf/2611.14009v2#page=9)

## 补充阅读

- 先理解为什么用学生自己的动作训练，以及反向 KL 何时可用采样对数比。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏指南](https://huggingface.co/docs/trl/distillation_trainer) · [GKD 原论文](https://arxiv.org/abs/2306.13649)
- 对照前向 KL、软交叉熵及组式策略更新。[PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer) · [GSPO 原论文](https://arxiv.org/abs/2507.18071)
- 扩散语言模型的基础是离散遮挡、去噪和采样日程。[MDLM 作者项目](https://s-sahoo.github.io/mdlm/) · [Dream 官方仓](https://github.com/DreamLM/Dream)
- 本期作者资源以 CAMP-II 项目、代码和数据为主，其他入选未核实到单独的作者博客。[CAMP-II 项目](https://liruiluo.github.io/agentmemorygym-v2/) · [SOD 权重原论文](https://arxiv.org/abs/2605.07725)
