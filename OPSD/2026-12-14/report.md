# OPD 与 OPSD 论文精读 · 2026-12-14

## 先读这五篇

**1. 用平淡的参考声音，也能读出新句子的情绪吗？** 这篇语音论文先用偏好对教模型区分有表现力和机械的读法，再给吐字、自然度、情绪和音色分别打分。最后让学生用平淡的参考声音生成，老师用有表现力的参考声音读同一份学生草稿，教它把语气更多交给当前句子决定。[跳到语音韵律](#user-content-paper-tts)

**2. 只给生成图片打分，怎么教一个四步模型改图？** RISE-DMD 让学生自己画图，再训练一个网络总结普通样本会怎样变化、另一个网络总结好样本和差样本分别指向哪里。学生学习两种方向的差，更新后的学生继续画下一批图。这样评分器只需返回分数，训练仍能得到细到每个加噪状态的目标。[跳到 RISE-DMD](#user-content-paper-rise)

**3. 新动作还在算，机器人已经动了，怎样补上这段时差？** DelayOPSD 让从旧画面开始规划的学生同时读到已经承诺执行的动作。老师等机器人走完这段再看新画面，教学生怎样生成真正会执行的后半段。作者分别在机器人走到的环境状态和采样器自己的中间动作上检查何处需要纠正。[跳到 DelayOPSD](#user-content-paper-delay)

**4. 如何让仿真驾驶学生保留老师的经验，又能检查道路约束？** 论文保留自博弈老师的观察网络，把最后直接给动作的头换成一个可微的约束优化器。学生在模拟器里自己驾驶，老师给学生真正走到的状态补标签。对照包括普通连续动作头、不开状态约束的优化头，以及完整方法。[跳到 DiffMPC](#user-content-paper-mpc)

**5. 同一条信息，为什么不同投资者会采取不同动作？** RoleCast 用历史持仓把市场参与者分成七类，为各类老师找能复现其持仓变化的角色说明。随后让学生自己写推理和持仓预测，老师逐词给反馈。论文把这些模拟持仓汇总成一个价格估计，用历史测试区间比较直接预测和角色蒸馏。[跳到 RoleCast](#user-content-paper-role)

## 本期范围与核对

检索窗口为北京时间 2026-11-14 至 2026-12-14 09:15。入选五篇，按去版本 arXiv ID、DOI、规范 URL 和标题与全仓索引及历史清单交叉核对。RISE-DMD 已修订，首发按 v1 计算，同一论文只入选一次。代码核对指检查公开入口和文件，实验数字来自原论文。

<a name="paper-tts"></a>
<a name="user-content-paper-tts"></a>

## 1. Rethinking Post-Training for Expressive Zero-Shot Text-to-Speech

**首发** 2026-11-17 · [arXiv](https://arxiv.org/abs/2611.19787) · [PDF v1](https://arxiv.org/pdf/2611.19787v1) · [作者样例](https://hujingbin1.github.io/TTS-Post-Train/)

### 问题与机制

**原文事实。** 同一个音色可以有平静或活泼等不同韵律。零样本 TTS 借短参考学习说话人身份，也容易照搬参考语气。作者依次做偏好对齐、组级奖励强化和条件自蒸馏。第三阶段将同一目标文字配平淡与表现力强两种参考，学生从弱参考生成音频 token，教师用强参考给当前学生前缀打分，部署只有学生的普通一路输入。论文的原架构相关图描述的是数据流水线，模型沿用 Qwen3-TTS。

![语音韵律原论文图 1](assets/tts-fig1.png)

**图 1，PDF 第 2 页。** 从场景库造句开始，老师候选一条、学生候选十条，经 ASR、韵律偏好复核和换音色扩充，最后用 WER、声音相似度和声学质评分过滤。它描绘第一阶段偏好数据构造，第三阶段使用的是配成强弱参考的另一批数据。

### 三段训练目标与算例

```math
\begin{aligned}
\ell_\theta(y\mid c)&=\log\frac{\pi_\theta(y\mid c)}{\pi_{\rm ref}(y\mid c)},\\
L_{\rm DPO}&=-\mathbb E_{(c,y_w,y_l)\sim\mathcal D}
\log\sigma\big(\beta[\ell_\theta(y_w\mid c)-\ell_\theta(y_l\mid c)]\big),\\
R&=w_P R_P+w_U R_U+w_W R_W+w_S R_S .
\end{aligned}
```

$`c`$ 为目标文字与参考音频，$`y_w,y_l`$ 是偏好与不偏好样本，$`\mathcal D`$ 为经过筛选的对，$`\pi_{\rm ref}`$ 是冻结初始模型，$`\sigma`$ 为 sigmoid，$`\beta`$ 设参考强度。两条序列的相对参考优势做差后形成偏好 logit；对该差求导得 $`-\beta[1-\sigma(\beta\,\mathrm{gap})]`$，预测仍不够偏向优胜样本时拉力更强。第二阶段的 $`P,U,W,S`$ 分别代表 Gemini 韵律判断、UTMOS 声学质量、WER 口径的可懂度和音色相似，$`w`$ 是各自权重，默认韵律和相似各 1.0，另外两项各 0.1。GSPO 用同一上下文的候选均分和标准差形成相对优势，再用对每词平均的序列重要性比更新；参见官方 GSPO 目标，本文未给出所有裁剪超参。

```math
\begin{aligned}
p_t(v)&=\pi_\theta(v\mid c_w,y_{\lt t}),\quad q_t(v)=\pi_{\rm teacher}(v\mid c_s,y_{\lt t}),\\
m_t&=(p_t+q_t)/2,\\
L_{\rm OPSD}&=\frac{1}{2T}\sum_{t=1}^T
[D_{\rm KL}(p_t\Vert m_t)+D_{\rm KL}(q_t\Vert m_t)],\\
L_{\rm ST}&=-\frac1T\sum_{t=1}^T\mathrm{sg}[\log q_t(y_t)-\log p_t(y_t)]\log p_t(y_t).
\end{aligned}
```

$`c_w,c_s`$ 分别给弱、强参考，$`v`$ 枚举下一语音 token，$`y_{\lt t}`$ 是学生已生成前缀，$`q_t`$ 在梯度里停住，$`T`$ 是语音 token 长度，$`m_t`$ 是两者均值。各自到中间分布的 KL 求平均得到对称 JSD。ST 中 $`y_t`$ 由学生采样，$`\mathrm{sg}`$ 固定权重；把对数似然比乘 score function 对样本求期望，会得到固定前缀反向 KL 的梯度，差一个对数概率梯度的零均值项。因此这是更省计算的不同目标。**本文推演。** 若两种节奏候选的学生概率为 0.2/0.8、老师 0.8/0.2，中间分布各半，JSD 约 0.193 nats；采到老师更认同的第一个候选时，ST 的反馈 $`\log(0.8/0.2)=1.386`$，促使学生更常选择它。数字只演示更新方向。

### 数据、实现、成本

```text
筛偏好对，以冻结底模为参考训练 DPO
从所选检查点做 GSPO，对同一句的多条语音按四种目标评分
将弱参考给学生，强参考给教师，保持目标句和学生前缀一致
匹配完整下一词分布，或用本文给的采样反馈做消融
部署只用普通参考和文字生成
```

**原文事实。** 骨干 Qwen3-TTS-12Hz-1.7B-Base。第一阶段三轮，基础配置 150k 音频/30 人，扩充配置 20k/500 人，来自 Gemini 生成与从 Emilia 采样的说话人扩充。第二阶段沿选定检查点再训一轮（默认每题 4 样本，批 64），第三阶段 2k/500 人再一轮。训练监督和 ABX 按说明用于研究对照。**原文未披露。** 作者样例页可听三阶段结果，未找到该论文专用训练代码或配对数据的公共下载入口，硬件及 GPU 小时未披露。底座代码和文中筛选规则可辅助复建，对齐效果仍依赖听评和专用评分模型。

### 对照、图表和局限

![语音韵律原论文表 1](assets/tts-table1.png)

**表 1，PDF 第 3 页。** 以 BASE、SFT、DPO、GSPO、OPSD 为行，先看 5 位见过和 5 位未见说话者的结果，再看英中客观指标和主观评分。GSPO 到 OPSD，总体 Emotion 69.6→81.2、副语言 66.3→73.9，未见说话者 Emotion 54.6→72.4。英/中音色 SIM 相比 BASE 分别由 0.72/0.77 降至 0.59/0.67，主观相似评分 4.00→3.80。固定 20k 偏好对将说话人数 100 增至 500，表 2 中六个维度有五个提升；去韵律奖励使单说话者 Emotion 从 92.3 掉到 62.9。表 3 中全词表 JSD 的 SIM 0.59、采样版 0.57，WER 1.55 对 1.53。以表格为准，正文有一处括号把 SIM 顺序写反。

![语音韵律原论文图 2](assets/tts-fig2.png)

**图 2，PDF 第 4 页。** 20 位听者、3,360 次 ABX 配对。上图同模型用强/弱参考，强参考获选 75.7%、弱参考 19.2%；下图固定弱参考比较模型，OPSD 67.4%、基线 25.7%。看每位测试说话者的条形和平均，剩余比例是平局；偏好结果和音色保真指标回答不同问题。**局限。** 少量说话人的听评、自动打分与跨域语言表现不能互相替代，音色与表达仍有取舍。

<a name="paper-rise"></a>
<a name="user-content-paper-rise"></a>


## 2. RISE-DMD: Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization

**首发** 2026-12-02 · [arXiv 版本记录](https://arxiv.org/abs/2612.01483) · [核对的 PDF v1](https://arxiv.org/pdf/2612.01483v1) · [作者代码快照](https://github.com/LiHuaMao0810/RISE-DMD-open/tree/47e9e45b5c98beb2e0becd9d8c25beff3779d76c)

### 问题与机制

**原文事实。** 若少步学生已经接近原本老师的分布，给固定老师的 DMD 梯度乘上奖励权重也可能没有新的方向。RISE-DMD 每轮让当前四步学生生成一批图并拿到黑盒分数，学习两个速度场。Fake Score 描述当前学生输出，Reward Score 用同批样本按奖励拆成正负监督，在旧目标上学改进方向。更新两个场后固定它们，让学生通过 DMD 匹配改进边际。下一轮学生重新采样，目标场随之变化。

![RISE-DMD 原论文图 2](assets/rise-fig2.png)

**图 2，PDF 第 5 页。** 左侧生成与评分，中间先更新 Fake Score 再更新 Reward Score，右侧冻结二者更新四步学生。旧场来自 Reward Score 的 EMA；学生分布估计却由 Fake Score 提供。部署只用四步学生。

### 从奖励到去噪方向

```math
\begin{aligned}
x_t&=(1-t)x_0+t\epsilon,\qquad u_t=\epsilon-x_0,\\
L_{\rm fake}&=\mathbb E\|\widehat v_\phi(x_t,t)-u_t\|_2^2,\\
v^\pm&=\bar v\pm\beta(v_\theta-\bar v),\\
L_{\rm RS}&=\mathbb E\!\left[
\frac{r}{\beta}\|v^+-u_t\|^2+
\frac{1-r}{\beta}\|v^--u_t\|^2
+\lambda_{\rm ref}\|v_\theta-v_{\rm ref}\|^2\right].
\end{aligned}
```

$`x_0`$ 是当前学生按提示生成的 latent，$`\epsilon`$ 是高斯噪声，$`x_t`$ 为前向混合，$`u_t`$ 是该路径对时间的导数，$`\phi`$ 为学生参数，$`\widehat v_\phi`$ 是单独训练的 Fake Score 对学生边际速度的估计。$`\bar v`$ 是停止梯度的上一轮 Reward Score EMA，$`v_\theta`$ 是待更新场，$`\beta`$ 决定两支偏移量，$`r\in[0,1]`$ 为按同提示候选归一化、裁剪后的标量分数，$`1-r`$ 偏重较差样本，$`v_{\rm ref}`$ 是冻结参考。两项在相同学生样本计算，偏好评分器无需可微。

```math
\begin{aligned}
v^\star-\bar v
&=\beta^{-1}\mathbb E[(2r-1)(u_t-\bar v)\mid x_t],\\
q_t&\propto p_{\phi,t}\exp(2\bar r_t/\beta),\qquad
\bar r_t=\mathbb E[r\mid x_t],\\
q_t^{\rm reg}&\propto p_{\phi,t}^{\rho}p_{\rm ref,t}^{1-\rho}
\exp\big(2\bar r_t/(\beta+\lambda_{\rm ref})\big),\quad
\rho=\frac{\beta}{\beta+\lambda_{\rm ref}} .
\end{aligned}
```

**推导。** 固定加噪位置，取 $`d=v_\theta-\bar v`$ 展开，无正则时得到与 $`d`$ 有关的二次项 $`\beta\|d\|^2`$ 与线性项 $`-2d^\top\mathbb E[(2r-1)(u_t-\bar v)\mid x_t]`$，求导归零得到第一式。理想旧场若等于学生的条件平均速度，高斯后验求导恒等式将剩余项写成 $`(2\xi_t/\beta)\nabla_{x_t}\bar r_t`$，$`\xi_t`$ 仅依赖时刻与噪声日程。速度差还等于 $`\xi_t\nabla_{x_t}\log(q_t/p_{\phi,t})`$，积分并归一化得到第二式。加参考场的平方正则后，最优速度为 $`\rho v^\star+(1-\rho)v_{\rm ref}`$；从速度转换到对数密度比是线性的，故密度做几何混合，得到第三式。实际 EMA 不是精确当前边际，结论不能当作真实训练逐次等价。

```math
\begin{aligned}
L_{\rm student}&=L_{\rm DMD}(v^{\rm new}_{\rm EMA},\widehat v_\phi),\\
\nabla_\phi D_{\rm KL}(p_{\phi,t}\Vert q_t^{\rm reg})
&=\frac{\lambda_{\rm ref}}{\beta+\lambda_{\rm ref}}
\nabla_\phi D_{\rm KL}(p_{\phi,t}\Vert p_{\rm ref,t})
-\frac{2}{\beta+\lambda_{\rm ref}}\nabla_\phi\mathbb E_{p_{\phi,t}}\bar r_t .
\end{aligned}
```

局部学生更新固定目标的构造来源，尤其固定第一式密度上倾斜前的学生锚，再在当前参数处取导。将对数目标代入 KL，当前锚相对自身的 KL 一阶导为零，留下参考约束和奖励上升，DMD 实际用两场差近似。**本文推演。** 两区域当前各半，条件平均奖励 0.8、0.2，若 $`\beta=1,\lambda_{\rm ref}=0`$，理想目标高分区比重为 $`\exp(1.6)/[\exp(1.6)+\exp(0.4)]\approx0.769`$。均匀参考下令 $`\lambda_{\rm ref}=1`$，比重约 0.646。不是实验数字。

### 实现、成本与实验

```text
四步学生按提示生成同一批正负候选，黑盒评分并归一化
给同一批生成 latent 随机加噪，先回归 Fake Score
冻结旧 EMA 与参考，按正负奖励分支更新 Reward Score
更新 EMA，冻结两个场，计算 DMD 更新学生
用新学生重新采样，推理仅跑四步学生
```

**原文事实。** SD3.5 Medium（官方卡约 2.5B）或 Sana 1.6B，主对照共同用 DMD 初始化、提示流、四步 Euler 采样、900 次奖励更新。每更新 48 组×24 样本，主奖励 PickScore、CLIPScore、HPSv2.1。训练 LoRA rank 32、alpha 64，场与学生分别适配。八张 A100 奖励阶段 212.6 GPU 小时，不含共用暖启；两阶段 DiffusionNFT→DMD 对照报告教师 212.0、学生 17.7 GPU 小时。两者四步学生对照相近，但训练样本数不同，当前方法约 103.68 万自产图。作者仓库提供训练、配置、评估脚本和检查点入口。

![RISE-DMD 原论文表 1](assets/rise-table1.png)

**表 1，PDF 第 7 页。** 2,048 个 Pick-a-Pic 提示、三个生成随机种子，比较 DMD/DMDR/RT-DM/TDM-R1 等。RISE-DMD PickScore 22.984，DMDR 22.818；留出 ImageReward 1.519 对 1.458；CLIPScore 0.29208 与 0.29210 几乎相同。本期采用表格的五项最高均值，正文部分概述说六项，不能覆盖表内差异。另以 OCR 奖励训练，四步 OCR 0.425→0.925，TDM-R1 得 0.946，却有较低图像偏好及更低的 LPIPS 多样性。

![RISE-DMD 原论文图 5](assets/rise-fig5.png)

**图 5，PDF 第 10 页。** 看最初 200 次更新内，不同奖励场目标的影像评估曲线。这里固定学生初始化、输出步数与提示，区分正负双分支、其他奖励重加权方式。配合图 4 可见改变旧场来源也会影响稳定性。**局限。** 奖励代理分数、四步设置和固定图像家族限制外推，高分可能伴随多样性下降；公开脚本已静态核对，未重跑训练。

<a name="paper-delay"></a>
<a name="user-content-paper-delay"></a>

## 3. DelayOPSD: On-Policy Self-Distillation from a Synchronous Teacher for Real-time Asynchronous Policies

**首发** 2026-11-24 · [arXiv](https://arxiv.org/abs/2611.30534) · [PDF v1](https://arxiv.org/pdf/2611.30534v1) · [作者代码快照](https://github.com/present091/DelayOPSD/tree/5766075fdc419325271694160450fd5845afffd4)

### 问题与机制

**原文事实。** 每次都停下来规划会拖慢执行。边动边算能让动作不断，但新动作块执行时其观察已过时。学生在规划开始时读旧观测和正在执行的前缀，冻结同步老师在块接管时读新观测。两者只比较对应同一物理时间的动作后缀，且使用当前学生自己的去噪中间状态。作者默认用初始学生的真实延迟轨迹离线收集物理上下文，一次固定；去噪路径仍随训练更新。论文将前者与不断重采的方案单独对照。

![DelayOPSD 原论文图 2](assets/delay-fig2.png)

**图 2，PDF 第 3 页。** 可沿时间线读同步停等与异步重叠两种执行。对齐老师与学生对应同一物理位置的后缀，再看流时间轴上两路在相同噪声动作处比较速度。教师不进入实际部署。

### 目标、界与可手算例子

```math
\begin{aligned}
c_t&=(o_t,p_t),\quad \Delta\tau=1/N,\quad
a^{\tau+\Delta\tau}=a^\tau+\Delta\tau\,v_S(a^\tau,\tau\mid c_t),\\
\ell(c_t,o_{t+K})&=\mathbb E_{\epsilon,\tau}\|
v_S(a^\tau,\tau\mid c_t)-\mathrm{sg}(v_T(a^\tau,\tau\mid o_{t+K}))\|_w^2,\\
L&=\mathbb E_{(K,c_t,o_{t+K})\sim\mathcal B}\ell(c_t,o_{t+K}).
\end{aligned}
```

$`t`$ 为控制时刻，$`K`$ 是推理等待的控制步数，$`R`$ 是重规划间隔，$`H`$ 为动作块长度。$`o_t,o_{t+K}`$ 是旧观察和生效时观察，$`p_t`$ 是等待时执行的已承诺动作。$`\tau`$ 是去噪时间，$`N`$ 为 Euler 步数，$`\epsilon`$ 是起始噪声，$`a^\tau`$ 是学生长 $`H-K`$ 的噪声动作后缀，采样路径停止反传。$`v_S`$ 以已完成去噪的旧前缀为条件，$`v_T`$ 输入新观察且掩去其块中不重叠的末尾 $`K`$ 格，取相同时间段的输出。$`\|\cdot\|_w`$ 用递减位置权更关注即将使用的动作。SmolVLA 因动作 token 因果结构直接用同期底模，非因果的其他骨干先按同样掩码短训再冻结。仿真蒸馏无独立 RL 奖励，实际机械臂小数据增加示教流匹配辅助。

```math
\begin{aligned}
D_{\rm KL}(P_\theta\Vert P^\star)
&=\sum_{t\in\mathcal T}\mathbb E_{P_\theta}
D_{\rm KL}(\pi_\theta(\cdot\mid c_t)\Vert\pi_T(\cdot\mid o_{t+K})),\\
D_{\rm KL}(\pi_\theta\Vert\pi_T)&\le
\sqrt{B\ell/(1-\rho)},\\
\mathbb E[\|v_S-v_T\|_w^2\mid c_t,a^\tau,\tau]
&=\|v_S-\bar v_T\|_w^2+
\mathbb E[\|v_T-\bar v_T\|_w^2\mid c_t,a^\tau,\tau].
\end{aligned}
```

$`P_\theta`$ 与 $`P^\star`$ 分别为学生与同调度下见新观察的参考轨迹分布，$`\mathcal T`$ 是各次重规划时刻，$`\pi`$ 为动作后缀分布。对联合轨迹用 KL 链式法则，公共环境转移项抵消，保留各次策略差。第二行假设后缀封闭、有正密度及光滑性。将确定性流的 KL 变化率写成学生轨迹下速度差与 score 差的内积并积分，用 Cauchy–Schwarz 与 score 差上界 $`B`$、欧拉映射的 Lipschitz 比 $`\rho\lt1`$ 得右侧。它引导使用学生状态做代理损失，不保证真实部署成功率。$`\bar v_T`$ 是给定学生条件后对可能新观测的教师平均，末式由加减均值展开，交叉项因零条件均值消失。**本文推演。** 若两种新观测等可能，老师分别给速度 0.2 与 1.0，学生最优为 0.6，仍有 0.16 的最小均方误差。若已执行动作可以区分两种情况，才可能消掉这一项。

### 数据、实现与实验

```text
用同步底模在各延迟下运行，记录旧观测、已执行前缀和新观测
保留有用的失败轨迹；在无法同步完成的场景按论文规则过滤
每步从固定缓冲抽一段，重新运行当前学生去噪至随机时刻
冻结路径与教师，匹配重叠后缀的速度
部署时只并行运行学生，不额外调用老师或预测模块
```

**原文事实。** LIBERO 4 套×10 任务，11 种延迟共 17,600 轨迹，340K 对观察过滤后 253K，示教对照 273K 帧。SmolVLA 与 π0.5 用 LoRA 及可训练动作模块，SmolVLA rank 16、10K 次、批 8、AdamW 峰值 $`3\times10^{-5}`$，EMA 0.999。三种仿真配置收集/准备/蒸馏分别为 SmolVLA 11.4/0/6.6、π0.5 18.5/3.1/16.9、Kinetix 7.7/1.5/5.2 GPU 小时，3090 或 4090。机械臂采用 π0.5，100 条延迟训练回合，2 个任务。**原文未披露。** 论文没有为每种改造给精确新增可训练参数总数。训练和采集脚本公开，核对版本的多个学生检查点列为待发布。

![DelayOPSD 原论文图 3](assets/delay-fig3.png)

**图 3，PDF 第 6 页。** 随延迟读成功率，相同骨干和配方分别比较朴素异步、RTC、训练版 RTC 及带模拟器未来状态的特权对照。SmolVLA 10 步朴素 70.4%，示教监督 70.2%，DelayOPSD 78.7%。在保持延迟场景不变的去噪状态消融中，重加噪教师为 73.5%，重加噪学生 77.0%，原学生路径为 78.7%，后两者在跨延迟平均差异不显著，不能将所有增益归给保留原路径。

![DelayOPSD 原论文表 5](assets/delay-table5.png)

**表 5，PDF 第 8 页。** 机械臂 30 Hz、15 步延迟，五个未见场景每任务各十次。朴素异步、RTC、本文成功率 46%、49%、62%，成功回合耗时 30.4、30.0、29.5 秒，块切换的速度变化量中位数为 0.079、0.053、0.030 rad/step。同步对照成功 59%、耗时 40.7 秒。**局限。** 老师自身失败、外部扰动以及超出固定训练延迟都会限制性能，真实机器人只涵盖两任务，不宜把无须停等解释为已有通用安全保证。

<a name="paper-mpc"></a>
<a name="user-content-paper-mpc"></a>


## 4. From Self-Play RL to Constrained Control: Distilling DiffMPC Students with DAgger

**首发** 2026-11-20 · [arXiv](https://arxiv.org/abs/2611.25197) · [PDF v1](https://arxiv.org/pdf/2611.25197v1) · [作者代码快照](https://github.com/lucahart/selfplay-to-mpc/tree/d327a951a2d3eb0ecbdd3b4c5952fcb5a593caae)

### 问题与方法

**原文事实。** 在已有 PPO 仿真驾驶策略中加显式约束，直接替换动作头会改变决策。论文复制老师的观测编码器及骨干，在学生动作头里预测跟踪参考、代价和各预测步的权重，再通过可反传的优化器选动作。DAgger 首先让老师执行，然后逐渐切换到学生，老师仍给每个访问状态产生动作标签。本文关注这种约束进入后训练的方式，所有结果为仿真评估。

![DiffMPC 原论文图 1](assets/mpc-fig1.png)

**图 1，PDF 第 6 页。** 左边老师在 63 个离散动作中取最大者并解码成连续标签；右边学生通过转接头给出优化目标与权重，由 WarpMPC 规划后只读第一步。环境由混合策略控制，梯度走学生的优化器，教师只出标签。

### 代价、约束与蒸馏损失

```math
\begin{aligned}
J&=\sum_{k=0}^{T-1}\frac{\kappa_k}{2}
(\tau_k-\bar\tau_k)^\top\mathrm{diag}(\widetilde q_k)(\tau_k-\bar\tau_k)\\
&\quad+\sum_{k=1}^{T-1}\kappa_k\left(\sum_h s_{kh}+\sum_i \xi_{ki}\right),\\
x_0&=\widehat x_0,\qquad x_{k+1}=f(x_k,u_k),\quad
u_{\min}\le u_k\le u_{\max},\\
&n_{kh}^\top p_k-b_{kh}\le s_{kh},\quad s_{kh}\ge0,\\
&\sqrt{[((p_k-c_{ki})^\top h_i)/a_i]^2+
[(h_i\times(p_k-c_{ki}))/b_i]^2+10^{-4}}+\xi_{ki}\ge1,\quad \xi_{ki}\ge0 .
\end{aligned}
```

$`k`$ 是未来预测节点，$`T`$ 为时域，$`\tau_k=(x_k,u_k)`$ 含预测状态与控制，$`\bar\tau_k`$ 是网络给的跟踪目标，$`\widehat x_0`$ 为当前测量，$`f`$ 为自行车运动模型，$`\kappa_k`$ 给节点整体权重，$`\widetilde q_k`$ 为状态和控制各分量的代价。$`p_k`$ 是预测位置，$`n_{kh},b_{kh}`$ 是左右道路半平面法向和截距，$`s_{kh}`$ 为越界松弛。$`c_{ki},h_i,a_i,b_i`$ 是第 $`i`$ 个参与者预测中心、朝向、椭圆纵横半轴，二维叉积给横向分量，$`\xi_{ki}`$ 容许软约束违背。归一化距离大于等于 1 对应在椭圆外。逐次二次规划在上轮参考附近线性化动力学与椭圆，求解近似 QP，再由 KKT 条件隐式求导。松弛保证冲突条件仍有训练梯度，不能保证零违约。

```math
\begin{aligned}
\widetilde q_{kj}&=(1-2\varepsilon)
\mathrm{softmax}(z_{5:10,k})_j+\varepsilon\,\mathbf1[j\in\{a,\omega\}],\\
\kappa_k&=1+0.75\tanh(z_{11,k}-T^{-1}\sum_lz_{11,l}),\\
L&=\frac{1}{2B}\sum_{b=1}^{B}\left\|
(u_{0,b}(\theta)-u_b^\star)\oslash
\left[(u_{\max}-u_{\min})/2\right]\right\|_2^2.
\end{aligned}
```

$`j`$ 枚举六个有非零权重的分量（横移、朝向、速度、转向、加速度 $`a`$、转向速率 $`\omega`$），纵向位置权重固定零。$`z`$ 为头部输出，$`\varepsilon=0.01`$ 为两控制权重保底，因此六项和为 $`1-2\varepsilon+2\varepsilon=1`$。代价总量固定能让统一松弛价格有意义；节点整体乘权同时缩放轨迹与松弛。$`u_{0,b}`$ 是第 $`b`$ 个规划的首动作，$`u_b^\star`$ 是教师标签，$`\oslash`$ 按控制量允许半幅逐项缩放，$`B`$ 为批量。对首动作求导得标准化平方残差的线性梯度，再通过求解器回到网络。**本文推演。** 简化到一维，跟踪目标 1.1，要求不超过 1，若两种价格均为 1，直接跟踪的松弛成本为 0.10，取边界 1 的平方成本仅 0.005。两候选比较展示为何模型可牺牲少量跟踪误差；真实问题同时存在多个节点和可行性条件。

### 训练、代码与结果

```text
在 PufferDrive 用 PPO 自博弈训练 4×512 与 4×1024 教师
复制观测编码和骨干，接线性适配器及可微 MPC
初期教师控制，4M 到 12M 标签逐步改由学生控制
每一步在实际访问状态读教师动作，归一化后回归学生首动作
按 CARLA 验证场景的失败率选择检查点，评估测试地图
```

**原文事实。** 两教师在分阶段 CARLA/nuPlan 数据上约 11 亿和 79 亿模拟步。教师 PPO 回报含目标、碰撞、出界、舒适等，课程将碰撞惩罚从 2 增至 4；学生用动作监督，无新增 RL 奖励。学生 Adam、学习率 $`3\times10^{-4}`$、批 1024，验证间隔千万标签，九个种子分别跑。MPC 十节点，仿真窗口约 1 秒。单 RTX 5090 下，受约束学生小/大配置约 2.8–4.7 / 2.0–3.3 小时，教师约 1 / 11.4 小时，因此「不超过教师成本 30%」只对大配置成立。核对仓库的训练入口、设置和蒸馏缓冲代码；未运行大规模实验。

![DiffMPC 原论文表 1](assets/mpc-table1.png)

**表 1，PDF 第 9 页。** 每个骨干分别比较教师、连续 MLP、无状态约束 DiffMPC、受约束 DiffMPC。CARLA 1,000、nuPlan 3,645、未见 Waymo 1,000 个模拟场景；Goals 是每车达目标数，Failures 是碰撞率和驶离道路率之和。小教师 CARLA 失败 0.245，受约束 0.180；大教师 Waymo 0.059，受约束 0.046，CARLA 0.052 对 0.053。目标数接近，不把全部差距归于行驶更少。

![DiffMPC 原论文表 7](assets/mpc-table7.png)

**表 7，PDF 第 18 页。** 在 250 个 CARLA 验证场景中，未经约束训练的学生仅在评估加道路/再加椭圆，失败从 0.045 到 0.135/0.307；训练时加入固定和及节点权后为 0.050。比较的是大模型单次运行，说明训练时适配有用，同时不能将每行差值视为统计稳健。**局限。** 使用模拟真值地图和参与者状态、椭圆为近似，松弛与线性化不提供真实道路整体安全证明。

<a name="paper-role"></a>
<a name="user-content-paper-role"></a>

## 5. Don't Model the Price, Model the Investors: Price Forecasting through Agent Role Learning with On-Policy Distillation

**首发** 2026-11-30 · [arXiv](https://arxiv.org/abs/2611.37390) · [PDF v1](https://arxiv.org/pdf/2611.37390v1)

### 问题与机制

**原文事实。** 直接预测下一季度价格可能只学到价格延续。RoleCast 先模拟七类投资者的持仓变化，再将其总量汇总。作者从训练示例归纳角色描述，用真实披露持仓作为结果奖励做 GRPO，按验证持仓误差选老师。第二阶段学生从相同信息和角色出发生成自己的推理与持仓，选定冻结老师在学生前缀上逐词评估。这里讲论文的历史预测实验与蒸馏方法。

![RoleCast 原论文图 3](assets/role-fig3.png)

**图 3，PDF 第 3 页。** 上排输入历史数值与文档，经多类行为代理输出持仓，再聚合。下排左边用持仓奖做 GRPO 与角色筛选，右边用共享前缀的教师 log-prob 给学生密集反馈。试验口径比较未来价格预测误差和持仓预测误差。

### 角色奖励、OPD 与汇总

```math
\begin{aligned}
z_i&=(V_i,D_i,R_i^{\rm prompt},U_i),\\
r_i^{(g)}&=\lambda_r\mathbf1[\mathrm{format}(\tau_i^{(g)})]
-\lambda_q\,\ell_\delta(\widehat q_i^{(g)}-q_i),\\
A_i^{(g)}&=(r_i^{(g)}-\mathrm{mean}_j r_i^{(j)})/
\mathrm{std}_j r_i^{(j)},\\
\ell_\delta(e)&=\begin{cases} e^2/2,&|e|\le\delta\\
\delta(|e|-\delta/2),&|e|\gt\delta\end{cases}.
\end{aligned}
```

$`i`$ 为投资者类，$`z_i`$ 的四元是类型标签、角色文本、系统提示和用户提示，$`g,j`$ 索引同题 GRPO 候选，$`\tau_i^{(g)}`$ 含推理和数值持仓，$`\lambda_r,\lambda_q`$ 调格式奖和持仓误差罚，$`\widehat q,q`$ 为预测和观测。Huber 中 $`e`$ 为误差、$`\delta`$ 为转折点，拼接时两段值和一阶导连续，故小误差平方惩罚，大误差梯度幅度有上限。组内标准化构成优势。原文式 (6) 的 min 项缺少可读第二分支，按标准 GRPO 理解为带裁剪的似然比与优势，但论文未给足信息重建完整超参。研究的验证决策只用验证集持仓误差排序，不能证明角色文本是真实动机。

```math
\begin{aligned}
S_m&=(X_t,z_i,y_{\lt m}),\qquad y_m\sim\pi_\phi(\cdot\mid S_m),\\
d_m&=\log\pi_{\rm tea}(y_m\mid S_m)-\log\pi_\phi(y_m\mid S_m),\\
\mathbb E[-d_m\mid S_m]&=D_{\rm KL}(\pi_\phi\Vert\pi_{\rm tea}),\\
L_{\rm surrogate}&=-\mathbb E\sum_m \mathrm{sg}(d_m)\log\pi_\phi(y_m\mid S_m),\\
\widehat P_{t+1}&=\widehat Q_{t+1}/S_t,\quad
\widehat Q_{t+1}=\sum_{i=1}^{N}\widehat q_{i,t+1}.
\end{aligned}
```

$`X_t`$ 是季度文字和历史交易数值，$`y_{\lt m}`$ 是学生前缀，$`\pi_\phi,\pi_{\rm tea}`$ 为学生和冻结 GRPO 教师，$`d_m`$ 直接比较同一个 token 的对数概率。对学生分布求期望即第三式；冻结同一前缀后，反向 KL 的额外常数 score-function 项期望为零，得第四式的固定反馈梯度。原文式 (13) 用 $`L`$ 标记包含 $`\nabla_\phi\log\pi_\phi`$ 的量，这里明确把它写成标量代理和对应梯度，而非当作原式逐字搬运。$`N=7`$，末式保留原文聚合，$`S_t`$ 是流通股数量，$`\widehat q`$ 原文称持仓，若输入是股数则除股数只能得无量纲比例，要按价格解释需确认价值量或换算定义，正文未给出足以独立校验这一口径的原始字段映射。

**本文推演。** 若某句出现「检查日期」与「跳过」两选择，学生概率 0.25/0.75，老师 0.75/0.25，则采到第一个得到 $`\log 3`$，第二个得到 $`-\log 3`$；负反馈的期望为反向 KL，约 0.549 nats。这里用普通序列的选择解释训练，不预测某只股票。

### 数据、实现与成本

```text
按持仓数据划分七类，为同类从训练示例生成候选角色
对各候选做 GRPO，按持仓误差选出教师并冻结
用当前学生采样同上下文下的完整推理和数值输出
老师重评分学生 token，用对数比作为稠密反馈训练 LoRA
在历史评估中汇总各模型的持仓输出并计算预测误差
```

**原文事实。** 底座 Qwen2.5-7B-Instruct；候选由 GPT-5.4-mini 用训练集的十组样例生成，GRPO 500 步、每题 4 个样本、学习率 $`10^{-6}`$、KL 系数 0.02、温度 0.9。OPD 300 步、八题/步，使用 LoRA、每题一轨、温度 0.9、top-p 0.95、AdamW 学习率 $`10^{-5}`$。S&P 500 成分期间 2014Q2 至 2024Q3，价格/股数来自 CRSP，持仓为 Thomson Reuters 汇总的 13F，文本为 SEC EDGAR 的 MD&A，历史日行情来自 Yahoo Finance。作者设季度末后 45 天信息截止。**原文未披露。** 未找到作者专用训练代码、全量切分及训练显存/时长，不同数据授权也影响复现；预训练时间重叠和组别持仓口径需另做检验。

### 原表、消融与局限

![RoleCast 原论文表 3](assets/role-table3.png)

**表 3，PDF 第 6 页。** 直接用 GRPO 老师的价格 MAPE 12.40、MAE 25.02，蒸馏后 10.03、21.05；对照含纯角色提示、正向与直接反向 KL 两种。作者把正向 KL 那行称为 Off-Policy，正文却说也用学生自身采样，因此表主要支持目标形式与完整配方的比较，不能把差异全部归因于采样分布。完整模型相对表中最强先验时间序列基线 ChatTime 的 MAPE 10.57 有约 5.1% 相对降幅，WAPE 10.31 对 10.24 约 0.7%。

![RoleCast 原论文图 6](assets/role-fig6.png)

**图 6，PDF 第 7 页。** 一个共同的 GRPO 检查点继续各 300 步，左图横轴训练步与 MAE，右图比较持仓与价格估计/误差的波动。OPD 曲线在该比较内更低、更平稳。共同训练步数不等同于项目披露了 GPU 时间。**局限。** 测的是历史预测误差，尚未给交易成本、样本外实时表现等证据。角色分组误差和数据获取口径可能随时期变化。

## 补基础

- 先理解「学生自己生成，教师对同一前缀评分」。 [Thinking Machines Lab 的 OPD 文章](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏训练器](https://huggingface.co/docs/trl/distillation_trainer) · [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)
- 语音训练的偏好和组级奖励可从两种目标入门。 [Qwen3-TTS 官方代码](https://github.com/QwenLM/Qwen3-TTS) · [TRL DPO 文档](https://huggingface.co/docs/trl/dpo_trainer) · [Qwen GSPO 作者博客](https://qwenlm.github.io/blog/gspo/)
- 学习速度场、边际分布和求解器时，可从这些公开资料读起。 [Flow Matching 原论文](https://arxiv.org/abs/2210.02747) · [DiffusionNFT 代码](https://github.com/NVlabs/DiffusionNFT) · [Differentiable MPC 原论文](https://arxiv.org/abs/1810.13400)
