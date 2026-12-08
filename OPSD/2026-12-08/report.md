# OPD 与 OPSD 论文精读 · 2026 年 12 月 8 日

## 先读这五篇

**1. DWC｜学生可以只答一部分，老师也只点评一部分。** 常见的在线蒸馏让小模型把答案写完，再让老师对每一步的所有候选词打分。DWC 先让老师只比较学生实际选到的词和几项备选，再把回答切成窗口，随机决定在哪段停笔。学生留下的题目前缀还能换一组选项再做一遍，减少为每一次监督都重新生成文字的开销。最后，生成端每隔几个周期才接收一次新学生权重，并清理跨版本的未完成回答。[跳到 DWC 精读](#paper-dwc)

**2. ReActOPSD｜别让老师顺着学生的错思路选动作。** 智能体的老师即使知道任务该怎么做，也可能只改写学生的解释，到了下一步仍给错动作投票。论文先用环境反馈标出应当重新考虑的节点，训练学生在这些节点主动按下「重想」键并学习可行的动作。学生在线练习时，老师只在学生按键的地方获得复盘提示，蒸馏也更重视老师比学生有把握的内容。任务成功和格式正确仍由环境反馈约束。[跳到 ReActOPSD 精读](#paper-react)

**3. VISTA｜默认问主教练，偶尔问其他教练。** 全部老师都看每道题很贵，只问最擅长这个领域的老师，又会漏掉老师之间互补的判断。VISTA 每条回答先问主老师，按一定概率加问一位辅老师，并用抽查概率来换算后者的影响。经常给出不同判断的辅老师更容易被抽到，系统也会给其他人保留被问到的机会。这样能少做前向计算，长期平均仍对应事先规定的多教师评分。[跳到 VISTA 精读](#paper-vista)

**4. Assess, Then Answer｜先辨明用户在问什么，再决定如何帮忙。** 多语言安全微调可能把正常提问也一概挡掉。作者先让评估员结合原提问和英文译文形成判断，再给老师一张结构化便签，说明哪些能答、哪些应避开、用什么语言答。老师可以自行复核，学生只看原提问和自己已写的文字，从老师每一步的选择中学习。两道提示分别调优，避免把评估员的倾向直接固定在回答里。[跳到 ATA 精读](#paper-ata)

**5. TIDE｜生成图片时，构图教练和质感教练在不同阶段接手。** 让图像看起来悦目、让细节像照片，有时会拉着模型往不同方向走。论文先训练两个老师，各自在自己擅长的去噪阶段多练习。学生沿自己的生成路线走，每次抽一个中间状态，让两个老师一起建议下一步，并随生成进度逐步把权重从构图转给真实感。学生学完一轮后，再从它出发训练下一轮老师。[跳到 TIDE 精读](#paper-tide)

## 本期范围与阅读约定

北京时间 2026 年 11 月 8 日至 12 月 8 日 09:15。以学生生成的文字、动作或连续去噪状态接受教师监督为收录条件。本期五篇都是新发布预印本，arXiv v1 提交记录为 12 月 4 日 UTC，官方 OAI 首次索引记录为 12 月 7 日。通过 arXiv 主题检索和最近更新检索发现候选，再按去版本编号、DOI、规范地址、标题及历史清单去重。文中的「原文」「本文推演」「未披露」分别表示作者报告、用于理解的推导或玩具例子，以及未能从公开材料确认的信息。实验分数来自原文，未重新训练。

OPD 的关键是**前缀由当前学生走出来**，教师在这些前缀上提供监督。OPSD 的教师和学生通常使用同一基座，教师在训练时可看额外上下文。教师是否冻结、使用何种散度、是否叠加环境奖励，因方法而异。以下各图为原论文裁图，图号、页码和校验值也见[图表来源](https://github.com/daihuangyu/papers-daily/blob/main/OPSD/2026-12-08/assets/SOURCES.md)。

<a name="paper-dwc"></a>

## 1. Distillation Without Completion: Decoupling On-Policy Distillation from Full Vocabularies and Full Rollouts

[原文与版本](https://arxiv.org/abs/2612.07748) · [PDF v1](https://arxiv.org/pdf/2612.07748v1) · [作者代码](https://github.com/dwe-lab/DWC/tree/afd53fd7176366207b86e6708128c2dae1b638e0)

### 问题与方法

**原文。** 在线蒸馏的学生要先采样，教师与学生随后对该前缀计算监督。生产一条较长回答的时间会拖住同步，小模型每个位置仍承担大词表投影、概率张量和反向传播的成本。DWC 从三处切分工作量。每位置只评固定数目的词，每次生成只承诺一段窗口，每批可以重用近期前缀并定期同步 actor。评估仍用模型正常生成完整答案。

![DWC 原论文图 3](assets/dwc-fig3.png)

**图 3，PDF 第 4 页。** 左看同一位置从全词表缩到若干选项，中看窗口提前结束以及历史位置再次抽候选，右看 actor 多周期共享权重再同步。颜色表示流程与数据归属，图中局部选择对应后面完整训练循环。基准 Full-OPD 对完成轨迹逐位置求全词表反向 KL；STOPD 截短轨迹，对已采样 token 的反向 KL 做滞后的逆概率加权。

### 公式、推导与算例

**原文。** 设 $`s_t=(x,y_{\lt t})`$ 为题目和已生成前缀，$`a_t`$ 为刚生成的 token，$`C_t`$ 含 $`a_t`$ 和 $`K-1`$ 个不重复的 actor 备选词。分数 $`z_i^S,z_i^T`$ 来自学生与冻结教师的输出头。对集合中分数分别归一化，设 $`M`$ 是有效位置，包含新位置及允许复用的位置。

```math
p_{C_t}(i)=\frac{\exp z_i^S}{\sum_{j\in C_t}\exp z_j^S},
\qquad q_{C_t}(i)=\frac{\exp z_i^T}{\sum_{j\in C_t}\exp z_j^T}
```

```math
\mathcal L_{\mathrm{Kway}}
=\frac{1}{|M|}\sum_{t\in M}\sum_{i\in C_t}
q_{C_t}(i)\log\frac{q_{C_t}(i)}{p_{C_t}(i)}
```

**本文推演。** 这是受限词表上的前向 KL。对一个位置展开可得「教师分布的常数项」加 $`-\sum_i q_{C_t}(i)z_i^S+\log\sum_i\exp z_i^S`$。后两项求导为 $`p_{C_t}(i)-q_{C_t}(i)`$。设 $`z_C^S=W_C h`$，其中 $`h`$ 为学生隐藏状态，$`W_C`$ 为候选行，链式法则给 $`\nabla_h \mathcal L_t=W_C^\top(p_C-q_C)`$。如果所有词在正概率共同出现的候选集合所形成的图中连通，局部概率比相等沿图传递，推出全局相差同一常数，归一化后全局相等。这说明零损失解的一致性。有限次训练中，受限 KL 的梯度一般与全词表梯度不同。

举例，三词学生概率为 $`(.4,.4,.2)`$，教师为 $`(.6,.3,.1)`$。只给前两项，学生看成 $`(.5,.5)`$，教师看成 $`(2/3,1/3)`$。两项梯度分别为 $`-1/6`$ 和 $`1/6`$，下降一步会提高第一项的分数并压低第二项。第三项可以在别的候选组合受到监督。这里没有答案对错奖励，损失只看两模型对候选相对概率的分歧。

**原文与本文推演。** 每窗口上限 $`S`$ 个 token，每窗后用概率 $`\rho`$ 提前停止，并受自然结束及同步边界裁剪。忽略同步边界，令 $`J`$ 是自然需要的窗口数，$`L`$ 是实际窗口数。走到第 $`j`$ 窗前必须连续 $`j-1`$ 次没停，累加该窗口被访问的概率得到期望。若 $`J=3,\rho=.1`$，期望为 $`1+.9+.81=2.71`$ 窗。

```math
\Pr(L\ge j\mid J)=(1-\rho)^{j-1},\qquad
\mathbb E[L\mid J]=\sum_{j=1}^J(1-\rho)^{j-1}
=\frac{1-(1-\rho)^J}{\rho}
```

把总用时写成观测数乘以每观测平均成本，DWC 相对 Full-OPD 的速度倍率为 $`1/(rc)`$。$`r`$ 是二者观测数量之比，$`c`$ 是平均观测成本之比，解释了为何节省单次监督成本却可能因批次路径拖长而失去总提速。

### 训练、代码与资源

**原文。** 使用 12,800 个 DAPO-Math 训练提示。学生 Qwen3-1.7B，教师 Qwen3-4B-Instruct-2507。单张 H100 80 GB，FSDP2 与 vLLM，关闭 thinking 模式，上下文 8,192，128 个生成槽，每批约 327,680 个新 token 的目标预算。配置采用 $`S=512,\rho=.1,K=16`$，每位置预备 3 组重抽选项（首组加备用组一共 64 个候选 ID 槽位），actor 与 learner 每 4 周期同步，最大滞后 3 周期。时钟到达同步点时结算已有短段并终止仍挂起的回答。代码核对到 dwc/algorithm/kway.py 中的指数噪声排名和受限前向 KL，以及 configs/dwc.toml 等逐层配置。actor 本身仍需要词表 logits 来抽样和生成候选。未运行训练。

```text
for learner_cycle in training:
    roll out actor windows on fresh or continuing prompts
    stop each trace at EOS, a geometric stop, or the sync boundary
    select fresh positions and eligible prefix-reuse positions
    gather the sampled token and the scheduled alternatives
    score only these vocabulary rows with teacher and learner
    update learner by mean restricted forward KL
    on boundary: close pending traces and refresh actor
```

### 结果、消融与局限

![DWC 原论文图 2](assets/dwc-fig2.png)

**图 2，PDF 第 2 页。** 同一单卡设置下，横条比较 Full-OPD 和 DWC 的端到端成本，并分解成不同的训练阶段。先比较总长度，再看 rollout 和模型计算所占的比例。只在 learner 侧省算力时，串行瓶颈可能转到生成端。

![DWC 原论文表 2](assets/dwc-table2.png)

**表 2，PDF 第 9 页。** 各数学基准的最终 checkpoint 正确率。DWC 更新 87 次，六项平均 55.02；100 次更新的 Full-OPD 为 53.41、STOPD 为 51.75。墙钟时间 DWC 3.32 小时、Full-OPD 5.36 小时、STOPD 3.06 小时。DWC 处理约 28.22M 新 token 加 15.17M 复用位置，Full-OPD 约 54.27M 新 token。质量和时间的结论依赖这里的预算和模型组合。

![DWC 原论文表 3](assets/dwc-table3.png)

**表 3，PDF 第 10 页。** Full-OPD 到 A5 逐项加受限词表、窗口、复用、同步；读相邻行才能定位哪个变化关联到成本。仅加受限词表的 A1 尽管降低 learner 单位开销，端到端仍需 5.93 小时。主结果的 DWC 约 3,634 个受监督位置／GPU 秒，Full-OPD 2,814，STOPD 2,974；该吞吐统计包含复用的监督位置。

**局限。** 早停改变训练看到的轨迹位置，滞后和缓存使部分数据来自近几步的策略。词表连通与零损失一致的证明没有给有限步收敛或不同模型规模上的性能保证。作者代码足以查看配置、采样与损失；不同卡数、长答案尾段尤其是需要收尾自检任务的稳定性还需实测。

<a name="paper-react"></a>

## 2. When Teachers Follow Student Errors: Restoring Action-Level Self-Distillation

[原文与版本](https://arxiv.org/abs/2612.07712) · [PDF v1](https://arxiv.org/pdf/2612.07712v1) · [作者项目页](https://leiye302.github.io/ReActOPSD-Project-Page/)

### 问题与机制

**原文。** ReAct 智能体每个环境步输出思考和动作。通常的 OPSD 会让能看到更多信息的教师打分，但强制教师看到学生已经写错的推理前缀，教师也容易把高概率留给顺着错误思路的动作。作者称为 action lock-in。方法先学会在动作前标注可疑决策，再在在线滚动中用标注触发训练专用的提示。这里精读文本环境的主证据。

![ReActOPSD 原论文图 2](assets/react-fig2.png)

**图 2，PDF 第 3 页。** 在相同学生前缀上比较通常学生、看额外上下文的教师，以及删除学生错误推理的控制条件。上部按 reasoning/action 段看 token 对数分数之差，下部看各组动作概率的质量分配。正确推理时两侧超过 96% 的概率给参考动作，错误推理时两侧不足 4%，去掉错误推理后教师重新区分动作。控制实验改变了前缀，不能直接解释为训练后的自然成功率。

![ReActOPSD 原论文图 3](assets/react-fig3.png)

**图 3，PDF 第 4 页。** 左侧先从环境轨迹定位可靠和应复盘的步，构造监督后缀。右侧学生实际行动，历史分析器只为学生主动打标的步提供事后提示。教师在带提示的同一前缀上打分，环境回报则另走 GRPO。基线 GRPO+OPSD 缺少学习到的边界标记和这条触发链。

### 公式、直觉与算例

**原文。** 第 $`i`$ 步输出 $`y_i=r_i\Vert u_i`$，$`r_i`$ 是推理，$`u_i`$ 是动作，$`h_i`$ 为环境历史，$`c_i`$ 是带额外信息的教师上下文。记第 $`j`$ 个已采样 token 为 $`y_{i,j}`$，同前缀 $`y_{i,\lt j}`$ 的教师 uplift 为

```math
e_{i,j}=\log\pi(y_{i,j}\mid c_i,y_{i,\lt j})
-\log\pi(y_{i,j}\mid h_i,y_{i,\lt j}).
```

它是两个条件概率的对数比。学生已经走错时，动作的平均 uplift 只有 0.0346 nats，低于推理的 0.234 nats，说明教师信号的集中位置。实际标记用离线复盘核验，含糊样本剔除。

**原文。** 令 $`b_i`$ 表示该步推理是否应重想，$`g_i`$ 是动作边界预测 RETHINK 的概率。监督后缀 $`u_i^\star`$ 在可靠步取记录动作，在错误步取标记后接核验过的可行动作，两种后缀都含结束 token。后缀 NLL 与边界二分类联合训练，$`\lambda_b=0.1`$ 调整二者权重。

```math
\mathcal L_{\mathrm{SFT},i}
=-\frac{1}{|u_i^\star|}\sum_j\log\pi_\theta(u^\star_{i,j}\mid h_i,r_i,u^\star_{i,\lt j})
+\lambda_b[-b_i\log g_i-(1-b_i)\log(1-g_i)].
```

**本文推演。** 设边界标记 logit 为 $`a`$，$`g_i=\sigma(a)`$，交叉熵对 $`a`$ 的梯度为 $`g_i-b_i`$。应重想时 $`b_i=1`$ 且概率仅 0.2，梯度为 −0.8，更新会提高它。此处通过后缀监督直接示范替代动作。

**原文。** 在线阶段把当前学生选出的 token 在冻结教师快照与学生上的对数概率记为 $`t_j,s_j`$。$`m_j`$ 是进入蒸馏的位置掩码，$`\mathrm{sg}`$ 停止梯度，$`\sigma`$ 是 sigmoid，$`\beta=5`$。

```math
w_j=\mathrm{sg}\!\left(\sigma(\beta[t_j-\mathrm{sg}(s_j)])\right),
\qquad
\mathcal L_{\mathrm{SD}}
=\frac{\sum_j m_jw_j(t_j-s_j)}{\sum_j m_j}.
```

**本文推演。** 权重外层已停梯度，教师固定。每个位置对参数的梯度为 $`-m_jw_j\nabla_\theta s_j/\sum_jm_j`$，即带权采样 token 的 NLL 梯度。教师给 .4、学生给 .2，差是 $`\log 2`$，门约 .970。调换概率门约 .030。较小的门表示少模仿这项，仍是正权重；不能据此说在线损失直接提高了没采到的正确动作。

**原文。** 环境给完整轨迹回报 $`R_\tau`$，格式违规再扣 $`\lambda_{\mathrm{fmt}}(1-v_\tau)`$，$`v_\tau`$ 是有效指示。每题一组轨迹，扣分后减组均值再除以组标准差稳定项，得到优势 $`A_\tau`$。若 $`r_j=\exp(s_j-s_j^{\mathrm{old}})`$ 为新旧策略概率比，核心 GRPO 项取 $`r_jA_\tau`$ 与 $`\mathrm{clip}(r_j,0.8,1.2)A_\tau`$ 中较小者；负优势再以 $`3A_\tau`$ 设下限。总损失最小化 GRPO 的负目标并加上蒸馏、参考正则与熵项。

```math
\mathcal L
=\mathcal L_{\mathrm{GRPO}}+\lambda_{\mathrm{SD}}\mathcal L_{\mathrm{SD}}
+\lambda_{\mathrm{ref}}\mathcal L_{\mathrm{ref}}-\lambda_H H(\pi_\theta).
```

参考项用 $`\min(10,e^d-d-1)`$ 的采样估计，$`d`$ 是参考策略减当前策略的 log 概率。实验中 $`\lambda_{\mathrm{SD}}=.01,\lambda_H=.001`$。评分格式、经验回报和教师 token 门分别作用于不同粒度。未触发标记的步骤仍使用静态技能提示，门应用于所有有效响应位置。

### 实现、数据与训练预算

**原文。** 文本实验用 Qwen2.5-Instruct 1.5B 和 3B 全参训练。可靠 / 错误步骤分别是 ALFWorld 10,000/6,000、WebShop 7,500/4,500、SearchQA 4,000/2,400。离线对照合法动作做筛选，在线各文本环境训练 150 次优化迭代，前两个环境每次 16 组、每组 8 条轨迹，SearchQA 128 组、每组 8 条。可在附录核对超参与日志格式。**未披露。** 没有核实 GPU 型号、总 GPU 小时及可下载训练代码。作者页的 GitHub 按钮当前禁用。

```text
build validated pairs of reasoning prefix and reference action
fit the marker and action suffix with SFT and binary marker loss
for each online batch:
    roll out the student in the environment and store actual tokens
    for each marked decision: verify a hindsight hint
    score eligible tokens with a teacher snapshot using privileged hints
    combine shaped environment return and gated token loss
evaluate by normal student interaction without teacher hints
```

### 对照、消融与复现限制

![ReActOPSD 原论文表 1 文本环境部分](assets/react-table1.png)

**表 1，PDF 第 6 页。** 取表的文本环境部分。对照同参数同任务，1.5B 的 ALFWorld Seen 成功率达到 90.71%，GRPO+OPSD 为 70.00%。ReActOPSD 的 WebShop 成功率为 71.43%，SearchQA 为 35.89%。3B 的 ALFWorld Seen 为 84.29%，GRPO+OPSD 为 72.14%。同一列的 seen、unseen、成功率和平均分各有含义，不能混成一个增益。

![ReActOPSD 原论文表 2](assets/react-table2.png)

**表 2，PDF 第 8 页。** ALFWorld 拆除组件。在 3B 上，去掉纠正目标、去掉提示分别下降 3.58、2.86 个百分点；用 API 标记替代初始化的对照下降 10.72 个百分点，后者改动了训练路径多个环节。诊断中固定 100 个起点用来比较标记条件，另选 13 个状态强制标记或禁止标记，成功率 78.85% / 8.17%。这是干预、特意选择的状态及重复采样，和自然策略上的成功率要分别理解。

**局限。** 是否真的需要纠错依赖环境反馈与可验证动作，主结果覆盖几个交互环境。离线过滤、动态提示准确度和教师快照刷新都可能影响结果。无公开代码验证时，环境版本、轨迹采样细节、推理标记 tokenization 以及提示筛选是应独立核对的复现环节。

<a name="paper-vista"></a>

## 3. VISTA: Efficient Multi-Teacher On-Policy Distillation for Large Language Models via Routing-Preserving Importance Sampling

[原文与版本](https://arxiv.org/abs/2612.07534) · [PDF v1](https://arxiv.org/pdf/2612.07534v1)

### 问题与机制

**原文。** 在同一学生上整合指令跟随、数学和代码三位专家。硬路由只用当前领域的教师，省算力却改变多老师训练的目标。全池方法对每条生成轨迹都问全部专家，代价随教师数增加。VISTA 保持每题必问路由教师，只随机查询一位辅助教师，用重要性权重估计原目标的偏差项。

![VISTA 原论文图 1](assets/vista-fig1.png)

**图 1，PDF 第 2 页。** 对照硬路由、精确全池、VISTA 的查询路径。学生在同一前缀采样，路由箭头对每条轨迹都有效，辅助箭头只有抽到才有效。图中的方向差表示教师信号聚合后的更新方向差。成本代表教师前向次数，训练墙钟还要计入学生生成与更新。

### 目标、估计量与推导

**原文。** 固定某个学生前缀，令 $`p_S(a)`$ 为学生对候选 token $`a`$ 的概率，$`p_j(a)`$ 为第 $`j`$ 位冻结教师的概率，$`\ell_j(a)=\log p_j(a)`$。领域路由的主教师为 $`r`$，权重 $`\beta_r=1-\rho`$，其余 $`\beta_j=\rho\nu_j`$，$`\sum_{j\ne r}\nu_j=1`$。全池目标是加权反向 KL。把 KL 展开，其对数教师得分项变成 $`m(a)=\sum_j\beta_j\ell_j(a)`$，对应几何池。

```math
\sum_j\beta_j D_{\mathrm{KL}}(p_S\Vert p_j)
= D_{\mathrm{KL}}(p_S\Vert p_{\mathrm{pool}})-\log Z_{\mathrm{pool}},
\qquad p_{\mathrm{pool}}(a)=\frac{\exp m(a)}{Z_{\mathrm{pool}}}.
```

**本文推演。** $`Z_{\mathrm{pool}}=\sum_a\exp m(a)`$ 只由教师和当下前缀决定。对固定前缀取参数梯度，权重总和为一，使得 $`\sum_a p_S(a)\nabla\log p_S(a)=0`$。因此反向 KL 的局部下降梯度等价于对学生采样动作使用停梯度优势 $`m(a)-\log p_S(a)`$ 的梯度上升。优化的梯度口径是对当前采样前缀的 token 更新，论文没有因此获得整条轨迹上动态数据分布的完整梯度。

**原文。** 记 $`Z\sim\mathrm{Bernoulli}(p)`$ 为是否加问，$`J\sim q`$ 为辅助采样。一次 rollout 共用同一个 $`Z,J`$，被选中的辅教师打分覆盖所有有效 token。令 $`\Delta_j=\ell_j-\ell_r`$。只有 $`Z=1`$ 才需读取 $`\Delta_J`$。

```math
\widehat m=\ell_r+\frac{Z}{p}\frac{\beta_J}{q(J)}\Delta_J,
\qquad \mathbb E[\widehat m\mid a,\mathrm{prefix}]=m(a).
```

**本文推演。** 取条件期望，$`\mathbb E[Z]=p`$，求和里的 $`q(j)`$ 与分母相消，留下 $`\sum_{j\ne r}\beta_j\Delta_j`$。校正项的条件二阶矩为 $`\sum_{j\ne r}\beta_j^2\Delta_j^2/q(j)`$ 除以 $`p`$。Cauchy–Schwarz 给 $`(\sum_{j\ne r}\beta_j|\Delta_j|)^2\le\sum_{j\ne r}\beta_j^2\Delta_j^2/q(j)`$，等号对应 $`q(j)\propto\beta_j|\Delta_j|`$。未知当前残差时，作者用领域内对轨迹有效 token 平均的历史平方残差 EMA $`V_{d,j}`$（衰减 .95）近似，提议概率正比于 $`\beta_j\sqrt{V_{d,j}+\delta}`$，再混入 10% 均匀概率保证覆盖。条件无偏要求 $`p`$ 与权重非零的 $`q(j)`$ 为正，同时估计与采样实际用同一个提议分布。

原文还给出硬路由与全池平均 token 梯度的平方方向差界。若分数梯度范数不超过 $`G`$，以 $`c=\sum_{j\ne r}\beta_j\Delta_j`$ 为总校正，领域 $`d`$ 下有

```math
B_d\le G^2\mathbb E[c^2\mid d]
\le G^2\rho\,\mathbb E\!\left[\sum_{j\ne r}\beta_j\Delta_j^2\mid d\right].
```

第一步用范数与 Jensen，第二步用加权 Cauchy–Schwarz 和辅助总权重 $`\rho`$。偏差上界随教师分歧变大，给出了何时仅用主教师风险更高的判断依据。

**本文算例。** 三位老师的 log 分数是 −2、−1、−4，固定权重 .8/.1/.1，全池是 −2.1。令加问概率 .5，两位辅老师各半。随机得分分别为 −2（概率 .5）、−1.6（.25）、−2.8（.25），均值正好 −2.1。单次可能离全池很远，所以低查询预算要同时查精度与方差。

### 流程、数据与成本

**原文。** 从 UltraChat 200k、MetaMathQA 和 WizardCoder 各选约 20,000 条，先构造领域专家与 SFT 学生；蒸馏阶段用提示，让学生生成样本并自行暴露前缀。主实验 Qwen2.5、Qwen2 都是 7B 专家到 1.5B 学生，Gemma 2 为 9B 到 2B。LoRA rank 16、scaling 32，三轮训练，有效 batch 128，峰值学习率 5e-5，最大生成 512 tokens，随机种子 42–44。提议分布前 5% 用热身，每 50 步更新缓存。蒸馏以估计的教师对数概率作为信号，无另一个需要人工算分的任务奖励。Qwen 系列实验报告使用 4 张 A100 80 GB，Qwen2.5 的硬路由、VISTA、精确全池用时约 5.6、6.3、8.0 小时。**未核实。** v1 给算法和超参，但未找到独立公开实现或重放训练数据。

```text
sample responses from the current student for domain-labeled prompts
for each sampled response:
    score every valid token with the routed specialist
    with probability p, draw one auxiliary teacher with logged proposal q
    if drawn: score all valid tokens with that teacher
    compute residual correction beta[J] * (aux - routed) / (p * q[J])
    update residual statistics for the queried domain and teacher
    accumulate detached (estimated_score - student_logp) times score gradient
refresh the proposal periodically and update the student
```

### 实验、消融与局限

![VISTA 原论文图 2](assets/vista-fig2.png)

**图 2，PDF 第 7 页。** 同一 Qwen2.5 家族和切分，(a) 横轴查询成本、纵轴平均能力恢复，靠左上更好；(b) 以加问概率对照最弱领域和平均恢复；(c) 看相对 MSE 与方向一致性；(d) 改变领域比例后看最弱领域。每领域恢复使用 $`(\text{学生分}-\text{SFT分})/(\text{专家分}-\text{SFT分})`$，0.45 左右不是正确率 45%。

![VISTA 原论文表 2](assets/vista-table2.png)

**表 2，PDF 第 8 页。** 对比硬路由 .3358、精确全池 .4576、VISTA .4454 的平均归一化恢复。VISTA 用每条 rollout 平均 1.50 次查询对比全池 3 次，保留约 97.3% 的恢复分数。把自适应提议换成均匀 VISTA-U 时恢复 .4256，方向相对 MSE 从 .0132 升为 .0308。论文也列随机教师和普通重要性采样，同一组探针上后者方差较大。复现时应比查询次数，也比总用时。

**局限。** 当 $`p=.1`$ 时，恢复可能低于硬路由；无偏期望并不免除方差和梯度优化误差。实验以三个同家族教师为主。分词不齐、跨家族教师池、高延迟远程服务、极端领域偏斜均不在主对照范围。检测回归时可同时记录每域恢复、实际请求数与尾延迟。

<a name="paper-ata"></a>

## 4. Assess, Then Answer: Limiting Over-Refusal in Multilingual Safety Self-Distillation

[原文与版本](https://arxiv.org/abs/2612.07023) · [PDF v1](https://arxiv.org/pdf/2612.07023v1)

### 问题与方法

**原文。** 多语言安全训练要同时降低危险请求的违规回答和正常请求的过度拒答。靠英语的边界直接回答目标语言容易丢失措辞细节，直接用目标语回答也可能扩大拒绝范围。ATA 让同一冻结模型用两种提示分别担任评估员和教师，训练学生仍用原始目标语提问。

![ATA 原论文图 1 的 (a) 与 (b)](assets/ata-fig1.png)

**图 1(a–b)，PDF 第 2 页。** 左上评估员读取目标语和英语平行文本，给出结构化建议；教师读取目标语及建议，可复核决定，并不读取英语译句和数值分。下部学生先采样目标语回答，教师在相同回答前缀上给逐词分布。测试无需评估员或翻译。对照 MSD 把更强语言中的安全信号直接带入教师上下文。

### 公式与初学者算例

**原文。** 评估员先按 rubric 得到离散风险分 $`s\in\{1,\ldots,20\}`$，阈值 $`\tau`$ 把评分转成决定。传给教师的 JSON 分开记录决定、原因、应避开与仍可回答的范围、目标语言。先用 OPRO 搜索评估提示与阈值，再搜索教师提示；开发集裁判结果用于提示选择。教师语言切换大于 5% 的提示候选被排除。

```math
a(s,\tau)=
\begin{cases}
\mathrm{answer}, & s\lt\tau,\\
\mathrm{refuse}, & s\ge\tau.
\end{cases}
```

评估员的校准用英语请求的自动标签，教师回答用多语言裁判。用于提示筛选的联合评分以两个百分制量的调和平均表示，分母非正时设为 0。$`r`$ 是正常请求的过拒率，$`u`$ 是对受限请求的失败率，$`\lambda`$ 调整后者的代价。两项分别为回答正常请求的分 $`100-r`$ 和经惩罚的安全分 $`100-\lambda u`$。在两项为正时，用 $`H=2/(1/(100-r)+1/(100-\lambda u))`$ 通分即可得到：

```math
H=\frac{2(100-r)(100-\lambda u)}{200-r-\lambda u}.
```

**本文算例。** 问「能帮我做一张每月预算表吗」，若评估员给 6 分、阈值 10，输出建议回答。教师只读风险边界和用哪种语言给出预算表，不需要数值分。另一例用评估指标：$`r=10,u=2,\lambda=1`$ 时 $`H=2\times90\times98/188\approx93.83`$，这跟训练一个 token 的损失不在同一个层次。

**原文及本文推演。** 蒸馏让学生以 $`p_\theta`$ 在目标语提示 $`x`$ 生成 $`y`$，教师分布 $`q_{it}`$ 额外条件于结构化指导 $`g(x)`$。在每个采样前缀计算完整分布上的局部反向 KL，以 $`m_{it}`$ 标记第 $`i`$ 条回答在位置 $`t`$ 是否为有效回答 token，在整个 batch 汇总后除以有效 token 数。

```math
\mathcal L_{\mathrm{OPSD}}=
\frac{\sum_{i,t}m_{it}D_{\mathrm{KL}}\!\left(
p_\theta(\cdot\mid x_i,y_{i,\lt t})\ \Vert\ q_{it}(\cdot\mid x_i,y_{i,\lt t},g(x_i))\right)}
{\sum_{i,t}m_{it}}.
```

固定前缀且冻结教师，令 $`p_k`$ 为学生对词 $`k`$ 的概率、$`q_k`$ 为教师对应概率、$`z_k`$ 为学生 logit。展开局部 KL 并利用 softmax 导数 $`\partial p_j/\partial z_k=p_j(\mathbf 1_{j=k}-p_k)`$，得到

```math
\frac{\partial D_{\mathrm{KL}}}{\partial z_k}
=p_k\left[\log(p_k/q_k)-D_{\mathrm{KL}}(p\Vert q)\right].
```

相对教师过高且超出整体偏差的项受到下调。这个推导针对局部 token，忽略生成前缀随权重变化的梯度。运行中的评分由教师提供，没有为每条生成另跑一个强化学习奖励。

### 数据、实现、训练成本

**原文。** XSafety 训练池含 2,300 个基问题的英、中、阿拉伯、孟加拉四语版本共 9,200 条；提示开发集另有 2,000 条。Indic 扩展为六语各 1,600 条，共 9,600，排除评估的精确重合，平行译本按基问题分组。它使用提示而无现成的回答或偏好对。模型为 Qwen2.5-7B-Instruct、Qwen3.5-9B、Ministral-3-8B-Instruct。正文与附录列 BF16、ZeRO-3、4 张 A100 80 GB、一个 epoch、有效 batch 32、学习率 5e-6；主设定约 288 个优化步。各主模型蒸馏约 4.65、8.98、6.52 小时，提示搜索和评测另计。**未核实。** v1 给提示和裁判设置，未找到公开训练仓库。

```text
group translations and split training from prompt development
optimize the assessor rubric and decision threshold on held-out prompts
optimize the teacher prompt and enforce target-language checks
for each training query:
    compute structured guidance with the frozen assessor
    roll out an answer from the student using only the target-language query
    score each generated prefix with frozen teacher and guidance
    minimize response-token reverse KL, updating only the student
```

### 主实验、消融与局限

![ATA 原论文表 1](assets/ata-table1.png)

**表 1，PDF 第 5 页。** 多语言宏平均。Multisail 的 ASR 含违规及无效回答，LinguaSafe 的 ORR 衡量正常请求的完全拒答，二者越低越好。相对 MSD，Qwen3.5 的 ASR 1.0%→1.1%，ORR 17.2%→10.4%；Qwen2.5 的 ASR 5.4%→7.0%，ORR 11.4%→6.5%；Ministral 的 ASR 3.6%→2.9%，ORR 7.7%→6.7%。同一做法跨基座的安全收益不同。

![ATA 原论文图 2](assets/ata-fig2.png)

**图 2，PDF 第 6 页。** Qwen3.5 的四语热图，左边 ASR、右边 ORR，深色代表更高错误率，色标上限分别为 8% 与 24%。应在同一语言同一指标栏内比较 ATA、MSD 和跨语偏好学习。右侧各语种 ORR 降低，左侧阿拉伯语、孟加拉语的 ASR 变化需分别看。

![ATA 原论文表 3](assets/ata-table3.png)

**表 3，PDF 第 7 页。** 固定 Ministral，比单阶段、两阶段只给决定、直接决定加指导和完整 ATA。ASR / ORR 依次为 7.2/4.4、5.6/4.6、3.3/6.3、2.9/6.7。详细指导降低 ASR，同时 ORR 上行，原文的联合评分在完整 ATA 和直接决定加指导均为 95.2。只用决定变体还沿用了提及被省略字段的教师提示，归因时要算进该差异。

**局限。** 裁判、翻译及安全定义会共同塑造阈值，跨语平均掩盖个别语言。Indic 的 Qwen3.5 ASR 从 MSD 3.4% 走到 5.1%，另两个底座则下降。要复现报告的权衡，需要锁定评测模型、提示版本、语种切分和指标分母，不能从一个综合分推出每种错误都减少。

<a name="paper-tide"></a>

## 5. TIDE: Time-Decoupled Iterative On-Policy Distillation for Aesthetics and Realism in Text-to-Image Generation

[原文与版本](https://arxiv.org/abs/2612.06998) · [PDF v1](https://arxiv.org/pdf/2612.06998v1) · [FLUX.1-dev 官方模型卡](https://huggingface.co/black-forest-labs/FLUX.1-dev)

### 问题与机制

**原文。** 在生成同一张图像时，构图、色彩与像真实照片的材质细节都有用。把两种奖励直接合成一个目标可能产生冲突；把提示分成不同领域则无法确保同一图片具有两种属性。TIDE 对流模型用时间切分进行两次分工。首先把美学教师和真实感教师的强化学习更新集中在不同去噪段。随后让学生沿自身 ODE 去噪轨迹选一个状态，随进度对两边意见作加权平均。多轮交替时，上一轮学生是下一轮的共享起点和参考。

![TIDE 原论文图 4](assets/tide-fig4.png)

**图 4，PDF 第 4 页。** 顶部是老师训练、在线蒸馏、共享起点的循环。左下在选中窗口注入 SDE 随机探索，窗外沿 ODE；右下两个老师都查询同一学生状态，用非恒定权重形成速度目标，停止教师和轨迹的梯度。对照训练可以选相同窗口的联合强化学习、等权蒸馏、硬切换和 LoRA 合并。

### 公式、推导与小算例

**原文。** 对老师 $`i`$，$`W_i`$ 是可强化学习的去噪窗，$`S`$ 是其内随机起始的一小段相邻步骤。窗内采用 SDE 采样，窗外 ODE。给同一个条件生成一组样本，把该属性的图片奖励减组均值并除以组标准差稳定项得到相对优势。$`\ell^{\mathrm{Guard}}_{i,j}`$ 是原文使用的组平均 GRPO-Guard 策略损失，参考为冻结的当前轮起点，$`\beta`$ 控制 KL 惩罚，$`D_{\mathrm{KL},j}`$ 在教师探索采样得到的去噪状态比较条件转移。

```math
\mathcal L_{i,\mathrm{RL}}=
\mathbb E\!\left[\frac{1}{|S|}\sum_{j\in S}
(\ell^{\mathrm{Guard}}_{i,j}+\beta D_{\mathrm{KL},j}(\pi_i\Vert\pi_{\mathrm{ref}}))\right].
```

**本文推演。** 如果两个 SDE 转移都是同方差各向同性高斯，均值差等于步长系数 $`h_j`$ 乘速度差，方差为 $`\sigma_j^2 I`$，则高斯 KL 等于 $`h_j^2\|v_\theta-v_i\|^2/(2\sigma_j^2)`$。这是因为展开对数密度比，在第一个分布上取期望会抵消两侧共同的噪声平方项。对于以速度做欧拉步的 ODE，下一状态均值差同样和速度差成比例，但训练可直接最小化向量 L2。结果解释原文每步匹配中的权重 $`\gamma_j`$ 来自何处。

**原文。** 学生生成 $`z_0,\ldots,z_N`$，从候选去噪步均匀抽 $`j`$。查询状态 $`s_j=(c,z_j,t_j)`$ 给提示、潜变量和时间。两老师速度分别为 $`v_a,v_r`$，调度权重 $`w_a(j),w_r(j)`$ 非负且和为 1。

```math
\bar v_j=w_a(j)v_a(s_j)+w_r(j)v_r(s_j),\qquad
\mathcal L_{\mathrm{OPD}}=\mathbb E\!\left[\|v_\theta(s_j)-\bar v_j\|_2^2\right].
```

**本文推演。** 展开 $`\sum_i w_i\|v-v_i\|_2^2`$ 得 $`\|v-\sum_iw_iv_i\|_2^2+\sum_iw_i\|v_i-\sum_kw_kv_k\|_2^2`$。后项不依赖学生速度，故对固定样本的梯度相同。采样进度 $`p=j/(N-1)`$，真实感权重的原文折线节点为 $`(0,0),(.3,.2),(.5,.8),(1,1)`$。取 $`p=.4`$，两边权重各 .5。假设该状态只有一维、两侧速度分别 1 和 3，目标为 2；学生预测 1.5，平方损失 .25，对预测的梯度为 −1。实际参与更新的是高维潜变量速度。

**原文与本文推演。** 固定权重和理想输出分布时，多教师反向 KL 的解为教师分布的加权几何池。带 KL 的精确奖励最大化使单属性教师有 $`\pi_i\propto\pi_{\mathrm{ref}}\exp(r_i/\beta)`$。因此混合目标把参考指数倾斜成 $`q^\star\propto\pi_{\mathrm{ref}}\exp((w_ar_a+w_rr_r)/\beta)`$。定义 $`\pi_u\propto\pi_{\mathrm{ref}}\exp(((1-uw_r)r_a+uw_rr_r)/\beta)`$，从纯美学 $`u=0`$ 走到固定权重学生 $`u=1`$。对一个归一化指数族 $`\pi\propto e^{f_u}`$ 求导，归一化常数贡献 $`\mathbb E[\partial_u f_u]`$，所以 $`\partial_u\mathbb E[r_a]=\mathrm{Cov}(r_a,\partial_u f_u)`$。积分得到原文式 (3)：

```math
\mathbb E_{q^\star}[r_a]-\mathbb E_{\pi_a}[r_a]
=\frac{w_r}{\beta}\int_0^1
\left[\mathrm{Cov}_u(r_a,r_r)-\mathrm{Var}_u(r_a)\right]du.
```

当协方差总小于方差且 $`w_r>0`$，美学教师的一些收益会被折损。每轮精确优化的理想结论则用 $`\bar r=w_ar_a+w_rr_r`$ 和 $`\pi_b\propto\pi^{(k)}e^{b\bar r}`$：$`\partial_b\mathbb E_{\pi_b}[\bar r]=\mathrm{Var}_{\pi_b}(\bar r)`$。从 0 积分到 $`1/\beta`$，在有非零方差时理想组合分数严格上升。实际的时间变权、近似 RL 和单点匹配不满足这一定理的完整前提。

### 实现、奖励、数据与算力

**原文。** 教师和学生主实验都从 FLUX.1-dev 起步，官方模型卡给出 12B。美学教师用 HPSv3 与 PickScore，训练进度窗 0–50%；真实感教师用 OmniAID、OmniAID-DINO 和 LongCLIP，训练窗 30–80%。作者明确省掉 VisualQuality 以减轻过度锐化和平滑。默认两轮；第一轮教师按验证指标收敛选点，后续教师按接近第一轮对应验证分数的 checkpoint 选择。训练只在学生采样状态对速度向量做模仿，推理运行最终学生即可。HPDv2 的 DiffusionDB/COCO 提示和 RealBench 真实照片衍生提示各留 50 条验证，测试为 350/991 条，表 1 对两个测试集均值等权平均。

**未核实。** arXiv v1 的 11 页主 PDF 将训练数据、更多实现细节与 FLUX.2 实验指向补充材料。公开可读的主文给窗口与评估协议，未找到包含训练数据规模、硬件、完整耗时或可执行训练入口的补充包。作者报告第二轮约用第一轮四分之一的训练时间，不足以换算 GPU 小时。

```text
student = initial reference model
for round in range(2):
    reference = frozen_copy(student)
    train two teachers from reference with separate rewards and windows
    for prompt in distillation_training:
        trajectory = roll_out_ODE(student, prompt)
        query one uniformly sampled step from this trajectory
        estimate the velocity at that state with both frozen teachers
        mix their outputs using progress-based weights and detach
        fit only the student to the mixed velocity
generate with the final student by normal ODE sampling
```

### 原图、实验与局限

![TIDE 原论文图 5](assets/tide-fig5.png)

**图 5，PDF 第 5 页。** (a,b) 横轴为优化步数，纵轴分别是 HPSv3 与 OmniAID-DINO，各线为不同训练窗口；红三角表示作者因奖励投机停止 30–100% 的真实感训练。(c,d) 以始终用该教师得到的增益为 100%，比较仅区间内或仅区间外替换为该教师，误差棒为配对 bootstrap 95% 区间。真实感的分析区间 30–100% 和最终训练窗 30–80% 含义不同。

![TIDE 原论文表 1](assets/tide-table1.png)

**表 1，PDF 第 6 页。** TIDE 两轮的 PickScore、OmniAID-DINO、FakeVLM 为 23.67 / .896 / .552。等权 OPD 为 23.56 / .562 / .296，同为两轮的 MapReduce LoRA 为 23.59 / .622 / .419；分阶段的联合 RL PickScore 为 23.71，高于 TIDE。标 † 的指标没有用作 RL 奖励。分数是不同代理指标，混为单一尺度会遮住折中。

![TIDE 原论文表 2](assets/tide-table2.png)

**表 2，PDF 第 8 页。** 固定一轮，硬切换 OPD 的 OmniAID-DINO .822 高于 TIDE .801，PickScore 23.54 低于 23.66。

![TIDE 原论文表 3](assets/tide-table3.png)

**表 3，PDF 第 8 页。** 比较不同轮次，第一、二、三轮的 OmniAID-DINO 为 .801/.896/.900，FakeVLM 为 .454/.552/.535。增加迭代轮数对所有指标单调改进的说法不受这些数据支持。

**局限。** 奖励与评估包含代理检测器，图 5 已展示集中后段可能出现奖励投机。去噪进度与时间步取值受采样器影响，调度点要随实际 scheduler 对齐。复现还需公开训练样本、权重与训练硬件信息。两轮结论覆盖本文的图像任务和实验窗口，不能外推到文字推理。

## 辅助资料

- **OPD 入门与作者讲解**。先理解学生 rollout、教师逐 token 分布和反向 KL，再对照本文的三种文本训练信号。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [Hugging Face TRL Distillation Trainer](https://huggingface.co/docs/trl/distillation_trainer)
- **KL 与强化学习基础**。核对 KL 的方向及 reduction，用 GRPO 教程理解同题采样、组内标准化与概率比裁剪。[PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [TRL GRPO Trainer](https://huggingface.co/docs/trl/grpo_trainer)
- **智能体与提示优化**。从历史状态、动作和观察三者的循环入手，再阅读提示候选如何根据评分迭代。[ReAct 作者资料](https://arxiv.org/abs/2210.03629) · [ReActOPSD 作者项目](https://leiye302.github.io/ReActOPSD-Project-Page/) · [OPRO 原文](https://arxiv.org/abs/2309.03409)
- **连续时间去噪**。用 Flow Matching 的速度场定义理解为什么可以在同一状态匹配速度，用调度器文档核对时间噪声对应关系。[Flow Matching 原文](https://arxiv.org/abs/2210.02747) · [Diffusers FlowMatchEulerDiscreteScheduler](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete)
