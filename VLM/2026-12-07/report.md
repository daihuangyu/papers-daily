# 2026-12-07 VLM 后训练论文精读

## 论文速读

### 1. RubricSearch｜搜到一半也能拿分，学的是怎么找证据

一道看图搜索题往往要先认出物体，再查人物、年代和作品。只看最后一句对错，找到了两条有用证据的回答和胡猜的回答可能都得零分。作者把题目写成必须交代多个事实的任务，给每项事实配来源和分值。先让强弱不同的模型从少到多试搜索轮数，收集最短的可用示范，再让学生自己搜。

训练时，同一道题过去的「调用了什么、看到了什么」给学生提供额外反馈。模型把自己的每次工具调用和最终答案重新评分，适度调整该鼓励哪些生成词。上线只给问题和图，不需要额外教师或历史答案。[精读](#paper-rubric)

### 2. MLLM-as-an-Annotator｜一边看无标注视频，一边给学生出新题

标注模型看原视频，自己写题、写参考答案，再写看哪一帧能证明。冻结的老师要连续四次从视频和提示中复现答案，题目才进入训练。学生看视频答题，参考答案决定这次尝试整体该鼓励还是该压低，老师再挑选支持同一方向的词。

学生每天会做的题变了，标注模型也跟着更新。它偏爱学生有时答对、有时答错的题，避免把时间花在全对或全错的题上。[精读](#paper-annotator)

### 3. ViBES｜给看图检索的助手十次机会，学会先找哪条、再放大哪块

面对固定图文库，模型先看搜到的短卡片，按需打开完整记录或放大图片。作者先给老师一点关于正确证据的提示，收集可用的查找过程。学生自己搜索时，答对和看到标注证据都能拿分。

再冻结搜索模型，让一个小组件根据当前问题和已读内容挑选需要放大的区域。这个小组件让已有回答的对错更容易被置信分区分，回答准确率的改善则不稳定。[精读](#paper-vibes)

### 4. REVA｜原图清楚、学生图模糊，教它还能看见的部分

同一张数学图出现在试卷照片里，细字和反光会让小模型漏读。REVA 给老师看清晰版，给学生挑一张更难但老师仍能读的版本。老师同时对学生图和一张空白图打分，判断哪些词依赖学生图仍保留的线索，再按这个判断调整蒸馏目标。

实验同时测标准题、合成拍摄图和真实翻拍。作者也把图换成灰底问模型是否还会作答，检查涨分有没有伴随更爱猜的副作用。[精读](#paper-reva)

### 5. VERVE｜找图里根本不存在的东西，要敢于答没有

如果题目问「红篮子里的坚果」，模型可能默认为红篮子存在。VERVE 从真实问题出发，只改一个物体、属性或关系，使前提变假，再用看图模型核查编辑。训练在正反例上做，基础版只奖答案对，核验版让模型先自己列检查项，再给又答对、又检查到关键前提的回答更多分。

评测把原题和改动后的题配成一对，两边都答对才计分。这样可以看出模型是否真的能区分「看见目标」和「找了半天也没这回事」。[精读](#paper-verve)

## 技术精读

时间窗为 2026-11-07 至 2026-12-07，日报按北京时间归档，arXiv 首发记录按 UTC。下文的图号、表号和页码指所读 v1 的 PDF 物理页。算例用简化数字解释机制，实验数字来自对应原文，均未独立复跑。

<a name="paper-rubric"></a>

### 1. RubricSearch：用事实项和历史搜索轨迹分配训练信号

2026-11-29 v1。主看 Qwen3.5-9B，论文另训 Qwen3.5-35B-A3B。在线多模态搜索要处理反向搜图、文字检索和读网页，终局二值正确性同时面临奖励稀疏与词元归因两个问题。作者把终局改为可分项打分，再通过同题搜索经验修改局部优势。[论文](https://arxiv.org/abs/2611.39664) · [固定原文](https://arxiv.org/pdf/2611.39664v1)

#### 题目与示范从何而来

![RubricSearch 数据、奖励和词元校准总览](assets/rubric-method.png)

图 1-1（原 Figure 2，p.3）。左上从图到多事实题与权重；右上比较不同 rollout 在事实、格式和资源三方面的分数；底部的老师用经过压缩的动作与工具观察重新评分。图里动作和答案位有额外颜色，正对应只校准这些位置的设计。[原图](https://arxiv.org/pdf/2611.39664v1#page=3)

先去重图片并筛选值得检索的视觉线索。GPT-5.5 合成代理从反搜、网页访问等获得材料，元数据只用于找线索。每条事实须有访问过的来源，问题要把中间事实当作要回答的项目。先检查不用工具是否可解，然后让强弱求解器各试 2、4、6、8、10 个助手轮，保留首条正确且格式有效的轨迹。两者都解出进入 SFT，仅一个解出进入 RL，两者都失败进入复查。清洗可以重写解释，保留真实工具调用及该轮已经看到的观察。

#### 部分分、节省资源和 token 优势

一条轨迹编号 $`i`$，题目的事实项编号 $`k`$。$`z_{i,k}\in\{0,1\}`$ 表示满足该项，权重 $`w_k>0`$ 且和为 1。精确匹配直接给全分；否则 Jev 估计各项概率，存在一项落在 [0.3,0.7] 时以 LLM 对所有项的评定替换。$`f_i`$ 为格式分，$`\alpha_s,\alpha_f`$ 是两个系数。$`A_i^{\mathrm{out}}`$ 为组内标准化后的结果优势。$`S`$ 只包含全对且格式有效的轨迹。对资源 $`d`$（轮数 $`T`$ 或逻辑工具成本 $`C`$）以成功组均值为中心，用该组极差缩放。

```math
\begin{aligned}
s_i&=\sum_{k=1}^{K} w_k z_{i,k},&
v_i&=\prod_{k=1}^{K}z_{i,k},&
r_i&=\alpha_s s_i+\alpha_f f_i,\\
b_i(d)&=\frac{\overline d_S-d_i}{d_S^{\max}-d_S^{\min}},&
A_i^{\mathrm{RL}}&=A_i^{\mathrm{out}}
             +\lambda_T b_i(T)+\lambda_C b_i(C).
\end{aligned}
```

组内成功不足两条、资源极差为零或该轨迹不在 $`S`$ 内时，奖励项 $`b_i`$ 为零。成功组内把分子求和得到零，因此只是把同题成功轨迹之间的训练偏好重新分配。$`C`$ 计实际请求的查询、图像区域和网页目的地等逻辑操作，论文没有把它换算成费用。简化手算：三事实权重 0.5、0.3、0.2，一条答对前两项得 0.8，另一条只对第一项得 0.5。二值奖励二者都是零，分项奖励能把它们分开。两个全对轨迹分别用 3 和 7 轮时，轮数加成为 +0.5、−0.5，主实验乘权重 0.2 后是 +0.1、−0.1。

经验库按题索引，接受通过执行和判断检查的同题轨迹，可含本批。优先选综合成本最低的成功；只有其它成功相对参考节省空间足够大才校准。无成功则取部分分最高的失败并标注缺哪些事实。删去参考的思考文本和最终答案，保留压缩的调用及观察。对原前缀 $`h_{i,t}`$ 和动作/答案词元 $`y_{i,t}`$，让冻结的同步副本 $`\pi_{\bar\theta}`$ 额外看经验 $`e_i`$；预更新的行为策略 $`\pi_{\mathrm{old}}`$ 照原条件评分。$`m_{i,t}`$ 为动作/答案掩码，$`c`$ 为截断半宽，$`\beta(u)`$ 从更新初期线性升至上限。

```math
\begin{aligned}
\Delta_{i,t}&=\log\pi_{\bar\theta}(y_{i,t}\mid h_{i,t},e_i)
                  -\log\pi_{\mathrm{old}}(y_{i,t}\mid h_{i,t}),\\
A_{i,t}&=A_i^{\mathrm{RL}}+m_{i,t}\,\mathrm{sg}\!\left[
        \beta(u)\mathrm{clip}(\Delta_{i,t},-c,c)\right],\\
L&=-E_{i,t}\min\{r_{i,t}A_{i,t},\,
                  \mathrm{clip}(r_{i,t},1-\epsilon_l,1+\epsilon_h)A_{i,t}\},\\
r_{i,t}&=\pi_\theta(y_{i,t}\mid h_{i,t})/
                     \pi_{\mathrm{old}}(y_{i,t}\mid h_{i,t}).
\end{aligned}
```

$`\mathrm{sg}`$ 阻止梯度穿过优势，$`\epsilon_l,\epsilon_h`$ 是策略比裁剪宽度。思考词仍受基础 RL 更新，工具返回不参加 loss；没有合格经验就取零。**本文推导。** 比值在可导未裁剪区间、接近 1 时，单词梯度系数约为 $`-A_{i,t}`$，因此校准项实际改变训练这一个词的强度，也可能翻转很弱的基础优势。例如基础优势 0.02，老师比学生对一段调用的对数概率低 0.7，取教学参数 $`c=0.5,\beta=0.1`$，新优势是 −0.03。这个差量测经验对已采样词的影响，无法直接解释改用别的工具会得到多少回报。

```text
policy = sft(curated_short_tool_traces)
for questions in prompt_batches:
    paths = rollout_without_privileged_context(policy, questions)
    rewards = score_facts_and_format(paths)
    for path in paths:
        reference = choose_validated_same_task_trace(path)
        base_adv = normalize(rewards) + successful_only_resource_bonus(path)
        adjust = rescore_sampled_tokens_with_reference(path, reference)
        train_clipped_policy(path, base_adv + action_answer_mask(path) * adjust)
```

#### 成本、实验和可比范围

SFT 7,479 条，RL 2,161 题；主实验每更新 64 题 × 4 rollout，150 更新，最多 10 助手轮、64K 上下文。Slime 异步部分 rollout，优化器状态卸到 CPU；单机 8 张 H200，9B 的 RL 小于 20 小时，按整机分配给出约 160 GPU 小时上界，未计 SFT、网页费用、合成及教师服务。消融为 60 更新、32 题 × 4。未核实专用代码和权重，Slime 是上游依赖。[作者研究页](https://dmmm1997.github.io/) · [Slime](https://github.com/THUDM/slime) · [MMSearch-R1](https://arxiv.org/abs/2506.20670)

![RubricSearch 六个基准的 Base、SFT 与 RL](assets/rubric-results.png)

图 1-2（原 Table 1，p.8）。9B 的 MMSearch Image 从工具版基座 65.5 到 SFT 78.4，再到 81.9；BC-VL 从 44.4 到 51.4 到 57.9，LiveVQA 从 60.6 到 68.7 到 78.0。六项等权平均，完整模型较工具版基座 +14.6 点，较 SFT +5.5 点。一些外部基线使用子集或混合图文题，与表内作者同协议三行的可比性不同。[原表](https://arxiv.org/pdf/2611.39664v1#page=8)

![RubricSearch 指导强度与非零优势覆盖](assets/rubric-coverage.png)

图 1-3（原 Figure 4，p.7）。右图把非零组内奖励方差比例和准确率放在不同纵轴；左表与中图看校准强度和优势相对量级。进阶多项题相对终点二值题把覆盖率 36.5% 提到 57.7%，五项终局均分只增 2.1 点，题目设计与打分同时改变。强度 0.1 的 371 题池为 62.8，0.2 反降至 58.5，纯 RL 59.8。[原图](https://arxiv.org/pdf/2611.39664v1#page=7)

![RubricSearch 经验内容、词元范围和费用消融](assets/rubric-ablate.png)

图 1-4（原 Tables 2–4，p.9）。训练只看经验时，动作观察轨迹比无校准 +3.0，直接给参考答案 −8.9；冻结 SFT 在推理时获答案是另一个诊断，不能当部署结果。扩大到全词元只得 58.2，动作加答案为 62.8。资源奖励从 0 到 0.5，平均轮数 6.0 到 4.5，三项等权均分 55.0 到 54.3。级联评分约 2.27 美元是 60 更新的判分估算，单用 Gemini 约 22.56，并非训练总成本。[原表](https://arxiv.org/pdf/2611.39664v1#page=9)

复现需固定网页快照与证据核验器，记录组方差、经验过期率、各类词元所获增量和工具故障；同时控制问题、工具、采样预算。最低成本的成功轨迹可能遗漏有效其它路径。经验带来的对数概率变化还可能偏好格式相似文本，应另外评估实际证据使用。

<a name="paper-annotator"></a>

### 2. MLLM-as-an-Annotator：用学生当前答题情况训练视频出题器

2026-11-30 arXiv v1。三个角色从同一 Qwen3-VL-4B 或 8B Instruct 起步。学生被更新，老师为初始学生冻结副本，标注器由独立 LoRA 更新。后训练只使用训练集原视频，不用公共数据集原有问答标签，与使用人工问答的比较另放在消融。[论文](https://arxiv.org/abs/2611.40814) · [固定原文](https://arxiv.org/pdf/2611.40814v1)

#### 同一原视频，三种不同条件

![视频自出题、验题、蒸馏和标注器闭环](assets/annotator-method.png)

图 2-1（原 Figure 3，p.5）。出题器看视频产生题、伪答案、视觉证据说明；老师也看说明；学生作答始终只看视频和题。同一批学生输出为学生蒸馏和出题器更新共用。红色与蓝色分开表示方向和词元权重。[原图](https://arxiv.org/pdf/2611.40814v1#page=5)

原视频 $`v`$ 出自 STAR、NExT-QA、Perception Test、Video-Holmes 训练集。每视频 $`M=4`$ 个候选 $`(q,a,p)`$，分别为选择/数值题、伪答案、证据文字。冻结老师看 $`(v,q,p)`$，独立采样 $`N=4`$ 次，解析出的答案 $`\mathrm{ans}(\tilde o_n)`$ 全等于 $`a`$ 才过门。学生对保留题采 $`G=8`$ 次，$`r_i`$ 是第 $`i`$ 个答案与 $`a`$ 的一致指示，$`\bar r`$ 是均值。混合组的正负号 $`s_i`$ 取 $`2r_i-1`$；全对或全错组设零。

```math
\begin{aligned}
g(q,a,p)&=\prod_{n=1}^{N}\mathbf{1}[\mathrm{ans}(\tilde o_n)=a],\\
\bar r&=\frac1G\sum_i r_i,\qquad
s_i=(2r_i-1)\mathbf{1}[0\lt\bar r\lt 1],\\
\delta_{i,t}&=\log \frac{\pi_T(o_{i,t}\mid v,q,p,o_{i,\lt t})}
                         {\pi_\theta(o_{i,t}\mid v,q,o_{i,\lt t})},\\
\rho_{i,t}&=s_i\max(s_i\delta_{i,t},0).
\end{aligned}
```

$`o_{i,t}`$ 是学生真实采样的词，$`\pi_T,\pi_\theta`$ 分别是老师和学生。比例可乘除一次老师「不看说明」的分数，拆成同一冻结老师因证据引起的变化、与初始化的偏移两项。后者帮助约束漂移，也使 $`\delta`$ 无法纯粹归因于证据。符号一致才更新：答对时只加强老师也喜欢的词；答错时只压低老师也排斥的词。通过伪答案门控表示一致性，不能消除老师和标注器共同看错的系统偏差。

```math
\begin{aligned}
L_{\mathrm{dist}}(q)&=-\frac1G\sum_i\frac1{|o_i|}
         \sum_{t\notin U_i}\mathrm{sg}(\rho_{i,t})\log \pi_\theta(o_{i,t}\mid v,q,o_{i,\lt t}),\\
R_{\mathrm{learn}}(q)&=\frac4G\sum_i(r_i-\bar r)^2=4\bar r(1-\bar r).
\end{aligned}
```

$`U_i`$ 为重复循环中的词元集合，这些位置另用降低其生成概率的 unlikelihood 正则；总 loss 对过门题求平均，加 $`\lambda L_{\mathrm{rep}}`$。对 0/1 样本有 $`r_i^2=r_i`$，展开方差得 $`\bar r-\bar r^2`$。四对四错给出题器 1 分，八对或八错均为零。若 $`s_i=1`$，教师比学生的已生成词对数比为 −0.4，则该词权重 0；若 $`s_i=-1`$，同一个差值给 −0.4，降该词概率。出题器用 GRPO，优势在同视频过门子集标准化；格式无效 −1，单纯未过老师门为 0。

```text
for videos in fixed_training_schedule:
    candidates = annotator.sample(videos, n=4)
    retained = keep_if_frozen_teacher_agrees_four_times(candidates)
    attempts = student.sample(video_and_question_only(retained), n=8)
    update_student(sign_agreement_loss(attempts) + repetition_loss(attempts))
    update_annotator_grpo(group_learnability(attempts), rejected=0, invalid=-1)
```

#### 评测、出题反馈与公开复现

![视频标注的准确率、词元符号与训练曲线](assets/annotator-motivation.png)

图 2-2（原 Figure 2，p.3）。左图在有人工答案的 493 题诊断样本上比较不同伪答案策略。过门 363 个样本准确率 74.9%，应同时读保留率。中图突出同一词元比值在对与错轨迹上可能和轨迹方向相反。右图同看训练后哪些题还产生混合正确率，说明静态出题的难度会过时。[原图](https://arxiv.org/pdf/2611.40814v1#page=3)

![视频自出题十项基准主表](assets/annotator-results.png)

图 2-3（原 Table 1，p.7）。4B 从 48.2 到 51.9，复现的 Video-OPSD 49.3、官方 Video-Zero 权重 48.7；8B 从 51.6 到 53.2。4B 的 MLVU +9.2、LongVideoBench +6.1。比较统一 VLMEvalKit、32 帧、答案解析，WorldSense 不给音轨，部分榜单只测选择题。Video-OPSD 只用可提供人工特权信息的 STAR 和 Video-Holmes，覆盖不是完全等同的。[原表](https://arxiv.org/pdf/2611.40814v1#page=7)

![视频自出题四组件消融](assets/annotator-ablate.png)

图 2-4（原 Table 4，p.8）。条件从异域视频数据、过门、蒸馏到可核验方向逐一移除。完整 51.9，移除可核验方向 50.8，换成 GRPO 不做词元蒸馏 48.5。Table 3 冻结出题器 51.3，在线 51.9。Table 2 在训练域 Video-Holmes，人工标注 49.4 对自动 38.9；域外八项平均人工 51.1 对自动 52.0，不能概括为自动标注处处优胜。[消融](https://arxiv.org/pdf/2611.40814v1#page=8) · [标注来源对照](https://arxiv.org/pdf/2611.40814v1#page=7)

50 步 × 16 视频；学生学习率由 $`10^{-5}`$ 降至 $`10^{-7}`$，出题器 $`5\times10^{-6}`$ 到零。作者 README 给出 9,312 条去重视频清单，A6000 48 GB 的 4B 参考配方为 5 卡约 13 小时（约 65 GPU 小时），4 卡替代约 15 小时；8B 为 8 卡约 17 小时（约 136 GPU 小时）。未披露峰值显存或租价。项目公开 4B 权重、训练脚本与评估入口，8B 权重标为待发布。复现先核对固定视频顺序、老师和学生采样帧数、答案解析和 gate 通过率；公开视频说明使用出题器 64 帧、学生 32 帧。把学生全错/全对比例、错误伪答案和重复输出单列，才能判断收益来自标注还是答案格式。[作者演示](https://tom919654.github.io/MLLM_as_an_Annotator/) · [官方实现](https://github.com/kaist-cvml/MLLM_as_an_Annotator) · [4B 权重](https://huggingface.co/tom919/MLLM-as-an-Annotator-Qwen3-VL-4B) · [VLMEvalKit](https://github.com/open-compass/VLMEvalKit)

<a name="paper-vibes"></a>

### 3. ViBES：固定检索预算里，同时训练找证据和看局部

2026-11-29 v1。与前一篇同有多轮工具，但 ViBES 在封闭图文索引里运行。固定索引有证据 ID，可以把「找到了有用记录」单独记分。作者再加一个读当前思考状态的区域选择器，考察更有信息的裁图究竟提升回答准确率，还是提升判断答案可靠程度的能力。[论文](https://arxiv.org/abs/2611.39967) · [固定原文](https://arxiv.org/pdf/2611.39967v1)

#### 先训练检索策略，再冻结它训练裁图器

![ViBES 的检索循环与区域选择](assets/vibes-method.png)

图 3-1（原 Figure 2，p.4）。Retrieve 返回含 ID、文字摘要及缩略图的卡片，Inspect 看全条，Crop 看输入或历史图的局部，Answer 给结论与引用。右下模型读已有图和历史推理，预测裁图；图中锁标记表示这个阶段主策略冻住。各工具有独立计数器，总次数用完强制回答。[原图](https://arxiv.org/pdf/2611.39967v1#page=4)

对图文 $`(q,x)`$ 预先做一轮统一检索，之后策略从历史 $`H`$ 继续搜索。全局 10 次上限，Retrieve 3（含种子检索）、Inspect 3、Crop 4。Qwen3-VL-Embedding-2B 为文本、图像和图文索引，用倒数名次融合汇总结果。训练先让基座看金记录标题、描述或分步子题提示，筛选答对且引用可见的示范。学动作序列的学生不看提示。训练和开发、测试按来源问题及图像近重复分组防泄漏；SAGE 只搜当前植物的参考库，隐藏输入图及近重复图。

令 $`S_i`$ 为轨迹 $`i`$ 实际看到的记录集合，包括卡片中显示的结果，$`G^\star(q)`$ 为该题在索引里可检索的黄金记录集合；$`F_1`$ 对归一化答案词元计精确率与召回率的调和平均。论文用回答和记录召回联合奖励。$`\bar R,\sigma_R`$ 是题内 $`G`$ 条轨迹的均值与标准差。一次 rollout 批只做一个优化步，重要性比在更新点为 1；等价梯度形式如下。$`\mathcal A_i`$ 排除工具输出及用户内容。

```math
\begin{aligned}
R_i&=F_1(\hat y_i,y^\star)+0.5\,\frac{|S_i\cap G^\star|}{|G^\star|},\\
A_i&=\frac{R_i-\bar R}{\max(\sigma_R,0.1)},\\
\nabla_\theta J&=\frac1G\sum_i A_i\sum_{t\in\mathcal A_i}
       \nabla_\theta\log\pi_\theta(a_{i,t}\mid H_{i,t}).
\end{aligned}
```

$`a_{i,t}`$ 是策略采样的助手词或动作参数，而非执行器给的观察。**手算。** 两条轨迹问答 F1 均 0.5，其中一条找齐 3 条金记录，另一条只找 1 条，两分为 1.000 和 0.667。只比较答对程度时完全打平，证据项让前者有训练优势。重复找到同一记录不加分，召回不会检查引用是否在推理中真正使用；对不完整黄金集合，可能偏好数据作者的证据路径。

#### 选择框与估计置信度

对裁图请求取冻结主策略最后一层末词状态 $`z_t`$ 和目标图的 $`32\times32`$ 像素块词元。PCA 压到 256 维后，经小网络得到查询 $`u`$ 和各块的键 $`k_j`$，用 $`d`$ 维点积计算注意力。One box 取峰值作中心并学习大小和跳过；Mask 保留高分块其余变灰；多个框贪心取互不覆盖的高峰，一个工具回合返回多个框。固定策略，用 GRPO 单独训练各选择器。一框奖励为相对于不裁图时的标准化金答案对数概率提升，减去 0.1 倍框面积占比；多框看冻结代理继续走完后答案对错，Mask 在一些 4B 配置用解码答案直接评分。

```math
\begin{aligned}
u_j &= u^\top k_j/\sqrt d,&
a_j &= \frac{\exp u_j}{\sum_\ell \exp u_\ell},\\
\psi(V_t)&=\log p_\theta(\mathrm{Yes}\mid\kappa_t)
          -\log p_\theta(\mathrm{No}\mid\kappa_t),&
c(\tau)&=\frac1{|\mathcal T(\tau)|}\sum_{t\in\mathcal T(\tau)}\psi(V_t).
\end{aligned}
```

$`V_t`$ 是对裁图请求另构造的可见性探针视图，$`\kappa_t`$ 加上原问题、历史及「这一块能否看到答题信息」的提问。受教评分只读下一词概率，不往原交互写入新话轮。学习式探针保留平滑后前 25% 块并在其外接盒遮灰，基线探针用模型自己裁的框。$`c(\tau)`$ 是有可比裁图请求的轨迹均分。若两步 Yes/No 概率分别 0.8/0.2 和 0.6/0.4，置信为 $`(\log 4+\log 1.5)/2\approx0.896`$；由于是对数比的均值，不能直接解释为「约 89.6% 正确」。AUROC 看是否把正确排在错误之前，ECE/Brier 看经交叉拟合缩放后概率校准，用同一套指标可区分两者。

```text
teacher_paths = collect_with_hidden_gold_record_hints(index)
policy = sft_on_visible_assistant_actions(teacher_paths)
policy = train_grpo_on_answer_f1_plus_record_recall(policy, fixed_call_limits)
for mode in ("one_box", "mask", "multi_box"):
    train_selector_with_frozen_policy(mode, saved_crop_states)
evaluate_accuracy_and_crop_confidence_separately()
```

#### 实验控制和代价

Qwen3-VL-4B/8B，语言注意力与前馈层 LoRA rank 16、alpha 32，视觉塔冻结。SFT 两 epoch、AdamW 峰值 $`10^{-4}`$；GRPO 每步 32 题 × 8、温度 0.8、$`2\times10^{-5}`$，WebQA/SAGE/MC-Search 各 100/53/60 步，无参考 KL。按题集独立训练，策略完成后合并 LoRA。选择器 16 状态/步、Adam $`3\times10^{-4}`$。未核验训练 GPU 型号、卡时、峰值显存和租价。[训练附录](https://arxiv.org/pdf/2611.39967v1#page=11)

![ViBES 在三个索引的端到端结果](assets/vibes-results.png)

图 3-2（原 Table 2，p.6）。8B 自有循环的 MC-Search/WebQA/SAGE 为 42.7/66.4/42.5，一次 RAG 为 28.9/55.7/26.2，均值差约 13.6 点；金证据召回平均高 20.2 点。同执行器的外部 32B INT4 SAGE 为 21.5，不能据此推所有任务 8B 都优于 32B。MC-Search 主表代理不会裁图，学习框一行复用成绩。WebQA 外部 SenseNova-MARS 69.4 仍更高。[原表](https://arxiv.org/pdf/2611.39967v1#page=6)

![ViBES 裁图对置信判别和校准的影响](assets/vibes-confidence.png)

图 3-3（原 Table 4，p.7）。同题同时发生可比裁图时，用各自轨迹的正确标签计算 AUROC。单框在 4B/8B × 三任务全升，平均 +0.061，Mask +0.054，多框 +0.009。ECE 和 Brier 改善不一致，例如单框 8B SAGE ΔECE −0.049、WebQA +0.024。主准确率也无稳定提升。探针视图按方法有所不同，试验只覆盖会请求裁图的子集。[原表](https://arxiv.org/pdf/2611.39967v1#page=7)

![ViBES 推理及训练调用数量](assets/vibes-usage.png)

图 3-4（原 Figure 4，p.8）。上半是 WebQA/SAGE 每题按工具类型堆叠调用，下半横轴是训练步、纵轴每 rollout 的调用。训练后 WebQA 裁图 0.6 到 2.3 次。8B ViBES 平均发 5.8–8.4 次调用，反复读长历史使提示 token 达一次 RAG 的 10–19 倍。pi 与 OpenCode 使用同权重且共享工具执行器，在六个对照格中的五格优于内部基线，但无保证换新索引或提示仍成立。[调用与接入对照](https://arxiv.org/pdf/2611.39967v1#page=8)

**复现边界。** 官方项目页标注代码待发布，未确认策略权重存在公开下载入口。使用相同索引、证据 ID、种子检索、预算和答案分组，先比较一次 RAG、同循环零样本、SFT、SFT+GRPO；看到证据和明确引用分开评估。研究作物图像只是闭库视觉分类例子，结果依赖各图文库的来源、覆盖与去重。[作者项目](https://vibes-lens.github.io/) · [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [LoRA](https://arxiv.org/abs/2106.09685)

<a name="paper-reva"></a>

### 4. REVA：蒸馏老师会读、学生还能看见的证据

2026-11-30 v1。RealForm 衡量同样的图和问题换了呈现形式后掉多少分；REVA 用有证据约束的学生视图不对称蒸馏。Qwen3-VL 4B/8B 由同族 32B 教，Qwen3.5 4B/9B 由 27B 教。[论文](https://arxiv.org/abs/2611.40644) · [固定原文](https://arxiv.org/pdf/2611.40644v1)

#### 挑图与改老师分布是两件事

![REVA 选视图、学生生成和相对证据目标](assets/reva-method.png)

图 4-1（原 Figure 4，p.5）。左边从同题视图库选出对学生难、对老师仍保留信息的一张；学生按它生成；右边原图老师决定基础目标，学生图和空白图的老师评分仅用于重加权。更新学生时老师冻结。[原图](https://arxiv.org/pdf/2611.40644v1#page=5)

基准侧，RealForm-Syn 只让图像生成器做空白媒介，原图像素经过几何变换与材质合成，再加光照、模糊或旋转，保留原始数字标签。筛选后是 1,580 个问题、15 类媒介、4,551 张合成图。RealForm-Real 从其中 120 题实拍屏幕与纸，和原图配对。训练侧独立使用 ViRL39K 中 16,384 个单图题，每题至多九个候选视图，例如噪声缩放、折射类高光、模糊、旋转或绘图改写。训练视图与基准媒介生成流程有别。对候选视图 $`v`$，初始学生 $`\pi_0`$ 只采一条 $`y`$，让清晰图老师在同一历史前缀评分。

记原图 $`x`$，清晰图老师动作概率 $`p_{x,t}(i)=p_T(i\mid x,q,y_{\lt t})`$，在候选图和均值色空白图上的概率为 $`p_{v,t}(i),p_{b,t}(i)`$。$`\pi_{0,v,t}`$ 是初始学生看候选图的评分，$`K_t`$ 是原图老师概率靠前的词元子集。视图挑选用 $`D(r)=r-1-\log r`$，学生差距和老师差距都对同一条初始轨迹取平均。

```math
\begin{aligned}
g_S(v)&=\frac1{|y|}\sum_t D\left(\frac{p_{x,t}(y_t)}{\pi_{0,v,t}(y_t)}\right),\\
g_T(v)&=\frac1{|y|}\sum_t D\left(\frac{p_{x,t}(y_t)}{p_{v,t}(y_t)}\right),&
v^\star&=\arg\max_v \{g_S(v)-g_T(v)\}.
\end{aligned}
```

$`D`$ 的最小值在 1，靠近 1 时由对数泰勒展开为 $`(r-1)^2/2`$ 再加高阶项。减去老师自己的差距可压低「连老师都一并看花」的视图。例如教学设 A 的两个差距 0.8/0.7，B 0.6/0.1，只最大化学生差距会选 A，超额差距则选 B。真实分数受一次采样波动和教师校准影响。

```math
\begin{aligned}
\rho_t(i)&=p_{v,t}(i)/p_{b,t}(i),&
m_t&=\sum_{j\in K_t}p_{x,t}(j),\\
p_t^\star(i)&=m_t\frac{p_{x,t}(i)\rho_t(i)^\beta}
                   {\sum_{j\in K_t}p_{x,t}(j)\rho_t(j)^\beta},\\
d_t&=\sum_{i\in K_t}p_t^\star(i)\bigl[
       \log p_t^\star(i)-\log\pi_{\theta,v,t}(i)\bigr].
\end{aligned}
```

$`\beta=2`$ 是证据重加权强度；$`d_t`$ 是原文截取词元集合的正向 KL 形式，学生概率用原分布。$`m_t`$ 保证总目标质量保持为原图老师在该子集上的质量，并非把截断目标强制归一化为 1；$`\beta=0`$ 还原原图老师。例：两个候选原图概率 0.6、0.3，空白比值分别 1、2，平方加权为 0.6 和 1.2，总质量 0.9，所以新目标变成 0.3、0.6。**本文推导。** 对全词表位置 $`j`$ 的学生 logit 求导，为 $`m_t\pi_{\theta,v,t}(j)-\mathbf1[j\in K_t]p_t^\star(j)`$；离开 Top-k 仍参加 softmax 归一化。把视觉图换为均值色图的差量只是操作性指标，可能也响应纹理缺失、位置变化和先验，不能当作人工标签。

```text
for question, clean, view_bank in training_data:
    selected = select_largest_student_minus_teacher_gap(view_bank)
for batch in training_batches:
    path = student.sample_on_selected_view(batch)
    clean_lp, view_lp, blank_lp = teacher_score_same_prefixes(path)
    target = reweight_clean_top_tokens(clean_lp, view_lp - blank_lp)
    update_student_on_truncated_forward_kl(path, target)
```

#### 控制实验、算力与适用范围

四学生各训练 256 步，64 题/步，AdamW $`2\times10^{-6}`$ 起、3% warmup，再余弦衰减至 $`10^{-6}`$。视图在训练前挑一次，每样本每步只生成一次，较普通 OPD 额外两次老师前向评分；教师推理显存、评估 judge 开销、视图生成、卡时、费用与峰值显存的总量未披露。实现上要对齐三个老师分支的词表和学生轨迹前缀，保留同一个 $`K_t`$，用 log-space 稳定算比和归一化。评估可重用 Qwen 官方处理器、ViRL 的训练协议及 OPD 文档；未核验 REVA 自有代码或权重。[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [蒸馏文档](https://huggingface.co/docs/trl/en/distillation_trainer)

![REVA 在十个标准基准的各基座结果](assets/reva-results.png)

图 4-2（原 Table 2，p.7）。同数据、日程及相应教师重训对比，NOPD 保留其自身基座教师。四个 REVA 标准均值 68.6/70.7/75.6/77.7，比各自 OPD 高 1.9–2.5 点，比干净图上重加权的 OPD-Aha 高 0.4–0.5。六个高分辨率基准的增量为 1.5–3.0 点（另见同页 Table 3）。标准表为单次评估，最小差异适合用多种子再确认。[原表](https://arxiv.org/pdf/2611.40644v1#page=7)

![REVA 合成介质、形态差距与真实翻拍对比](assets/reva-robust.png)

图 4-3（原 Table 4，p.8）。每组四列依次为 Qwen3-VL 4B/8B、Qwen3.5 4B/9B。合成准确率、干净减合成的差距、实拍准确率是三块指标。以 Qwen3.5-9B 为例，合成 OPD 65.5 对 REVA 69.7，实拍 68.9 对 72.2；27B 老师实拍也是 72.2，限于该样本和协议。合成原图每题采八次、每个合成图采两次；实拍每图两次。[原表](https://arxiv.org/pdf/2611.40644v1#page=8)

![REVA 灰图作答率与标准基准收益](assets/reva-gray.png)

图 4-4（原 Figure 6，p.8）。横轴是相对 OPD 的标准均分收益，纵轴是在 800 张灰图仍作答的比例。点为四个学生平均，竖区间为学生间跨度。若只让学生读困难视图并沿用清晰目标，部分模型的灰图作答显著增加。改在学生图而非原图上测证据时，标准准确率得以保留并减少灰图作答。[原图](https://arxiv.org/pdf/2611.40644v1#page=8)

![REVA 视图选择及重加权消融](assets/reva-ablate.png)

图 4-5（原 Table 5，p.8）。在 Qwen3-VL-4B 看学生图证据的完整 REVA 灰图率 0.9%，去证据目标 3.8%，随机视图 2.3%。灰图有显式弃答选项，这个测试只衡量完全失去视觉内容后的反应。合成形态差距仍约 10–12 点，构图外的新模糊、题型和真实拍摄分布需要分层验证。[原表](https://arxiv.org/pdf/2611.40644v1#page=8)

<a name="paper-verve"></a>

### 5. VERVE：用成对反事实问题训练模型核验前提

2026-12-01 arXiv v1。这里「搜索」指高分辨率图内定位和验证，问题可跨两个关系跳。检索后的常见失败是找到一个相似目标就顺着错误前提答。用同一张图的一正一负问题，衡量是否兼顾接受真实前提和拒绝错误前提。[论文](https://arxiv.org/abs/2612.00589) · [固定原文](https://arxiv.org/pdf/2612.00589v1)

#### 评测对与训练对的制作

原问题分成目标和 1/2 跳关联，通过物体、属性或关系的一处编辑制造否定样本。评测候选 2,736 对，两位标注者检查后保留 1,759 对，其中 617 对人工改写。每对共用五选项，固定一种可表达目标不在图中。设 $`p`$ 是一对，正确指示 $`c_p^+,c_p^-`$ 分别表示正题和负题答对。论文主指标 $`|\mathcal P|^{-1}\sum_{p\in\mathcal P} c_p^+c_p^-`$。若十对里正题对八、负题对六，其中只有五对都对，配对正确率是 50%。正负各 80%、60% 时，交集可以在 40% 到 60%，所以配对指标包含错误是否发生在同一图的信息。Binary 把编辑的部分单独问 yes/no，用来区分长前提遗漏和简单辨别也失误。

![VERVE 训练负例与自核验奖励](assets/verve-method.png)

图 5-1（原 Figure 4，p.5）。上半先写密集图像描述，文本 proposer 试改一处，视觉 verifier 发现修改后仍真实则退回重写；最后标注结论和黄金检查。下半策略输出自己提出的检查项、判断、证据短句和答案，奖励模型按已有检查匹配覆盖度。[原图](https://arxiv.org/pdf/2612.00589v1#page=5)

训练从 ZwZ-RL 的约 74K 高分辨率样本起步，Qwen3.5-27B 负责读图说明与核验，GPT-OSS-120B 负责文本提案及标注。每原题生成一条反例，三轮共验收 95.5% 的 73,996 个候选。第三轮未过的 3,312 条，作者抽检 100 条发现 67 条确为有效负例，因此保留该批再生成的结果，仍可能引入错标。金标准平均每题 3.8 个二值前提。最终 57,447 道，正负约 2:1。

#### 自核验奖励与 GRPO

$`R_c`$ 为最终答案正确，先解析选项，必要时用 Qwen3-30B 语义判等。$`G=\{(g_j,\ell_j)\}_{j=1}^m`$ 是黄金检查；$`\hat g_i,\hat v_i`$ 是模型自行写的检查与判断。匹配器 $`\mu(i)`$ 将输出检查匹配到黄金项或空。格式 $`R_f`$ 检查 XML 式检查、判断和答案标签。$`w_f=0.1`$，$`\alpha`$ 控制答对时奖励有多少与覆盖无关。

```math
\begin{aligned}
C&=\{j:\exists i,\ \mu(i)=j,\ \hat v_i=\ell_j\},\qquad R_k=|C|/m,\\
R_{\mathrm{plain}}&=R_c,\\
R_{\mathrm{OPSV}}&=(1-w_f)R_c\bigl[\alpha+(1-\alpha)R_k\bigr]+w_f R_f.
\end{aligned}
```

重复命中同一黄金项仍只算一次。最终答错时覆盖不再加分，格式最多得 0.1。若四项黄金检查，答对两项，答对最终题且格式有效，$`\alpha=0.5`$ 时总分 0.775，四项全对为 1。**本文推导。** 在小模型其他项相同的情况下，每额外一个正确命中提高 $`(1-w_f)R_c(1-\alpha)/m`$；答错时边际为零。用于 Qwen3.5-9B 的官方调度在第 40 到 80 步区间线性减掉覆盖与格式两项，第 80 步后只计答案正确，但仍沿用核验提示。每条轨迹组内优势用组均值与标准差归一化；GRPO 用词元新旧策略比和下/上裁剪 0.2/0.3，参考 KL 系数为零。核验匹配器只看输出与黄金对照，证据句并未逐句独立检查像素。

```text
pairs = edit_one_premise_and_verify_against_images(zwz_rl)
examples = sample_positive_negative_ratio(pairs, 2, 1)
for batch in prompts(examples):
    paths = policy.sample(batch, group_size=8)
    matched = match_checks_to_golden_once(paths)
    reward = gated_correctness_coverage_and_format(paths, matched)
    update_grpo(paths, reward)
```

四基座 Qwen2.5-VL-7B、Qwen3-VL-8B、Qwen3.5-9B、MiMo-VL-7B，全参含视觉塔。单 epoch 约 150 步，384 prompts/步，训练全局 mini-batch 96 prompts；每题八样本、温度 1。AdamW 学习率 $`10^{-6}`$、BF16，最大提示 25,000 和回复 2,048 tokens，图像像素范围 $`512^2`$ 至 $`4096^2`$。运行脚本通过 EasyR1/veRL，区分 plain 和 OPSV 的 prompt、reward 文件及数据。原文披露卡时，合成与标注费用、峰显存未披露。[官方训练代码](https://github.com/ExplainableML/verve) · [作者项目及交互示例](https://sean-xr.github.io/verve_project/) · [公开评测](https://huggingface.co/datasets/xiaorui638/VERVE-MCQ) · [训练数据](https://huggingface.co/datasets/xiaorui638/VERVE-Data) · [模型集合](https://huggingface.co/collections/xiaorui638/verve-models)

#### 结果与可复现边界

![VERVE-MCQ 成对准确率及细分编辑](assets/verve-main.png)

图 5-2（原 Table 1，p.7）。9B 基座 20.1，带工具 17.9，Vision-OPD 15.6，VERVE plain 49.7，OPSV 55.3；Gemini-3.7-Flash 41.5。OPSV 的 2 跳物体列为 50.0、Gemini 为 26.2。各列的对象、属性、关系子集难度不同。给其它模型同样核验提示最多改变 4.4 点；OPSV 对 plain 的 +5.6 仍同时包含训练和推理提示差异。[原表](https://arxiv.org/pdf/2612.00589v1#page=7) · [同提示对比](https://arxiv.org/pdf/2612.00589v1#page=32)

![VERVE 感知与幻觉跨基准结果](assets/verve-results.png)

图 5-3（原 Table 2，p.8）。同样的 9B，Vision-OPD 感知均分 70.2、幻觉组 71.3；VERVE plain 71.5/84.1，OPSV 71.1/82.9。感知均值排除 PerceptionBench，配对榜最好的配置也未必在所有幻觉集合最好。应结合具体错误类型而非只看配对总分。[原表](https://arxiv.org/pdf/2612.00589v1#page=8)

![VERVE 正负比和奖励组件消融](assets/verve-ablate.png)

图 5-4（原 Tables 4–5，p.9）。左表 10K 样本同 8B，1:1 的 VERVE 得分 26.8 超过 2:1 的 24.1，但 HR8K 74.4 低于 76.8。右表是全量 57K、Qwen2.5-VL-7B，只有自核验提示 32.6，加入覆盖 35.7，最终门控 40.8。附录同 57K 数据训练 8B SFT 得 25.8，对应 plain 41.8 和 OPSV 42.2，应分别报告格式、配对与普通感知。[原消融](https://arxiv.org/pdf/2612.00589v1#page=9) · [同数据 SFT](https://arxiv.org/pdf/2612.00589v1#page=30)

![VERVE 实测 GPU 和挂钟成本](assets/verve-cost.png)

图 5-5（原 Table 9，p.20）。每次训练 24 张 GH200 跑策略、4 张跑奖励评分。9B plain 和 OPSV 均约 17.2 小时、481 GPU 小时；8B OPSV 19 小时、531 GPU 小时。表里每步速度含对应训练协议，不代表相同策略的线上推理。复现时可先用公开配对基准和 9B 权重核对正负分开准确率，从数据分割排除近重复图。核验项的自动匹配和五选项的题目格式都可能影响分数，尤其是非目标、局部属性很相像的图。[原表](https://arxiv.org/pdf/2612.00589v1#page=20)

## 按问题选精读

| 你的问题 | 从哪篇开始 | 可以重点对照 |
| --- | --- | --- |
| 搜到几条事实如何提供梯度 | [RubricSearch](#paper-rubric) | 结果分项和历史轨迹再评分 |
| 没有人工视频标注怎样做 OPSD | [视频自出题](#paper-annotator) | 出题、冻结老师验题、学生符号门 |
| 工具次数固定，怎样更早看到证据 | [ViBES](#paper-vibes) | 检索训练、裁图与置信判别 |
| 学生看的图少了细节，怎么蒸馏 | [REVA](#paper-reva) | 同前缀的原图、困难图、空白图 |
| 怎么测模型是否会拒绝错误前提 | [VERVE](#paper-verve) | 成对准确率和正负问句训练 |

基础阅读可先了解图像如何进入语言模型，再看 SFT 和 GRPO 的训练接口。[图文模型入门](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro) · [TRL 监督微调](https://huggingface.co/docs/trl/en/sft_trainer) · [TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer)

实际由 macOS 本机补位，云端独立日程仍待环境核验。来源、代码可见性和去重信息见同日清单。
