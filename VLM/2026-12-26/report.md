# VLM 训练与后训练论文精读 · 2026-12-26

检索窗口为 2026-11-26 至 2026-12-26（北京时间）。本期收录五篇经历史查重的论文。云端日程仍暂停，本期由本机补位。

## 论文速读

### 1. DFAR · 先找对页，再放大看细节

文档问答模型面对几十页幻灯片，容易乱调用工具，答错后也不知道错在哪一步。DFAR 规定先搜索拿到页面，才可裁剪和读字。训练前期多看工具是否用得通，随后更重视找到有用证据与答对问题。它让模型自己试路径，教练只看答案和相关页标注。 [读精读](#paper-dfar)

### 2. MedTrace · 答案猜对了，也别给看错图的步骤发奖

同一题有多张影像，最后选对也可能是某张图看错后碰巧猜中。作者把已有标签和分割标注变成每张图的核对材料。模型分段写观察与结论，每段只拿自己挣到的奖，正确答案的奖励仍大家共享。另检查答案是否真的跟前面观察一致。 [读精读](#paper-medtrace)

### 3. Minecraft-CoT · 教代理使用行动前能看到的线索

从录像写训练解释时，老师容易说出行动后才出现的结果。这里先让老师只看行动前画面写草稿。能看后续的审阅员只告诉它要重看哪类线索，最后再核查每条陈述。过不了就只教动作。模型先模仿，再进游戏环境靠是否完成任务来练。 [读精读](#paper-minecraft)

### 4. 视频模型的置信度 · 同一个错答案，强化学习后更敢说

作者拿两个训练阶段都答错的题做配对，发现模型常常连错选项都没换，却给得更高分。一种修法在发布前统一缩放分数，另一种在训练中让模型保持参考模型对候选答案的分数差。适合需要用固定阈值决定自动处理或人工复核的场景。 [读精读](#paper-confidence)

### 5. VeriWeb-RL · 让浏览器给生成的页面打分

一个模型先写布局计划，再写网页。训练时用占位素材把网页实际渲染，检查组件有没有重叠、内容是否贴边，并从截图看主视觉块是否偏向一侧。浏览器给整条轨迹打分，计划和代码一起学。最终再生成真素材，验证页面是否更好。 [读精读](#paper-veriweb)

## 技术精读

<a name="paper-dfar"></a>

### 1. DFAR · 无专家工具轨迹的文档问答强化学习

首发 2026-12-19。Qwen3-VL-8B 在多页文档回答问题，检索和 OCR 是外部工具。与 MMSearch-R1 都从工具返回的证据回答问题，DFAR 额外设定「只有见过某页，才能对该页做局部操作」的约束。 [论文](https://arxiv.org/abs/2612.31885v1) · [原文 PDF](https://arxiv.org/pdf/2612.31885v1) · [作者代码](https://github.com/Zenithwaltzxystus/DFAR)

#### 把可执行性写进环境

![DFAR 的可见页面、工具轨迹与奖励课程](assets/dfar-method.png)

图源为 Figure 3，第 3 页。左侧问答与相关页标注进入环境。中间轨迹从搜索得到整页，再裁剪或运行 OCR，最后提交答案。右边训练早、中、晚三组权重平滑过渡。 [原图](https://arxiv.org/pdf/2612.31885v1#page=3)

设 $`q`$ 为问题、$`D`$ 为全页库、$`H_{t-1}`$ 为过往动作与观察、$`E_{t-1}`$ 为已获得证据。状态 $`s_t=(q,H_{t-1},E_{t-1})`$ 始终只带已经取得的证据。策略输出 JSON，其中 $`u_t`$ 是 search、crop、ocr 或 answer，$`\eta_t`$ 是参数。只有已暴露页 $`i\in\mathcal I_t`$ 与范围有效的归一化框 $`b\in\mathcal B(i)`$ 才能被裁剪或 OCR。首次搜索返回前 5 页，此后每次 1 页。无效调用消耗一步并返回纠错信息，只有合法 answer 结束轨迹，最长 $`T=12`$。这能区别「没找到这一页」和「找到但没看对位置」。

标注是标准答案 $`y^\star`$ 和相关页 $`P^\star`$，没有专家动作、查询改写、裁剪框和停止时刻。自探轨迹 $`\tau`$ 的四个反馈如下。

- 格式 $`R_{\mathrm{fmt}}`$ 为校验通过指示量的连乘。只错一次也变成零，避免只盯最后一条 JSON。
- 检索 $`R_{\mathrm{ret}}`$ 取有效搜索中相对相关页的最佳 nDCG。二值相关性记为 $`\mathrm{rel}_k`$，$`\mathrm{DCG}@K=\sum_{k=1}^{K}\mathrm{rel}_k/\log_2(k+1)`$。再除以理想排序的 DCG，所以找到了但排得低会少得分。重复页只记首次出现。
- 感知 $`R_{\mathrm{per}}`$ 用冻结 jina-embeddings-v4 比较取回的局部证据与答案，最大余弦经 $`(1+\cos)/2`$ 到单位区间，再乘效率项。图像和 OCR 文本用对应分支。$`c(u)`$ 是动作成本，搜索、裁切、OCR、回答分别为 3、1、2、0。
- 最终回答 $`R_{\mathrm{ans}}`$ 由 Skywork-Reward-V2-Llama-3.2-3B 打连续语义分。测试评分独立于这个训练奖励模型。

```math
 R_{\mathrm{per}}(\tau)=R_{\mathrm{use}}(\tau)
       \exp\!\left(-\frac{1}{T}\sum_t c(u_t)\right),\qquad
 R(\tau;p)=w(p)^\top(R_{\mathrm{fmt}},R_{\mathrm{per}},R_{\mathrm{ans}},R_{\mathrm{ret}}).
```

若最相关证据映到 0.9，搜索一次、裁一次、OCR 一次后回答，成本为 6，得到感知分约 0.546。若多一次无用搜索，仍只靠同一个最佳证据，分数降到约 0.425。这是教学算例，实际可以通过新搜索拿到得分更高的证据。

#### 课程权重和组相对优化

$`p=u/U`$ 是训练进度。两条 sigmoid $`g_j(p)=(1+\exp[-12(p-\tau_j)])^{-1}`$ 的转折点是 $`0.25,0.80`$。因为第一扇门先打开，$`g_1\ge g_2`$，三个混合系数均非负且和为 1。

```math
 w(p)=(1-g_1)w_0+(g_1-g_2)w_1+g_2 w_2,\quad
 A_i=\frac{R_i-\bar R}{\sigma_R+\epsilon},\quad
 \rho_{i,t}=\frac{\pi_\theta(a_{i,t}\mid s)}{\pi_{\mathrm{old}}(a_{i,t}\mid s)} .
```

附录给出三组实际权重按格式、感知、答案、检索排列，分别是 $`(0.2,0.2,0.5,0.1)`$、$`(0.1,0.2,0.6,0.1)`$、$`(0.1,0.15,0.7,0.05)`$。答案从早期就占最大权重，变化在于其它反馈的相对比重。$`i`$ 是同一文档问题采样的五条轨迹之一，$`\bar R,\sigma_R`$ 是组内平均和标准差。GRPO 将概率比乘优势并做 clip，抑制一次更新走太远，再加对固定参考模型的 KL。论文 $`\epsilon_{\mathrm{clip}}=0.2,\beta=0.01`$。只给模型生成的推理、工具参数、回答 token 算损失，遮掉提示和工具回包。若组奖励为 0.2、0.4、0.6、0.8、1.0，最高一条的优势约 1.41，最低约 -1.41（教学例用总体标准差）。

```text
for progress, (question, document, answer, relevant_pages) in updates:
    trajectories = [run_policy_with_page_gate(question, document) for _ in range(5)]
    returns = [score(t, answer, relevant_pages, weights(progress)) for t in trajectories]
    advantages = group_normalize(returns)
    optimize_clipped_grpo(trajectories, advantages, mask_tool_observations=True)
```

SlideVQA 训练集每条先采 12 次，去掉已全答对的，剩约 6.9K。两个 epoch、global batch 8 约 1,730 次更新，verl 在 A800 平台运行。附录启动脚本可见 8 个设备索引，文中未给总 GPU 小时。代码入口包含 dfar_agent、search_engine、eval、scripts 与 verl。复现要锁定检索器索引和 OCR 版本，答案奖励与评估保持独立。 [GRPO 入门](https://huggingface.co/docs/trl/grpo_trainer) · [PaddleOCR 文档](https://www.paddleocr.ai/)

#### 结果和跨页边界

![DFAR 在三个文档基准与多种工具基线的准确率](assets/dfar-main.png)

图源为 Table 2，第 5 页。Overall 是三基准合并样本上的分数。DFAR 62.80，AgenticOCR 60.63，MMSearch-R1 58.25，原始 Qwen3-VL-8B 46.08。三个单列分别为 71.45、65.89、32.17。ViDoSeek 和 MMLongBench 未参与该策略训练。不同基线的模型规模与工具配置写在表前半部。 [原表](https://arxiv.org/pdf/2612.31885v1#page=5)

![DFAR 的页面召回和课程奖励机制对照](assets/dfar-ablation.png)

图源为 Figure 4，第 6 页。左边对照页召回和问答，右边分解工具调用和基准差异。Table 4 的条件下固定奖励从仅搜索到全工具只涨 45.98→46.56，完整课程下全工具达到 62.80，非法调用率从 33.12% 到 27.21%。初始搜索扩到 7 页后召回继续升，但 Overall 从 62.80 到 60.17。证据的质量和上下文干扰要同时看。 [原图和表](https://arxiv.org/pdf/2612.31885v1#page=6)

作者在 SlideVQA 多跳子集得 53.00，低于 Q-RAG 55.96。最好的局部证据按答案嵌入打分，容易偏好文字相似的证据，不能发现每个必要证据是否到齐。结构化引用证据与回答理由是复现时应分开测的指标。

<a name="paper-medtrace"></a>

### 2. MedTrace · 把奖励路由到读图的每一段

首发 2026-12-22。模型基于 Qwen3.5-4B 和 9B，覆盖单图、多图、医学切片和知识问题。重点是用源标注给观察分段提供可核对目标。 [论文](https://arxiv.org/abs/2612.36561v1) · [原文 PDF](https://arxiv.org/pdf/2612.36561v1) · [作者项目](https://csyifan.github.io/medtrace/) · [代码](https://github.com/csyifan/medtrace)

#### 从图像标注到可验证的序列

![MedTrace 从现有图像标注构造各段参考，逐段奖励](assets/medtrace-method.png)

图源为 Figure 2，第 5 页。左侧由检查元数据、逐图标签和分割、诊断映射出参考字段。中间策略先输出检查类型，然后读每张图，写结论和最终答案。右侧将全局信号与各段局部信号分开。 [原图](https://arxiv.org/pdf/2612.36561v1#page=5)

检查 $`r_{\mathrm{mod}}`$ 对照检查类型，观察 $`r_{\mathrm{obs},k}`$ 对照第 $`k`$ 张图标签或掩码，结论 $`r_{\mathrm{con}}`$ 与诊断或知识参考比较。答案绑定 $`r_{\mathrm{bind}}`$ 只在观察能唯一推出选项时评分，检验模型的答案是否由它自己写出的观察推出。通用答案和格式记为 $`r_{\mathrm{ans}},r_{\mathrm{fmt}}`$，另有图像索引奖励。先用确定性规则匹配，匹配不定时才交给只看文本的判断器。判断器还对照干扰标签，避免「图像有异常」这种笼统描述两边都通过。缺参考的步骤跳过相应检查。

#### 按 token 分配经验，而非让每句话共享同一个奖

设 $`G`$ 为同题回答数、$`i`$ 为当前回答、$`c`$ 为奖励分量。基线 $`\bar r_{-i,c}`$ 取其它回答这个分量平均，避免让自己抬高基线。$`\lambda_c`$ 是权重，$`T_{i,c}`$ 为局部奖励覆盖的 token 位置，答案绑定只路由给答案段。

```math
 \bar r_{-i,c}=\frac{1}{G-1}\sum_{j\ne i}r_{j,c},\qquad
 A_{i,t}=\sum_{c\in\{\mathrm{ans},\mathrm{fmt}\}}\lambda_c(r_{i,c}-\bar r_{-i,c})
   +\sum_{c\in\mathcal C_{\mathrm{local}}}
      \mathbf1[t\in T_{i,c}]\lambda_c(r_{i,c}-\bar r_{-i,c}).
```

令 $`\bar r_c`$ 为包含自己的组均值，代数可得 $`r_{i,c}-\bar r_{-i,c}=\frac{G}{G-1}(r_{i,c}-\bar r_c)`$。因此差异的关键是按组件、按 token 路由。同一题当前答案比其余回答的均值多 0.5 分，第二幅图观察少 1 分。若示例权重分别为 1 和 0.75，第二幅观察段优势 $`0.5-0.75=-0.25`$，没有其它局部信号的 token 仍为 $`+0.5`$。若将奖励全加给所有 token，改错一段会连带压低正确的段，或者全对答案把错误观察掩盖。

```math
 \mathcal L=-\mathbb E_{i,t}\min(\rho_{i,t}A_{i,t},
       \mathrm{clip}(\rho_{i,t},0.8,1.28)A_{i,t})
       +0.001D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
```

$`\rho_{i,t}`$ 是当前模型相对采样策略的概率比。按 DAPO 的非对称上、下截断，给低概率动作上升稍宽的空间。每次更新前把 token 优势除以公共标准差，无换符号。答案格式与判断器分数从 $`r`$ 到优势是训练反馈，表中 Accstep 是按照评估协议测推理后回答的准确率，需要和逐张图读对率分开。

```text
for case in training_batch:
    samples = sample_structured_answers(case.images, case.question, count=16)
    rewards, spans = score_against_step_references(samples, case.references)
    relative = rewards - leave_one_out_mean(rewards)
    token_advantages = broadcast_global(relative) + route_local(relative, spans)
    optimize_asymmetric_clipped_policy(token_advantages, reference=base)
```

#### 数据、开销和效果

数据先按近重复分组，并与 MedFrameQA、M3CoTBench 用感知哈希去重。多图由 2 到 5 张有标签图按模板组成，切片由 3D 分割掩码算计数和最大病变切片。底模八次采样作难度筛选，保留成功率 1/8 至 3/4，以及全错但局部奖励仍有变化的样本。General 共 48,567 条、17% 多图，CoT-enhanced 共 39,078 条、41.8% 多图，其中第一阶段 33,078 条。Next 加入 4,000 短答案与 2,000 个重放三图问题。两种规模均以 16 张 A100 全参 RL，每题采 16 回答，前段 150 步、学习率 $`10^{-6}`$，Next 重置优化器再训 70 步、$`5\times10^{-7}`$。短答案用 token F1，多选可用集合 F1。未披露总训练小时。

![MedTrace 的公开和专有模型结果对照](assets/medtrace-main.png)

图源为 Table 1，第 9 页。MedTrace-9B-Next 的综合平均 73.40，对照 Qwen3.5-9B 69.08。MedFrameQA 的最高本系列结果是 General 9B 的 62.61。这里训练配方有差异，方法消融应看同 9B 同训练预算的 Table 2/3。表内 M3CoTBench F1 用于评估推理文字，Accdir 和 Accstep 分别对应直接与逐步回答。 [原表](https://arxiv.org/pdf/2612.36561v1#page=9)

![MedTrace 的分段奖励与信用分配消融](assets/medtrace-ablation.png)

图源为 Table 3，第 11 页。完整 72.83，去观察降为 71.41，去绑定为 70.44，改成所有局部奖励发给所有 token 为 71.25；按原权重合成每序列一个优势为 69.97。同预算 Table 2 的答案级 GRPO 平均为 71.83，但 Accstep 59.59 高于阶段一 MedTrace 的 58.48。 [原表](https://arxiv.org/pdf/2612.36561v1#page=11)

标签可能结构化得不够细，纯文本判断器不能独立确认图上有哪些信号，合成多图也可能与真实同一病例分布不同。论文代码有训练配置与测试，未重跑原评估。对照模板先验时应固定图像和问题打乱顺序，检查每段引用更新是否一致。 [verl 官方文档](https://verl.readthedocs.io/) · [DAPO 原文](https://arxiv.org/abs/2503.14476)

<a name="paper-minecraft"></a>

### 3. Minecraft-CoT · 用行动前证据监督决策

首发 2026-12-22。Qwen3.5-9B 在 OpenHA 的 Minecraft 仿真中接收画面和任务文字，输出游戏键鼠控制。和前一期 STPI 不同，此处重点是离线监督的时间边界，以及同配方在线 RL 如何放大监督差异。 [论文](https://arxiv.org/abs/2612.36183v1) · [原文 PDF](https://arxiv.org/pdf/2612.36183v1)

#### 三个角色切断未来线索

![Minecraft-CoT 对行动前草稿、受限审阅和验证的流程图](assets/minecraft-method.png)

图源为 Figure 1，第 3 页。上半是离线标注，A 写草稿，B 给类别提醒，C 验证。下半是保留思考和动作的 SFT，并在仿真中进行 GRPO。 [原图](https://arxiv.org/pdf/2612.36183v1#page=3)

令 $`h_t=(g,o_{t-1},o_t,a_{\lt t})`$。$`g`$ 是任务，$`o`$ 是动作前画面，$`a_{\lt t}`$ 是过往动作。起始时没有前一帧。先从录像中用起始步和控制变化挑稀疏候选。A 读 $`h_t`$，按「感知｜可见界面状态（可选）｜下一步理由」写英语短句，不能看示范动作 $`a_t`$、也不能看后继画面。B 可以看草稿、动作和后一帧，却只能输出 $`c_t`$ 这一类名字，例如 hotbar、terrain 或 none。A 收到「重看快捷栏」这种固定提醒后再看原画面。C 对修订内容 $`\widehat z_t`$ 分别检查是否有行动前证据以及是否与示范动作一致。C 可以用动作检验意图，不能把动作当作视觉证据。

```math
 z_t^{\mathrm{target}}=
 \begin{cases}
  (\widehat z_t,a_t),&\mathrm{grounded}(\widehat z_t,h_t)\land
                         \mathrm{compatible}(\widehat z_t,a_t),\\
  (a_t),&\mathrm{otherwise}.
 \end{cases}
```

例如按下键后箱子打开，回看录像就知道确实开了。部署时按键前只能看到箱盖、准星和手中物品。提醒类别可以是 crosshair，老师可写「准星正对箱子，尝试打开」，却不能写「打开后发现物品」。硬规则还过滤超 45 词、模板不合和明显的未来结果表达。失败只保留原动作，所以仍训练完整交互序列。

#### SFT 的稀疏监督与在线 GRPO

先按 OpenHA 最初两阶段配置重训初始化，将主干由原 Qwen2-VL-7B 换成 Qwen3.5-9B。$`m_t`$ 是按重复动作设置的随机 focal mask，$`w_j`$ 是每个 token 类型的损失权重（动作 1、思考 0.5）。旧动作反复出现的轮次采样省下来，转折点获得较多相对更新。

```math
 \mathcal L_{\mathrm{SFT}}=-\sum_{t,j}m_t w_j\log\pi_\theta(y_{t,j}\mid h_t,y_{t,\lt j}),
 \qquad A_i=\frac{r_i-\bar r}{\sigma_r+\epsilon}.
```

SFT 的两项举例。若一个思考 token 的目标概率是 0.5，某动作 token 的目标概率是 0.25，其损失分别是 $`0.5\log 2=0.347`$ 和 $`\log 4=1.386`$，所以短动作目标仍有足够监督。RL 前每种任务跑三次，挑具有成功和失败样本的任务，再跑一轮 GRPO，成功二元奖励 $`r_i\in\{0,1\}`$。每条轨迹采四步就各步产生的思考和动作共用同一优势，在线不再给思考额外折扣。每次更新 8 组、每组 8 局。过去 29 轮的图、思考、动作用于后续决策，环境只执行动作段。

```text
for record in demonstrations:
    for t in control_change_candidates(record):
        forward_context = observations_before_action(record, t)
        draft = draft_from_visible_evidence(forward_context)
        cue = review_and_return_only_cue_category(draft, record, t)
        revised = recheck_visible_evidence(forward_context, draft, cue)
        keep_thought_if_grounded_and_action_compatible(revised, record.action[t])
train_sft(thought_weight=0.5, action_weight=1.0)
train_online_grpo(mixed_difficulty_tasks, completion_reward, sample_steps=4)
```

共 199,748 条记录、5,576,407 动作、390,754 条保留思考，含 83,005 条纯动作重放。SFT 一轮，每设备 batch 1、累积 8，上下文 19,456 token，两阶段学习率 $`10^{-6}`$。论文报告重训预算和抽样配置，未核实总训练 GPU 小时。复现材料主要为论文提示和 OpenHA 上游基准，暂无已核实的专用训练代码。

#### 匹配配方的闭环实验

![Minecraft-CoT 对应同底模同数据的动作监督对照](assets/minecraft-main.png)

图源为 Table 3，第 7 页。400 步内完成才算成功，Steps 只对成功局算平均。看 All 两列，SFT 从 26.2→29.2 与 9.8→11.4。在线 RL 的配对从 35.1→44.5 与 20.8→29.8。OpenHA 上游在 Combat All 为 31.9，高于 29.8，但并非这组同底模对照。 [原表](https://arxiv.org/pdf/2612.36183v1#page=7)

![Minecraft-CoT 移除审阅或验证、使用随机选步的结果](assets/minecraft-ablation.png)

图源为 Table 4，第 7 页。动作前证据约束的 A+B+C 得 29.2 的 Embodied All，自由事后理由 25.2，去 C 的 27.5，改随机选步 27.9。比较验证器时看思考密度，去 C 增到 15.2 条/百动作，但完成率下降。 [原表](https://arxiv.org/pdf/2612.36183v1#page=7)

独立审读 1,000 条保留思考，92.3% 有证据支持，3.4% 仍带未来信息。封闭词表降低带宽，类别本身还可能受后续画面影响。仿真任务成功也不能证明文字原因是模型决定动作的唯一依据。 [审读表](https://arxiv.org/pdf/2612.36183v1#page=11) · [行为克隆入门](https://imitation.readthedocs.io/en/latest/algorithms/bc.html)

<a name="paper-confidence"></a>

### 4. Confidence Inflation · 视频 RL 后训练与共同错题置信度

首发 2026-12-24。先比较公开 Video-R1 的 CoT-SFT 与 T-GRPO 检查点（Qwen2.5-VL-7B 初始化），再复训并加入参考 margin 约束。诊断还考察 Open-o3-Video 和 InternVL3.5 的 2B、8B、14B。 [论文](https://arxiv.org/abs/2612.40101v1) · [原文 PDF](https://arxiv.org/pdf/2612.40101v1) · [Video-R1 上游](https://github.com/tulerfeng/Video-R1)

#### 配对估计隔离正确率变化

不给模型先写 CoT，读取选项字母位置的 $`k`$ 个 logits $`z`$，仅对这些选项做 softmax。取最大概率 $`c_A(x)`$ 作检查点 $`A`$ 的置信度，最小为 $`1/k`$。$`\mathcal W_{AB}`$ 是 A、B 都错的同题集合。差值固定了题目和正确性，$`\mathrm{TAX}`$ 衡量局部读出变化。它与全域置信度校准以及真实自由文本生成是不同问题。

```math
 c_A(x)=\max_{j}\frac{\exp(z_{A,j})}{\sum_{\ell=1}^k\exp(z_{A,\ell})},\qquad
 \mathrm{TAX}(A\!\to\!B)
   =\frac{1}{|\mathcal W_{AB}|}\sum_{x\in\mathcal W_{AB}}[c_B(x)-c_A(x)] .
```

再将选项 logits 按题中心化。给定 $`z_S,z_R`$，拟合 $`z_R=t z_S+e`$。对 $`\|z_R-tz_S\|^2`$ 求导置零，$`t=z_S^\top z_R/\|z_S\|^2`$，$`e`$ 为剩余分量。若只看二选一教学例，分数 $`(1,0)`$ 到 $`(2,0)`$，同一错误选项的概率从 0.731 到 0.881，增加约 15 个百分点。每题正比例缩放保留选项排序，题间置信度排序则可能变化。沿同一对检查点估计平均倍率 $`\bar t`$ 并折入输出层，可以减少常数倍率造成的税。

#### 训练时锚定分差

![参考模型和策略的选项分差受到约束，另走正常 GRPO 支路](assets/confidence-method.png)

图源为 Figure 3，第 6 页。GRPO 仍根据完整生成的轨迹计算损失。旁路用冻结参考和当前策略各执行一次无 CoT 的前向，比较第一、第二选项的 logit 差。参考必须答对该训练样例才应用这一项。 [原图](https://arxiv.org/pdf/2612.40101v1#page=6)

$`m=z_{(1)}-z_{(2)}`$，$`m_\theta,m_{\mathrm{ref}}`$ 分别是学生和参考的 gap。$`\hat y_{\mathrm{ref}},\hat y_\theta`$ 是两者预测，$`y`$ 是标准答案。最终损失如下，$`\mathrm{CE}`$ 在选项字母 softmax 上计算。

```math
 \mathcal L=\mathcal L_{\mathrm{GRPO}}+
 0.45\,\mathbf1[\hat y_{\mathrm{ref}}=y]|m_\theta-m_{\mathrm{ref}}|
 +0.10\,\mathbf1[\hat y_{\mathrm{ref}}=y,\ \hat y_\theta\ne y]\mathrm{CE}(z_\theta,y).
```

参考 gap 是 1，学生 1.8 时双边项除门控外为 0.36，学生降到 0.2 也为 0.36。若改成只惩罚超过参考，当学生降到 0.2 时损失为零，分差可能过度压缩。若参考答错，两项均为零，这些题上的影响来自共享模型参数。RL 还是用 Video-R1 数据和 T-GRPO 轨迹奖励，额外监督只用固定的前向读出。

```text
rollouts = sample_video_r1_trajectories(video, question)
loss = t_grpo_objective(rollouts, verifier, reference)
z_reference = option_logits(reference, video, question, no_cot=True)
z_policy = option_logits(policy, video, question, no_cot=True)
if argmax(z_reference) == gold:
    loss += 0.45 * abs(top_two_gap(z_policy) - top_two_gap(z_reference))
    if argmax(z_policy) != gold:
        loss += 0.10 * option_cross_entropy(z_policy, gold)
update(loss)
```

作者复训用 5 张 A100，4 张训练、1 张采样，bf16、ZeRO-3、梯度检查点；训练 300/1,200 步看强度和时长，没有总 GPU 小时。代码链接为上游，未核实 RMA 专用实现。复现应对有空格拼法、实际发出的字母和先输出 CoT 三种读出分别测一遍，避免把 tokenization 差异当成训练效果。

#### 固定阈值下的误判风险

![固定 SFT 参考下未经校准、事后缩放及 RMA 的变化](assets/confidence-main.png)

图源为 Figure 4，第 8 页。横轴训练步，纵轴共同错题的税。红色虚线代表未经处理的检查点逐步上升，事后缩放去掉一部分，图中 RMA 是四次运行中的第一条，不应拿它当均值。公开检查点在 HERBench 的 16 帧、448px 下共同错 1,220 题，tax 为 +3.74 个百分点，同错选项子集为 +4.08。复训图用 224px，二者应分别读。 [原图](https://arxiv.org/pdf/2612.40101v1#page=8)

![标准校准指标、配对税和准确率代价](assets/confidence-ablation.png)

图源为 Table 2，第 7 页。1,200 步未经处理 tax +3.26，RMA 四次范围 +0.16 至 +1.38，事后缩放 +1.04，移植的 Brier 训练目标 +3.12。这四次 RMA 的整体准确率代价在 0.20 至 1.40 个百分点。另在 1,659 条预测始终相同的题、阈值 0.8 下，未经处理的自动接受率 13.4%、错率 37.2%，RMA 的覆盖 9.5% 至 10.6%、错率 28.7% 至 32.4%。降错误率也付出覆盖成本。 [校准表](https://arxiv.org/pdf/2612.40101v1#page=7) · [阈值表](https://arxiv.org/pdf/2612.40101v1#page=8)

共同错题依模型对而变。参考已对的训练例会影响可学分差，选择题的受限 logits 也不能直接推广到开放视频问答。评估应同时给固定阈值的覆盖、错误率、可靠性图和任务准确率。 [校准基础论文](https://arxiv.org/abs/1706.04599)

<a name="paper-veriweb"></a>

### 5. VeriWeb-RL · 从渲染结果构造可验证布局奖励

首发 2026-12-20。基于 Qwen3.5-9B。该多模态代理最终生成含图、视频和图表的网页，训练反馈来自真正渲染的 DOM 和截图。策略在训练时完成计划和 HTML 编写，素材生成器留到评估阶段。 [论文](https://arxiv.org/abs/2612.32883v1) · [原文 PDF](https://arxiv.org/pdf/2612.32883v1)

#### 从轨迹到浏览器可计算的分数

![VeriWeb-RL 的规划、编写、渲染与两类结构奖励](assets/veriweb-method.png)

图源为 Figure 2，第 4 页。策略共享一套权重，先根据请求写结构化计划，再写带占位符的 HTML。中间浏览器输出布局状态与全页图，右边组合几何和视觉奖励，将最终分数同时送回两阶段。 [原图](https://arxiv.org/pdf/2612.32883v1#page=4)

令 $`\tau=(p,h)`$ 为计划与 HTML，浏览器给 DOM 状态 $`B_\tau`$ 和截图 $`I_\tau`$。碰撞 $`R_{\mathrm{col}}`$ 识别不合预期的重叠、父容器逃逸和页面溢出，保留合法容纳和背景分层。边界 $`R_{\mathrm{bd}}`$ 看正文与页面的安全距离，允许刻意满幅元素。平衡 $`R_{\mathrm{bal}}`$ 把重要元素的面积加权中心与页中心比较。$`a_j,c_j,\omega_j`$ 分别表示面积、归一化质心与类别权重。三个 DOM 奖励权重 0.5、0.25、0.25，若缺一则剩余权重重归一。

```math
 C=\frac{\sum_j a_j\omega_jc_j}{\sum_j a_j\omega_j},\quad
 R_{\mathrm{DOM}}=0.5R_{\mathrm{col}}+0.25R_{\mathrm{bd}}+0.25R_{\mathrm{bal}} .
```

只有一维时，两个元素中心 0.2、0.8，面积 3、1，权重均为 1。整体质心是 $`(3\times0.2+0.8)/4=0.35`$，离 0.5 有 0.15。另一张网页的 DOM 质心也可为 0.35，但背景大色块纹理差别很大，故还需看截图。以归一化 RGB 图块为节点、局部颜色相似为边，从最大连通分量数左、右半屏节点。$`N_L,N_R`$ 是该分量在左右侧的节点数，$`N`$ 是所有节点数。目标用整个页面作分母，因此 20 个节点的小偏团不会像 500 个节点的大偏团一样主导奖励。

```math
 P_{\mathrm{vis}}=\left|\frac{N_L}{N}-\frac{N_R}{N}\right|,\qquad
 R_{\mathrm{veri}}=R_{\mathrm{DOM}}-0.5P_{\mathrm{vis}} .
```

教学例中 $`N=100,N_L=45,N_R=15`$，DOM 0.8 时最终 0.65。DOM 同分而左右为 33、27 则是 0.77。无效计划、空代码或渲染失败得到 -1 分。最终奖励经同提示组内标准化，应用给 Planner 和 Writer 输出 token，难以直接区分到底是计划错还是代码没实现好，环境会按整个轨迹综合反馈。

```text
for instruction in synthetic_instructions:
    trajectories = []
    for _ in range(4):
        plan = policy.plan(instruction)
        document = policy.write_html(instruction, plan)
        rendered = chromium_render_placeholders(document)
        trajectories.append((plan, document, score_layout(rendered)))
    optimize_grpo(trajectories, reference=base, kl_coefficient=0.01)
```

训练场景由 GPT-5.6-Terra 合成，只给任务描述，不提供目标网页或专家计划。LoRA rank 64、alpha 128，AdamW 学习率 $`10^{-6}`$，每指令 4 条，temperature 0.9、top-p 0.95，训 1,100 步。Chromium viewport 1440×900，计算全页，训练时关闭外部资源并冻结动画。评估使用固定 Wan 图像和视频素材生成器。论文未给合成语料总量、总 GPU 小时和已核验的训练仓库。 [Chromium 自动化入门](https://playwright.dev/docs/intro) · [官方基准](https://huggingface.co/datasets/microsoft/MM-WebGen-Bench)

#### 训练奖励和实测网页指标分开读

![VeriWeb-RL 在 MM-WebGen-Bench 的多媒体布局结果](assets/veriweb-main.png)

图源为 Table 1，第 8 页。六个归一化指标等权，平均在舍入前算。相同工具环境下，原始 Qwen3.5-9B 的 Avg 0.45，完整 0.49。布局 0.24→0.32，风格 0.08→0.16；视频项 0.55，低于另一个模型 Qwen3-30B-A3B-Thinking 的 0.73。Code-only 两组缺少部分素材工具，不宜拿它们直接推断强化学习的独立收益。 [原表](https://arxiv.org/pdf/2612.32883v1#page=8)

![VeriWeb-RL 移除截图或 DOM 几何奖励的对照](assets/veriweb-ablation.png)

图源为 Table 3，第 10 页。以 1,100 步为共同终点，原始 0.45、仅几何 0.45、仅截图 0.46、完整 0.49。双奖励组合的布局 0.32，高于独立几何或截图使用时的 0.24 与 0.23。均值小数位只有两位，大小不能直接当统计显著性。 [原表](https://arxiv.org/pdf/2612.32883v1#page=10)

奖励偏好空间均衡，可能误罚设计师有意用一边留白和另一边主视觉的布局。占位图到真素材可能改变尺寸和留白，固定视口的结果还需要手机端、不同长宽比、真实媒体载入与可访问性测试。本文推演是用多个布局视口共享同一个任务的反馈，可减轻单一视口的评分偏差，论文未做这项实验。

## 按问题选精读

- 想做文档搜索或 OCR 工具智能体，从 [DFAR](#paper-dfar) 看可见页约束、无效调用和课程奖励。
- 想把正确反馈发给具体步骤，从 [MedTrace](#paper-medtrace) 看逐图参考与每段 token 的优势。
- 想用录像教决策、减少后见泄漏，从 [Minecraft-CoT](#paper-minecraft) 看离线三角色核查。
- 要用置信度决定是否人工复核，从 [Confidence Inflation](#paper-confidence) 看固定阈值的风险和覆盖。
- 想把编写网页的结果变成训练反馈，从 [VeriWeb-RL](#paper-veriweb) 看 DOM、截图和占位素材。

本期未复跑论文实验。 [检索与去重](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-26/manifest.json) · [原图出处](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-26/assets/SOURCES.md)
