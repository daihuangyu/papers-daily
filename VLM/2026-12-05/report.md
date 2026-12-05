# 2026-12-05 VLM 后训练论文精读

## 论文速读

### 1. PMM｜让 9B 模型自己从几天的视频里查证据

面对一周的录像，提前做一份总摘要容易丢掉随后才被问到的小事。作者先把视频整理成按时间对齐的多层字幕和描述。回答时，小模型先写几行代码筛出有关的时间段。读文字就能答的直接答，还缺人物或物品细节的，再请一个视觉模型看那几秒。几次搜索的中间表可以存在解释器里，只把真的需要读的结果放回上下文。

作者先教模型模仿能查到证据的正确过程，再让它自己试答。强化学习先做有时能答对的题，学过一轮才回头挑战原先全错的题。9B 读者在五项基准平均提高 12.08 个百分点。[读精读](#paper-pmm)

### 2. GAR-v2 / GAR-Lite｜教会模型描述框里的一小块，又保住读图表的能力

描述被标出的物体时，模型常把旁边的东西也写进去。作者让大模型同时看整图、裁图和精确遮罩，淘汰类别不对或混入背景的旧描述，再训出看遮罩的区域专家。

区域专家只在训练时出场。学生用普通的框和可选裁图自己回答，老师用遮罩判断哪些词该改。普通视觉问答交给原基座老师，帮助学生保留 OCR、图表和数学能力。9B 基本保住通用平均分，区域任务提升。[读精读](#paper-gar)

### 3. AdaOPD｜专科老师和学生说话风格差太远时，换一种教法

小模型跟专科老师学写报告时，老师对学生措辞不满意，可能源于写法习惯，可能源于学生看错了图。作者把同一份学生答案给老师分别在有图、无图下打分，估计两种来源。学生若开始反复写同一句，逐词模仿的损失有时还会继续下降。

训练增设了一条路。还不会按专科体例写时，多模仿老师完整示范，写法接近后再加重对自己答案的逐词反馈。论文在固定的影像报告和问答数据上验证了这种切换。[读精读](#paper-ada)

### 4. MEANDER / MapMaker｜给视频模型一张轨迹地图，让它分清人动还是镜头动

从正面、侧面或第一视角拍同一个人，画面里的人会往不同方向移动。作者同步渲染同一动作，让模型认出哪些片段在三维里走的是同一条路。普通 VLM 看到新视角时常把屏幕里的移动方向当成人的实际转向。

MapMaker 先估计人和镜头怎么动，再按问题输出地面轨迹、屏幕轨迹或相机运动说明。小 VLM 同时看视频和这些文字地图，微调后学会利用它们。训练后的模型仍需要准确的地图才能吃到大部分收益。[读精读](#paper-map)

### 5. QAPT｜先看题，再花算力渲染需要检查的部分

在仿真里，给视觉模型看一张精美完整的图往往很慢。如果问题只问杯把朝哪边，就先把杯子和相关光路渲染清楚。作者预测每个区域、直接光或反射等成分和问题的关系，也估计要打多少采样光线。

最后再教 8B 模型适应这些只在关键位置清楚的图。它用便宜的光照预览和少量高质量样本获取答案。文中比较了每像素采样数、问答准确率和机器人仿真环路的用时。[读精读](#paper-qapt)

## 技术精读

选题窗口为 2026-11-05 至 2026-12-05（北京时间归档，首次公开采用 arXiv UTC 提交记录）。五篇均有小型模型后训练实验。数值注明来自论文或为本文算例。截图页码按原 PDF 物理页计。

<a name="paper-pmm"></a>

### 1. PMM：可编程长视频记忆，先查文字再看原帧

2026-11-30 v1。Qwen3.5-9B 是唯一被更新的 Root；写入器为 Qwen3.8-27B，读取时的视觉子模型为冻结的 Qwen3-VL-8B。较大的 DeepSeek-V4.1-Flash 用来生成示范。在一小时到一周的录像里，读者按问题决定在何时、以哪种粒度看数据。[论文](https://arxiv.org/abs/2611.41408) · [固定原文](https://arxiv.org/pdf/2611.41408v1) · [作者项目](https://shadow-weave.github.io/PMM/)

#### 时间记忆、状态和工具

对视频 $`V`$，每条描述是 $`(t_0,t_1,x)`$，即时间起止和文本。底层每 10 秒用冻结 VLM 生成一次视觉描述，并读取与该窗口重叠的语音转写。30 秒、3 分钟、10 分钟、1 小时层从邻接较细记录生成摘要，所有层共用原帧时间轴。只用结束时刻在提问 $`t_q`$ 之前的记录，禁止跨越问题时刻取未来视频。

![PMM 架构图](assets/pmm-method.png)

图 1-1（原 Figure 2，p.3）。左边把各粒度字幕和原帧投到同一时间轴，灰色是提问时点以后的片段。右边每轮 Root 先生成代码，解释器仅返回打印结果或报错。图中的橙色是实际进入 Root 上下文的片段。学生最后用工具提交选项。[原图](https://arxiv.org/pdf/2611.41408v1#page=3)

$`h_r`$ 是第 $`r`$ 轮上下文，$`z_r`$ 是解释器状态，$`a_r`$ 是学生输出，$`c_r`$ 是其中第一段代码，$`o_r`$ 是工具输出，$`\oplus`$ 为拼接。Root 只持有初始工具说明、问答选项、时间与存储索引的元信息。用户问题需要哪几个证据，由模型程序筛选。

```math
\begin{aligned}
a_r&\sim\pi_\theta(\cdot\mid h_r),\\
(z_{r+1},o_r)&=\mathrm{Exec}(c_r,z_r),\\
h_{r+1}&=h_r\oplus a_r\oplus\mathrm{Trunc}(o_r).
\end{aligned}
```

本地筛选只查已建时间索引，ask 将候选文本成批交给冻结子模型，see 从指定时间窗抽原帧再问同一子模型。一次程序可以处理多窗口。只有选中的输出进入神经上下文，未打印的中间列表留在解释器。原文设置为每窗 1 fps 且最多 64 帧、每题 20 轮、单轮 4,096 token、总上下文 65,536、打印截断 20,000 字符，单程序 300 秒、每题 600 秒。到轮数上限可要求补一条终答，到 token 或超时上限且无答案记错。

#### SFT、GRPO 与由易到难的样本回收

SuperMemory-VQA 上，仅凭题干和选项就被教师答对的题先剔除。余下经检查必须正确、工具和格式无错、可在学生预算内回放，带证据时间段的还需真的读到该段。保留每题一条，共 2,514 条教师轨迹，SFT 约 3 epoch。SFT 只预测 Root 产生的字，包括到轮数上限后的补答。环境返回的字幕与报错只作条件。

对强化训练令 $`\tau_i`$ 是该题第 $`i`$ 条完整轨迹，$`\hat y_i`$ 是程序实际提交的选择，$`y^\star`$ 为正解。无答奖励 0。组均值和标准差为 $`\bar R,s_R`$，$`\epsilon`$ 防除零，$`A_i`$ 分给整条 Root 轨迹里的生成词元。作者用 clipped GRPO；下式写出 clipping 项帮助对照。

```math
\begin{aligned}
R_i &=\mathbf1[\hat y_i=y^\star],\qquad
A_i=\frac{R_i-\bar R}{s_R+\epsilon},\\
u_{i,t}&=\frac{\pi_\theta(a_{i,t}\mid h_{i,t})}
                  {\pi_{\mathrm{old}}(a_{i,t}\mid h_{i,t})},\\
J_{\mathrm{clip}}&=E\big[\min(u_{i,t}A_i,
             \mathrm{clip}(u_{i,t},1-c,1+c)A_i)\big].
\end{aligned}
```

$`u`$ 为同历史下新旧策略比例，$`c`$ 为 clipping 幅度，$`t`$ 只枚举 Root 生成位置。正文未给 $`c`$、KL 系数、学习率、训练卡数、显存或总时长，不能把示意式的变量当已公开的运行值。奖励也没有格式、工具次数、账单项。**本文推导。** 若成功率为 $`p`$，用总体标准差 $`\sqrt{p(1-p)}`$ 并忽略小常数，正确轨迹优势 $`\sqrt{(1-p)/p}`$，失败为 $`-\sqrt{p/(1-p)}`$。全对或全错分子皆为零。这解释为什么在策略太弱时先拿掉全错组，能力提升后再重扫。

**教学算例。** 八条轨迹二对六错，则 $`p=0.25`$，对的优势约 +1.73，错的约 −0.58。某题第一次八条都错，会进入失败池。第一次强化更新后的策略重采，如果出现这种二对六错，就成为第二阶段可用样本。训练目标给对答奖励，一条多看了两段确认视频的正确轨迹仍只得 1。

```text
memory = build_time_aligned_captions_and_transcript(video)
sft = replay_teacher_paths_after_answer_and_evidence_checks()
root = fit_next_token_loss(sft, ignore_tool_outputs=True)
mixed, all_wrong = screen(root, rl_questions, attempts=8)
root = train_grpo(root, mixed, updates=80)
recovered, _ = screen(root, all_wrong, attempts=8)
root = train_grpo(root, recovered, updates=5)
```

RL pool 3,000 问取自 DramaVQA 和 S-EMBER，另 200 问开发集，训练视频与评估基准分开。初筛得到 1,639 道对错混合题、578 道全错题，第二轮恢复 108 道。剩余多为全对。复现实做时，解析时间戳要在工具层强制执行同样可见前缀，并分别记录无答案、超时、工具报错及错误答案。

#### 实验与可复现性

![PMM 五个基准原表](assets/pmm-results.png)

图 1-2（原 Table 2，p.6）。五项为 EgoLifeQA、HippoVlog、MLVU、LongVideoBench、VideoMME Long。同 9B Root、同 8B 子模型，从无训练 60.62 到 SFT 68.84 到 SFT+RL 72.70。周录像 EgoLifeQA 从 49.6 到 68.4。作者给 GPT-5、Gemini 2.5 Pro 的 69.78、66.48 是发表过的不同系统协议结果。MLVU 上闭源直接帧仍更高。训练和 Zero-shot 使用同一写入和工具架构，才是隔离训练效果的一组。[原表](https://arxiv.org/pdf/2611.41408v1#page=6)

![PMM 检索轨迹案例](assets/pmm-case.png)

图 1-3（原 Figure 4，p.8）。橙色段是第 2、3 轮打印的记忆候选。放大的 W1–W3 是随后视觉检查的短窗。最后从有蓝莓的窗口定位人物。上下两条时间尺度解释如何从长记录到秒级证据。[原图](https://arxiv.org/pdf/2611.41408v1#page=8)

第 7 页受控消融使用五集各 200 题而非全量主表。教师 Root 用代码 76.38，等功能单工具 JSON 75.02。去掉看帧工具为 73.89，说明文本仍会丢掉少见细节。教师自适应地使用最多 10 轮，成绩比先固定用满 10 轮的方案高 5.89 点。全量表中训练后 PMM-9B 每题总输入约 158K，已合计 Root 和子模型不同调用，并非单上下文长度。写入成本一次摊给多问，若每视频只问一次，需把建索引加回账单。无等硬件的整体时间和训练 GPU 小时。[工具消融](https://arxiv.org/pdf/2611.41408v1#page=7)

视频字幕会漏事件，镜头未拍到的事实只能拒答。文中只评估选择题，跨时段文本相似可能找错人。作者仓库公开推理、建记忆和 HippoVlog 例程，README 标注训练代码待发。仓库还指出默认写入器与部分发布记忆不同。复现时固定读取器、记忆版本和写入配置。作者项目列出的 4B 属于另行发布的模型。[作者代码](https://github.com/Shadow-Weave/PMM) · [作者权重](https://huggingface.co/Shadow-Weave/PMM-9B) · [GRPO 训练基础](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-gar"></a>

### 2. GAR-v2 / GAR-Lite：区域专家与通用教师的双流蒸馏

2026-12-02 v1。论文继承会议版 GAR 的遮罩输入与区域特征重放。本版新增多视图数据过滤、训练 Qwen3.5 区域专家及 GAR-Lite 的双教师后训练，有独立模型、结果与消融。[论文](https://arxiv.org/abs/2612.03255) · [固定原文](https://arxiv.org/pdf/2612.03255v1) · [作者项目](https://msalab-pku.github.io/projects/Grasp-Any-Region-v2/index.html)

#### 先做区域专家，再做到可部署学生

给区域描述一个不规则二值遮罩，专家可识别「这只手持有的物件」并屏蔽别的人。GAR-v2 对视觉编码后合并的特征图做 RoI-Align，每区域取 $`16\times16=256`$ 个位置，并编码二值前景。框本身容易包含干扰物。作者的 Qwen3.5-27B 过滤器同时看整图、紧裁、对齐掩码、类别及旧 caption，仅检查类别和描述是否忠于白色掩码，不改写文本。

过滤 DAM 1,456,787 条，保留 861,955；另一个 Fine-Grained Dataset 保留 279,534，合成 1,141,489 条描述。推理流从 511,111 增加 VCR 234,377 和 Osprey 115,323，合为 860,811。专家 full SFT 一轮。400 条平衡抽取的保留/拒绝样本以原分布重加权后，严格干净率为 53.6%→66.0%，被拒样本中仍有 35.5% 干净。图中标注的是噪声类型而非噪声绝对真值。

![GAR-v2 多视图过滤图](assets/gar-filter.png)

图 2-1（原 Figure 4，p.6）。左侧拼进整图、局部、掩码和原描述。右边剔除小物体类错、掩膜外背景和错误属性。掩膜为区域监督，箭头没有把新生成的文字替换原 caption。[原图](https://arxiv.org/pdf/2612.03255v1#page=6)

![GAR-Lite 训练架构](assets/gar-method.png)

图 2-2（原 Figure 5，p.8）。学生原生支持整图和文本框坐标。单区域详细描述训练中有一半概率再给局部裁图，部署时这一类始终加裁图。多区域关系继续用整图与 bbox，保留空间关系。区域教师看同题遮罩和 RoI，通用教师是冻结原 Qwen3.5，和学生读相同输入。每份回答只指派一名老师，按数据流区分。[原图](https://arxiv.org/pdf/2612.03255v1#page=8)

#### 两阶段目标与截断 KL

冷启动从 60,000 区域和 30,000 普通 prompt 让两教师贪心生成。剔除 919 条截断普通输出，留 89,081 条 SFT 一轮；OPD 阶段恢复全部 90K prompt，此时只需输入。$`\pi_\theta`$ 产生回答 $`y`$，$`t`$ 是回复位置，$`p_{\theta,t}`$ 是学生在自己前缀上的全词表分布。$`q_{d,t}`$ 是冻结教师对于同前缀的全词表分布，$`d=R,G`$ 分别为区域和通用流。$`K_{d,t}`$ 是老师该位的 top-1024。每步 16 区域、8 普通，先回答内取均值，再按 2:1 混合。

```math
\begin{aligned}
\ell_{d,t}&=\sum_{v\in K_{d,t}}q_{d,t}(v)
 \big[\log q_{d,t}(v)-\log p_{\theta,t}(v)\big],\\
L_d&=E_{x,y}\left[\frac1{|y|}\sum_t\ell_{d,t}\right],\qquad
L_{\mathrm{OPD}}=\tfrac23 L_R+\tfrac13 L_G.
\end{aligned}
```

这是只截求和位置、保留 full-softmax 概率的 forward KL 近似。$`y`$ 和老师分数停梯度。没有手写区域准确奖或额外 reward model。**本文推导。** 对学生 logit $`s_j`$，记保留的教师总质量 $`M_K=\sum_{v\in K}q(v)`$，则梯度为 $`M_Kp(j)-\mathbf1[j\in K]q(j)`$。因此尾部的学生 logit 仍受 softmax 归一化影响。老师尾部质量被截去，不能用两方只在 top-K 上重归一化代替。

**教学算例。** 老师及学生对「袖口、手表、栏杆」的概率分别为 $`q=(0.6,0.3,0.1)`$、$`p=(0.2,0.3,0.5)`$。只保留前二，$`M_K=0.9`$。三个 logit 梯度为 −0.42、−0.03、+0.45。梯度下降将袖口概率往上，压掉常被误写进标注区域的栏杆。若区域和通用流的样本平均损失分别 0.60、0.15，本步合成 0.45。数据比率改变就会改变约束强度。

```text
region_expert = sft(base, filtered_captions_and_reasoning)
warm_student = sft(base, regional_and_general_teacher_answers)
for batch in exact_mix(n_region=16, n_general=8):
    y = rollout(warm_student, native_image_and_bbox_inputs(batch))
    teacher = select_by_stream(batch, region_expert, frozen_base)
    target = score_shared_prefixes(teacher, privileged_if_regional(batch), y)
    loss = mean_sequence_truncated_forward_kl(target, student_logits(y), K=1024)
    update_student(loss)
```

学生与两教师均按同规模 2B/4B/9B 配对。训练框架为 ms-swift、verl 和 FSDP2。专家 AdamW $`2\times10^{-5}`$、余弦、3% warmup、最大 16,384 token、BF16/ZeRO-2，单图最多 4,352 视觉 token。学生先用 $`10^{-5}`$ 一轮 SFT，再用 $`3\times10^{-7}`$、温度 1、3,750 步蒸馏一轮。原文未给训练卡时、租价或显存峰值。论文在 H100、1,000 条、贪心最多 256 token 的离线推理测时中，9B 的插件专家 114.5 秒，原生学生 120.7 秒，表 2 不含 CPU 预处理。

#### 局部收益与通用遗忘的对照

![GAR-Bench 区域问答主表](assets/gar-regional.png)

图 2-3（原 Table 3，p.11）。左侧 Avg 是区域问答的汇总，随后为材质、颜色、相对关系等分列。9B 的原基座 52.6、GAR-v2 75.0、GAR-Lite 74.3。比较时对 VQA 的 Qwen3.5/GAR-Lite 走 bbox-only，旧模型及作者基座使用的输入接口有区别。作者正文另报 GAR-v2-9B 的 caption 综合 75.0。单区域详细描述采用 crop 的结果不能与 VQA 当同一输入实验。[原表](https://arxiv.org/pdf/2612.03255v1#page=11)

![GAR 通用能力原表](assets/gar-general.png)

图 2-4（原 Table 6，p.12）。看 11 项平均，9B 基座 81.7、区域专家 73.1、学生 81.4。4B 基座 80.1、学生 79.8；2B 基座 74.7、学生 73.0。同样的 bbox+crop 只做区域 SFT，2B 通用平均掉 14.3 点，说明部署输入本身解释不了保留能力。4B 表 11 冷启动单独 68.6 的区域 VQA，cold-start+forward KL 为 73.1；用 reverse KL 的另一个变体为 74.5，但在不同区域任务的成绩互有得失。[原通用表](https://arxiv.org/pdf/2612.03255v1#page=12) · [原蒸馏消融](https://arxiv.org/pdf/2612.03255v1#page=16)

**复现边界。** 隔离真实增益时需要固定 bbox/crop 策略、LVLM judge 及原基座，按区域大小和遮挡分别报告错误。Tab. 8 匹配抽样量后，过滤数据比等尺寸随机数据在 DLC-Bench 好 3.5 点，也存在把干净稀有样本筛掉的问题。区域都在同框内时，bbox+crop 仍不能表达不规则目标。作者公开 SFT、Stage 2 OPD 启动脚本、推理例程、模型与数据。已复核 OPD 启动脚本可分发到冷启动 SFT 或固定的训练环境入口，未重新运行训练。[作者代码](https://github.com/Multimedia-Semantic-Analytics-Lab/Grasp-Any-Region-v2) · [模型与数据](https://huggingface.co/collections/laolida-w/grasp-any-region-v2-6b002a71be1352a0fb2ccbd4) · [TRL 蒸馏说明](https://huggingface.co/docs/trl/en/distillation_trainer)

<a name="paper-ada"></a>

### 3. AdaOPD：按专科语言差距调节 SFT 与逐词蒸馏

2026-12-01 v1。主学生为 Qwen3-VL-2B-Instruct，专科报告教师 UniRG-CXR-8B，VQA 教师 MediX-R1-8B，另测 4B 学生。这是医学影像文本模型的训练研究，以下指标均是论文给定数据上的生成与问答评测。[论文](https://arxiv.org/abs/2612.02892) · [固定原文](https://arxiv.org/pdf/2612.02892v1) · [作者图解与权重演示](https://jornywan.github.io/AdaOPD/)

#### 同一段前缀，老师看图与不看图各打一次分

令 $`v`$ 为图像，$`c_t=(q,y_{\lt t})`$ 是问题与学生已写出的前缀，$`w`$ 为候选词元。简记学生带图分布 $`p_t`$、老师带图 $`q_t`$、老师去图 $`q_t^0`$。实际 sampled OPD 用学生采出的词 $`y_t`$，优势是 $`-\mathrm{sg}[\ell_t(y_t)]`$，使用 GRPO 式比例裁剪，没加参考 KL。$`\mathrm{sg}`$ 为停止梯度。

```math
\begin{aligned}
g_t(w)&=\log\frac{p_t(w)}{q_t^0(w)},\qquad
e_t(w)=\log\frac{q_t(w)}{q_t^0(w)},\\
\ell_t(w)&=\log\frac{p_t(w)}{q_t(w)}=g_t(w)-e_t(w),\\
D_t&=E_{w\sim p_t}\ell_t(w)
    =D_{\mathrm{KL}}(p_t\Vert q_t)=G_t-E_t,\\
G_t&=D_{\mathrm{KL}}(p_t\Vert q_t^0),\qquad E_t=E_{p_t}e_t(w).
\end{aligned}
```

$`g`$ 是去图后还剩的差，可能混合术语、体例、学生依赖图像等因素。$`e`$ 是老师带图与去图的分数差，可以为负。上式由加减同一个 $`\log q_t^0(w)`$ 得到，$`G_t\ge0`$ 是固定前缀下全分布性质。实际算法只统计采样的新鲜词元，EMA 值并不等于严格的总体 KL。学生已和带图老师同分布时，$`G_t`$ 仍可能等于老师带图/去图之间的正 KL，因此需要允许残差。

![AdaOPD 训练架构图](assets/ada-method.png)

图 3-1（原 Figure 2，p.4）。左是普通 OPD，右侧增加去图老师前向，用同批学生回答估计差距。平滑后的差距决定从离线教师报告学习的比例。学生仍然读图；两路老师都在同一输出前缀评分。[原图](https://arxiv.org/pdf/2612.02892v1#page=4)

#### 为什么重复可能得高相对权重

**本文推导。** 固定当前上下文和老师，$`\sum_w \nabla p_t(w)=0`$。将 $`D_t=\sum p_t\log(p_t/q_t)`$ 求导，概率导数的常数项抵消。再用同一个零和性质减去 $`D_t`$，得到下降方向

```math
-\nabla_\theta D_t
 = \sum_w p_t(w)\big[D_t-\ell_t(w)\big]
       \nabla_\theta\log p_t(w).
```

$`p_t(w)`$ 乘在外面，学生几乎从不选的专科术语，即使老师非常愿意教，在 on-policy 中也很难被练习。若进入重复上下文，老师也能预料学生继续重复，使得该词的罚分低于整分布均值，更新相对偏向它。推导只在 rollout 参数、上下文固定、局部未触发裁剪时成立。SFT 则直接拿老师的贪心示范，词元不靠学生先采到。

**教学算例。** 假设某词学生概率 0.2，带图老师 0.05，去图老师 0.04。其罚分是 $`\log4=1.386`$，可拆成 $`\log5=1.609`$ 减 $`\log1.25=0.223`$。如果另一候选是罕见术语，学生 0.002、老师 0.3，单次被采到几率很低；即使 $`\ell_t`$ 为负，更新的期待贡献仍受 0.002 限制。SFT 直接在老师选出的写法上训练。

#### 调度、数据与成本

$`\widehat g_s`$ 取本步选中教师下非重复词的 $`g_t(y_t)`$ 平均。非重复指该词未完成同一回答中早先出现过的 4-gram，仅用于差距统计。$`\bar g_0=\widehat g_0`$、之后 $`\bar g_s=0.9\bar g_{s-1}+0.1\widehat g_s`$。超阈值的初始教师进 SFT 池；混训时从所选教师合算一个权重，统一乘完整 OPD 项。

```math
\begin{aligned}
\mu_s &= \mathrm{clip}\left(
\frac{\bar g_s-\tau}{\max(\bar g_0-\tau,1)},0,1\right),\\
L &= (1-\mu_s)L_{\mathrm{OPD}}+\mu_s L_{\mathrm{SFT}} .
\end{aligned}
```

$`\tau`$ 由验证集选，主设定为 1 nat。若 $`\bar g_0=3.05`$，初始权重 1；后来 2.025 时权重为 0.5，至 0.90 后为 0。若从头就没有老师超过阈值，直接做 OPD。SFT 是每份示范辅助的负 log 概率均值，无外部答案打分。$`L_{\mathrm{OPD}}`$ 的优势只用采样位置。

```text
high_gap_teachers = screen_initial_gaps(student, teachers, tau)
references = greedy_teacher_responses(high_gap_teachers)
for batch in training_prompts:
    turns = student_rollout(batch)
    scores = teacher_scores_with_and_without_image(turns)
    g_ema = update_average(scores, turns, fresh_ngrams_only=True)
    mu = fraction_above_tolerance(g_ema, initial, tau)
    step((1 - mu) * clipped_opd(turns, scores) + mu * sft(references))
```

主报告训练用 20K MIMIC-CXR 研究检查，每条一张正位图。联合设定另加 VQA。300 步、每步 64 轨迹、温度 1，混合时每步另取 64 示范。报告任务学习率 $`5\times10^{-6}`$、仅 VQA $`10^{-6}`$，BF16/ZeRO-2，冻结视觉塔，单报告上限 512 token、联合/VQA 2,048。每设定三种子。仅报告单次训练 4 张 A40，AdaOPD 2.1h、OPD 1.8h、GKD 2.6h，分别 8.4/7.2/10.4 GPU 小时。4B 对照使用 4 H100，不能沿用 A40 时长。额外去图评分的计算开销和在线租价没有单列。

#### 实验读图与复现边界

![AdaOPD 训练反复率与报告结果](assets/ada-results.png)

图 3-2（原 Table 1，p.8）。2B 经同一报告教师训练，MIMIC-CXR 上 1/RadCliQ（越高越好）从 OPD 的 $`0.726\pm0.074`$ 到 $`0.931\pm0.005`$；GKD 为 $`0.919\pm0.013`$。外部 IU X-ray 分别为 1.749、1.950 和 1.892。“截断率”按输出触及上限统计，也可能包括合法长文本。[原表](https://arxiv.org/pdf/2612.02892v1#page=8)

![AdaOPD 循环与混合权重](assets/ada-loops.png)

图 3-3（原 Figure 4，p.8）。横轴是更新步。上面是触及长度上限的 rollout 比例，下面是 SFT 权重。最初普通 OPD 橙线接近全截断，蓝色 AdaOPD 权重逐步减少。虚线为固定 CHORD 日程。[原图](https://arxiv.org/pdf/2612.02892v1#page=8)

![AdaOPD 双教师结果](assets/ada-joint.png)

图 3-4（原 Table 2，p.9）。双教师设定只对报告老师取示范。MIMIC 0.920 对普通 OPD 0.619；IU X-ray 为 1.915，和固定调度 CHORD both 的 1.933 接近。VQA 三列中 PMC-VQA 和 MMMU-H&M 的均值居首，MedXpertQA 非最高。小差距的 MediX-R1 单教师实验在阈值下全程退化为普通 OPD；同家族专科中也有初始差距很大、迅速收敛且不循环的反例。[双教师表](https://arxiv.org/pdf/2612.02892v1#page=9) · [反例与对照](https://arxiv.org/pdf/2612.02892v1#page=10)

去图前缀可能已经包含依赖图像的文字。要把差距当诊断，应核对前缀、视觉条件、长度与重复指标，跨教师分开记录。公开代码入口目前是项目网站的 README 和 docs，未核验训练源代码、模型权重。复现 MIMIC-CXR 需使用其原始授权数据。 [作者入口](https://github.com/JornyWan/AdaOPD) · [PhysioNet 原数据](https://physionet.org/content/mimic-cxr/) · [Thinking Machines 的 OPD 博客](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-map"></a>

### 4. MEANDER / MapMaker：用可读几何地图教小型视频 VLM

2026-12-01 v1。作者诊断 19 种模型，MapMaker 零样本适配 9 个，其中 Qwen3-VL-4B/8B 还有 LoRA 后训练。问题是运动视角改变后，模型会把屏幕投影当成物体在世界坐标的轨迹。[论文](https://arxiv.org/abs/2612.02737) · [固定原文](https://arxiv.org/pdf/2612.02737v1)

#### 同一条路的多视角训练对照

作者用 Blender 中的同步静止相机、移动相机和第一视角摄像机渲染，有同一路径不同环境的人物运动、反向或只改某段的难负样本。MEANDER-bench 约 1.2 万 QA，含合成视频和 Ego-Exo4D 真实片段。题型包括视频匹配视频、用文字找视频和描述运动。对同一世界轨迹，改变背景或衣着改变外观，变视角会同时改变屏幕轨迹，两组对照的难度不同。训练与基准隔离场景、轨迹、人物和实拍片段。

![MEANDER 同步相机与变换](assets/map-data.png)

图 4-1（原 Figure 2，p.2）。共用动作的多个相机观察同一几何轨迹。读图时看地面箭头与相机坐标框如何同时出现，再比较侧面、对面或第一视角看到的表面方向。数据可构造表面相似但真实运动不同的干扰项。[原图](https://arxiv.org/pdf/2612.02737v1#page=2)

#### 估计几何、转成文字、适配解答器

MapMaker 的静态规则从题目内容、视频数和画面是否第一视角确定地图类型。GroundingDINO 找主体、ViTPose++ 找姿态、SAM 2.1 做分割和角色颜色标记。再按需求走三条路：

1. **主体地面地图。** CoTracker3 和姿态头跟踪位置。VGGT-1B 估计相机和地面。把脚等关键点的像素射线和地平面求交，转换到主体初始方向坐标，再以两层 Transformer 探针输出 12 步、8×8 格子。朝向用 Orient Anything，置信不足用轨迹方向。
2. **屏幕地图。** 给二维轨迹和估计深度。框的中心点落入画面网格，保留「向左、向下」之类观测。此路径无需训练。
3. **相机地图。** 相机位姿相对第一帧，在重力对齐坐标下求路径、转角和缩放等，另一个两层探针输出格子与相机运动摘要。估计尺度用域校准，如行走场景的人高先验。

![MapMaker 流程](assets/map-method.png)

图 4-2（原 Figure 5，p.6）。上游是图像和问题，中间不同的几何管线生成 map，最后将视频帧、文字地图和题一起送进 VLM。两条小探针与可选 LoRA 是报告中的训练环节，其余检测、跟踪、位姿估计为既有冻结组件。[原图](https://arxiv.org/pdf/2612.02737v1#page=6)

**本文推导。** 用简化针孔相机说明第一个运动技能。$`C`$ 是世界坐标相机中心，$`d`$ 是把像素反投影并旋转到世界坐标的射线方向。地面写为 $`n^\mathsf{T}X+b=0`$，$`n`$ 是法向量，$`b`$ 是偏置。由 $`X=C+\lambda d`$ 代入得到

```math
\lambda=-\frac{n^\mathsf{T}C+b}{n^\mathsf{T}d},\qquad
X=C+\lambda d.
```

若 $`n^\mathsf{T}d`$ 接近 0，射线与地面近乎平行，误差会被放大。相机高 1.5m、方向简化为 $`(0.8,-0.6,0)`$ 且竖直为第二坐标，落地距离比例 $`\lambda=2.5`$，脚点在水平方向 2m。用 0.5m 网格时向前走 2m 对应 4 格，与屏幕里向左或向右无直接对应。这是几何例子，论文使用的地图还会进行估计、域归一化与带噪校正。

**LoRA 和学习目标。** 题目、帧和图文地图作为条件，标签由原始训练数据提供。作者说明适配器训练 3 epoch，输入混合 12/4/2 帧。用下式解释标准监督式 LoRA 的含义；文章未给足以逐项核对的优化器、loss reduction、秩、缩放和显存配置。$`W_0`$ 为冻结权重，$`U,V`$ 为小秩因子，$`\gamma`$ 是缩放，$`y^\star`$ 为应答。

```math
W=W_0+\gamma U V,\qquad
L_{\mathrm{SFT}}=-\sum_t\log p_W(y_t^\star\mid
          \mathrm{frames},\mathrm{maps},q,y^\star_{\lt t}).
```

输入同一答题位置时，若真选项概率从无图的 0.20 到加地图的 0.70，单位置 NLL 从约 1.61 到 0.36。这个差量只衡量模型如何利用提供的地图，地图自身测量误差仍需另外验证。主方法不以可验证奖励强化。论文未完整披露两个小探针的优化参数与训练 GPU 时间。

```text
kind = route_from_question_and_camera(video, question)
tracks = detect_segment_pose_and_track(video)
geometry = ground_plane_or_screen_or_camera_pose(tracks, kind)
maps = encode_tracks_as_text(geometry)
qa = answer_model(frames, maps, question)
# optional: fit the answer-model LoRA on the same inputs with reference answers
```

MEANDER-data 有 119,864 条带轨迹标记的视频和 89,763 条 QA。探针用 10,794 视频，LoRA 用 5,690 QA 涉及的 16,296 视频。训练包含 ARKitScenes、Ego-Exo4D、EgoHumans、Panoptic 与有伪标注的网络视频，以及按训练轨迹合成的片段。一个 A100 上原文测 Qwen3-VL-8B 的单视频问答从 0.88 到 3.18 秒。增加的约 2.3 秒是地图推理成本，不可推出 LoRA 训练预算。

#### 主实验、消融与复现边界

![MapMaker 运动几何实验](assets/map-results.png)

图 4-3（原 Table 2，p.7）。包括内部与外部准确率，+map 行多给相对差，Avg 等列是绝对值。对九个模型平均，内部 MEANDER 加 6.8 点，外部六集加 5.8 点；合计用到 14,879 个问题。外部集条件各异，均值不等于在任意视频问答上有同样增益。[原表](https://arxiv.org/pdf/2612.02737v1#page=7)

![MapMaker 同骨干 LoRA 结果](assets/map-train.png)

图 4-4（原 Table 3，p.7）。按类别配平的 MEANDER 视频匹配中，同 8B 的准确率为 Vanilla 23.8、加图 29.0、加图微调 41.7。4B 是 25.5、31.8、38.6。4B 的加图在真实视频聚合列低 1.3 点，合成增益更好。[原表](https://arxiv.org/pdf/2612.02737v1#page=7)

![MapMaker 预测地图与真值](assets/map-tracks.png)

图 4-5（原 Figure 6，p.8）。三列分别为主体世界、主体屏幕和相机运动。绿色是估计、黑虚线是真值，起止与网格误差帮助判断局部误差能否改变答案。[原图](https://arxiv.org/pdf/2612.02737v1#page=8)

![MapMaker 有图与无图 LoRA](assets/map-ablate.png)

图 4-6（原 Figure 7，p.8）。同 8B、同一训练子集，比较无后训练、无图 LoRA、有图 LoRA。依靠地图训练和推理才取得大部分增益。这支持模型能使用显式几何，内部仅从原帧重建 3D 的能力还没有被这个实验隔离出来。[原图](https://arxiv.org/pdf/2612.02737v1#page=8)

误检人、遮挡脚点、相机内参和规模先验会带来轨迹偏移。复现时按视角切片，并做表面外观变化、带地图/无地图 LoRA、预测地图和真值地图上限的交叉。作者写明发布时提供代码和数据，暂未验证本方法公开仓库或权重。[LoRA 原论文](https://arxiv.org/abs/2106.09685) · [VGGT 官方模型](https://github.com/facebookresearch/vggt) · [OpenCV 相机几何入门](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

<a name="paper-qapt"></a>

### 5. QAPT：渲染采样预算与 Qwen3-VL-8B 联合适配

2026-12-03 v1。它针对仿真器里“给读图模型看什么”的预算分配，把问题提前传给渲染器，再用 rank-16 LoRA 教下游适应采样不均的图。训练与实验在 Blender/Cycles 内完成。[论文](https://arxiv.org/abs/2612.06237) · [固定原文](https://arxiv.org/pdf/2612.06237v1) · [作者项目页](https://whois-jiahui.fun/project_pages/QAPT)

#### 先找可能有证据的块，再估样本数

输入是相机位置、场景、问题和低分辨率缓冲 $`G`$（颜色、法线、深度）。OWLv2 给可能出现的物体位置，题目文本的 VLM 嵌入帮助条件化小 U-Net $`U`$。每块 $`b`$ 是原图的 4×4 像素，$`c`$ 表示 diffuse、glossy、transmission，$`\sigma_{b,c}`$ 是相关度。按论文 10% 峰值规则确定相关集合 $`R`$，对光路类别用归一化相关度 $`p_{b,c}`$；样本空间分配使用区域分数 $`r_b`$。

```math
\begin{aligned}
r_b&=1-\prod_c(1-\sigma_{b,c}),&
p_{b,c}&=\frac{\sigma_{b,c}}{\sum_{c'}\sigma_{b,c'}},\\
d_{b,c}&=D(G_b,P_{b,c},r_b),&
\kappa_b&=\kappa\,\frac{r_b}{\sum_{j\in R}r_j},\quad b\in R,\\
q_{b,c}&=\min(1,\sqrt{d_{b,c}T}) .
\end{aligned}
```

$`D`$ 是预算 U-Net，$`P_{b,c}`$ 是初步探测光线的均值/标准差，$`d_{b,c}`$ 为估计困难度。总预算 $`\kappa`$ 由一个 8 隐单元 MLP 根据各类困难度、相关度汇总、曝光和 probes 数输出。$`\kappa_b`$ 为分块预算，$`T`$ 指当前路径 throughput，$`q`$ 是从第二次反弹起的俄式轮盘存活概率。区域外没有样本。实现要处理归一化分母趋零和整数样本分配。不要把 $`q`$ 当分类概率或重要性权重本身。

**本文推导与手算。** 如果两候选图块的分数为 0.75 和 0.25，总预算 32，分别分到 24、8 个样本。第一块类别分数 $`(0.2,0.6,0.2)`$ 给漫反射、镜面反射、透射的抽样约 20%/60%/20%。对一条可能终止的光线路径，若原继续贡献为 $`X`$，以概率 $`q>0`$ 保留时贡献设为 $`X/q`$，否则 0，则期望仍为 $`X`$。例如 $`q=0.25,X=0.4`$，保留时得到 1.6，四分之一机会的期望还为 0.4。这说明概率调整能减少平均光线长度，也会提高估计方差。它不能补回从一开始就完全不渲染的区域。

![QAPT 原文架构图](assets/qapt-method.png)

图 5-1（原 Figure 2，p.3）。相关度模块先读题，预算模块从稀疏 probes 估难度，最后得到局部渲染。下面的两遍训练由教师回传依赖区域和最低可答预算。右端读图模型的输出是问答选项，训练过的教师用来造反馈，不参与最终推理。[原图](https://arxiv.org/pdf/2612.06237v1#page=3)

#### 模型如何适配与两遍训练

原图大片未采区域是黑色，直接删 token 容易失去它在整图的位置参考。对每个视觉 patch 把三类采样比例与 spp 线性投影后加到 embedding。相关 patch 同时看彼此与预缓存的全黑画布状态，画布不反向看相关 patch，且沿用整帧位置编码。最终只把活跃位置的视觉词元送进语言模型。

第一遍用生成器给每类可能物件及影子区域标签，QAPT 的相关度用二元交叉熵、Dice 和归一化成分交叉熵。$`y_{b,c}`$ 是组件标签，$`y_b`$ 为区域标签汇总，$`\sigma'`$ 是 sigmoid 前的值。作者将 Dice 和组件交叉熵分别乘 0.5。预算网络第一遍拟合多次重渲染测出的不同光路噪声；$`z_{b,c}^2`$ 为其标签量，$`d_{b,c}^2`$ 为预测方差。下面按附录总结目标，其中 $`L_{\mathrm{CE}}`$ 喂归一化的组件标签。

```math
\begin{aligned}
L_U&=L_{\mathrm{BCE}}+\tfrac12 L_{\mathrm{Dice}}+\tfrac12 L_{\mathrm{CE}},\\
L_{\mathrm{Dice}}&=1-\frac{2\sum_b r_b y_b+1}
             {\sum_b r_b+\sum_b y_b+1},\\
L_D&=\sum_{b,c}\left[\frac{z_{b,c}^2}{d_{b,c}^2}
                              +\log d_{b,c}^2\right].
\end{aligned}
```

Dice 衡量区域重叠，BCE 做每格每类选择，组件 CE 防止全部光路分数平均化。**本文推导。** 写预测方差为 $`s=d^2>0`$，单项导数为 $`-z^2/s^2+1/s`$，若目标为正，最优在 $`s=z^2`$。模型损失兼顾噪声拟合与别把方差无代价放大。训练采用分两折的老师。第二遍只给老师看对折新场景，答对后用正确选项 log 概率对视觉 token 的积分梯度标区域，保持旧光路类别标签。五档预算里先求正确选项的最高概率，再挑置信度距最高值不超过 0.05 的最低预算。若所有档位正确选项的概率均低于 0.5，则整题无预算标签。预算 MLP 以 L2 加正则拟合。最终的 sample-aware 消费端在二遍新渲染上做 LoRA，正文未列消费端精确的 token loss 除数、batch 或累计步数，不把教师归因误写成最终 VLM 的训练目标。此实验没有代理 RL 奖励。

```text
fit_relevance_and_variance_on_generator_labels()
for seen_fold, held_out_fold in cross_fit_two_folds():
    teacher = lora_fit_vlm(first_pass_renderings(seen_fold))
    outputs = evaluate_correct_answers_at_five_budgets(teacher, held_out_fold)
    labels = derive_positive_region_attribution_and_minimum_budget(outputs)
refit_rendering_modules(labels)
fit_sample_aware_vlm(final_renderings, questions, answers)
```

700/167/533 个 train/val/test 场景，每场七题，9,800 QA，960×720。两小 U-Net 第一遍 AdamW $`1.5\times10^{-3}`$ 跑 30 epoch，第二遍在教师反馈上 $`5\times10^{-4}`$ 跑 10 epoch。附录称 LoRA 微调约 2 张 RTX A6000 跑 4 小时，约 8 GPU 小时按卡数估算，系统其他训练、场景生成和重渲染总成本未披露。推理时间为单 RTX 4090 的完整渲染加回答，二者硬件与预算分开读。

#### 结果、控制变量与复现边界

![QAPT 不同问题得到不同的渲染](assets/qapt-cases.png)

图 5-2（原 Figure 4，p.6）。同一批场景题目变化时，看各列采样预算图与渲染图中清楚的部位。高反射信息和物体区分可以落到不一样的位置，空黑处表示未分配样本。[原图](https://arxiv.org/pdf/2612.06237v1#page=6)

![QAPT 速度与准确率原表](assets/qapt-results.png)

图 5-3（原 Table 5，p.7）。0.8 spp 是除以全图像素的**平均**，活跃区用得更多。QAPT 为 84.0%、45 视觉 token、98ms；RTXPT 32 spp 为 72.9%、660、223ms；512 spp 参考为 86.4%、660、4162ms。单设备对比均从渲染至答案。作者为渲染对照用各自的渲染输入微调，语言模型部分保持不变。论文给出约 ±1.2 点的 95% 区间。表中 GazeVLM 使用生成器框作参考，测试任务只有四选一。[原表](https://arxiv.org/pdf/2612.06237v1#page=7)

![QAPT 遮罩与仿真消融原表](assets/qapt-ablate.png)

图 5-4（原 Tables 2–4，p.6，右栏）。去掉不对称注意力只硬删视觉位置，84.0 降到 70.2；去光路分类 74.9；去采样元信息 80.7；去两阶段 81.3；去预算网络精度为 82.7，作者称追到相同精度约需 4 倍样本。仿真时预先给多种候选移动，VLM 只做评判。QAPT 物体移动和布局任务分别 56%/92% 成功、3.35/2.21 秒，RTXPT 是 24%/32%、5.55/4.05 秒。每组 50 个场景，动作为预定义随机探索，性能不能外推到真实机器人。[原表](https://arxiv.org/pdf/2612.06237v1#page=6)

主要限制是需要渲染器提供 G-buffer 和可控光路，已经拍好的照片无同类输入。每问一题重新渲染，在同图多问时需要计入共享缓存。可以复现不同预算下的整图有效 token、等时间精度和问题区域召回，额外报告暗场与普通场景。作者项目页面有示例与结果，暂未核验训练代码或权重。[Blender Cycles 采样官方文档](https://docs.blender.org/manual/en/latest/render/cycles/render_settings/sampling.html) · [LoRA 入门论文](https://arxiv.org/abs/2106.09685) · [积分梯度原论文](https://proceedings.mlr.press/v70/sundararajan17a.html)

## 按问题选精读

| 你正在做什么 | 读哪篇 | 对照实验 |
| --- | --- | --- |
| 找长视频里短暂、分散的证据 | [PMM](#paper-pmm) | 同一读者 SFT、GRPO 与无训练，工具预算 |
| 提高区域描述又保留通用问答 | [GAR-Lite](#paper-gar) | 区域与通用两组成绩，cold-start 与样本比例 |
| 蒸馏时开始反复生成 | [AdaOPD](#paper-ada) | 去图 log 概率、重复率、动态与固定日程 |
| 让视频模型分清真运动和投影 | [MapMaker](#paper-map) | 同一视频跨视角、有图与无图 LoRA |
| 在仿真环路里省图像采样 | [QAPT](#paper-qapt) | 相同 GPU 上的端到端时间、精度、每帧采样 |

从零开始可顺着 [Hugging Face 图文模型入门](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro)、[蒸馏文档](https://huggingface.co/docs/trl/en/distillation_trainer) 和 [策略梯度入门](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) 阅读。背景教程不计入五篇。

本期在 macOS 本机补位并沿用已授权 SSH 发布路径。云端日程待执行环境绑定核验。首发日期、固定 PDF、原图、许可和代码核验见清单。
