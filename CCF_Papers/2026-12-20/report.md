# CCF-A/B 论文日报 2026-12-20 | 视觉度量、图推理与高效解码

## 快速导读

**1. DepthLM 用文字回答图中一点离镜头多少米。** 同样的物体可因镜头不同而看起来大小不一。作者先把图像换算到同一焦距，再在要询问的位置画小箭头，最后用带真实距离的图文问答微调模型。这样模型可以直接输出米数。[查看精读](#user-content-paper-depth)

**2. 图推理中的工具和程序。** 把节点、边和长文本全塞给模型，很容易撑满上下文。作者让同一个模型分别读预先整理的邻居文本、调用预设工具，以及写短程序按需查图，比较它们在图稀疏程度和文本长度变化时的表现。[查看精读](#user-content-paper-graph)

**3. EDIT-Bench。** 真实编辑命令常很短，意图藏在用户选中的代码里。作者通过编辑器收集获准使用的请求，删去重复和难以测试的例子，再由人写测试、交叉复核，并用同一套测试比较模型生成的完整编辑结果。[查看精读](#user-content-paper-edit)

**4. OverRIDE。** 对同一问题反复采样，模型常给几条近似答案。作者先按原模型生成，再用额外的轻量输出头学习已经出现的写法。后续生成时降低这些写法的权重。并行版在解码过程中同步更新下一轮的输出头。[查看精读](#user-content-paper-over)

**5. CATS-SD。** 投机解码先让小模型写候选，再由目标模型核验。小模型过度自信会把算力花在错误分支上。作者先让草稿的词元排序贴近目标，再在训练中模拟候选树，重点纠正靠近根的错误。推理时仍由目标模型决定接受哪些词元。[查看精读](#user-content-paper-cats)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [DepthLM: Metric Depth from Vision Language Models](#user-content-paper-depth) | A · Oral | 2025-09-29（arXiv v1） | 53 |
| [Actions Speak Louder than Prompts: A Large-Scale Study of LLMs for Graph Inference](#user-content-paper-graph) | A · Oral | 2025-09-23（arXiv v1） | 6 |
| [EditBench: Evaluating LLM Abilities to Perform Real-World Instructed Code Edits](#user-content-paper-edit) | A · Oral | 2025-11-06（arXiv v1） | 26 |
| [Diverse Text Decoding via Iterative Reweighting](#user-content-paper-over) | A · Poster | 2026-02-06（会议日程） | 3 |
| [Calibrated Tree-Structured Speculative Decoding: Mitigating Overconfidence via Path-Level Calibration](#user-content-paper-cats) | B · Poster | 2026-10-26（会议日程） | 0 |

五篇均为 2026 年主会长文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用为北京时间 12 月 20 日的 OpenAlex 快照。文中手算是说明性推演，实验数字来自原文。OverRIDE 使用可核验的官方节目页发布日期，审稿稿件首次公开日未确认。CATS-SD 使用官方会议日程可核验日。

[CCF 第七版](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 日程](https://2026.emnlp.org/program/)

<a name="paper-depth"></a>
<a name="user-content-paper-depth"></a>

## 1. 让视觉语言模型用米回答像素距离

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d98405b2aff29aef4b4b92a42559478e-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10009768) · [作者代码](https://github.com/facebookresearch/DepthLM_Official) · [模型](https://huggingface.co/facebook/DepthLM)

同一个物体在照片里占多少像素，既随距离变，也随镜头焦距变。DepthLM 先把图像变换到统一的有效焦距，再把箭头画到待询问的像素上，让模型用文本输出距离。视觉标记缩小了文字坐标映射到图像时的误差。$`W,H`$ 是图像尺寸，$`f_x,f_y`$ 是以像素计的焦距，$`f_u`$ 是统一焦距。针孔相机里，像平面相对主点的横坐标等于焦距乘射线横纵分量比。把坐标和焦距同时乘 $`f_u/f_x`$，比例不变，纵向同理。

```math
\begin{aligned}
W'&=Wf_u/f_x,\qquad H'=Hf_u/f_y,\\
\mathcal L&=-\sum_{t=1}^T\log p_\theta(y_t\mid I',u,y_{\lt t}),\\
\delta_1&=\frac1N\sum_{i=1}^N {\bf 1}
 \left\{\max(\widehat d_i/d_i,d_i/\widehat d_i)\lt1.25\right\}.
\end{aligned}
```

$`I'`$ 是已变换和标注的图，$`u`$ 是文本询问，$`y_t`$ 是回答第 $`t`$ 个词元，$`T`$ 是回答长度。这个训练目标是普通自回归交叉熵。精度指标里 $`d_i,\widehat d_i`$ 分别为真值和预测的正距离，$`N`$ 为评估点数，取双向比值使过高与过低都受约束。手算实距 4 米，报 4.8 米的最大比值 1.2，通过；报 3 米的最大比值约 1.33，失败。原图宽 600 像素、横焦距 500 像素，统一到 1000 时新宽为 1200 像素。物体真实距离保持原值。

![统一焦距、标记与文本回答](assets/depth-fig6.png)

图 1-1（原 Fig. 6，物理第 6 页）。按图追踪原图到统一焦距、在变换后的位置加标记，再进入 VLM。训练输出为按两位小数处理的文本距离。

```text
从指定拍摄场景采样已标注图像和少量有效深度像素
用内参统一焦距，同时变换待查询像素，再把箭头画上去
把测得的欧氏距离写进模板，用回答词元的交叉熵微调
推理读出文本的米数，按固定场景切分计算阈值准确率
```

训练七来源约 1,600 万图，室外含 Argoverse2、Waymo、NuScenes，室内含 ScanNet++、Taskonomy、HM3D、Matterport3D。作者对相似帧抽子集，Matterport3D 权重降到其他来源的 0.1。评估用八套数据，共享数据集按场景隔开。通常取每图二到四点，共 2,300 万至 6,000 万样本，比较 3B、7B、12B。预训练 VLM 直接做文本 SFT。另试 GRPO，候选奖励中负绝对误差较强，同样样本量的 SFT 精度接近，论文报告 GRPO 每样本计算约慢 8 至 16 倍。附录 3B、7B、12B 的全局批量分别为 1280、1280、384。按样本量除以批量，估算约 2.73 万、4.69 万、5.99 万步。作者代码按横向焦距统一缩放宽高，论文写法分别使用两个轴的焦距。公开评估脚本示例固定为 750 像素，复核 3B 和 7B 设置时需对照论文的 1000 像素。

![同任务下的视觉语言模型比较](assets/depth-table1.png)

图 1-2（原 Table 1，物理第 8 页）。各列是不同评估集，末列是平均阈值准确率。DepthLM 3B 为 0.824、7B 为 0.838，GPT-5 提示基线 0.370。训练过度量深度的 Seed1.5-VL 采用作者提示达到 0.400。同表存在专项训练和提示调用的不同训练条件。

固定 8 万问答时，每图一点比每图十点或百点覆盖更多场景，原 Fig. 5 显示精度随图像多样性上升。原文 128 张 H100 训练约两到四天，按满配连续运行估算约 6,144 至 12,288 GPU-hours。显存峰值和实付费用未披露。镜头内参可得、近针孔及畸变可忽略是焦距变换前提。点标记主要给稀疏查询，整图逐点询问的代价另计。

<a name="paper-graph"></a>
<a name="user-content-paper-graph"></a>

## 2. 模型应该读邻居，还是按需查图

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca3b1f24fc0238edf5ed1ad226b9d655-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10009928) · [作者解读](https://www.microsoft.com/en-us/research/articles/actions-speak-louder-than-prompts-rethinking-how-llms-reason-over-graph-data/)

任务是给文本属性图中的目标节点分类。一个节点可能是论文、商品或页面，边代表引用或其他关系。只读节点文本省上下文，但可能遗漏邻居。把两跳邻居全部展开，在度高或邻居文本长时会超出窗口。论文以静态提示、逐次工具调用和 Graph-as-Code 为三种接口，最后一种由模型写查询程序，在可用接口上组合结构、特征与已知标签。

![图推理的三种交互方式](assets/graph-fig1.png)

图 2-1（原 Fig. 1，物理第 3 页）。按箭头比较静态整理、一次一调用和执行自写查询。程序控制检索与聚合，分类仍由语言模型给出。

标签传播基线便于理解结构能提供多少信息。$`A_{ij}`$ 表示节点是否相连，$`D`$ 是度数对角矩阵，$`Y`$ 是已知标签的独热矩阵，未知行初始全零。每轮用邻居分数均值更新；连乘相同算子十次得到论文所用的分数。

```math
P = D^{-1}A,\qquad Y^{(\ell)}=P^\ell Y,\qquad
\widehat c_i = \arg\max_c Y^{(\ell)}_{ic}.
```

$`P`$ 是随机游走归一化邻接，$`\ell`$ 是传播步数，$`c`$ 是类别。手算一个节点有三邻居，标签为 A、A、B，第一步的 A 和 B 分数分别为三分之二、三分之一。若同质性低，这种邻居多数规则可系统误导。Graph-as-Code 能查文本、调整邻域或只取部分标签。

```text
按论文的训练与评估切分准备图结构、文本及可见标签
选一个输入接口并给目标节点和允许的类别
静态输入直接预测，工具或程序接口反复调用后预测
按相同测试节点统计准确率，并单列超窗口与成本
```

原文横跨 14 个数据集、四类应用领域，比较同质与异质图、不同文本量和模型配置，主设置用 o4-mini。测试标签不向工具开放，随机、众数及标签传播提供参照。未找到完整公开实现，正式稿附录给出提示及可读示例。没有新训练步骤或训练损失。闭源规模、卡型、显存、账单和总卡时未披露。

![长文本同质图的分类准确率](assets/graph-table3.png)

图 2-2（原 Table 3，物理第 6 页）。在同一列比较准确率与超窗口标记。Reddit 的预算两跳为 54.40，GraphTool+ 为 61.80，Graph-as-Code 为 61.60，后两者很接近。wiki-cs 对应预算两跳 80.80 与 Graph-as-Code 82.20。附录给 wiki-cs 两跳提示估计 115.7 万 token、代码法约 5.71 万，后者仍约 155 秒一题。短文本同质图中普通两跳往往足够。邻域预算和模型规划能力共同影响结果。

<a name="paper-edit"></a>
<a name="user-content-paper-edit"></a>

## 3. 用真实编辑指令衡量代码模型

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/98ddf59eb1c622132a1cf04cb5f59ac7-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10010553) · [作者代码](https://github.com/waynchi/editbench)

现实里的指令常像“给这个分支也加缓存”，仅凭任务文字很难判断“这个”指哪里。论文通过 VS Code 扩展收集获准访问的指令、选择范围、光标、前后文和接受记录。458 名用户共接受 2,672 次编辑。作者筛出 Python 和 JavaScript，去掉相似、琐碎、格式性和意图不清的例子。约 470 项进入可行性筛选，109 项形成核心集，五种语言的扩展集按论文正式稿为 540 项。测试由五位程序员编写并交叉复核，依赖、模拟文件和环境在测试外壳中固定，个人信息按流程清理。

![真实编辑的评估构造](assets/edit-fig1.png)

图 3-1（原 Fig. 1，物理第 2 页）。从真实编辑任务出发，模型根据高亮和指令返回代码，再由测试核对行为。不同写法可通过同一行为测试。

```math
\mathrm{pass@1}=\frac1N\sum_{i=1}^{N}
 {\bf 1}\{\text{task }i\text{ passes all tests}\}.
```

$`N`$ 是题数，$`i`$ 是题号，指示函数只在全部测试通过时等于 1。手算三题里第一和第三全过、第二只过了 9 个测试中的 8 个，最终得分仍是三分之二。编辑时所给提示是生成条件，$`\mathrm{pass@1}`$ 是评测，不作为训练奖励。论文根据 40 个受测模型的通过情况划分难度，至多 20 个模型完成的题归为困难组，这个定义随模型集合变化。

```text
加载任务、代码上下文、语言和测试环境
同一提示格式下生成一次完整编辑，提取并保存代码
按题在隔离环境中执行测试，记录超时或失败
对全体、语言和难度分组汇总全部通过的比例
```

作者代码的 evaluation 模块有生成解析、按题构造路径、执行测试和汇总的入口。论文比较 40 个模型，能设温度时用 0，推理模型另对比推理档位。模型从开源 3B 级到 405B 级和闭源接口。实验不训练新模型，没有统一训练步数、硬件、显存、GPU-hours 或费用。

![完整集模型排名](assets/edit-fig4.png)

图 3-2（原 Fig. 4，物理第 7 页）。按横轴模型与纵轴总分读柱状排名，40 个模型只有 Claude Sonnet 4 在主图口径超过 60%。表 3 的上下文试验中，Claude Sonnet 4 的 62.41% 加高亮后为 64.81%，而 o3-mini 从 60.00% 降到 56.85%。加光标也有起伏。扩展集的翻译抽检以中、西文为主，测试要求及可测试性筛选会影响代表性，单文件编辑与跨仓库维护的测量范围不同。

<a name="paper-over"></a>
<a name="user-content-paper-over"></a>

## 4. 用历史输出改变下一轮采样

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/98a440911fe754f0d708c0cbf1911ef7-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10011729) · [作者代码](https://github.com/shi-rq/OverRIDE)

对同一题抽十次，后几次可能重复前几次的典型解法。OverRIDE 第一次按原模型抽；随后以过去的上下文与回答集合 $`\mathcal D`$ 最大化辅助模型的条件似然。设 $`p_i`$ 为原模型下一词概率、$`q_{t,i}`$ 为第 $`t`$ 轮辅助头概率、$`\lambda`$ 为重加权强度，$`Z_t`$ 归一化全词表。

```math
\begin{aligned}
\mathcal L_t&=-|\mathcal D|^{-1}\sum_{(c,r)\in\mathcal D}\log q_t(r\mid c),\\
p_{t,i}&=Z_t^{-1}p_i(p_i/q_{t,i})^\lambda,\\
z'_t&=(1+\lambda)z_p-\lambda z_q.
\end{aligned}
```

$`c`$ 是上下文，$`r`$ 是历史回答。对概率比取对数后，两个 softmax 的归一常数与词元无关，故可直接在 logits $`z_p,z_q`$ 上加减再 softmax。手算两词的原概率为 0.6 和 0.4，辅助头偏好第一词，给 0.8 和 0.2。取强度 1，未归一权重为 0.45 和 0.80，第二词概率升为 0.64。合适的强度需按模型和任务选择。

![逐轮学习与重加权流程](assets/over-fig2.png)

图 4-1（原 Fig. 2，物理第 3 页）。从初次解码沿历史数据箭头追踪辅助头训练。经过新分布抽出的文本会进入后续轮次的历史。

```text
为同一前缀准备多个有序解码请求，复用可共享的缓存
当前轮读取主模型隐藏状态，计算原始与辅助 logits
从重加权分布选词，把样本反馈给后续轮次的辅助头
只优化低秩头的交叉熵，主干与原输出头冻结
```

并行版本借用低秩结构，$`z_q=z_p+B_t A_t h`$，其中 $`h`$ 是共享隐藏状态，$`A_t,B_t`$ 是该轮的低秩矩阵。作者代码中的 logits 处理器、低秩头和 vLLM 运行器分别处理以上步骤。秩消融采用 Qwen2.5-7B 和 MATH500，最终取秩 16。附录学习率 0.001，A 用标准差 0.02 的正态初始化，B 初始为零。3B、7B、14B、32B、72B 分别占用 1、1、2、4、8 张 L40S，显存利用率 0.8 是配置上限而非实测峰值。未披露全部实验卡时或费用。

![HumanEval 与 MATH500 的成对对照](assets/over-table1.png)

图 4-2（原 Table 1，物理第 6 页）。每个成对数字左是基线、右是加 OverRIDE，pass@k 比较多次作答至少成功一次，CodeBLEU 较低表示代码样本之间更不相似。Qwen2.5-7B 在 HumanEval、top-p 温度 0.6 的 pass@10 由 81.4 到 86.4，CodeBLEU 由 0.754 到 0.610；Mistral 7B 的 min-p pass@5 从 48.7 到 48.6，存在退化。论文另测 CCNews 和 GSM8K，72B 并行设置报告吞吐损失 6.4%。更多差异不保证符合任务，过大的强度可压低有效路径。

<a name="paper-cats"></a>
<a name="user-content-paper-cats"></a>

## 5. 校准草稿模型对候选树的信心

[正式论文](https://aclanthology.org/2026.emnlp-main.80/) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

投机解码在目标模型检查之前，让较小的草稿模块生成若干候选路径。树可覆盖不同续写，提前停止依据草稿分数。分数过高但目标拒绝时，扩展出的后代浪费计算。作者沿用 HASS 的隐藏状态蒸馏框架，把词元概率匹配、限制在前几个候选上的匹配、隐藏状态 MSE 和双向 logits 差约束合并，再加训练树。教师路径缺失时补到候选。每层保留剪枝候选用于算损失，同时只扩展排名前列的节点。

```math
\begin{aligned}
\mathcal L_d&=-\log \frac{p_{d,*}}{\sum_j p_{d,j}},\qquad
w_d=e^{-(d-1)/\gamma},\\
\mathcal L&=\mathcal L_{\rm base}
 +\frac1m\sum_{i=1}^{m}\frac{\sum_{d=1}^D w_d\mathcal L_{i,d}}{\sum_{d=1}^D w_d}.
\end{aligned}
```

$`p_{d,*}`$ 属于目标节点，$`p_{d,j}`$ 是同层各候选的路径分数，在候选层内归一化。$`d`$ 从一层起算，最大深度 $`D`$，$`m`$ 为一条序列抽取的根数，$`\gamma`$ 控制深度折扣。靠近根的拒绝会丢掉整棵后代树，所以赋更高权重。手算一层教师和两个竞争分支的分数 0.2、0.3、0.1，教师份额三分之一，损失约 1.10。教师升到 0.4、其余不变，损失约 0.69。APC 把每个候选的条件概率与接受标记配对，算 Pearson 相关，特意纳入最后成功层之后那一层的全拒绝候选，用来暴露错误高分。

![候选树及逐层训练目标](assets/cats-fig2.png)

图 5-1（原 Fig. 2，物理第 3 页）。按原图追踪教师路径与草稿保留、剪枝的节点。示意深度四层、每层扩展两个节点，实际主实验深度更大。

```text
用目标模型续写 ShareGPT 首问，蒸馏草稿的表征与词元排序
从每个样本随机取根并构造树，补入教师节点
逐层算候选交叉熵，近根权重更大，平均各根的损失
推理让草稿提议，目标模型验证，按阈值停止扩展
```

ShareGPT 约 6.8 万对话，主实验先训练 40 轮再用树微调 10 轮。主目标是 Qwen2.5-3B-Instruct，树训练取五根、深度 16、候选宽度 8、衰减系数 4。推理一次验证 32 个词元，用单张 H20 和贪心解码，另在 Qwen3-1.5B 上用 EAGLE-3 检验迁移。附录同算力比较在八张卡上测到每轮 28 分钟的 HASS、30 分钟的预训练变体和 120 分钟的树微调，后者十轮约 160 GPU-hours（按八卡乘 20 小时推算）。训练卡型号、峰值显存、实付费用及完整实现未找到。

![动态停止下的接受长度和端到端加速](assets/cats-table1.png)

图 5-2（原 Table 1，物理第 8 页）。同一任务同一阈值横向核对深度、接受率、接受长度与相对原模型速度。在 GSM8K、阈值 0.2 的设置，HASS 到 CATS-SD 的接受长度从 5.11 提到 5.59，加速倍率从 2.51 到 2.71。附录续训基线在近似墙钟预算下饱和，但初始化不同。更复杂的随机采样、更多硬件或长上下文还需单独验证。

## 基础材料

采样、图查询和投机解码入门见 [生成策略](https://huggingface.co/docs/transformers/generation_strategies) · [NetworkX 教程](https://networkx.org/documentation/stable/tutorial.html) · [投机解码原论文](https://arxiv.org/abs/2211.17192)。

原图、日程与引用见 [核验来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-20/assets/SOURCES.md)，排版见 [全文检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-20/assets/QA.md)。
