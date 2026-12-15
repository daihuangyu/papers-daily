# CCF-A/B 论文日报 2026-12-15 | 如何让视觉推理真正用上证据

## 快速导读

**1. VC-STaR · 用相似图找出关键差异。** 单独看一张图时，模型可能答对却说错理由。作者先为同义问题配对两张相似的图，保留模型独立答不出、借助对比和提示能答出的样本。再让模型逐图作答、比较两图，请语言模型据此修正原解释，最后拿修正后的单图解释微调，部署时仍只输入一张图。[查看精读](#user-content-paper-vc)

**2. OmniVerifier · 用解释来检验候选答案。** 多采几次能找到更好的答案，前提是模型能认出哪一个好。作者让验证器检查提示和候选图，找出支持或反对的视觉证据。验证器可以在多张图里选出更贴合描述的，也能指出有问题的部分，让生成器逐轮改图。[查看精读](#user-content-paper-omni)

**3. CA-MLLM · 给图像里的每个位置补上相机信息。** 一把椅子在图片里变大，可能是变近，也可能是相机放大了。作者把每个图块对应的观察方向输入模型，训练时同步变换图片和镜头参数，再从深度模型借来三维线索。评估时用放大裁切过的同一场景，观察换镜头后定位是否仍可靠。[查看精读](#user-content-paper-cam)

**4. MSSR · 查够证据后把无关信息移走。** 给空间问答模型一堆三维坐标，也可能让它被无关物体带偏。感知模块先定位物体、估计方向与坐标。推理模块检查现有信息，删掉与问题无关的结果，需要更多证据时再回去查，最后只用留下的材料回答。[查看精读](#user-content-paper-mss)

**5. VDrop · 让模型答题时真的依赖中间图。** 生成一张看起来合理的全景图之后，模型仍可能绕开它，从两张原始照片直接猜答案。训练先教它生成中间图，再逐步挡住答题时能看到的一块原始图像，同时让生成中间图的步骤继续看全两张照片。作者还做了生成后遮住中间图的对照，检验答案有没有依赖图中内容。[查看精读](#user-content-paper-vdrop)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Through the Lens of Contrast: Self-Improving Visual Reasoning in VLMs](#user-content-paper-vc) | A · Oral | 2026-03-03（arXiv v1） | 14 |
| [Generative Universal Verifier as Multimodal Meta-Reasoner](#user-content-paper-omni) | A · Oral | 2025-10-15（arXiv v1） | 31 |
| [On the Generalization Capacities of MLLMs for Spatial Intelligence](#user-content-paper-cam) | A · Oral | 2026-03-05（arXiv v1） | 12 |
| [Pursuing Minimal Sufficiency in Spatial Reasoning](#user-content-paper-mss) | A · Poster | 2025-10-19（arXiv v1） | 12 |
| [How and What to Imagine? Visual Thinking in Unified Multimodal Models for Cross-View Spatial Reasoning](#user-content-paper-vdrop) | B · Poster | 2026-05-26（arXiv v1） | 4 |

本期收录 4 篇 CCF-A、1 篇 CCF-B，主展示为 3 篇 Oral、2 篇 Poster。ICLR 录用以正式论文集为准，展示以官方名单为准。EMNLP 论文在 ACL Anthology 主会论文集，官方日程安排为 Session 9 Poster Session E、展板 383。CCF 第七版目录物理第 57、58 页分别列 ICLR、EMNLP。OpenAlex 引用按北京时间 2026-12-15 查询，公开时长和子题差异均影响数值。报告区分论文数值与本文手算。未运行模型或基准。

[CCF 正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 日程](https://2026.emnlp.org/program/)

<a name="paper-vc"></a>
<a name="user-content-paper-vc"></a>

## 1. VC-STaR：从两张图的差异学会解释一张图

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3de07848adb9a0df1c6d4ba5cdbfa88-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10008760) · [作者项目](https://github.com/zhiyupan42/VC-STaR)

### 对比证据与难度筛选

看两张都有路牌的图，问题都问牌子禁止什么。一张是禁止停车，一张是禁止转弯。对比可促使模型专门检查箭头或符号，减少把常见牌子含义背成解释。作者从 21 套数据收集推理、图表、数学、一般问答和 OCR。每套数据内部用 GTE 做问题向量，用训练过的视觉嵌入衡量图片相似性，筛出问题意思相近且视觉容易混淆的候选。

设 $`e_i^v,e_j^v`$ 为两图向量，$`e_i^q,e_j^q`$ 为两个问题向量。$`d(x,y)`$ 为余弦距离，$`\phi_v,\phi_q`$ 为视觉和问题的阈值。

```math
d(x,y)=1-\frac{x^\top y}{\|x\|_2\|y\|_2},\qquad
d(e_i^v,e_j^v)\lt\phi_v,\quad d(e_i^q,e_j^q)\lt\phi_q.
```

点积除以两向量的长度可去掉整体尺度，向量越同向距离越小。实际 $`\phi_q=0.15`$，一般图片 $`\phi_v=0.5`$，图形、图表、几何及图标设 0.3。距离为 0.11 与 0.35 的候选可用于一般图，放到几何类会因视觉阈值而被过滤。这道筛子只控制相似程度。难度再由同一视觉模型决定，原本就对的丢开，对比及提示后还错的也丢开，保留由错转对的中等题。

![VC-STaR 配对筛选](assets/vc-fig3.png)

图 1-1（原 Fig. 3，正式 PDF 物理第 5 页）。从左至右看来源、双嵌入近邻和难度过滤。相似度阈值筛配对，随后使用模型表现筛难度，两个判断针对不同属性。

### 生成解释、损失、推理

原式（2）至（4）依次生成粗解释 $`r_i`$、对比分析 $`c_i`$、修正解释 $`\tilde r_i`$。$`v_i,q_i,a_i`$ 是图片、问题、已知答案，带帽的是配对样本。$`\theta`$ 为生成粗解释及对比的 VLM，$`\psi`$ 是重写模型。不同提示简记为 $`\delta_t,\delta_c,\delta_r`$。

```math
\begin{aligned}
r_i&=f(v_i,q_i,a_i\mid\theta,\delta_t),\\
c_i&=f((v_i,q_i,a_i),(\hat v_i,\hat q_i,\hat a_i)\mid\theta,\delta_c),\\
\tilde r_i&=f(r_i,c_i\mid\psi,\delta_r).
\end{aligned}
```

$`f`$ 代表一次提示生成。对比时同答案找共同点，异答案找决定区别的细节。Qwen2.5-72B 把对比证据融回单图解释，避免把另一张图留在推理输入中。用文本匹配后处理，得到 VisCoR-55K。训练 Qwen2.5-VL-7B 的常规目标可写成 $`-\sum_t\log p_\theta(y_t\mid v,q,y_{1:t-1})`$，$`y_t`$ 为修正解释或答复的目标 token。条件交叉熵写法是本文整理，方法采用监督微调，未使用强化学习奖励。

```text
对原 VQA 找相似图和同义问题，再按对比是否能纠正错误筛选
生成单图草稿及双图分析，重写为只依赖目标图的解释
过滤并构建监督样本，冻结视觉塔微调
部署输入单图和问题，直接生成解释与答案
```

![VC-STaR 三段流程](assets/vc-fig4.png)

图 1-2（原 Fig. 4，物理第 5 页）。沿 Think、Contrast、Rethink 三条路径看读书与看风景怎么区分。两张图的比较用于训练数据生成，正式答题可以只给目标图。

![VC-STaR 六项主结果](assets/vc-table1.png)

图 1-3（原 Table 1，物理第 7 页）。同底座比较六项均值 55.5 → 58.1。MMVP 70.0 → 75.7，Hallusion 53.1 → 56.3。STaR 与 Feedback 对照也从相同样本生成理由，表内最佳外部数据方法 LPT 为 56.9。正文写平均提升 2.4，表中这两行相减为 2.6，本篇以表值为准。

同底座使用 HQ-Edit 或 DOCCI 的生成策略，在 Hallusion 上 HQ-Edit 得 56.9，略高于 VisCoR 56.3，但 MME-RealWorld 为 49.6 对 59.3。加入 20k 简单题反而让该次 Hallusion 由 56.3 到 52.2。训练采用 3 epoch、批量 256、学习率 $`10^{-5}`$，冻结视觉塔，使用 LLaMA-Factory。未找到训练机型、卡数、实际更新步数、墙钟、显存峰值或训练费用。公开作者仓库可读数据整理、提示及训练说明。该快照未找到端到端项目脚本或公开模型文件，因此无法靠仓库独立核实过滤各步骤与硬件。作者另发布了训练样本。[VisCoR-55K](https://huggingface.co/datasets/5551z/VisCoR-55K)已知答案可能让生成器合理化错误视觉细节，仍需逐图核对解释质量。


<a name="paper-omni"></a>
<a name="user-content-paper-omni"></a>

## 2. OmniVerifier：让视觉验证器指出错在哪里

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b174dca3b7b903bc578ef3e515d2d790-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10010787) · [作者代码](https://github.com/Cominclip/OmniVerifier) · [作者项目与权重](https://omniverifier.github.io/)

### 任务、数据和奖励

一张生成图画对了猫，却漏了桌上的草莓。这个错误有明确视觉证据，可用于判别以及后续编辑。ViVerBench 将对象、属性、空间关系、物理、图像标注、状态价值等拆成 16 个子项，真假平衡，随机准确率 0.5。作者观察到，识别显式对象的能力和判断空间关系有一定迁移，迷宫等综合验证对专门训练更敏感。

数据从生成复杂图和真实图两路进入。Seedream 3.0 生成图，初始提示来自 ShareGPT-4o-Image 并由 GPT-5 加细节；LVIS 抽取 20k 后用 GPT-5 过滤简单图。第一种构造固定图片，用 GPT-5 生成只包含可辨认事实的描述，然后改变对象、属性或位置，制造负例。第二种固定描述，用 SAM 2.1 分割对象并由 FLUX 重绘一个区域。Seed1.5-VL 清洗保留十次评估中正确比例达到 0.6 的样本。正式 OmniVerifier 用约 28k 数据，Qwen2.5-VL-7B 起步。

![OmniVerifier 训练数据](assets/omni-fig2.png)

图 2-1（原 Fig. 2，物理第 6 页）。上方的复杂图片库进入两种真负配对方式。读图时区分改提示的文字事实与改图的局部像素，负例对应可检查的错误。

论文以 DAPO 强化学习。将真伪正确指示记作 $`r_{\mathrm{ans}}`$，合规输出格式指示 $`r_{\mathrm{fmt}}`$，两项分别权重 0.9 和 0.1。将组内奖励转为相对优势的过程可概括为

```math
R_i=0.9r_{\mathrm{ans},i}+0.1r_{\mathrm{fmt},i},\qquad
A_i=\frac{R_i-\bar R}{\sigma_R}.
```

$`i`$ 是同一输入的第几条生成，$`\bar R`$ 和 $`\sigma_R`$ 是该组均值、标准差。这里用教材式写法解释相对优势，训练细节以 DAPO 实现为准。裁剪目标按现策略相对采样策略的 token 概率比来限制更新。**手算**，合规且判对得 1.0，只合规但判错得 0.1，判对但格式得零可贡献 0.9。若只比较前两条，均值 0.55、总体标准差 0.45，优势 1 和 −1。此奖励对真假有规则核验，解释本身的每个视觉细节并没有逐词金标准。

```text
训练：合成真负样本 → 同一输入生成多个判定 → 检查真假与格式 → DAPO
推理：生成图 → 验证图文一致性
      通过则返回，判错则生成局部编辑提示 → 编辑后再验证
并行基线：生成多个候选图，用验证器做逐对筛选
```

![OmniVerifier 推理时编辑](assets/omni-fig5.png)

图 2-2（原 Fig. 5，物理第 8 页）。先看验证器如何指出不一致，再跟随反馈箭头读生成器局部编辑与停止条件。主对照评估最多 10 步。并行基线的图必须独立生成，再用验证器筛选。

### 指标、对照和成本

![OmniVerifier 图像生成主结果](assets/omni-table2.png)

图 2-3（原 Table 2，物理第 9 页）。同一 Qwen-Image 从 T2I-ReasonBench 55.5、GenEval++ 0.675，变为 59.2、0.718。用未训练 Qwen2.5-VL 做验证器分别只有 57.4、0.682。两个指标量纲不同，分别读对应 Overall。

ViVerBench 整体 0.570 → 0.653，GPT-4o 0.645，Qwen2.5-VL-72B 0.661。少数子项下降，例如非空间关系 0.694 → 0.679。论文表 3 限额取 10，在 Qwen-Image 上并行、逐轮编辑总体为 58.1、59.2。同一路径的生成和编辑次数不同，质量增益无保障延伸到不支持局部编辑的底座。正文单任务消融明确每项 100 步、64 张 A100 80GB。最终 28k 模型沿用此训练过程描述，未见单独墙钟、峰值显存、独立训练账单或 GPU-hours。图像编辑实验配置为单张 A100 80GB。代码已查数据库构造、顺序编辑与规则奖励入口。公开仓库同时维护更新变体，本文数值以 ICLR 正式版为准。

<a name="paper-cam"></a>
<a name="user-content-paper-cam"></a>

## 3. CA-MLLM：让视觉 token 知道它从哪条射线看出去

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aa5a581a221f1e431fcad9d7ccfedaa2-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10010798) · [作者代码与权重说明](https://github.com/Vegetebird/CA-MLLM)

### 针孔投影与可区分性

身体大小、距离和镜头放大可以同时影响物体在图片上的尺寸。当模型只见 RGB 而所学先验默认一个镜头时，放大裁切可能被当成物体靠近。对平行成像平面的竖直物体，$`H`$ 是真实高度、$`Z`$ 是深度、$`f_y`$ 为纵向焦距（像素单位），$`h`$ 为投影像素高度。由针孔的相似三角形得到 $`h=f_yH/Z`$。如果 $`f_y,Z`$ 同乘一个常数，投影高度不变。即使相机参数已知，若缺少尺度或多视角，物体大小和绝对深度仍会混淆。

**手算。** 高 1 米、深 4 米，用 800 像素焦距拍摄，得到 200 像素高。图片放大 1.2 倍后为 240 像素，焦距应更新至 960。误用 800 会算出 3.33 米。在论文受控变换下，这给出深度比例约 $`1/1.2`$ 的系统偏差。若知道实际内参且物体尺寸先验正确，则仍得到 4 米。

### 架构、训练和实现

内参 $`(f_x,f_y,c_x,c_y)`$ 中 $`c_x,c_y`$ 是主点，$`u,v`$ 是视觉格子所对应的像素中心。先减主点再除焦距，把像素单位变为无量纲的方向分量。用正弦编码将方向及全局焦距映射到 token 的维度。方法把来自相机的 $`E_{\mathrm{cam}}`$ 和 3D 先验 $`E_{\mathrm{geo}}`$ 加入原外观特征 $`F_{\mathrm{vis}}`$。

```math
R_x=\frac{u-c_x}{f_x},\quad R_y=\frac{v-c_y}{f_y},\qquad
F_{\mathrm{GAVE}}=F_{\mathrm{vis}}+E_{\mathrm{cam}}+E_{\mathrm{geo}}.
```

三个特征需要相同宽、高、通道数。每帧缩放 $`s`$ 后同步缩放焦距和主点，裁切或补边则平移主点。没有内参时，用冻结 UniDepth v2 估计内参和点云，再用可训模块把深度先验投影进图块。这里的 distillation 通过添加教师派生几何先验实现。论文未列额外独立的蒸馏损失权重，答复训练按监督生成理解，可概括为目标答复 token 的条件负对数似然。

![CA-MLLM 架构](assets/cam-fig4.png)

图 3-1（原 Fig. 4，物理第 6 页）。GAVE 示意图分别追踪 2D 图像、相机射线和 UniDepth 点云如何进入视觉表征，然后投到语言模型。图中不是先把图像采样到同一镜头。

```text
准备单图或视频、任务监督、真实内参或深度老师估计
缩放、裁切或补边时同步更新内参
计算每个视觉格的射线，融合外观、射线编码和几何教师特征
生成 3D 坐标或空间答案，在同设置跨相机测评
```

主底座 VG-LLM-4B 将 Qwen2.5-VL-3B 与 VGGT-1B 组合。训练含 ScanNet、ARKitScenes、Matterport3D、SUN RGB-D 等多源数据，通用问答再加 SPAR 和 LLaVA-Hound。冻结原视觉编码器、VGGT 和 UniDepth v2，训练语言主体及新增适配层。实验用 8 张 H100 80GB、1 epoch、总批量 64、Adam、峰值学习率 $`10^{-5}`$、warmup 比例 0.03。未找到统一的总更新步数、实际显存峰值、总时间、GPU-hours 和费用。静态阅读相机变换、训练入口和 spatial-reasoning 配置。

![CA-MLLM 跨相机对照](assets/cam-fig6.png)

图 3-2（原 Fig. 6，物理第 7 页）。横轴是对 ScanNet 验证图的缩放，纵轴分别是定位任务指标。对照采用同样的混源训练来源，曲线在原尺度接近时，应继续观察偏离原尺度后的下降幅度。

![CA-MLLM 缩放消融](assets/cam-table5.png)

图 3-3（原 Table 5，物理第 9 页）。ScanNet 验证图按 1.2 放大裁切，基线 3D 检测 F1@0.25 为 39.1，射线单项 41.2，增强单项 42.0，几何先验单项 43.1，三项合用 52.1。

一般空间任务并非均改善。SPAR 完整版 68.35，VG-LLM-4B 为 60.36。VSI 平均反而 46.8 对 47.3，出现顺序子项 20.2 对 36.4。CV-Bench-3D 为 90.7 对 91.3，BLINK-Spatial 的多视角表现 87.2 对 54.1。镜头模拟控制的是投影变化，未覆盖镜头畸变、传感器噪声等全部域偏移。未知内参时仍依赖教师估计准确度。


<a name="paper-mss"></a>
<a name="user-content-paper-mss"></a>

## 4. MSSR：用最小充分证据做空间推理

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c4ff64d68ba491b9048f00d25690d363-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10008600) · [作者代码](https://github.com/gyj155/mssr) · [作者项目](https://gyj155.github.io/mssr/)

### 什么叫「证据够用」

要判断相机右边的书桌和餐椅哪个更远，通常需要相机坐标和两物体位置。附近墙上的画、椅子的颜色会给模型增加歧义。作者令 $`W`$ 为场景能提取的全部事实，$`S^\star`$ 为用于问题 $`q`$ 的候选最小集合，$`a^\star`$ 是正确答案，$`\mathcal R^\star`$ 为理想推理者。论文式（1）和（2）给出充分性与包含意义的最小性两条要求。

```math
\mathcal R^\star(S^\star,q)=a^\star,\qquad
\forall S'\subsetneq S^\star,\ \mathcal R^\star(S',q)\ne a^\star.
```

第一条保证答得出，第二条说删任何一项成为严格子集就不够。可能有多种互不包含但都够用的集合，等式没有给出对整个 $`W`$ 的全局基数最优保证。实际系统用两个代理近似。感知方从 VGGT 等模型提取场景和相机几何、标定地面和方向、定位物体及做坐标变换；推理方组织计划并裁去无关事实，缺什么回去补什么。最后仅用当前保留集合答题，减少旧上下文干扰。

![MSSR 双代理工作流](assets/mss-fig2.png)

图 4-1（原 Fig. 2，物理第 3 页）。上半图展示原图通往不同的视觉模块，下半图是收集、筛选、补查循环。从询问人物视角关系的例子看，回答前保持统一坐标参考尤其重要。

### 坐标、方向估计与手算

附录 C 的相对位置计算使用从世界到相机的 4×4 外参 $`E`$。物体位置 $`p=(x,y,z)^\top`$ 增添齐次常数 1，与 $`E`$ 相乘得到相机坐标 $`p^C`$，旋转与平移可在一次矩阵乘法中执行。

```math
\begin{bmatrix}p^C\\1\end{bmatrix}=E\begin{bmatrix}p\\1\end{bmatrix}.
```

**手算。** 坐标轴不转、相机在世界位置 (1,0,0)，餐椅在 (2,0,2)，相机坐标为 (1,0,2)，位于右前。书桌在 (1,0,3)，相机坐标为 (0,0,3)。两者距相机分别为 $`\sqrt5`$ 和 3，回答书桌更远。删书桌位置则证据不充分，墙画颜色可直接舍弃。SOG 把难以直接回归的方向变成挑箭头，两图分别用原视角和虚拟俯看视角。先四选一，再围绕粗方向测试 −45°、−22.5°、0°、22.5°、45° 五个细候选。该分辨率适合粗方向，不能作为精密场景测量。

![MSSR 方向选择](assets/mss-fig4.png)

图 4-2（原 Fig. 4，物理第 6 页）。从左到右是粗选、合成补充视角并细选。查看不同箭头是否重叠，双视角可降低远近投影造成的方向重合。

```text
指定场景和空间关系问题，收集候选坐标与关系
筛去无关事实；如果缺必要证据，针对缺项补取几何
确认事实足够后，仅依据筛过的事实集合答题
可另将通过筛选的事实及答案写成小模型监督样本
```

### 对照、消融和开销

![MSSR 两项基准](assets/mss-table1.png)

图 4-3（原 Table 1，物理第 7 页）。MMSI-Bench、ViewSpatial-Bench 分别 49.5、51.8。用作骨干的 GPT-4o 直接回答为 30.3、35.0，o3 为 41.0、51.1。阅读时注意代理版多次请求并依赖外部几何输入，额外资源并未与一次解码基线匹配。

表 2 去循环为 47.2、48.8，去 SOG 为 46.9、43.2，ViewSpatial 尤为依赖方向。附录的感知模块消融去三维重建时，MMSI 降为 30.1。推理主流程零样本，没有训练目标或奖励。服务器 8 张 3090，每个推理进程用 1 张。附录报告 MMSI 每轮 45.4 秒、其中远端调用 37.1 秒，还报告了本地每查询 7GB 显存。附录表 7 的 MSSR 准确率 51.8 与主表另一基准相同，本文用主表作准确率依据。论文另将代理结果筛后用于 Qwen2.5-VL-7B LoRA，4 张 A6000、批量 32、5 epoch、约 45 步、峰值学习率 $`2\times10^{-5}`$。作者从其 MMSI 作答中抽取 300 道答对的题，用 GPT-4o 筛得 258 条轨迹并整理为监督样本，表 4 为 25.9 到 30.1。训练样本来自同一基准的作答，论文未交代此表是否剔除这些样本，增益不能直接视为独立测试泛化。用常规监督训练，未找到该实验运行时间、训练峰值显存、GPU-hours 或费用。已读代理循环与视觉模块入口。误定位、深度误差、同类对象关联错会随工具结果进入证据集，模型的充分性自检也无法保证理想条件。

<a name="paper-vdrop"></a>
<a name="user-content-paper-vdrop"></a>

## 5. VDrop：让模型需要中间生成的全景图

[ACL 主会论文](https://aclanthology.org/2026.emnlp-main.1404/) · [EMNLP 展示日程](https://2026.emnlp.org/program/) · [作者代码](https://github.com/MyLittleChange/VDrop) · [作者项目](https://mylittlechange.github.io/vdrop/)

### 训练中切断部分原图直读

两张照片各拍到房间的一部分。要算哪件家具最远，最好把共同物体对齐。让模型输出中间图不等于它看了中间图，因此作者用 View Dropout 只修改答复 token 的注意力。设输入视角 $`V_1,V_2`$，中间图 $`I_{\mathrm{vt}}`$，答复查询位 $`Q_a`$。随机选其一作为 $`v`$，选该视角连续矩形图块位置 $`D_v`$，被遮挡比例 $`\rho`$。普通注意力加性掩码允许读的位置为 0，禁读为负无穷。把原来的注意力用 $`M`$ 表示，则

```math
M_{qk}\leftarrow-\infty\quad(q\in Q_a,\ k\in D_v),\qquad
\rho=\frac{|D_v|}{|V_v|}.
```

$`q`$ 是正在答题的查询位置，$`k`$ 是被读取的源图位置。Softmax 对被加负无穷的位置给 0 权重。生成中间图的查询仍看两张原图，答题时必须经由其他可达证据补回缺失内容。在 BAGEL 里同一区域的 ViT、VAE 两路都遮，避免从另一种编码绕回。损失权重仍采用原监督方案的文本交叉熵和图像 MSE，各为 1.0。若 $`\hat z,z`$ 是图分支预测与训练目标，MSE 为 $`\|\hat z-z\|_2^2/d`$，$`d`$ 是归一化使用的元素计数，这里用于解释两类 loss，保持具体目标以底座实现为准。

![VDrop 注意力掩码](assets/vdrop-fig2.png)

图 5-1（原 Fig. 2，物理第 4 页）。红色小块表示答题禁止直读的矩形源位置。看生成中间图对应的行仍能访问两张照片，答题行有缺口。掩码发生在训练，而盲化对照另发生在测试。

**手算。** 一张图有 20 个格子，$`\rho=0.5`$ 就遮连续 10 格。热身 $`s_w=500`$ 步不遮，随后 $`s_a=1500`$ 步线性增加施加遮挡的概率 $`p=(s-s_w)/s_a`$。在第 1,250 步，$`p=0.5`$，已选中的样本仍遮一半格子。第 2,000 步及后固定施加。遮挡概率与区域大小各管一件事。

```text
用 3D 合成场景渲染两张输入与中间图，监督答案和图
热身后逐步开启只对答复有效的视角掩码
测试先生成中间图再回答；对照测试生成后遮住中间图
按同样问题顺序比较有无中间图时的准确率
```

### 数据、图像选择与实验

Infinigen Indoors 提供 1,584 场景、7,921 个问答。输入两张有重叠的视角，构造共享物体、计数、相对距离和相对方向。中间监督有广角全景、高角度俯瞰、两图对应点三种形式。测试中用真实渲染图估计信息量上限，用模型生成图估计能否学到这些线索。COSMIC 的 720 个配对样本里，给 Qwen3-VL-32B 增加真全景提高 8.61 分，真俯瞰 4.58，真对应点下降 1.53。此探针由独立答题器使用并不能保证全景永远最优。

![VDrop 主结果及对照](assets/vdrop-table2.png)

图 5-2（原 Table 2，物理第 6 页）。比较成对 BAGEL 全景行，五个域外基准平均 37.6 → 40.0，域内 85.2 → 84.0。不能把平均结果解释成每个切片都变好，MindCube 的全景 36.9 → 34.1。No-Think 同域外均值 35.1。

![VDrop 盲化探针](assets/vdrop-fig3.png)

图 5-3（原 Fig. 3，物理第 7 页）。横轴为四个域外任务，纵轴比较能看和看不到中间图时的准确率差。模型仍生成该图，读取原始图和题目。多数任务中 VDrop 的差值更大。注意力占比额外作支持，而非单凭注意力断言因果。

BAGEL 总 14B、每 token 激活 7B，LoRA rank 32、alpha 64，在 4 张 H100 跑 7,000 步，Adam 学习率 $`10^{-5}`$。SenseNova-U1 8B 解冻语言模型顶端六层，490 步、学习率 $`5\times10^{-5}`$；域外 34.2 → 36.7。未找到可核实的完整运行时间、显存峰值、GPU-hours 或费用，SenseNova 同节也未明示单独卡型和卡数。静态阅读 bridge-mask 数据、训练与 MMSI 评估代码。方法需要可靠中间图标注，生成图本身仍可错置物体，作者限制集中在室内跨视角任务，模型更依赖中间图也可能更容易受错误中间图影响。

## 基础阅读与核验记录

- 针孔投影、主点与内参可从相机标定文档入门。[OpenCV 相机模型](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- 同题相对优势可结合 DeepSeekMath 的 GRPO 章节理解，再对照 OmniVerifier 的强化学习实施。[GRPO 原论文](https://arxiv.org/abs/2402.03300)
- 想理解同一个模型如何既读图又生成图，可看 VDrop 的骨干开源文档。[BAGEL](https://github.com/ByteDance-Seed/Bagel)
- 报告内原图源、文献版本、裁框、代码修订和 PDF 检查记录随日报一起归档。[当日证据](https://github.com/daihuangyu/papers-daily/tree/main/CCF_Papers/2026-12-15/assets)
