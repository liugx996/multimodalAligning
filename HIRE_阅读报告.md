# HIRE 阅读报告

**Hallucination-aware Intermediate Representation Edit in Large Vision-Language Models**  
（大型视觉语言模型中的幻觉感知中间表征编辑）

> **出处**：ICLR 2026  
> **代码**：<https://github.com/ASGO-MM/HIRE>

**核心概括：**<span style="background-color:rgb(243, 245, 247)">HIRE 面向 LVLM 幻觉抑制，提出一种不改动原模型权重的中间表征编辑方法。它用 Editor 在隐空间中找出“减幻觉方向”，用 Router 判断哪些 token 需要编辑，再用编辑强度 $\alpha$ 控制修正幅度，在单次前向推理中把高风险表征移向忠实表征区域。</span>

## 一、文章解决了什么下游任务？

**在不重训 LVLM、也不进行双路解码的前提下减少幻觉。**&#8203;

模型生成文字前，中间层隐藏状态已经包含“是否会出现幻觉”的线索。HIRE 的任务不是等到输出层再纠正，而是在 Transformer 中间层直接修改高风险 token 的表征，使后续生成更忠实于图像。

## 二、传统做法都是怎么解决的？

传统方法主要有两类：一类是**重训练/偏好对齐**，构造幻觉偏好数据后微调模型，成本高；另一类是**对比解码**，比较原始输入与扰动输入的输出分布，不需要训练，但需要两次前向传播且增加推理延迟。两类方法都没有直接利用“真实表征与幻觉表征在隐空间中可分”这一性质。

## 三、本文发现了什么此前解决不好的问题？

作者指出两个缺口：

第一，幻觉信息在中间层已经出现，但此前方法多在输出 logits 或模型参数上处理，没有对隐藏状态做定向编辑。

第二，并非每个 token 都需要修正。对 “the”“is”“of” 等功能词也做编辑，既浪费算力，又可能破坏语言连贯性；因此需要同时解决“**往哪个方向编辑**”和“**哪些 token 需要编辑**”。

## 四、本文具体怎么做？

### 第一步：构造真伪中间表征

用同一文本输入分别配完整图像和视觉退化图像，抽取每层 attention-layer 的隐藏状态，得到真实集合 $H_l^{+}$ 与幻觉集合 $H_l^{-}$。（完整猫图产生“cat”相关表征，退化图像诱导“dog”等错误表征。）

### 第二步：用双编码器拆分语义与幻觉成分

Editor $G_\phi$ 包含语义编码器 $E_{\text{sem}}$ 和幻觉编码器 $E_{\text{hal}}$：

$$
h_{tl,\text{sem}}=E_{\text{sem}}(h_{tl}),\qquad h_{tl,\text{hal}}=E_{\text{hal}}(h_{tl}).
$$

$h_{tl,\text{sem}}$ 保存与幻觉无关的语言/上下文意义；$h_{tl,\text{hal}}$ 分离视觉接地错误与幻觉风险。

### 第三步：计算层级的减幻觉方向并生成 token 专属编辑方向

在幻觉子空间中，对真实与幻觉表征的 token 级差异取平均，得到与具体 token 无关的层方向 $\delta_l$。再用 $+\delta_l$ 与 $-\delta_l$ 两次解码之差，得到当前 token 专属方向 $\Delta_{tl}$：

$$
\Delta_{tl}=D\!\left(h_{tl,\text{sem}}+f_{\text{attn}}(h_{tl,\text{sem}},h_{tl,\text{hal}}+\delta_l)\right)
-D\!\left(h_{tl,\text{sem}}+f_{\text{attn}}(h_{tl,\text{sem}},h_{tl,\text{hal}}-\delta_l)\right).
$$

$h_{tl,\text{sem}}$ 作 query，$h_{tl,\text{hal}}$ 作 key/value。含义：把整体的“减幻觉方向”翻译成当前 token 在原始表征空间中的具体平移方向。

### 第四步：Router 决定是否编辑

轻量 MLP 读取第一层表征 $h_{t0}$，输出二值决策 $c$。若 $c=1$，该 token 在后续所有层启用 Editor；若 $c=0$，保持不变。（“the”不编辑，“dog”这类高风险物体词编辑。）

### 第五步：用 $\alpha$ 控制方向、强度并写回隐藏状态

$$
h_{tl,\text{aug}}=
\begin{cases}
h_{tl}+\alpha\Delta_{tl}, & c=1,\\
h_{tl}, & c=0.
\end{cases}
$$

$\alpha\in[-1,1]$：正值把表征推向低幻觉方向，负值可反向放大幻觉，便于检验可控性；绝对值决定编辑幅度。

| 模块 | 输入 | 输出 | 学习目的 |
|---|---|---|---|
| Editor | $h_{tl}$ 与真伪表征对 | $\Delta_{tl}$ | 确定往哪个方向编辑 |
| Router | 第一层 $h_{t0}$ | $c\in\{0,1\}$ | 只编辑高风险 token |
| Regulator | $\alpha$ | 编辑强度/方向 | 控制抑制或放大幻觉 |

## 五、小结

HIRE 解决：重训练成本高、对比解码需要双路前向，且两者都没有直接编辑中间表征。

本文用“**真伪隐状态构造 → 双编码器解耦 → 对称解码得到 $\Delta_{tl}$ → Router 门控 → $\alpha$ 写回**”在单次前向中完成表征级幻觉修正；不改原 LVLM 权重，不涉及 CoT。
