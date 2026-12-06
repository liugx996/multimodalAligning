# Modular Attribution 阅读报告

**Understanding and Mitigating Hallucination in Large Vision Language Models via Modular Attribution and Intervention**  
（通过模块归因与干预理解并缓解视觉语言模型幻觉）

> **出处**：ICLR 2025  
> **论文**：<https://proceedings.iclr.cc/paper_files/paper/2025/hash/8001c3568152d134d821cd46d4d84768-Abstract-Conference.html>  
> **代码**：<https://github.com/TianyunYoung/Hallucination-Attribution>  


**核心概括：** 论文借助反事实零消融，将幻觉溯源到中后层少量幻觉注意力头（对文本 token 注意力远高于视觉 token）；这类头过度偏向文本 token，论文针对它们设计推理动态抑制和定向微调两种方案缓解幻觉。
1推理时动态抑制其过强文本注意力，2或是对这些头做定向注意力惩罚微调。

## 一、文章解决了什么下游任务？

缓解大视觉语言模型的**物体幻觉**，具体场景是：**开放式图像描述、视觉问答**。

> 覆盖两种干预：
> 1. **推理阶段（训练免费 AD‑HH）**：模型权重完全不动，只在推理生成图片描述 / 问答答案时做动态干预；
> 2. **训练微调阶段（TF‑HH）**：对已定位的幻觉头做定向微调更新，得到修改后的模型权重，后续推理直接使用微调好的模型。

## 二、传统做法都是怎么解决的？

传统方法通常整体调整输出分布、增加视觉注意力或重新微调整个模型。这些操作默认所有层、所有 attention heads 对幻觉的贡献相似，既缺乏定位，也可能伤害承担语言流畅性或正常视觉理解的模块。



## 三、本文发现了什么此前解决不好的问题？

论文发现：MHA 对幻觉的影响远大于 MLP；幻觉集中在中后层少量注意力头；这类头偏好文本 token，行为接近纯文本 LLM，视觉微调难以修正。
实验就是单独关掉一个注意力头，其他部分不变，对比幻觉词概率的变化，用来找出是哪些头在放大语言先验、催生幻觉。
\(I_c\) 用来打分，衡量一个注意力头 `h`“爱催生幻觉”。
$$
I_c=\frac{1}{m}\sum_{t=1}^{T}\mathbf{1}[y_t\in\mathcal{H}]\left(P_M(y_t\mid v,x,y_{<t})-P_{M\setminus c}(y_t\mid v,x,y_{<t})\right)
$$

> **公式解读：** H 是幻觉 token 集合。- \(P_M\)：正常模型，幻觉词的概率- \(P_{M\setminus c}\)：把这个组件关掉之后，同一个幻觉词的概率

**创新一：** 只看幻觉词的影响仍可能误选承担通用语言能力的 head，因此论文进一步减去该 head 对正常词的影响，形成对比归因分数。
\(I_{h,\mathrm{hallucination}}\)：关掉 head‑h 之后，**幻觉词的概率下降了多少**。（对幻觉的贡献）
$$I_{h,non-hallucination}$$ 关掉头 h，**正常正确词**的概率下降多少（对正常描述的贡献）

$$
I_{h,\mathrm{contrast}}=I_{h,\mathrm{hallucination}}-I_{h,\mathrm{non-hallucination}}
$$
- 如果结果很大：关掉它，幻觉掉得多、正确词掉得少 → 这个头主要在催生幻觉，适合干预；
- 如果结果很小甚至负数：关掉它，正确词掉得更多 → 这个头主要负责正常表达，不能随便删。

## 四、本文具体怎么做？

1**推理时动态干预** :模型权重不变，每一步解码都要监控注意力、做条件处理。
每生成一个词的时候，先算一下：这个头花了多少注意力放在文本上（指令、已经生成的文字），加起来就是文本依赖分数 \(I_h^{\mathrm{text}}(t)\)。
- 如果这个分数没有超过阈值：正常运行，什么都不改；
- 如果文本注意力太高、超过阈值：这一步直接把这个头投向所有文本 token 的注意力清零，强制它不能过度依赖语言先验。

$$
I_h^{\mathrm{text}}(t)=\sum_{j\in\mathcal{T}}A_h(t,j),\qquad A_h^{\mathrm{text}}(t,\cdot)=0\ \ \text{if}\ \ I_h^{\mathrm{text}}(t)>\tau
$$
\(\mathcal T\)是文本 token 位置集合。
\(A_h(t,j)\)在 head‑h 下，生成第t个词时，对第j个 token 分配的注意力权重 
\(I_h^{\mathrm{text}}(t)\)**文本依赖分数**
条件触发：把该 head 对所有文本 token 的注意力权重全部置 0。

实验发现简单增加图像注意力不如降低文本注意力有效，因为文本表示空间包含一些视觉空间不能表达的方向。创新点是阻断少数异常 head 对语言先验的过度复制。


2 **训练微调方案**:直接修改模型权重，训练完之后推理不需要额外干预，直接跑原生生成即可。
训练版本 TF-HH 只更新 hallucination heads 和最终语言头。损失保留标准 next-token prediction，同时惩罚 hallucination heads 的文本注意力总量。

$$
\mathcal{L}=\sum_{t=1}^{T}\left[-\log P_M(y_t\mid v,x,y_{<t})+\lambda\sum_{h\in\mathcal{H}_{\mathrm{hall}}}\log A_h^{\mathrm{text}}(v,x,y_{<t})\right]
$$

1. 第一项：常规的下一个 token 预测损失，保证回答通顺、内容基本正确；
2. 第二项：正则惩罚项。幻觉头的文本注意力越大，这一项就越大，抬高整体损失。训练的时候模型就会主动压低这些头分配给文本的注意力，减少语言先验带来的幻觉。
> - v：图像的视觉特征- x：用户指令 / 提示文本
- \(\boldsymbol{A_h^{\mathrm{text}}}\)**幻觉头 h 的文本注意力总和**：该注意力头分配给全部文本 token 的注意力权重相加，取值范围 \(\boldsymbol{0 < A_h^{\mathrm{text}} < 1}\)。

## 五、小结与局限
论文先用消融和对比归因定位幻觉头，再分别用推理动态干预和定向微调两种方式缓解幻觉。

