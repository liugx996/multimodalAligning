# System-Mediated Attention Imbalances 阅读报告
## （把token分成system图像问题三种，推理修改解码器注意力权重）
**System-Mediated Attention Imbalances Make Vision-Language Models Say Yes**  
（系统提示介导的注意力失衡使视觉语言模型倾向回答“Yes”）

> **出处**：Findings of ACL 2026  
> **论文**：<https://aclanthology.org/2026.findings-acl.1940/>  
> **代码**：<https://github.com/anisha0325/vlm-hallucination-yes-bias>  

**核心概括：** 研究 VQA 中的 yes‑bias，即模型不顾图文事实，倾向无脑输出 “Yes”。问题并非仅源于图像注意力不足：解码器高层大量注意力被`<BOS>`、系统提示等 system token 占用，挤压图像与用户问题的注意力。将冗余的 system 注意力按比例重分配给图像和问题，可有效抑制 yes‑bias，该方法更适配细粒度图文判别任务。

## 一、文章解决了什么下游任务？

解决 Yes/No 形式 VQA 中的单 token 幻觉：**yes-bias**。

并非长文本描述类幻觉。

## 二、传统做法有什么不足？

已有方法大多采用 **image-centric hypothesis（图像中心假设）**：认为幻觉主要因为图像 attention 不足，因此直接提高图像 token 的权重。

两个问题：

1. attention 是归一化分配的，提高图像权重必然会减少其他模态权重，性能提升不一定能证明“只缺图像 attention”；
2. 模型输入不仅包含图像和用户问题，还有 `<BOS>`、固定模板、system message 等 system tokens。它们可能形成 attention sink，占据大量权重，但过去常被忽略或和普通文本混在一起。

传统图像‑文本二划分，本文将 token 划分为 system token、图像 token、用户问题 token 三类

## 三、本文发现

1. yes‑bias 发生在解码器高层
2. 清除 system 注意力必须配合权重重分配
3. 提升问题注意力有时比提升图像更重要
4. 干预仅适配细粒度判别任务

## 四、本文具体怎么做？

### 第一步：把输入划分成三种模态

- **System**：`<BOS>`、system message、固定输入模板等；
- **Image**：视觉编码器产生并映射到 LLM 空间的图像 tokens；
- **Text**：用户实际提出的 VQA 问题。

把 system 模板与用户问题做拆分。如果合并统计，无实际语义的模板会占用绝大部分 “文本注意力”，从整体数值看文本注意力充足，但用户问题实际分配到的注意力很少，造成错误分析

### 第二步：统计三模态注意力总预算

对干预层，分别统计 system、image、text 三类模态的注意力总和 \(\alpha_m\)，即把同一模态下所有 token 的 post‑softmax 注意力权重累加，得到每个模态整体占有的注意力资源。

$$
\(\alpha_m=\sum_{i\in m}A_i,\quad m\in\{\mathrm{system},\mathrm{image},\mathrm{text}\}\)
$$

### 第三步：清空指定模态注意力（system  零消融）

这一步相当于先把 system token 获得的 attention 全部取出来。

### 第四步：将释放的注意力按原有比例分给其余模态（2：1：3==>4:2:0）

把清空 system 后腾出来的注意力，按照**image 和 text 原本的占比**，分摊给这两个模态。

$$
\(\alpha'_r
=\alpha_r+\alpha_s \cdot
\frac{\alpha_r}{\sum_{r'\in R}\alpha_{r'}}\)
$$

比例重分配。

### 第五步：对照实验

做了几组对照转移实验来验证猜想。
结果发现：不是把注意力多加给图像就最好，**核心是要把 system 多余的注意力挪走**。

## 五、减少 Yes-bias原因

system token 一直占用大量注意力，会让图像和问题的信息被揉成粗略的整体特征。这种粗特征适合分辨大体场景，很难判断细节，模型就容易直接答 “Yes”。

把 system 的注意力分给图像和问题之后，高层能拿到更多细节信息。实验上可以看到，图像和文本特征的相似度下降，说明两者不会过早融合成粗糙表征，各自保留更多细节。

## 六、实验结果说明了什么？

在 HallusionBench、Winoground 等多个细粒度评测集上，高层 system 注意力重分配效果优于单纯增强图像注意力；
但它不是万能的：在 MME 这类粗粒度任务上效果变差，POPE 也只有对抗样本能受益。
说明该方法只适合需要精细比对图文、容易被语言先验带偏的场景。

## 七、小结与局限

Yes‑bias 不只是图像注意力不够。解码器高层的 system token 抢占注意力，让模型既看不清图像细节，也读不仔细问题；把这部分注意力还给图像和用户问题，效果比单纯拉高图像注意力更好。
⚠️区分：本文是 system 模板挤占资源，不是用户提问自带错误内容误导视觉判断。

局限：

2. 只研究 Yes/No 单 token 输出，不能直接说明长文本生成中的物体幻觉；
3. 以 8 层为一组干预，没有精确定位到具体 layer/head；
4. 主实验采用完全清零并全部重分配，没有系统研究更温和的动态比例；
5. 对粗粒度任务可能有害，不能无条件用于所有 VQA 样本；

