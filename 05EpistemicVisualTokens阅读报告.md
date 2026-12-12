# Epistemic Visual Tokens 阅读报告
## （PGD评估视觉token不确定性 视觉编码器端抑制高不确定视觉 token）
**On Epistemic Uncertainty of Visual Tokens for Object Hallucinations in Large Vision Language Models**  

> **出处**：NeurIPS 2025  
> **论文**：<https://proceedings.neurips.cc/paper_files/paper/2025/hash/bd6673d95a2a994a5647dca1df91a000-Abstract-Conference.html>  
> **代码**：<https://github.com/joohoonlee/Epistemic>  

**核心概括：** 在视觉编码器源头，借助轻量 PGD 微小扰动估算每个视觉 token 的认知不确定性；推理阶段不训练、不动 LLM，在编码器注意力层弱化高不确定 token，从视觉端抑制物体幻觉。

## 一、文章解决了什么下游任务？

任务是减少 LVLM 在图像描述和视觉问答中的物体幻觉。

## 二、传统做法都是怎么解决的？

1. **MC‑Dropout**：推理时不关闭 Dropout，同一张图多次跑模型，用输出特征的波动方差，衡量每个视觉 token 的认知不确定性。
2. **现有大部分抗幻觉方法**：只在后期的跨模态注意力、logits、文本输出上做修正，能缓解幻觉，但不会追溯视觉编码器，识别不出哪些图像块模型本身就识别不准。

本文用 PGD 小扰动当检测工具：稍微改动一点像素，特征就大变的图像块，就是模型拿不准、容易出幻觉的 token。

## 三、本文发现了什么此前解决不好的问题？

MC-Dropout 可估计视觉 token 不确定性，但多次前向开销大；其余多数方法在注意力或 logits 层面修正，无法定位编码器里不可靠的视觉 token。

实验证明**视觉 token 不稳定程度和物体幻觉正相关**。

所以拿像素扰动造成的特征变化程度，**当作间接评判标准**。给每个视觉 token 打分，定位不可靠 token

## 四、本文具体怎么做？

第一步是对视觉编码器做 PGD 攻击。定位不可靠 token
PGD：迭代式给图片施加微小像素改动，每次都约束改动不能太大；
运行 PGD 得到扰动图片。找出：哪些图像块只要像素轻微变化，视觉编码器输出就会剧烈波动，用来评估 token 的不稳定程度。尽量拉大原图和扰动图的视觉特征差距。

$$
\hat{x}_{r+1}=\Pi_{\|\hat{x}-x\|_\infty\le k}\left(\hat{x}_r+\alpha\,\text{sign}\left(\nabla_{\hat{x}_r}\mathcal{L}\big(F(\hat{x}_r),F(x)\big)\right)\right)
$$

第二步：选取视觉编码器**第 2~5 层这类靠前早期层**。**逐层、逐 token 对比原图与扰动图特征差异。**。

$$
u^{l}=\left\|f_{\mathrm{attk}}^{l}-f_{\mathrm{orig}}^{l}\right\|_2,\qquad U=\frac{1}{j-i}\sum_{l=i}^{j-1}\frac{u^l-u_{\min}^{l}}{u_{\max}^{l}-u_{\min}^{l}}
$$

得到每个视觉 token 的综合不确定性分数 U。

第三步：把不确定性分数标准化，标记为 0（不可信），剩下的标记为 1（可信），得到掩码M。

第四步：在编码器中间层的注意力输出上逐 token 乘掩码M。残差通路还保留原有特征。
       
$$
\(\text{Attention}(Q,K,V,M)=\left[\text{Softmax}\left(\frac{QK^{\top}}{\sqrt{d'}}\right)V\right]\odot M\)
$$

## 五、小结与局限

公式主线是：PGD 找到敏感方向，表示偏移构成不确定性图 U，阈值化得到掩码 M，再在视觉 self-attention 中衰减不确定 token。因果链比单纯对比 logits 更明确：视觉表示不稳定 → 高不确定 token → 幻觉增加 → 屏蔽后幻觉下降。


