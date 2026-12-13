# PAVE 阅读笔记

**PAVE: Prefill-Conditioned Activation Editing for Hallucination Mitigation in LVLMs**

> 会议：NeurIPS 2026  
> 论文：[OpenReview](https://openreview.net/forum?id=hiYMBdcGSJ)
 Code will be released.
> 
**核心概括：PAVE 冻结模型，利用 prefill 激活构造图像专属证据子空间，逐生成步动态增强视觉证据、压制表征漂移，缓解语言先验引发的幻觉。**

## 一、文章解决了什么问题？

LVLM 在长文本生成过程中，视觉证据会逐渐衰减，语言先验开始主导后续 token，最终补出图中不存在但“很符合常识”的物体。
PAVE 研究如何在不训练、不改模型权重、不修改最终 logits 的情况下，直接编辑中间层 hidden state。

## 二、此前方法哪里不够？

- 对比解码通常需要额外前向，并且直到 logits 层才纠错。
- 固定 activation steering 对所有输入使用同一方向，无法判断真实还是幻觉。同一段回答的不同 token 风险不同：实体词可能需要强干预，功能词并不需要。

因此，PAVE 同时实现了 **图像自适应** 和 **生成步自适应**。

## 三、本文具体怎么做？

### 3.1 离线计算出两个低秩先验 代表一般规律

作者仅用约 100 个 MSCOCO 图文样本，在一个**中后某一层（steering layer 干预层）**收集 hidden state，并通过 SVD 得到：

-E：**通用图像信号模板**（从很多图片统计出来，图像一般会在模型里面产生什么样信号）同一张图上【忠实回答】和【幻觉回答】的激活之差，用来捕捉幻觉对应的表征偏移
-H：**通用幻觉跑偏模板**（从很多图片统计出来，模型产生幻觉的时候，信号会往哪边歪）同样文字下，【真实图像】和【空白图】的激活之差，用来捕捉图像自带的视觉证据。

是保存**一组基向量**组成的低秩子空间。

### 3.2 用 prefill 实时信息更新证据空间，给幻觉空间 “去重叠”

用 prefill 视觉激活，按 prompt 相关性加权得到图像专属视觉基 \(V(x,q)\)，把它和提前离线得到的证据子空间基 E 拼在一起，再正交化，得到适配当前样本的证据空间 $$\(\widetilde E\)$$ 。

$$\(\widetilde E=\text{orth}([E;V(x,q)]).\)$$

原始H与真实证据存在重叠，直接压制会误伤图像真实信息。 利用 $$\(I-P_{\widetilde E}\)$$ 剔除幻觉方向中落在证据空间内的分量，再正交化得到 $$\(\widetilde H\)$$


$$
\(\widetilde H=\text{orth}\big((I-P_{\widetilde E})H\big).\)
$$

$$\(\widetilde H\)$$ 仅保留纯幻觉漂移；**先构造 $$\(\widetilde E\)$$ ，再处理 $$\(\widetilde H\)$$ **，压制幻觉时不会抹除本图真实视觉证据。


### 3.3 每个生成步分别决定干预强度

对当前 hidden state (h_t)，分别测量它在证据空间和幻觉空间中的投影能量：

$$
\[
\rho_E(h_t)=\frac{\|P_{\widetilde E}h_t\|}{\|h_t\|},\qquad
\rho_H(h_t)=\frac{\|P_{\widetilde H}h_t\|}{\|h_t\|}.
\]
$$

编辑形式可概括为：

$$
\[
h'_t=h_t+g_E(t)P_{\widetilde E}h_t-g_H(t)P_{\widetilde H}h_t.
\]
$$

 $$\(P_{\widetilde E}h_t\)$$ 是激活里属于视觉证据的部分； $$\(P_{\widetilde H}h_t\)$$ 是激活里属于幻觉漂移的部分。
视觉证据不足时增大 $$(g_E)$$ ，幻觉漂移升高时增大 $$(g_H)$$ 。每一个新 token动态调整干预力度。



## 六、小结与局限

PAVE 的整套思路：离线先验子空间 + prefill 实时信息适配单张图 + 每个生成 token 动态调干预强度。
局限：要拿到模型内部隐藏状态（白盒）；离线先验来自 COCO，存在域偏差；用来加权的 prompt 相关性权重，本身会被带错误预设的提问带偏。
它只能间接缓解 Query 诱导幻觉。可以把图像基拆成纯图像证据、被 Query 影响后的证据两部分，对比同图不同提问下子空间的变化；当提问预设把表征往错误方向拉动时，针对性削弱这部分 Query 带来的分量，而不是统一增强全部视觉空间。
