# PAVE 阅读笔记
## (离线先验子空间 + prefill 单图适配 + 逐 token 动态干预)
**PAVE: Prefill-Conditioned Activation Editing for Hallucination Mitigation in LVLMs**

> 会议：NeurIPS 2026  
> 论文：[OpenReview](https://openreview.net/forum?id=hiYMBdcGSJ)
 Code will be released.
> 
**核心概括：PAVE 在推理，利用 prefill 激活构造图像专属证据子空间，通过 activation steering 修改隐藏状态，逐生成步动态增强视觉证据、压制表征漂移，缓解语言先验引发的幻觉。**

## 一、文章解决了什么下游任务？

多模态大模型图文问答、图像描述等生成任务，缓解视觉语言模型的幻觉问题。

LVLM 在长文本生成过程中，视觉证据会逐渐衰减，语言先验开始主导后续 token，最终补出图中不存在但“很符合常识”的物体。
PAVE直接编辑中间层 hidden state。

## 二、此前方法哪里不够？

- 对比解码通常需要额外前向，并且直到 logits 层才纠错。
- 固定 activation steering 对所有输入使用同一方向，无法判断真实还是幻觉。同一段回答的不同 token 风险不同：实体词可能需要强干预，功能词并不需要。

因此，PAVE 同时实现了 **图像自适应** 和 **生成步自适应**。

## 三、本文具体怎么做？

### 3.1 离线计算出两个低秩先验 代表一般规律

作者仅用约 100 个 MSCOCO 图文样本，在一个**中后某一层（steering layer 干预层）**收集 hidden state，并通过 SVD （奇异值分解）得到：

-E：**通用图像信号模板**（从很多图片统计出来，图像一般会在模型里面产生什么样信号）同一张图上【忠实回答】和【幻觉回答】的激活之差，用来捕捉幻觉对应的表征偏移
-H：**通用幻觉跑偏模板**（从很多图片统计出来，模型产生幻觉的时候，信号会往哪边歪）同样文字下，【真实图像】和【空白图】的激活之差，用来捕捉图像自带的视觉证据。
（空白图 + prompt：模型只靠语言常识去回答）
（真实图 + 同一个 prompt：模型 = 语言先验 + 图像视觉证据）

是保存**一组基向量**组成的低秩子空间

### 3.2 用 prefill 实时信息更新证据空间，给幻觉空间 “去重叠”

用 prefill 视觉激活，按 prompt 相关性加权得到图像专属视觉基 (V(x,q))，把它和提前离线得到的证据子空间基 E 拼在一起，再正交化，得到适配当前样本的证据空间 $$\(\widetilde E\)$$ 。

$$
\(\widetilde E=\text{orth}([E;V(x,q)]).\)
$$

原始H与真实证据存在重叠，直接压制会误伤图像真实信息。 利用 $$\(I-P_{\widetilde E}\)$$ 剔除幻觉方向中落在证据空间内的分量，再正交化得到 $$\(\widetilde H\)$$


$$
\(\widetilde H=\text{orth}\big((I-P_{\widetilde E})H\big).\)
$$

$$\(\widetilde H\)$$ 仅保留纯幻觉漂移；**先构造 $$\(\widetilde E\)$$ ，再处理 $$\(\widetilde H\)$$ **，压制幻觉时不会抹除本图真实视觉证据。

-  $$\(\widetilde E\)$$ ：当前样本专属证据空间（看图正确方向）
-  $$\(\widetilde H\)$$ ：提纯后的纯幻觉漂移空间（脑补跑偏方向）


### 3.3 每个生成步分别决定干预强度

对当前 hidden state (h_t)，分别测量它在证据空间和幻觉空间中的投影能量：

$$
\[
\rho_E(h_t)=\frac{\|P_{\widetilde E}h_t\|}{\|h_t\|},\qquad
\rho_H(h_t)=\frac{\|P_{\widetilde H}h_t\|}{\|h_t\|}.
\]
$$

依据占比动态确定增益 $$\(g_E(t),g_H(t)\)$$ 通过激活编辑增强证据分量、减去幻觉漂移分量，实现逐 token 自适应 steering。

$$
\[
h'_t=h_t+g_E(t)P_{\widetilde E}h_t-g_H(t)P_{\widetilde H}h_t.
\]
$$

 $$\(P_{\widetilde E}h_t\)$$ 是激活里属于视觉证据的部分； $$\(P_{\widetilde H}h_t\)$$ 是激活里属于幻觉漂移的部分。
视觉证据不足时增大 $$(g_E)$$ ，幻觉漂移升高时增大 $$(g_H)$$ 。每一个新 token动态调整干预力度。



## 六、小结与局限

PAVE：离线先验子空间 + prefill 单图适配 + 逐 token 动态干预。
局限：白盒依赖；COCO 离线先验存在域偏差；prompt 权重易被错误提问带偏，仅能间接缓解查询诱导幻觉。
