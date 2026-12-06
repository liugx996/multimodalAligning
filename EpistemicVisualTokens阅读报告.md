# Epistemic Visual Tokens 阅读报告

**On Epistemic Uncertainty of Visual Tokens for Object Hallucinations in Large Vision Language Models**  

> **出处**：NeurIPS 2025  
> **论文**：<https://proceedings.neurips.cc/paper_files/paper/2025/hash/bd6673d95a2a994a5647dca1df91a000-Abstract-Conference.html>  
> **代码**：<https://github.com/joohoonlee/Epistemic>  

**核心概括：** 物体幻觉根源是视觉编码器不稳定的视觉 token；借助微小对抗扰动的早层特征偏移估算 token 认知不确定性，在自注意力输出削弱高不确定 token。

## 一、文章解决了什么下游任务？

任务是减少 LVLM 在图像描述和视觉问答中的物体幻觉。
方法是训练免费的推理时视觉编码器干预，不更新 LLM，也不依赖额外检测器。
核心是视觉编码器一开始就把一部分不可靠视觉 token 传给了后续模块。

## 二、传统做法都是怎么解决的？

传统认知不确定性估计常使用 Monte Carlo dropout（推理阶段故意不关掉 Dropout）：每一次前向，随机关掉不一样的一批神经元。同一张图片，重复跑多次。并计算同一视觉 token 的表示方差。其问题是上千次前向传播，不适合作为日常推理模块。

已有 VLM 减幻觉方法更多在语言模型 logits、跨模态注意力或输出文本上操作，没有直接回答视觉编码器中的哪些 token 不可靠。
**本文将对抗攻击改造成诊断工具**：越容易被微小扰动改变的 token，越可能具有高认知不确定性。

## 三、本文发现了什么此前解决不好的问题？

论文首先做统计验证说明视觉 token 不确定性是和物体幻觉强度直接相关。

**证明：** 更关键的理论观察是：在小扰动和局部光滑条件下，在原图附近施加各种微小扰动，得到一堆对应的 token 特征近似服从正态分布；干净图的 token 特征 和 扰动后图的 token 特征之间的距离（L2 平方距离）越大，该 token 表示的微分熵上界越高。==>特征偏移越大，不确定性越高

**因此可以用一次定向的 PGD 攻击近似昂贵的 MC-dropout 不确定性。**

$$
\overline{H}(Z_i^{(t)})\ \uparrow\quad\text{as}\quad \mathbb{E}_{\epsilon}\!\left[\left\|Z_i^{(t)}-z_i^{(t)}\right\|_2^2\right]\ \uparrow
$$
> 随着右「扰动带来的特征平方偏移的平均值」增大，该 左token 特征微分熵的上界同步增大。

## 四、本文具体怎么做？

第一步是对视觉编码器做 PGD 攻击。目标是在像素扰动受限的条件下，最大化干净图像与扰动图像的视觉特征差异。

$$
\hat{x}_{r+1}=\Pi_{\|\hat{x}-x\|_\infty\le k}\!\left(\hat{x}_r+\alpha\,\operatorname{sign}\!\left(\nabla_{\hat{x}_r}\mathcal{L}\big(F(\hat{x}_r),F(x)\big)\right)\right)
$$

> **公式解读：** Π 把新图像投影回半径 k 的扰动集合，保证攻击仍是小扰动；α 是步长。
> 这样得到的是视觉编码器最敏感的方向。$$x$$ 干净原始图像 $$\hat x_r$$ 第 r 轮迭代的扰动图像 $$\mathcal{L}\big(F(\hat x_r),F(x)\big)$$ **自定义损失函数**目标：最大化「扰动图特征$$F(\hat x_r)$$」与「原图特征$$F(x)$$」之间的差距；

第二步是在若干早层（编码器前面几层）逐 token 比较原图和扰动图。早层仍较符合局部小扰动假设；若直接使用后层，难以解释为局部不确定性。

$$
u^{l}=\left\|f_{\mathrm{attk}}^{l}-f_{\mathrm{orig}}^{l}\right\|_2,\qquad U=\frac{1}{j-i}\sum_{l=i}^{j-1}\frac{u^l-u_{\min}^{l}}{u_{\max}^{l}-u_{\min}^{l}}
$$

> **公式解读：** \(f_{\mathrm{orig}}^l\)：原图 $$\ x$$在第 l 层的特征；\(f_{\mathrm{attk}}^l\)：扰动图 $$\hat x_r$$在第 l 层的特征 。$$u$$ 的每个位置对应一个视觉 token 的偏移量（差距多大）；$$U$$ 先对各层做 min-max 归一化，再跨层平均，避免某一层数值尺度独占结果。 U 就是这个 token 在这一组早层上，综合的扰动响应分数

第三步把连续不确定性图标准化并阈值化。论文把高于均值若干标准差的 token 标成 0，表示不可信；其余 token 标成 1。

$$
M=1-\frac{1}{2}\left[\operatorname{sign}\!\left(\frac{U-\mu_U}{\sigma_U}-\sigma_{\mathrm{th}}\right)+1\right],\qquad M\in\{0,1\}^{N}
$$

> **公式解读：** 当标准化不确定性超过阈值时，sign 项为 1，最终 M=0；否则 M=1。σ_th 决定屏蔽强度。\(\mu_U\)全部 token 的 U 的平均值\(\sigma_U\)全部 token 的 U 的标准差\(\sigma_\mathrm{th}\)阈值超参

第四步不删除输入 token，而是在视觉编码器中间层的 attention 输出上做 token-wise masking。残差连接仍保留原始表示，因此这是衰减不可靠增量，而不是彻底丢弃区域。

$$
\operatorname{Attention}(Q,K,V,M)=\left[\operatorname{Softmax}\!\left(\frac{QK^{\top}}{\sqrt{d'}}\right)V\right]\odot M
$$

> **公式解读：** M 在 token 维度乘到 attention 输出上。M_i=0 的不确定 token 无法通过该注意力分支继续放大，但残差仍可保留必要信息。

## 五、小结与局限

公式主线是：PGD 找到敏感方向，表示偏移构成不确定性图 U，阈值化得到掩码 M，再在视觉 self-attention 中衰减不确定 token。因果链比单纯对比 logits 更明确：视觉表示不稳定 → 高不确定 token → 幻觉增加 → 屏蔽后幻觉下降。



## 六、与 SHIELD 等方法的合并改进思路

### 1. Epistemic Visual Tokens + SHIELD：全局分析改为局部（**视觉编码器输出之后**）

原版 SHIELD 是把所有视觉 token 的偏移放一起平均，得到一个全局偏差向量，不分 token 是否可靠，统一校正，容易把本来准确的视觉信息改坏。

用 EVT 先算出每个视觉 token 的不确定性分数 \(U_i\)：\(U_i\) 越大，这个 token 越不稳定、越容易产生幻觉。
拿 \(U_i\) 做权重，对扰动偏移 \(z_i^{\mathrm{adv}}-z_i^{\mathrm{clean}}\) 加权求和，得到新的偏差方向 \(b_U\)。这样算出来的偏差，主要由高风险 token 主导，不再被稳定 token 稀释。

校正的时候，每个 token 的修正幅度再乘上自己的不确定性 \(U_i\)：
\(\tilde z_i=z_i-\lambda U_i b_U\)
高不确定的 token 修正力度大；可靠的 token，\(U_i\) 很小，几乎不改动

### 2. 使用动态门控替代固定强度修正（对比解码）

普通 SHIELD 用固定强度做 logits 校正，不管模型当下在关注哪里，都统一加修正，容易把正常生成改出错。

我们提前用 EVT 拿到每个视觉 token 的不确定性 \(U_i\)。在**每生成一个文本词的时候**，取出这个词对应的跨模态注意力权重 \(A_{t,i}\)，算出风险得分：
\(r_t=\sum_i A_{t,i}U_i\)，代表模型这一步有多依赖不稳定的视觉 token。

再用 sigmoid 函数把风险转换成动态校正系数 \(\alpha_t\)：风险越高，\(\alpha_t\) 越大；风险很低时，\(\alpha_t\) 趋近于 0。

最后修正预测分数：

$$\tilde{\ell}_t = \ell_t^{\text{clean}} + \alpha_t \left( \ell_t^{\text{debiased}} - \ell_t^{\text{bias}} \right)$$

模型盯着可靠区域生成，就基本不改动原始 logits；只有模型在依靠高不确定视觉区域时，才开启 SHIELD 的去偏校正，防止过度干预破坏正确的视觉描述。
