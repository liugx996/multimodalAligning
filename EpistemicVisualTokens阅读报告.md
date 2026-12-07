# Epistemic Visual Tokens 阅读报告

**On Epistemic Uncertainty of Visual Tokens for Object Hallucinations in Large Vision Language Models**  

> **出处**：NeurIPS 2025  
> **论文**：<https://proceedings.neurips.cc/paper_files/paper/2025/hash/bd6673d95a2a994a5647dca1df91a000-Abstract-Conference.html>  
> **代码**：<https://github.com/joohoonlee/Epistemic>  

**核心概括：** 修改视觉编码器源头，用轻量 PGD 微小对抗扰动，代替开销巨大的 MC‑Dropout，计算每个视觉 token 的认知不确定性；推理阶段（无训练、不改 LLM、不用额外检测器），在视觉编码器内部注意力层衰减高不确定的不可靠 token，从视觉输入源头上缓解物体幻觉。

## 一、文章解决了什么下游任务？

任务是减少 LVLM 在图像描述和视觉问答中的物体幻觉。

## 二、传统做法都是怎么解决的？

1. **MC‑Dropout**：推理时不关闭 Dropout，同一张图多次跑模型，用输出特征的波动方差，衡量每个视觉 token 的认知不确定性。
2. **现有大部分抗幻觉方法**：只在后期的跨模态注意力、logits、文本输出上做修正，能缓解幻觉，但不会追溯视觉编码器，识别不出哪些图像块模型本身就识别不准。

本文用 PGD 小扰动当检测工具：稍微改动一点像素，特征就大变的图像块，就是模型拿不准、容易出幻觉的 token。


## 三、本文发现了什么此前解决不好的问题？

MC-dropout 可以估计视觉 token 的不确定性，但需要对同一张图进行大量随机前向传播，计算成本很高。
其他减幻觉方法大多直接修改 attention 或 logits，能够减少幻觉，却没有明确指出视觉编码器中的哪些 token 不可靠。

实验统计：高不确定性视觉 token 数量越多，CHAIR 指标越高，证明**视觉 token 不稳定程度和物体幻觉正相关**。

理论上，满足小扰动、局部光滑假设时，微小扰动下的 token 特征近似高斯分布。扰动前后的特征 L2 平方偏移越大，token 微分熵上界越高，即不确定性越高。

所以拿像素扰动造成的特征变化程度，**当作间接评判标准**，不用像 MC‑Dropout 那样反复跑很多遍模型。既能给每一个视觉 token 打出 “靠不靠谱” 的分数，还能直接找出哪些 token 本身不可信。

## 四、本文具体怎么做？

第一步是对视觉编码器做 PGD 攻击。找到对像素最敏感的图像区域。
PGD：迭代式给图片施加微小像素改动，每次都约束改动不能太大；
运行 PGD 得到扰动图片。找出：哪些图像块只要像素轻微变化，视觉编码器输出就会剧烈波动，用来评估 token 的不稳定程度。尽量拉大原图和扰动图的视觉特征差距。

$$
\hat{x}_{r+1}=\Pi_{\|\hat{x}-x\|_\infty\le k}\left(\hat{x}_r+\alpha\,\text{sign}\left(\nabla_{\hat{x}_r}\mathcal{L}\big(F(\hat{x}_r),F(x)\big)\right)\right)
$$

> **公式解读：** $$\(\Pi\)$$ （投影）：强制约束像素改动幅度，保证只是微小扰动； $$\(\alpha\)$$ 每轮改动的步长。
x：干净原图； $$\(\hat x_r\)$$ ：第r轮迭代的扰动图像；损失 $$\(\mathcal{L}\)$$ 目标：尽量放大扰动图与原图之间的视觉特征差异。

第二步：选取视觉编码器**第 2~5 层这类靠前早期层**。**逐层处理，每层内部再逐 token，对比原图与扰动图对应位置 token 的特征差异**。

$$
u^{l}=\left\|f_{\mathrm{attk}}^{l}-f_{\mathrm{orig}}^{l}\right\|_2,\qquad U=\frac{1}{j-i}\sum_{l=i}^{j-1}\frac{u^l-u_{\min}^{l}}{u_{\max}^{l}-u_{\min}^{l}}
$$

> **公式解读：** \(f_{\text{orig}}^l\)原图第l层特征，\(f_{\text{attk}}^l\)扰动图第l层特征；\(u^l\)代表**第l层里每个 token 的特征偏移**。各层先做 min‑max 归一化，再跨层求平均，得到 token 综合不确定性分数U，避免某一层的数值尺度主导最终结果。

第三步：把不确定性分数标准化，高于均值若干倍标准差的 token 标记为 0（不可信），剩下的标记为 1（可信），得到掩码M。

第四步：不会直接删掉 token，而是在编码器中间层的注意力输出上逐 token 乘掩码M。
       掩码为 0 的不可信 token，注意力分支的贡献被关掉；但残差通路还保留原有特征。
       
$$
\(\text{Attention}(Q,K,V,M)=\left[\text{Softmax}\left(\frac{QK^{\top}}{\sqrt{d'}}\right)V\right]\odot M\)
$$

> **公式解读：** 掩码M在 token 维度和注意力输出相乘。\(M_i=0\)时，该 token 的注意力分支输出被屏蔽，残差部分仍然保留信息。

## 五、小结与局限

公式主线是：PGD 找到敏感方向，表示偏移构成不确定性图 U，阈值化得到掩码 M，再在视觉 self-attention 中衰减不确定 token。因果链比单纯对比 logits 更明确：视觉表示不稳定 → 高不确定 token → 幻觉增加 → 屏蔽后幻觉下降。



## 六、与 SHIELD 等方法的合并改进思路

### 1. EVT + SHIELD：全局校正 → token 局部校正（视觉编码器输出后）

原版 SHIELD 用全局统一偏差向量校正所有 token，容易改动可靠信息。
利用 EVT 的不确定性分数 \(U_i\) 加权，偏差由高风险 token 主导；校正幅度随 \(U_i\) 变化：高不确定 token 改得多，可信 token 基本不动。

### 2. 动态门控代替固定修正强度

原版 SHIELD 固定力度修改 logits，容易误伤正常结果。
每一步解码，用跨模态注意力加权 \(U_i\) 算出当前风险；动态生成校正系数：风险高才开启去偏，风险低就不干预。

$$
\(\tilde{\ell}_t = \ell_t^{\text{clean}} + \alpha_t \left( \ell_t^{\text{debiased}} - \ell_t^{\text{bias}} \right)\)
$$
