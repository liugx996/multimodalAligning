# Self-Aug 阅读笔记
## （推理时依据文本决定图像增强方法CD 。动态做 token 截断）
**Self-Aug: Query and Entropy Adaptive Decoding for Large Vision-Language Models**  
（面向大视觉语言模型的查询与熵自适应解码）

> **出处**：ICLR 2026  
> **论文**：[OpenReview](https://openreview.net/forum?id=Z1zHgGGG3B) / [arXiv](https://arxiv.org/abs/2510.13315)  
> **代码**：[GitHub](https://github.com/eunwooim/selfaug)

**核心概括：** 视觉对比解码不是随便破坏一下图片就行。Self-Aug 先让 LVLM 根据问题，自己选择最能破坏当前问题语义的图像增强，再根据每一步输出分布决定保留多少候选token。前者解决“问题和增强不匹配”，后者解决“固定阈值看不出模型当前有多确定”。

## 一、文章解决了什么下游任务？

这是一个**推理时的解码过程免训练的 LVLM 幻觉缓解方法**，同时面向：

- 判别式任务：物体是否存在、视觉感知、多选视觉模式判断；
- 生成式任务：开放式图像描述、复杂视觉问答和多步推理。

## 二、此前方法哪里不够？

视觉对比解码（VCD）有两个问题：

1. **图像增强与问题无关。** 问颜色、位置、文字识别时，最有效的破坏方式并不一样。固定加噪声可能根本没有破坏问题真正依赖的视觉证据。
2. **词表截断与置信度无关。** 使用固定系数 β，仅依靠全局最大 token 概率计算截断阈值。模型很确定和很犹豫时都使用同一规则，低置信度状态下容易把正确 token 一起删掉。

VACoDe 虽然会自适应选增强，但要对每种增强分别前向计算，并只根据第一个生成 token 的 logits 差异做选择。第一个 token 不一定能代表整段开放式回答或多步推理。

## 三、本文的核心思路是什么？

Self‑Aug 包含输入、输出两层自适应：

1. **SAS（输入侧）**：根据用户查询挑选合适的图像增强，构造针对性对比图，放大当前问题的视觉差异。考察颜色 → 选【颜色反转】
2. **SAT（输出侧）**：依据每一步 logit 分布的熵动态调整词表截断阈值；模型自信则收紧候选集，模型犹豫则放宽候选集，避免固定阈值误删正确 token。

## 四、本文具体怎么做？

### 4.1 SAS：参考文本，在 6 种图像增强里，greedy decoding 选出 1 种，做图像变换得到对比图。

随机裁剪、随机遮挡、加噪声、颜色反转、水平翻转、垂直翻转

问题是“外套是什么颜色”，选颜色反转。

### 4.2 两组 logits 做对比

直接沿用 VCD 现成公式：

\(l_{\mathrm{CD}}=(1+\alpha)l-\alpha l'\)

### 4.3 SAT：哪些词能参加对比

APC：β 写死，只看最大概率。

$$
\mathcal V_{\mathrm{APC}}=
\{y_t\in\mathcal V\mid p(y_t)\geq\beta\max_{w\in\mathcal V}p(w)\}
$$

SAT：利用熵算出**每步变化的\(\beta_t^\mathrm{SAT}\)**。模型自信就卡严一点，拿不准就放宽。
不在候选集的 token 直接废掉，只有选出来的 token 才跑 VCD 相减公式。

$$
H_{\mathrm{decay}}(p)=
\sigma\!\left(-\gamma\sum_{i=0}^{|\mathcal V|-1}p_i\log_2p_i\right),\qquad \gamma<0
$$

$$
\beta_t^{\mathrm{SAT}}=H_{\mathrm{decay}}(\text{softmax}(l))
$$


$$
l_{\mathrm{CD}}(y_t)=
\begin{cases}
(1+\alpha)l(y_t)-\alpha l'(y_t), & y_t\in\mathcal V_{\mathrm{SAT}},\\
-\infty, & \text{其他。}
\end{cases}
$$


## 五、实验结果

相比 VCD、VACoDe 整体效果更好；强基座模型增益会变小。
SAT 可以拆出来给别的对比解码方法用，属于通用组件。
缺点：推理开销变大，速度下降；删掉推理理由可以提速。

## 六、小结与局限

①按问题选图像变换生成对比图；②用熵动态调整词表截断阈值。
局限：弱模型 SAS 容易出错；图像变换种类有限；依赖对比解码假设；推理成本高
