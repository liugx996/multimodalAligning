# CausalMM 阅读报告
## （推理时用注意力分离视觉语言先验影响，相减衡量其致幻程度）
**Mitigating Modality Prior Induced Hallucinations in Multimodal Large Language Models via Deciphering Attention Causality**  
（通过注意力因果分析缓解模态先验诱发的幻觉）

> **出处**：ICLR 2025  
> **论文**：<https://proceedings.iclr.cc/paper_files/paper/2025/hash/86fe62e3b315d2578721562d9fd1a433-Abstract-Conference.html>  
> **代码**：<https://github.com/The-Martyr/CausalMM>  

**核心概括：** **从因果角度出发，把视觉、语言先验视作混杂干扰；构造注意力反事实干预，通过双模态因果差分修正解码 logits，推理阶段无需训练，专门缓解模态先验诱发的多模态幻觉。**

## 一、文章解决了什么下游任务？

多模态大模型的视觉问答 VQA、图像描述。先验引发的多模态幻觉。

## 二、传统做法都是怎么解决的？

以 VCD 为代表的对比解码方法，依靠原图‑噪声图两条分支的 logits 差值压制幻觉。

## 三、本文发现了什么此前解决不好的问题？

VCD 这类对比解码只能得到相关性，干扰混杂，无法区分因果。
视觉、语言先验属于混杂因子，会带来注意力与输出的虚假相关。
本文固定其余输入不变，对注意力做 do 反事实干预，用输出差分解耦注意力的真实因果效应。

$$
P_{\mathrm{effect},V}=\mathbb{E}\left[P(O\mid A_i,I,P_v)-P(O\mid \text{do}(A_i=a_i),I,P_v)\right]
$$

$$\(\operatorname{do}(\cdot)\)$$ ：强制将注意力置为失效的反事实状态，语言分支同理
   

## 四、本文具体怎么做？

第一步构造反事实 attention。论文尝试随机、均匀、反转和打乱四种状态。以反转方式为例： $$\(A_i\)$$ 为原始注意力权重， $$\(A_i'\)$$ 为反转后的反事实注意力

**第二步：多次前向推理，用因果差分修正Logit打分**
2. 同一模型执行 3 次前向：原生注意力得到原始logit\(\ell_k\)；分别替换视觉、语言反事实注意力，得到 $$\(\ell_{cf,V,k}\)、\(\ell_{cf,L,k}\)$$  。

$$
\(\tilde{\ell}_k=\ell_k+\gamma\left[(\ell_k-\ell_{cf,V,k})+(\ell_k-\ell_{cf,L,k})\right]\)> 
$$

> 在 logit 空间完成修正。
> - 真实：注意力失效后分数显著下降，差分大，加分；
> - 先验产生的幻觉：注意力失效分数几乎无变化，差分小，打分被抑制。


## 五、小结与局限

结：构建含视觉、语言先验的因果模型，构造反事实注意力，依据因果效应调整 logits 抑制幻觉。

局限：
1. 反事实注意力为人为设计，不存在标准无偏注意力；
2. 多次前向，推理开销更高；
3. 效果依赖因果假设的合理性。
