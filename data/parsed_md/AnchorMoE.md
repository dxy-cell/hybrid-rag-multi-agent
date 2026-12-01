## AnchorMoE: Interpretable Time Series Classification via Anchor-Routed MoE

Tao Xie

Guangdong University of Technology

Guangzhou, China

3123001085@mail2.gdut.edu.cn

Mengke Li Shenzhen University Shenzhen, China mengkeli@szu.edu.cn Zexi Tan

Guangdong University of Technology Guangzhou, China

3123004194@mail2.gdut.edu.cn

## Yiqun Zhang ∗

Guangdong University of Technology Guangzhou, China yqzhang@gdut.edu.cn

## Cuie Yang

Northeastern University Shenyang, China yangcuie@mail.neu.edu.cn Haoyi Xiao

Guangdong University of Technology

Guangzhou, China

3124004599@mail2.gdut.edu.cn

Yang Lu Xiamen University Xiamen, China luyang@xmu.edu.cn

Yiu-ming Cheung Hong Kong Baptist University Hong Kong SAR, China ymc@comp.hkbu.edu.hk

## Keywords

Multivariate Time Series Classification, Interpretable Machine Learning, Self-Explaining Models, Mixture of Experts

## ACM Reference Format:

Tao Xie, Zexi Tan, Haoyi Xiao, Mengke Li, Yiqun Zhang, Yang Lu, Cuie Yang, and Yiu-ming Cheung. 2026. AnchorMoE: Interpretable Time Series Classification via Anchor-Routed MoE. In Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD '26), August 09-13, 2026, Jeju Island, Republic of Korea. ACM, New York, NY, USA, 12 pages. https://doi.org/10.1145/3770855.3817786

## Resource Availability:

The source code of this paper has been made publicly available at https://doi. org/10.5281/zenodo.20449598 (GitHub: https://github.com/kuxit/AnchorMoE).

## 1 Introduction

Multivariate Time Series (MTS) capture complex, co-evolving measurements pervasive in domains like network security, industrial monitoring [23, 24], and clinical care [44, 50]. In these high-stakes applications, MTS Classification (MTSC) is crucial for state identification, such as detecting equipment failure or predicting patient deterioration. Because these predictions dictate critical interventions, accuracy must be accompanied by transparency, thus the specific temporal segments driving the model's decision should be isolated. However, localizing this evidence is fundamentally challenging. In real-world MTS, class-discriminative signals are typically sparse, localized within brief temporal windows, and restricted to a subset of variables, while the remainder of the sequence constitutes uninformative background. Furthermore, this evidence is highly heterogeneous, comprising distinct patterns across different variables, timeframes, and frequency domains [55] that jointly determine the class label. This structural sparsity and diversity are well-documented in the literature [5, 43], and the multivariate nature of the data further exacerbates the difficulty by distributing the signal unevenly across spatial and temporal dimensions [10, 19].

## Abstract

Multivariate time series classification (MTSC) is pivotal in highstakes domains, such as clinical diagnosis and industrial fault detection, where safe deployment necessitates transparent decisionmaking. However, isolating the temporal segments that drive model predictions is challenging because discriminative signals in realworld time series are typically sparse, heterogeneous, and heavily obscured by background noise. This paper, therefore, proposes AnchorMoE, an interpretable-by-construction classification framework. Built upon a Mixture-of-Experts (MoE) architecture, AnchorMoE encodes multi-view representations of local patches and routes them to specialized experts, ensuring that the final prediction is formulated as an exact additive decomposition over the input segments, facilitating ante-hoc transparency rather than relying on post-hoc estimations. To maintain the reliability of this decomposition under sparse signal distributions, we introduce a geometric orthogonality constraint that penalizes representational redundancy, compelling distinct experts to specialize in heterogeneous predictive patterns. Furthermore, an uncertainty-aware reliability gate is designed to dynamically calibrate the contribution of each segment, effectively suppressing residual background noise. Extensive experiments on real-world and synthetic benchmarks demonstrate that AnchorMoE achieves highly competitive classification performance while faithfully grounding its decisions in the raw time series.

## CCS Concepts

· Information systems → Data mining; · Computing methodologies → Machine learning.

∗ Corresponding author.

<!-- image -->

This work is licensed under a Creative Commons Attribution 4.0 International License. KDD '26, Jeju Island, Republic of Korea © 2026 Copyright held by the owner/author(s). ACM ISBN 979-8-4007-2259-2/2026/08 https://doi.org/10.1145/3770855.3817786

Figure 1: Standard MoE (left) vs. AnchorMoE (right). Conventional MoE enforces uniform routing, causing experts to learn redundant representations and absorb background noise from sparse MTSC signals. To resolve this, AnchorMoE employs orthogonal posterior anchors for distinct expert specialization, while an uncertainty-aware reliability gate dynamically suppresses uninformative segments, ensuring highly localized and faithful attribution.

<!-- image -->

To address this, the prevailing paradigm relies on post-hoc attribution, which estimates the contribution of input regions after prediction. Existing techniques span multiple families, including gradient-based methods (e.g., Integrated Gradients [42] and DeepLIFT [39]), perturbation-based masking (e.g., DynaMask [7] and FIT [45]), surrogate self-explainers (e.g., TimeX [32]), and the heuristic interpretation of attention weights. However, each approach presents specific vulnerabilities: gradients suffer from saturation [42], perturbations often push inputs off the data manifold, surrogates lack guaranteed fidelity to the target model, and attention weights reflect information routing rather than causal feature importance [21]. More fundamentally, these methods share a structural limitation, i.e., the explanation process is decoupled from the predictive computation. Accordingly, since attribution and decisionmaking are driven separately, the faithfulness of the explanation requires external verification, which itself may be unreliable [1, 46]. Given the sparse and scattered nature of the signal, the abovementioned post-hoc methods can easily assign high attribution to correlated background noise, with no architectural safeguard to prevent the mis-attribution.

A promising alternative is to construct models that are interpretable by design, often referred to as ante-hoc or interpretable-byconstruction architectures [11, 34]. The most transparent structure for such models is additive, where the final prediction is formulated as an explicit sum of contributions from individual input segments, allowing direct inspection of each segment's role. The Mixture-ofExperts (MoE) routing [37] naturally facilitates this decomposition. By employing a gating function to dispatch segments to specialized experts, the network constrains each segment to contribute solely through its assigned expert, rendering the prediction an exact summation of per-segment terms. Consequently, classification and explanation unify into a single process, facilitating a faithful decomposition without relying on external attributors.

Such architectural faithfulness, however, solely ensures that the explanation reflects internal computational logic, and does not guarantee that the model relies on genuinely discriminative segments. That is, a faithful but poorly grounded model will accurately report its reliance on background noise, which is still incompetent in interpreting accurate MTSC. In other words, standard routing mechanisms fail to resolve the key problem because conventional MoE architectures drive expert specialization through load-balancing objectives that enforce uniform utilization [13, 22, 37]. This is structurally misaligned with MTSC, as distributing predominantly uninformative sequence data evenly across experts compels them to absorb background noise rather than isolating distinct and predictive patterns. Consequently, experts learn overlapping representations, allowing uninformative background noise to enter the additive composition as genuine evidence, ultimately yielding diffuse and unreliable attributions (Figure 1, left).

This paper, therefore, proposes AnchorMoE, an ante-hoc interpretable classification framework. Within this framework, each multivariate patch is first enriched into a comprehensive evidence unit integrating temporal, spectral, and contextual representations. These units are then routed to specialized experts, formulating the final prediction as a transparent, inspectable sum of per-patch contributions. To ensure this decomposition remains reliable under signal pattern heterogeneity, we extract a posterior anchor characterizing the evidence processed by each expert. By enforcing mutual orthogonality among these anchors, distinct experts are compelled to specialize in heterogeneous patterns, preventing representational smoothing. Furthermore, to prevent uninformative background segments from artificially inflating the sum, each segment's contribution is dynamically scaled via an uncertainty-aware reliability gate prior to composition. Extensive evaluations across real-world and synthetic benchmarks demonstrate that AnchorMoE is extremely competitive in classification performance against strong baselines, while explicitly grounding its decisions in the raw data (Figure 1, right). The main contributions are:

- To overcome the inherent unreliability of decoupled posthoc explanations in MTSC, we formulate the MTSC problem as an interpretable-by-design expert-routing problem. This ensures attribution as an exact, additive decomposition of the decision process rather than a post-hoc approximation.
- AnchorMoE is introduced with orthogonal posterior anchors and uncertainty-aware reliability gate to prevent the additive decomposition from being corrupted by sparse signals and background noise. Such design structurally compels experts to specialize in heterogeneous predictive patterns and dynamically suppress uninformative segments.
- Rigorous evaluation of AnchorMoE is designed to demonstrate that strict ante-hoc transparency does not necessitate a compromise in predictive performance. To substantiate this, datasets are constructed with controlled distractors to confirm that AnchorMoE rivals state-of-the-art classifiers in accuracy while yielding uniquely faithful decompositions.

## 2 Related Work

This section reviews related work in three key areas: post-hoc explanation, interpretable time series models, and MoE architectures.

## 2.1 Post-hoc Explanation

Post-hoc explanation methods seek to interpret trained models by attributing predictions to salient input features. These approaches can be broadly categorized by their underlying mechanisms. Gradientbased techniques (e.g., Grad-CAM [36], Integrated Gradients [42], DeepLIFT [39]) quantify feature relevance by backpropagating prediction signals through the network. Perturbation-based methods instead estimate importance by measuring output variations under input alterations, including model-agnostic frameworks (e.g., LIME [33], SHAP [27]) and time-series-specific masking strategies (e.g., DynaMask [7], FIT [45]). Other methods train surrogate models (e.g., TimeX [32]) or extract attention weights as attributions, although the theoretical validity of attention-based attribution remains contested [21]. The aforementioned methods decouple explanation generation from the underlying predictive computation, necessitating unreliable external faithfulness validation [1, 46]. This limitation has motivated a transition toward interpretable-byconstruction models [11, 34], where explanatory mechanisms are embedded directly into the forward inference process.

## 2.2 Interpretable Time Series Models

Inherently interpretable time series models originated with shapelets [16, 51], which provide explanatory signals by aligning discriminative subsequences with inputs. Parallel research characterizes classes using learned prototypes [3, 28], a paradigm later adapted to time series [15]. Recent architectures focus on the contributions of local temporal units. Specifically, SoftShape [26] routes learned soft shapelets along class-specific paths. Concurrently, InterpGN [48] uses a gating mechanism to integrate an interpretable shapelet branch with a deep representation model. Beyond the above advances, other frameworks achieve local interpretability by attending to critical variables and temporal intervals [19] or by using masking-guided attention to isolate salient features [54]. Nevertheless, extending these inherently interpretable designs to multivariate settings remains underexplored.

## 2.3 Mixture-of-Experts

Routing local representations to specialized computational units is the foundational mechanism of MoE architectures [13, 37, 57]. A primary challenge in scaling these models is the frequent failure of experts to achieve intended specialization, which often culminates in representation collapse [6]. Recent work mitigates this degradation by enforcing orthogonality constraints across expert modules, either within low-rank adapters [14] or across heterogeneous objectives in multi-task learning [17]. In the time series domain, MoE architectures are predominantly deployed for forecasting. Largescale approaches, such as Time-MoE [38] and Moirai-MoE [25], integrate sparse experts into foundation models to handle scale. Conversely, smaller-scale frameworks like MoLE [30] and FMoE [4] employ lightweight linear and frequency-guided experts, respectively. The most closely related work [20] attains inspectability by exposing explicit expert assignments. However, its reliance on standard expert networks limits its capacity to capture the complex inter-variable dependencies and spatiotemporal heterogeneity essential to MTSC, the focus of this work.

## 3 Proposed Method

This section first formulates the problem, and then presents the three components of AnchorMoE: Multi-View Representation Embedding (MVRE) encodes each patch, Diversified Posterior-Anchor Routing (DPAR) specializes the experts, and Reliability-Gated Composition (RGC) calibrates each contribution, which are finally combined into an additive prediction. The overall architecture is summarized in Figure 2.

## 3.1 Problem Formulation

Consider a multivariate time series sample 𝑿 ∈ R D×T , where D and T denote the numbers of variables and time steps. The corresponding label 𝑦 resides in an nc-class label space. MTSC learns a classifier mapping 𝑿 to a logit vector 𝒖 ∈ R nc , with the predicted class ˆ 𝑦 = argmax c 𝑢c. For interpretable MTSC, prediction accuracy alone is insufficient. Each class logit should be admitted with a patch-level decomposition to ensure that local terms supporting ˆ 𝑦 are directly inspectable.

To define these local units, 𝑿 is divided along the time axis into P multivariate patches. Given patch length L and stride s, the p-th patch is 𝒙p ∈ R D×L . A binary validity mask 𝑚p tracks observed time steps, excluding padded windows from routing and composition. The patch set of 𝑿 is denoted by:

<!-- formula-not-decoded -->

AnchorMoE requires each class logit to be decomposed over valid patches. In particular, the target form is:

<!-- formula-not-decoded -->

where 𝐴p,c denotes the contribution of the p-th patch to the c-th class, with 𝐴p,c = 0 if 𝑚p = 0. Such an additive structure resolves the decoupling inherent in post-hoc explanations, as it ensures that patch-level contributions are readable directly from the forward pass. Accordingly, attribution becomes inherently homologous to the predictive computation, obviating the need for external, unreliable post-hoc estimators. Thus, X serves as the unified foundation for the following patch representation, expert assignment, and additive score construction.

## 3.2 Multi-View Representation Embedding

Raw local patches lack sufficient discriminative information, while class relevance typically depends on a complex combination of temporal patterns, frequency content, and sequence-level context. To tackle this, MVRE encodes these multi-view features into holistic semantic space to provide robust and information-rich inputs for the downstream expert routing.

Given the p-th patch 𝒙p, a channel-joint embedding layer maps it into a token with positional encoding:

<!-- formula-not-decoded -->

Figure 2: Overview of AnchorMoE. Multi-View Representation Embedding (MVRE) encodes temporal, spectral, and contextual patch cues. Diversified Posterior-Anchor Routing (DPAR) routes patches while regularizing anchors to prevent expert overlap. Reliability-Gated Composition (RGC) aggregates calibrated logits into an explicitly decomposable additive prediction.

<!-- image -->

Here 𝜓emb denotes a convolutional embedding function followed by normalization and positional encoding. The temporal view preserves ordered local morphology through:

<!-- formula-not-decoded -->

where 𝑔tmp = 𝜎 (𝜃tmp ) is a learnable gate and 𝜃tmp is a scalar parameter.

To complement the time-domain cue, MVRE summarizes frequency content through B frequency bands. For the j-th variable and the b-th band, the energy is computed as:

<!-- formula-not-decoded -->

where Bb and F denote the b-th band and Fourier transform, respectively. Let 𝒗p collect the log-scaled band energies over all variables and bands:

<!-- formula-not-decoded -->

then the spectral view can be written as:

<!-- formula-not-decoded -->

which captures frequency-level regularities that are less dependent on exact temporal alignment.

MVRE further introduces a contextual view that situates each patch within the whole series, so that a patch is encoded not in isolation but relative to the global context. To this end, MVRE first summarizes all valid patches into a reference centroid, then scores each token against this centroid, and finally lifts the score into a contextual representation:

<!-- formula-not-decoded -->

Here ¯𝒉 is the mask-weighted centroid of all valid patch tokens, which serves as a sequence-level reference and excludes padded windows through 𝑚i. The scalar 𝑟p is the scaled alignment between the p-th token and this reference, where the division by √d stabilizes the inner product across dimensions. Finally, 𝜓ctx maps the relation score 𝑟p to a contextual embedding 𝒉ctx p ∈ R d , giving each local patch a sequence-aware reference before expert routing.

The three views 𝒉tmp p , 𝒉spec p , and 𝒉ctx p extracted by Eqs. (4), (7), and (8), respectively, are ultimately fused into the patch unit 𝒆p:

<!-- formula-not-decoded -->

where 𝑔spec = 𝜎 (𝜃spec ) and 𝑔ctx = 𝜎 (𝜃ctx) are learnable gates that balance the spectral and contextual cues against the temporal backbone. The fused unit 𝒆p then produces the routing query 𝒒p = 𝜓q (𝒆p ) and is also passed to the experts for score composition. So far, the shared representation that will be further processed by DPAR and RGC has been facilitated.

## 3.3 Diversified Posterior-Anchor Routing

To prevent experts from converging on homogeneous patterns, DPAR regularizes the geometric diversity of assigned representations. Given the routing query 𝒒p obtained through Eq. (9) in Section 3.2, the probability ˜𝑤p,r of assigning the p-th patch to the r-th expert is computed via a learnable router 𝜓g:

<!-- formula-not-decoded -->

where softmaxr normalizes the output into a probability distribution over the M experts.

To capture which patch representations are routed to each expert, DPAR summarizes them into a single representative vector per expert. Concretely, for the r-th expert, the patch units 𝒆p are averaged with their routing probabilities ˜𝑤p,r as weights, yielding the posterior anchor ˜𝒂r:

<!-- formula-not-decoded -->

where the validity mask 𝑚p excludes padded patches from the average, and 𝜖 is a small constant that prevents division by zero when an expert receives negligible routing weight. Unlike statically predefined parameters, ˜𝒂r acts as a posterior anchor dynamically induced by the routing distribution ˜𝑤p,r in Eq. (10). Geometrically, it represents the weighted centroid of the patch units allocated to the r-th expert, establishing the basis for the subsequent diversification.

Given these posterior anchors, expert redundancy is penalized via an orthogonal loss based on their pairwise cosine similarity:

<!-- formula-not-decoded -->

Although posterior anchors are not directly utilized as inputs for the routing computation, Eq. (12) implicitly regularizes the routing distribution through the dependencies established in Eq. (11). Its gradients update both ˜𝑤p,r and 𝒆p, driving a differentiated allocation of patch units across different experts. As a result, the additive terms passed to RGC are diversified to better align the patterns.

## 3.4 Reliability-Gated Composition

Although the additive formulation provides inherent interpretability, it remains vulnerable to background noise. That is, task-irrelevant patches may still exert a substantial influence on the final prediction, undermining the reliability of the attribution. To mitigate this issue, RGC calibrates each patch-expert term via expert reliability and patch admission prior to aggregation, strictly preserving the additive decomposed structure.

The core mechanism of RGC is the formulation of the calibrated patch logit ℓp. Rather than uniformly summing all expert outputs, ℓp selectively aggregates the expert class logits 𝒐p,r, modulated by a sparse routing weight 𝑤p,r and an expert reliability score 𝜅p,r:

<!-- formula-not-decoded -->

where 𝒐p,r = 𝑾cls𝒛p,r with 𝒛p,r = 𝑓r (𝒆p ) denotes the representation extracted by the r-th expert from the patch unit 𝒆p and 𝑾cls represents the shared classification head.

To construct the gating factors in Eq. (13), RGC evaluates both expert confidence and routing sparsity. The reliability score 𝜅p,r ∈ [0, 1] assesses the confidence of the generated representation 𝒛p,r:

<!-- formula-not-decoded -->

where 𝜓 r𝜅 denotes the reliability head. Moreover, rather than utilizing the dense distribution ˜𝑤p,r from Eq. (10), RGC derives the sparse routing weight 𝑤p,r by restricting the composition to a subset Sp containing the top-𝐾s experts:

<!-- formula-not-decoded -->

where I(·) indicates the indicator function. The sparse weights satisfy ∑M r=1 𝑤p,r = 𝑚p, so that a valid patch distributes a unit of weight over its top-𝐾s experts. This sparsity strictly confines nonzero contributions to specific patch-expert paths.

Although the reliability score 𝜅p,r in Eq. (14) suppresses unreliable expert signals at the patch-expert level, it does not guarantee the global relevance of the patch to the final prediction. Therefore, the routed reliabilities are aggregated into patch-level score 𝑠p, and normalized across all patches to form global admission weight 𝜋p:

<!-- formula-not-decoded -->

where 𝑚p serves as the validity mask. This formulation naturally suppresses 𝜋p for patches with low overall reliability.

Finally, the global prediction 𝒖 can be written as:

<!-- formula-not-decoded -->

and its c-th entry 𝑢c directly satisfies the decomposition objective in Eq. (2) with 𝐴p,c = 𝜋pℓp,c. Ultimately, MVRE encodes the patches, DPAR diversifies the routing process, and RGC filters unreliable terms. This ensures that all contributions are directly readable from the forward pass while effectively suppressing noise.

## 3.5 Model Training

The additive logit 𝒖 in Eq. (17) aligns the prediction and attribution into a shared objective. Given the ground-truth label 𝑦, the overall training objective L is formulated as:

<!-- formula-not-decoded -->

where LCE is the classification loss formulated as the standard crossentropy loss over the final prediction 𝒖, Lorth is the orthogonal loss previously defined in Eq. (12) to promote expert specialization, and Lra is the reliability alignment loss. The balancing factors 𝜆orth and 𝜆ra are introduced to trade off the contributions of the corresponding loss terms.

To formulate the alignment loss Lra, the reliability gate 𝜅p,r is supervised using the actual class support of a patch. Crucially, to avoid trivial optimization solutions, this target should remain strictly decoupled from the gating mechanism itself. We therefore derive the target from the routing-only contribution, obtained by omitting 𝜅p,r from Eq. (13):

<!-- formula-not-decoded -->

Let ˆ 𝑦 = arg max c 𝑢c denote the predicted class. The support of the p-th patch is the ˆ 𝑦-th entry of ¯ ℓp, normalized across all patches:

<!-- formula-not-decoded -->

To align the reliability score 𝑠p in Eq. (16) with this target, the following alignment loss is employed:

<!-- formula-not-decoded -->

where𝑏p = sg (𝑡p ) employs the stop-gradient operator, Pv = ∑P p=1 𝑚p denotes the total number of valid patches, and 𝜌(·, ·) denotes the binary cross-entropy loss. Consequently, strongly supported patches obtain higher reliability scores, whereas background patches receive smaller admission weights 𝜋p.

Regarding computational efficiency, AnchorMoE scales linearly with the number of generated patches and avoids pairwise patch interactions. Detailed analysis can be found in Appendix A.

## 4 Experiments

In this section, we first outline the experimental settings, and then demonstrate experimental results with discussions.

## 4.1 Experimental Settings

The evaluation is organized into four parts.

- Classification performance. To evaluate predictive performance, we compare AnchorMoE against nine classifiers on 18 UEA benchmark datasets.
- Explanation evaluation. To verify whether the explanations accurately reflect the model's underlying decisionmaking process, the proposed AnchorMoE is evaluated against post-hoc baselines on both real-world and synthetic datasets with known patterns.
- Ablation study. To validate the necessity of each module, we perform ablation studies by systematically excluding key components of AnchorMoE and evaluating the degradation in both predictive and interpretability performance.
- Qualitative analysis. To qualitatively demonstrate interpretability, patch-level evidence attribution for individual predictions is visualized, and the supplementary detailed expert anchor diversity analyses are provided in Appendix D.

Datasets. The 18 datasets from the UEA archive [2] span diverse domains and vary significantly in scale, sequence length, and dimensionality. To quantitatively and qualitatively validate evidence localization, four synthetic datasets are specifically constructed. These datasets provide explicit ground-truth masks for class-defining segments, intentionally leaving distractors and context offsets unmarked. To maintain narrative conciseness and logical flow within the main text, comprehensive generation details are deferred to Appendix B.

Compared methods. Nine multivariate time series classifiers serve as baselines, spanning Transformer-based models (PatchTST [31], FEDformer [56]), MLP and lightweight architectures (DLinear [52], LightTS [53], TSLANet [12]), multi-scale and convolutional models (MICN [47], TimesNet [49], MPTSNet [29]), and a kernelbased model (MiniRocket [8]). For explanation evaluation, the intrinsic attribution of AnchorMoE is compared against nine attribution baselines, including gradient-based methods (Vanilla Gradient [41], Input×Gradient [40], Integrated Gradients [42], DeepLIFT [39], DeepSHAP [27]), perturbation- and learning-based explainers (DynaMask [7], FIT [45], TimeX [32]), and a Random baseline.

Implementation details. Models are implemented in PyTorch and trained on a single NVIDIA RTX 4090 GPU. AnchorMoE utilizes AdamW, with hyperparameters (e.g., learning rate, batch size, patch dimensions, expert count) configured per dataset and documented in the provided configuration files. Training incorporates linear warmup for auxiliary losses, early stopping, and dropout regularization across the embedding, MVRE, routing, and expert modules. The official UEA train/test splits are strictly followed for evaluation. Unless otherwise stated, results are reported as the mean and standard deviation over random seeds.

Evaluation metrics. Classification performance is assessed via accuracy (ACC) and macro F1-score (F1), with average rank summarizing relative algorithmic standing across datasets. Explanation evaluation follows two complementary settings: (1) on real-world datasets, feature retention is measured using the 𝐼 (20) metric, which follows the retain-and-retrain protocol of [32] (with the maskingsensitivity considerations noted by [18]), and the Gap metric [35]; (2) on synthetic datasets, evidence localization is evaluated via AUPRC, IoU@K, and Precision@K against ground-truth masks. Formal definitions of these faithfulness metrics are provided in Appendix B. Higher values indicate superior performance across all metrics.

## 4.2 Classification Performance

ACC, F1, and average rank of AnchorMoE against nine counterparts on the 18 multivariate datasets are reported in Table 1, with the best and second-best results in each row highlighted in different colors. The observations are as follows.

Consistent overall superiority: AnchorMoE achieves the most robust overall ACC and F1 performance, ranking first by a substantial margin with average ranks of 1.42 and 1.28, respectively, compared to 4.39 and 4.33 for the next-best method, MPTSNet. This superiority is exceptionally consistent across the evaluation suite. By ranking first on 28 of the 36 dataset-metric entries and remaining within the top two across all instances, AnchorMoE demonstrates robust, dataset-agnostic efficacy. Furthermore, a critical-difference analysis (Appendix C) formally confirms this statistical superiority.

Advantage on localized non-stationary signals: Performance gains are most substantial on multivariate signals characterized by strong local structures, such as RacketSports and NATOPS. This advantage becomes particularly pronounced on the short, isolated events of Cricket, where AnchorMoE attains an accuracy of 0.995 relative to 0.449 for FEDformer. Such contrast empirically confirms that patch-level expert routing isolates localized discriminative evidence far more effectively than global frequency-domain decomposition paradigms.

Boundary case analysis: AnchorMoE ranks second under two specific conditions. First, on near-saturated datasets (e.g., CharacterTrajectories, SpokenArabicDigits), accuracies already exceed 0.99, rendering gaps of at most 0.007 practically negligible. Second, datasets lacking localized patterns attenuate our patch-level prior: InsectWingbeat's globally diffuse textures favor MiniRocket's dense kernels, while the globally correlated spatial structure of PEMS-SF aligns with MPTSNet's multi-scale periodic modeling. Rather than indicating fundamental flaws, these cases merely reaffirm AnchorMoE's exceptional suitability for prevalent MTSC tasks driven by sparse, localized evidence.

## 4.3 Explanation Evaluation

The faithfulness evaluation comprises feature retention testing on real-world UEA datasets alongside ground-truth mask alignment on synthetic benchmarks. AnchorMoE is benchmarked against nine post-hoc explainers to validate its intrinsic interpretability.

Real-world evaluations in Table 2 expose a discrepancy in posthoc baselines between subset informativeness (𝐼 (20)) and faithful importance ranking (Gap). For instance, while perturbation-based FIT occasionally matches or even surpasses AnchorMoE's 𝐼 (20) (e.g., on the Heartbeat, CharacterTrajectories, and DuckDuckGeese datasets), it trails in Gap by margins of +0.03 to +0.12. Furthermore, a random baseline with near-zero Gap but a non-trivial 𝐼 (20)

Table 1: Classification ACC (↑) and F1 (↑), with the best and second-best results highlighted in different colors.

| Datasets                         | Metrics   | Method - PatchTST       | Method - FEDformer      | Method - DLinear        | Method - LightTS        | Method - MICN           | Method - TimesNet       | Method - TSLANet        | Method - MPTSNet        | Method - MiniRocket     | Method - AnchorMoE (ours)   |
|----------------------------------|-----------|-------------------------|-------------------------|-------------------------|-------------------------|-------------------------|-------------------------|-------------------------|-------------------------|-------------------------|-----------------------------|
| ArticularyWordRecognition        | ACC F1    | 0.978±0.002 0.978±0.002 | 0.752±0.126 0.735±0.133 | 0.973±0.003 0.973±0.003 | 0.973±0.003 0.973±0.003 | 0.954±0.014 0.952±0.014 | 0.978±0.003 0.978±0.003 | 0.976±0.066 0.911±0.078 | 0.977±0.000 0.977±0.000 | 0.981±0.002 0.981±0.002 | 0.992±0.004 0.992±0.004     |
| BasicMotions                     | ACC F1    | 0.700±0.000 0.695±0.005 | 0.850±0.020 0.845±0.023 | 0.875±0.000 0.873±0.002 | 0.975±0.020 0.975±0.021 | 0.925±0.020 0.925±0.020 | 0.992±0.012 0.992±0.012 | 1.000±0.000 1.000±0.000 | 0.950±0.025 0.950±0.024 | 1.000±0.000 1.000±0.000 | 1.000±0.000 1.000±0.000     |
| CharacterTrajectories            | ACC F1    | 0.954±0.017 0.953±0.018 | 0.976±0.001 0.975±0.001 | 0.973±0.003 0.973±0.003 | 0.978±0.002 0.977±0.002 | 0.999±0.007 0.997±0.007 | 0.987±0.002 0.985±0.002 | 0.979±0.001 0.977±0.002 | 0.985±0.001 0.984±0.001 | 0.916±0.003 0.911±0.003 | 0.992±0.001 0.992±0.001     |
| Cricket                          | ACC F1    | 0.957±0.007 0.954±0.007 | 0.449±0.035 0.372±0.039 | 0.917±0.000 0.914±0.002 | 0.912±0.007 0.909±0.007 | 0.773±0.010 0.771±0.011 | 0.917±0.020 0.911±0.025 | 0.973±0.059 0.915±0.080 | 0.931±0.001 0.931±0.001 | 0.986±0.000 0.986±0.000 | 0.995±0.008 0.995±0.008     |
| DuckDuckGeese                    | ACC F1    | 0.260±0.033 0.220±0.042 | 0.287±0.009 0.243±0.012 | 0.627±0.009 0.622±0.009 | 0.513±0.009 0.500±0.011 | 0.465±0.015 0.462±0.015 | 0.567±0.019 0.564±0.021 | 0.519±0.047 0.315±0.044 | 0.640±0.005 0.618±0.005 | 0.620±0.020 0.619±0.026 | 0.670±0.012 0.673±0.017     |
| FaceDetection                    | ACC F1    | 0.667±0.006 0.664±0.008 | 0.665±0.003 0.665±0.003 | 0.680±0.002 0.680±0.002 | 0.666±0.004 0.666±0.004 | 0.686±0.012 0.682±0.013 | 0.671±0.008 0.671±0.007 | 0.594±0.016 0.573±0.026 | 0.684±0.006 0.680±0.007 | 0.591±0.011 0.591±0.011 | 0.696±0.007 0.693±0.011     |
| FingerMovements                  | ACC F1    | 0.583±0.026 0.578±0.030 | 0.573±0.009 0.567±0.007 | 0.590±0.029 0.588±0.030 | 0.597±0.029 0.592±0.032 | 0.594±0.012 0.591±0.012 | 0.577±0.005 0.574±0.004 | 0.525±0.030 0.499±0.053 | 0.610±0.005 0.601±0.005 | 0.590±0.010 0.588±0.010 | 0.627±0.012 0.622±0.015     |
| Heartbeat                        | ACC F1    | 0.709±0.005 0.454±0.019 | 0.745±0.005 0.628±0.007 | 0.756±0.004 0.627±0.016 | 0.756±0.004 0.617±0.025 | 0.770±0.011 0.767±0.011 | 0.792±0.013 0.692±0.039 | 0.782±0.030 0.575±0.070 | 0.751±0.004 0.674±0.006 | 0.724±0.012 0.688±0.015 | 0.810±0.008 0.797±0.015     |
| InsectWingbeat                   | ACC F1    | 0.459±0.015 0.455±0.015 | 0.572±0.009 0.569±0.009 | 0.190±0.001 0.182±0.002 | 0.647±0.001 0.645±0.002 | 0.583±0.012 0.580±0.012 | 0.595±0.008 0.592±0.009 | 0.565±0.004 0.192±0.004 | 0.597±0.005 0.569±0.005 | 0.659±0.009 0.658±0.009 | 0.651±0.011 0.648±0.011     |
| JapaneseVowels                   | ACC F1    | 0.956±0.003 0.952±0.004 | 0.975±0.005 0.972±0.006 | 0.968±0.002 0.966±0.002 | 0.951±0.008 0.951±0.007 | 0.781±0.011 0.779±0.011 | 0.972±0.005 0.973±0.006 | 0.974±0.005 0.971±0.005 | 0.966±0.020 0.963±0.020 | 0.982±0.004 0.983±0.005 | 0.986±0.002 0.988±0.002     |
| NATOPS                           | ACC F1    | 0.776±0.017 0.775±0.018 | 0.933±0.009 0.933±0.009 | 0.943±0.003 0.943±0.003 | 0.939±0.008 0.936±0.008 | 0.725±0.010 0.722±0.010 | 0.850±0.012 0.848±0.013 | 0.925±0.062 0.898±0.085 | 0.931±0.107 0.927±0.108 | 0.922±0.015 0.922±0.015 | 0.974±0.006 0.970±0.003     |
| PEMS-SF                          | ACC F1    | 0.865±0.007 0.857±0.006 | 0.852±0.007 0.845±0.007 | 0.823±0.020 0.816±0.021 | 0.891±0.009 0.887±0.009 | 0.864±0.009 0.860±0.009 | 0.850±0.030 0.846±0.030 | 0.730±0.179 0.669±0.202 | 0.929±0.007 0.925±0.007 | 0.827±0.010 0.818±0.012 | 0.907±0.004 0.899±0.005     |
| PenDigits                        | ACC F1    | 0.962±0.002 0.962±0.002 | 0.978±0.001 0.979±0.001 | 0.921±0.005 0.921±0.004 | 0.991±0.006 0.989±0.007 | 0.977±0.006 0.977±0.006 | 0.986±0.002 0.986±0.002 | 0.975±0.015 0.963±0.022 | 0.985±0.013 0.985±0.013 | 0.971±0.002 0.971±0.002 | 0.991±0.001 0.991±0.001     |
| RacketSports                     | ACC F1    | 0.776±0.009 0.784±0.008 | 0.840±0.008 0.850±0.008 | 0.761±0.011 0.771±0.007 | 0.748±0.010 0.745±0.011 | 0.780±0.011 0.777±0.011 | 0.855±0.011 0.864±0.011 | 0.837±0.016 0.598±0.018 | 0.868±0.010 0.865±0.010 | 0.871±0.004 0.878±0.003 | 0.921±0.004 0.921±0.004     |
| SelfRegulationSCP2               | ACC F1    | 0.535±0.014 0.498±0.031 | 0.532±0.016 0.511±0.029 | 0.537±0.019 0.536±0.019 | 0.563±0.012 0.559±0.012 | 0.553±0.013 0.549±0.013 | 0.545±0.012 0.536±0.008 | 0.526±0.037 0.478±0.069 | 0.564±0.059 0.561±0.060 | 0.539±0.010 0.538±0.009 | 0.576±0.004 0.573±0.002     |
| SpokenArabicDigits               | ACC F1    | 0.972±0.002 0.972±0.002 | 0.984±0.001 0.984±0.001 | 0.965±0.000 0.965±0.001 | 0.999±0.006 0.996±0.006 | 0.982±0.000 0.982±0.000 | 0.991±0.001 0.991±0.001 | 0.981±0.006 0.978±0.006 | 0.979±0.119 0.975±0.120 | 0.988±0.001 0.988±0.001 | 0.995±0.001 0.995±0.001     |
| StandWalkJump                    | ACC F1    | 0.533±0.031 0.503±0.030 | 0.511±0.063 0.463±0.090 | 0.444±0.063 0.408±0.036 | 0.491±0.114 0.488±0.114 | 0.533±0.030 0.427±0.031 | 0.533±0.054 0.475±0.085 | 0.381±0.058 0.278±0.146 | 0.523±0.031 0.519±0.030 | 0.400±0.067 0.330±0.067 | 0.533±0.144 0.524±0.154     |
| UWaveGestureLibrary              | ACC F1    | 0.857±0.004 0.858±0.003 | 0.508±0.089 0.446±0.127 | 0.821±0.002 0.812±0.005 | 0.927±0.008 0.923±0.008 | 0.813±0.002 0.812±0.001 | 0.868±0.010 0.867±0.011 | 0.897±0.008 0.894±0.009 | 0.866±0.079 0.863±0.080 | 0.918±0.007 0.917±0.006 | 0.927±0.005 0.927±0.005     |
| Avg.Rank (ACC) ↓ Avg.Rank (F1) ↓ |           | 7.39                    |                         | 7.06                    | 5.06                    | 6.08                    |                         | 6.44                    | 4.39                    | 5.25                    | 1.42                        |
|                                  |           | 7.42                    | 7.22 7.08               | 6.92                    | 4.83                    | 5.97                    | 4.69 4.78               | 7.69                    | 4.33                    | 4.69                    | 1.28                        |

Table 2: Faithfulness evaluation on seven real UEA datasets under 𝐼 (20) (↑) and Gap (↑) metrics.

| Dataset               | Metric     | Explanation Method       | Explanation Method       | Explanation Method       | Explanation Method       | Explanation Method       | Explanation Method       | Explanation Method       | Explanation Method      | Explanation Method      | Explanation Method      |
|-----------------------|------------|--------------------------|--------------------------|--------------------------|--------------------------|--------------------------|--------------------------|--------------------------|-------------------------|-------------------------|-------------------------|
| Dataset               | Metric     | Random                   | Vanilla                  | Input×Grad               | IG                       | DeepLIFT                 | DeepSHAP                 | DynaMask                 | FIT                     | TimeX                   | AnchorMoE               |
| CharacterTrajectories | 𝐼 (20) Gap | 0.771±0.003 0.007±0.013  | 0.819±0.005 0.228±0.000  | 0.851±0.002 0.277±0.000  | 0.920±0.003 0.333±0.000  | 0.851±0.002 0.277±0.000  | 0.891±0.002 0.333±0.012  | 0.871±0.006 0.216±0.000  | 0.939±0.005 0.499±0.000 | 0.906±0.004 0.204±0.000 | 0.938±0.002 0.620±0.000 |
| SpokenArabicDigits    | 𝐼 (20) Gap | 0.748±0.007 0.058±0.016  | 0.887±0.005 0.115±0.000  | 0.909±0.005 0.179±0.000  | 0.926±0.003 0.252±0.000  | 0.909±0.005 0.179±0.000  | 0.920±0.007 0.279±0.014  | 0.888±0.003 0.217±0.000  | 0.961±0.003 0.374±0.000 | 0.933±0.002 0.293±0.000 | 0.962±0.001 0.476±0.000 |
| Heartbeat             | 𝐼 (20) Gap | 0.693±0.037 -0.008±0.011 | 0.649±0.018 0.070±0.000  | 0.696±0.020 0.109±0.000  | 0.675±0.015 0.110±0.000  | 0.696±0.020 0.109±0.000  | 0.699±0.020 0.128±0.019  | 0.724±0.017 0.129±0.000  | 0.777±0.017 0.347±0.000 | 0.712±0.030 0.043±0.000 | 0.729±0.015 0.431±0.000 |
| NATOPS                | 𝐼 (20) Gap | 0.624±0.068 0.008±0.012  | 0.563±0.017 -0.162±0.000 | 0.576±0.018 -0.051±0.000 | 0.648±0.020 -0.010±0.000 | 0.576±0.018 -0.051±0.000 | 0.644±0.026 0.030±0.013  | 0.833±0.006 0.111±0.000  | 0.844±0.006 0.238±0.000 | 0.852±0.003 0.080±0.000 | 0.837±0.017 0.307±0.000 |
| DuckDuckGeese         | 𝐼 (20) Gap | 0.353±0.012 -0.004±0.010 | 0.320±0.053 -0.033±0.000 | 0.327±0.023 -0.036±0.000 | 0.320±0.035 -0.033±0.000 | 0.327±0.023 -0.036±0.000 | 0.307±0.050 -0.034±0.003 | 0.440±0.000 0.080±0.000  | 0.440±0.035 0.159±0.000 | 0.413±0.058 0.052±0.000 | 0.440±0.020 0.192±0.000 |
| PEMS-SF               | 𝐼 (20) Gap | 0.437±0.052 0.007±0.031  | 0.778±0.020 0.100±0.000  | 0.757±0.010 0.117±0.000  | 0.734±0.031 0.116±0.000  | 0.757±0.010 0.117±0.000  | 0.730±0.022 0.114±0.004  | 0.669±0.017 0.105±0.000  | 0.790±0.035 0.148±0.000 | 0.586±0.029 0.082±0.000 | 0.836±0.024 0.207±0.000 |
| Cricket               | 𝐼 (20) Gap | 0.713±0.035 -0.008±0.011 | 0.681±0.014 0.061±0.000  | 0.685±0.032 -0.006±0.000 | 0.681±0.014 -0.007±0.000 | 0.685±0.032 -0.006±0.000 | 0.704±0.045 -0.004±0.005 | 0.866±0.032 -0.003±0.000 | 0.880±0.021 0.131±0.000 | 0.880±0.021 0.049±0.000 | 0.940±0.008 0.186±0.000 |

score confirms that 𝐼 (20) alone cannot establish overall faithfulness. In contrast, AnchorMoE consistently attains optimal Gap scores, verifying its faithful alignment with the decision process.

Synthetic evaluations in Table 3 highlight severe performance inconsistencies among post-hoc baselines: basic gradient methods (e.g., Vanilla and Input×Grad) fall to or even below the Random baseline in sparse and compositional settings (Localized-Context, Composition-Context), while perturbation methods like FIT fall to mid-rank against salient distractors (Distractor). AnchorMoE inherently avoids these structural vulnerabilities, maintaining optimal metrics across all conditions. This robustness peaks exactly where baselines fail, outperforming the best competitor in AUPRC by 0.23

Table 3: Evidence localization on four synthetic datasets under AUPRC (↑), IoU@K (↑), and Precision@K (↑).

| Dataset             | Metric                  | Explanation Method - Random         | Explanation Method - Vanilla        | Explanation Method - Input×Grad     | Explanation Method - IG             | Explanation Method - DeepLIFT       | Explanation Method - DeepSHAP       | Explanation Method - DynaMask       | Explanation Method - FIT            | Explanation Method - TimeX          | Explanation Method - AnchorMoE      |
|---------------------|-------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|-------------------------------------|
| Localized-Context   | AUPRC IoU@K Precision@K | 0.199±0.009 0.122±0.009 0.190±0.014 | 0.148±0.010 0.056±0.006 0.086±0.008 | 0.165±0.015 0.093±0.005 0.134±0.012 | 0.256±0.083 0.188±0.094 0.250±0.107 | 0.165±0.015 0.093±0.005 0.134±0.012 | 0.241±0.050 0.186±0.076 0.251±0.087 | 0.207±0.016 0.155±0.042 0.217±0.051 | 0.353±0.068 0.377±0.072 0.492±0.065 | 0.197±0.024 0.159±0.082 0.234±0.103 | 0.584±0.015 0.434±0.015 0.560±0.025 |
| Composition-Context | AUPRC IoU@K Precision@K | 0.389±0.013 0.250±0.007 0.384±0.009 | 0.317±0.021 0.175±0.026 0.279±0.038 | 0.348±0.031 0.217±0.037 0.335±0.048 | 0.458±0.110 0.322±0.092 0.457±0.106 | 0.348±0.031 0.217±0.037 0.335±0.048 | 0.457±0.073 0.306±0.056 0.441±0.063 | 0.411±0.016 0.272±0.029 0.406±0.037 | 0.510±0.009 0.403±0.015 0.551±0.018 | 0.414±0.042 0.294±0.043 0.432±0.044 | 0.643±0.011 0.444±0.008 0.579±0.009 |
| Distractor          | AUPRC IoU@K Precision@K | 0.392±0.018 0.250±0.007 0.384±0.009 | 0.512±0.024 0.409±0.020 0.559±0.016 | 0.573±0.022 0.461±0.022 0.605±0.020 | 0.734±0.012 0.558±0.029 0.698±0.023 | 0.573±0.022 0.461±0.022 0.605±0.020 | 0.676±0.010 0.519±0.018 0.663±0.014 | 0.469±0.017 0.347±0.014 0.489±0.015 | 0.578±0.015 0.462±0.038 0.613±0.037 | 0.555±0.010 0.481±0.027 0.627±0.022 | 0.799±0.018 0.580±0.013 0.719±0.012 |
| Multi-Distractor    | AUPRC IoU@K Precision@K | 0.396±0.005 0.253±0.006 0.387±0.010 | 0.492±0.037 0.385±0.023 0.531±0.023 | 0.552±0.033 0.436±0.035 0.581±0.035 | 0.657±0.020 0.501±0.024 0.646±0.022 | 0.552±0.033 0.436±0.035 0.581±0.035 | 0.626±0.007 0.485±0.009 0.628±0.009 | 0.489±0.022 0.362±0.031 0.503±0.032 | 0.589±0.006 0.464±0.032 0.615±0.029 | 0.521±0.020 0.414±0.015 0.562±0.012 | 0.746±0.006 0.513±0.009 0.662±0.006 |

Figure 3: Component ablation on 18 UEA datasets.

<!-- image -->

Figure 4: Evidence localization ablation on synthetic datasets.

<!-- image -->

on Localized-Context. Such stability derives from an inherent architectural synergy, i.e., the reliability gate suppresses high-variance patches prior to additive composition, while multi-view representations supply reliable evidence for accurate attribution.

## 4.4 Ablation Study

To quantify the contribution of individual mechanisms, we evaluate three reduced variants by ablating the MVRE, DPAR, and RGC components, respectively, across two evaluation axes: classification performance on real-world datasets (Figure 3) and evidence localization on synthetic benchmarks (Figure 4).

Classification results demonstrate that the MVRE and DPAR components primarily drive discriminative capability. The DPAR component proves critical on challenging datasets such as FingerMovements. Without the orthogonality constraint, experts collapse onto identical evidence, neutralizing the diversity essential for effective routing. Conversely, the MVRE component dominates in scenarios where single views are prone to misinterpretation, as observed on BasicMotions. Although the RGC component also benefits classification, its impact on predictive accuracy remains moderate.

Evidence localization, however, reveals a reversed functional hierarchy where the RGC component becomes paramount. Without reliability weighting, background noise contaminates the additive decomposition, inducing severe degradation across all localization metrics. The MVRE component supports this process by supplying reliable upstream queries. Interestingly, DPAR exhibits limited direct influence on temporal boundaries. Its orthogonality constraint diversifies the captured feature types to resolve segment heterogeneity, rather than sharpening their precise temporal locations.

Figure 5: Visualization of evidence localization. Per-patch contributions and RGC reliability accurately localize within ground-truth evidence (blue) while attenuating across distractors and background (pink).

<!-- image -->

Collectively, these observations reveal an elegant architectural decoupling. That is, the DPAR component drives class discrimination via expert diversity, the RGC component ensures faithful evidence localization, and the MVRE component serves as the shared representational foundation for both objectives.

## 4.5 Visual Results

To qualitatively corroborate the quantitative faithfulness established previously, we visualize the decision-level evidence routing of AnchorMoE on synthetic datasets with annotated ground truth (i.e., Multi-Distractor and Composition-Context datasets).

As illustrated in Figure 5, the routed patch contributions and the reliability scores generated by the RGC component align perfectly with the genuine evidence. The visualizations reveal that high reliability is exclusively assigned to regions carrying true discriminative features, strictly bypassing visually salient yet label-irrelevant distractors. Specifically, on Composition-Context dataset, AnchorMoE successfully identifies and composes multiple distinct evidence fragments to form the final prediction, validating its local-evidence composition principle. On Multi-Distractor dataset, it assigns decisive positive contributions to the ground-truth regions while effectively silencing the background noise. Even when minor negative background artifacts emerge, their associated reliability is profoundly suppressed, preventing them from influencing the final decision. Ultimately, these visual results intuitively confirm that the RGC component accurately binds isolated local patterns into trustworthy class evidence, robustly shielding the additive composition from background interference.

## 5 Concluding Remarks

This paper introduces AnchorMoE, an interpretable-by-design MoE framework for MTSC that inherently formulates predictions as exact additive decompositions over local patches. To robustly handle sparse signals and background noise, AnchorMoE integrates Multi-View Representation Embedding (MVRE) for rich evidence extraction, Diversified Posterior-Anchor Routing (DPAR) for nonredundant expert specialization, and Reliability-Gated Composition (RGC) to penalize uninformative segments. Evaluations confirm that AnchorMoE achieves highly competitive accuracy while preserving strict ante-hoc transparency. Although effective at localizing independent patterns, the additive formulation limits the capture of higher-order segment interactions, and the strict reliability gate may occasionally attenuate subtle contextual cues. Promising future directions include addressing these constraints and extending the transparent routing paradigm to broader domains like industrial anomaly detection and weather forecasting.

## Acknowledgments

We gratefully acknowledge the creators and maintainers of the UEA multivariate time series classification archive [2], as well as the original donors of the individual datasets, for making these benchmarks publicly available.

## References

- [1] Julius Adebayo, Justin Gilmer, Michael Muelly, Ian J. Goodfellow, Moritz Hardt, and Been Kim. 2018. Sanity Checks for Saliency Maps. In Proceedings of the 32nd International Conference on Neural Information Processing Systems (NeurIPS). 9525-9536.
- [2] Anthony Bagnall, Hoang Anh Dau, Jason Lines, Michael Flynn, James Large, Aaron Bostrom, Paul Southam, and Eamonn Keogh. 2018. The UEA Multivariate Time Series Classification Archive, 2018. arXiv:1811.00075.
- [3] Chaofan Chen, Oscar Li, Daniel Tao, Alina Barnett, Cynthia Rudin, and Jonathan K. Su. 2019. This Looks Like That: Deep Learning for Interpretable Image Recognition. In Proceedings of the 33rd International Conference on Neural Information Processing Systems (NeurIPS). 8928-8939.
- [4] Taochen Chen, Jialiang Chen, Yiqun Zhang, Mengke Li, Yang Lu, and Yiu-ming Cheung. 2026. FMoE: Frequency-Guided Multi-Period MoE Modeling for Time Series Forecasting. In Proceedings of the 39th International Joint Conference on Neural Networks (IJCNN).
- [5] Xiwen Chen, Peijie Qiu, Wenhui Zhu, Huayu Li, Hao Wang, Aristeidis Sotiras, Yalin Wang, and Abolfazl Razi. 2024. TimeMIL: Advancing Multivariate Time Series Classification via a Time-Aware Multiple Instance Learning. In Proceedings of the 41st International Conference on Machine Learning (ICML). 7190-7206.
- [6] Zewen Chi, Li Dong, Shaohan Huang, Damai Dai, Shuming Ma, Barun Patra, Saksham Singhal, Payal Bajaj, Xia Song, Xian-Ling Mao, Heyan Huang, and Furu Wei. 2022. On the Representation Collapse of Sparse Mixture of Experts. In Proceedings of the 36th International Conference on Neural Information Processing Systems (NeurIPS). 34600-34613.
- [7] Jonathan Crabbé and Mihaela van der Schaar. 2021. Explaining Time Series Predictions with Dynamic Masks. In Proceedings of the 38th International Conference on Machine Learning (ICML). 2166-2177.
- [8] Angus Dempster, Daniel F. Schmidt, and Geoffrey I. Webb. 2021. MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification. In Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD). 248-257.
- [9] Janez Demšar. 2006. Statistical Comparisons of Classifiers over Multiple Data Sets. Journal of Machine Learning Research 7, 1 (2006), 1-30.
- [10] Bhaskar Dhariyal, Thach Le Nguyen, and Georgiana Ifrim. 2021. Fast Channel Selection for Scalable Multivariate Time Series Classification. In Proceedings of the 6th ECML PKDD Workshop on Advanced Analytics and Learning on Temporal Data (AALTD). 36-54.
- [11] Antonio Di Marino, Vincenzo Bevilacqua, Angelo Ciaramella, Ivanoe De Falco, and Giovanna Sannino. 2025. Ante-Hoc Methods for Interpretable Deep Models: A Survey. Comput. Surveys 57, 10 (2025), 1-36.
- [12] Emadeldeen Eldele, Mohamed Ragab, Zhenghua Chen, Min Wu, and Xiaoli Li. 2024. TSLANet: Rethinking Transformers for Time Series Representation Learning. In Proceedings of the 41st International Conference on Machine Learning (ICML). 12409-12428.
- [13] William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. Journal of Machine Learning Research 23, 120 (2022), 1-40.
- [14] Jinyuan Feng, Zhiqiang Pu, Tianyi Hu, Dongmin Li, Xiaolin Ai, and Huimu Wang. 2025. OMoE: Diversifying Mixture of Low-Rank Adaptation by Orthogonal Finetuning. arXiv:2501.10062.
- [15] Alireza Ghods and Diane J. Cook. 2022. PIP: Pictorial Interpretable Prototype Learning for Time Series Classification. IEEE Computational Intelligence Magazine 17, 1 (2022), 34-45.
- [16] Josif Grabocka, Nicolas Schilling, Martin Wistuba, and Lars Schmidt-Thieme. 2014. Learning Time-Series Shapelets. In Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 392-401.
- [17] Ahmed Hendawy, Jan Peters, and Carlo D'Eramo. 2024. Multi-Task Reinforcement Learning with Mixture of Orthogonal Experts. In Proceedings of the 12th International Conference on Learning Representations (ICLR).
- [18] Sara Hooker, Dumitru Erhan, Pieter-Jan Kindermans, and Been Kim. 2019. A Benchmark for Interpretability Methods in Deep Neural Networks. In Proceedings of the 33rd International Conference on Neural Information Processing Systems (NeurIPS). 9737-9748.
- [19] Tsung-Yu Hsieh, Suhang Wang, Yiwei Sun, and Vasant Honavar. 2021. Explainable Multivariate Time Series Classification: A Deep Neural Network Which Learns to Attend to Important Variables as Well as Time Intervals. In Proceedings of the 14th ACM International Conference on Web Search and Data Mining (WSDM). 607-615.
- [20] Aya Abdelsalam Ismail, Sercan Ö. Arik, Jinsung Yoon, Ankur Taly, Soheil Feizi, and Tomas Pfister. 2023. Interpretable Mixture of Experts. Transactions on Machine Learning Research (2023).
- [21] Sarthak Jain and Byron C. Wallace. 2019. Attention Is Not Explanation. In Proceedings of the 17th North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT). 3543-3556.
- [22] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. 2021. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. In Proceedings of the 9th International Conference on Learning Representations (ICLR).
- [23] Xinglin Lian, Chengtai Cao, Ting Zhong, Yong Wang, Kai Chen, and Fan Zhou. 2026. Decompose to Understand, Fuse to Detect: Frequency-Decoupled Anomaly Detection for Encrypted Network Traffic. arXiv:2605.02970.
- [24] Xinglin Lian, Yu Zheng, Yan Liu, Fan Zhou, Chunlei Peng, and Xinbo Gao. 2026. Contextual Masking Distillation for Network Traffic Anomaly Detection. IEEE Transactions on Information Forensics and Security 21 (2026), 1273-1286.
- [25] Xu Liu, Juncheng Liu, Gerald Woo, Taha Aksu, Yuxuan Liang, Roger Zimmermann, Chenghao Liu, Silvio Savarese, Caiming Xiong, and Doyen Sahoo. 2025. Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts. In Proceedings of the 42nd International Conference on Machine Learning (ICML).
- [26] Zhen Liu, Yicheng Luo, Boyuan Li, Emadeldeen Eldele, Min Wu, and Qianli Ma. 2025. Learning Soft Sparse Shapes for Efficient Time-Series Classification. In Proceedings of the 42nd International Conference on Machine Learning (ICML).
- [27] Scott M. Lundberg and Su-In Lee. 2017. A Unified Approach to Interpreting Model Predictions. In Proceedings of the 31st International Conference on Neural Information Processing Systems (NeurIPS). 4765-4774.
- [28] Yao Ming, Panpan Xu, Huamin Qu, and Liu Ren. 2019. Interpretable and Steerable Sequence Learning via Prototypes. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 903-913.
- [29] Yang Mu, Muhammad Shahzad, and Xiao Xiang Zhu. 2025. MPTSNet: Integrating Multiscale Periodic Local Patterns and Global Dependencies for Multivariate Time Series Classification. In Proceedings of the 39th AAAI Conference on Artificial Intelligence (AAAI), Vol. 39. 19572-19580.
- [30] Ronghao Ni, Zinan Lin, Shuaiqi Wang, and Giulia Fanti. 2024. Mixture-of-LinearExperts for Long-Term Time Series Forecasting. In Proceedings of the 27th International Conference on Artificial Intelligence and Statistics (AISTATS). 4672-4680.
- [31] Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam. 2023. A Time Series Is Worth 64 Words: Long-Term Forecasting with Transformers. In Proceedings of the 11th International Conference on Learning Representations (ICLR).
- [32] Owen Queen, Thomas Hartvigsen, Teddy Koker, Huan He, Theodoros Tsiligkaridis, and Marinka Zitnik. 2023. Encoding Time-Series Explanations through Self-Supervised Model Behavior Consistency. In Proceedings of the 37th International Conference on Neural Information Processing Systems (NeurIPS).
- [33] Marco Tulio Ribeiro, Sameer Singh, and Carlos Guestrin. 2016. "Why Should I Trust You?": Explaining the Predictions of Any Classifier. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 1135-1144.
- [34] Cynthia Rudin. 2019. Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead. Nature Machine Intelligence 1, 5 (2019), 206-215.
- [35] Wojciech Samek, Alexander Binder, Grégoire Montavon, Sebastian Lapuschkin, and Klaus-Robert Müller. 2017. Evaluating the Visualization of What a Deep Neural Network Has Learned. IEEE Transactions on Neural Networks and Learning Systems 28, 11 (2017), 2660-2673.
- [36] Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, and Dhruv Batra. 2017. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. In Proceedings of the 16th International Conference on Computer Vision (ICCV). 618-626.
- [37] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. In Proceedings of the 5th International Conference on Learning Representations (ICLR).
- [38] Xiaoming Shi, Shiyu Wang, Yuqi Nie, Dianqi Li, Zhou Ye, Qingsong Wen, and Ming Jin. 2025. Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts. In Proceedings of the 13th International Conference on Learning Representations (ICLR).
- [39] Avanti Shrikumar, Peyton Greenside, and Anshul Kundaje. 2017. Learning Important Features Through Propagating Activation Differences. In Proceedings of the 34th International Conference on Machine Learning (ICML). 3145-3153.
- [40] Avanti Shrikumar, Peyton Greenside, Anna Shcherbina, and Anshul Kundaje. 2016. Not Just a Black Box: Learning Important Features Through Propagating Activation Differences. arXiv:1605.01713.
- [41] Karen Simonyan, Andrea Vedaldi, and Andrew Zisserman. 2014. Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps. In Proceedings of the 2nd International Conference on Learning Representations (ICLR).
- [42] Mukund Sundararajan, Ankur Taly, and Qiqi Yan. 2017. Axiomatic Attribution for Deep Networks. In Proceedings of the 34th International Conference on Machine Learning (ICML). 3319-3328.

- [43] Zexi Tan, Xiaopeng Luo, Yunlin Liu, and Yiqun Zhang. 2026. Mask the Redundancy: Evolving Masking Representation Learning for Multivariate Time-Series Clustering. In Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI).
- [44] Zexi Tan, Tao Xie, Binbin Sun, Xiang Zhang, Yiqun Zhang, and Yiu-Ming Cheung. 2025. MEET-Sepsis: Multi-Endogenous-View Enhanced Time-Series Representation Learning for Early Sepsis Prediction. In Proceedings of the 22nd Pacific Rim International Conference on Artificial Intelligence (PRICAI). 678-686.
- [45] Sana Tonekaboni, Shalmali Joshi, Kieran Campbell, David Duvenaud, and Anna Goldenberg. 2020. What Went Wrong and When? Instance-Wise Feature Importance for Time-Series Black-Box Models. In Proceedings of the 34th International Conference on Neural Information Processing Systems (NeurIPS). 799-809.
- [46] Hugues Turbé, Mina Bjelogrlic, Christian Lovis, and Gianmarco Mengaldo. 2023. Evaluation of Post-Hoc Interpretability Methods in Time-Series Classification. Nature Machine Intelligence 5, 3 (2023), 250-260.
- [47] Huiqiang Wang, Jian Peng, Feihu Huang, Jince Wang, Junhui Chen, and Yifei Xiao. 2023. MICN: Multi-Scale Local and Global Context Modeling for Long-Term Series Forecasting. In Proceedings of the 11th International Conference on Learning Representations (ICLR).
- [48] Yunshi Wen, Tengfei Ma, Ronny Luss, Debarun Bhattacharjya, Achille Fokoue, and Anak Agung Julius. 2025. Shedding Light on Time Series Classification Using Interpretability Gated Networks. In Proceedings of the 13th International Conference on Learning Representations (ICLR).
- [49] Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, and Mingsheng Long. 2023. TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. In Proceedings of the 11th International Conference on Learning Representations (ICLR).
- [50] Tao Xie, Zexi Tan, Haoyi Xiao, Binbin Sun, and Yiqun Zhang. 2025. DE3S: Dual-Enhanced Soft-Sparse Shape Learning for Medical Early Time-Series Classification. In Proceedings of the 19th IEEE International Conference on Bioinformatics and Biomedicine (BIBM).
- [51] Lexiang Ye and Eamonn J. Keogh. 2009. Time Series Shapelets: A New Primitive for Data Mining. In Proceedings of the 15th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 947-956.
- [52] Ailing Zeng, Muxi Chen, Lei Zhang, and Qiang Xu. 2023. Are Transformers Effective for Time Series Forecasting?. In Proceedings of the 37th AAAI Conference on Artificial Intelligence (AAAI), Vol. 37. 11121-11128.
- [53] Tianping Zhang, Yizhuo Zhang, Wei Cao, Jiang Bian, Xiaohan Yi, Shun Zheng, and Jian Li. 2022. Less Is More: Fast Multivariate Time Series Forecasting with Light Sampling-Oriented MLP Structures. arXiv:2207.01186.
- [54] Zhipeng Zhang, Yiqun Zhang, An Zeng, Dan Pan, Yuzhu Ji, Zhipeng Zhang, and Jing Lin. 2023. Time-Series Data Imputation via Realistic Masking-Guided Tri-Attention Bi-GRU. In Proceedings of the 26th European Conference on Artificial Intelligence (ECAI). 3074-3082.
- [55] Zhipeng Zhang, Yiqun Zhang, An Zeng, Dan Pan, and Xiaobo Zhang. 2023. Learning Hierarchical Representations in Temporal and Frequency Domains for Time Series Forecasting. In Proceedings of the 6th Chinese Conference on Pattern Recognition and Computer Vision (PRCV). 91-103.
- [56] Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, and Rong Jin. 2022. FEDformer: Frequency Enhanced Decomposed Transformer for Long-Term Series Forecasting. In Proceedings of the 39th International Conference on Machine Learning (ICML). 27268-27286.
- [57] Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Y. Zhao, Andrew M. Dai, Zhifeng Chen, Quoc V. Le, and James Laudon. 2022. Mixtureof-Experts with Expert Choice Routing. In Proceedings of the 36th International Conference on Neural Information Processing Systems (NeurIPS). 7103-7114.

## A Complexity Analysis

This section details the per-sample time complexity of AnchorMoE. Let M denote the number of experts, d the hidden dimension, nc the number of classes, B the number of frequency bands, D the number of variables, L the patch length, and P the number of generated patches in the patch grid. The validity mask 𝑚p excludes padded patches from routing normalization, score composition, and loss computation, while the computation is constructed over the generated patch grid.

The total computational cost can be decomposed across the three primary modules. For MVRE, embedding each generated patch, transforming it into the spectral domain, and projecting it across the three views incurs O (PDLd), O (PDL log L), and O ( P ( DBd + d 2 )) complexity, respectively, where the logarithmic factor arises from the fast Fourier transform along the patch length. In the DPAR module, mapping each patch query to a distribution over the M experts and aggregating the posterior anchors requires O (PMd) operations. For RGC, evaluating all M experts and projecting their class logits prior to sparse masking dominates the per-patch overhead, requiring O ( PM ( d 2 + dnc )) . Summing these contributions yields the overall per-sample complexity:

<!-- formula-not-decoded -->

Given that the number of frequency bands satisfies B ≤ L and the expert evaluation term d 2 +dnc strictly dominates the routing term d, Eq. (22) simplifies to O ( PDL(d + log L) + PDBd + PM(d 2 + dnc) ) . Here, the expert evaluation within RGC constitutes the leading cost.

This complexity formulation highlights two critical properties. First, every term is strictly linear with respect to the number of generated patches P, entirely avoiding the O(P 2 ) bottleneck characteristic of standard attention-based encoders. Second, the calibrated terms 𝜋p𝑤p,r𝜅p,r𝑜p,r,c that form the final attribution are explicitly computed during the forward pass. Consequently, extracting patchlevel explanations reuses these intermediate quantities and requires no additional model forward or backward pass, introducing no additional asymptotic cost. AnchorMoE therefore achieves intrinsic interpretability without compromising scalability.

## B Faithfulness Evaluation

Faithfulness is evaluated on four synthetic multivariate datasets with ground-truth temporal evidence masks. Each sample has length 128, four channels, and one of three classes. The base signal is Gaussian noise (std 0.18), and class evidence is inserted as one or two motifs of length 16 into class-dependent channels, drawn from sine, square, triangular, Gaussian-bump, and high-frequency sine patterns. The mask marks only the spans of class-defining motifs. The four datasets share this construction but differ in what competes with the true evidence.

Localized-Context. A single class-defining motif, plus a weak class-dependent offset spanning the last channel that provides context but is left unmarked. It tests whether a method identifies the compact motif rather than spreading importance onto the weak global context.

Composition-Context. Two class-defining motifs, one in each half of the sequence, with the same unmarked global offset. It tests whether a method recovers multiple local units that jointly determine the label.

Distractor. Two class-defining motifs and one strong but labelindependent distractor, deliberately salient yet unmarked. It tests whether a method separates decision-relevant evidence from spurious saliency.

Multi-Distractor. As above, but with three distractors, so that non-causal patterns are more frequent and prominent. It tests localization robustness under such interference.

Evaluation protocol. We train on 900 synthetic samples and evaluate attribution on 300, restricted to correctly classified cases (up to 120 per run), and report mean and standard deviation over three seeds.

Figure 6: Critical difference diagram of the average ranks for 10 methods across 18 UEA datasets, evaluated on ACC (top) and F1 (bottom). AnchorMoE achieves the lowest average rank on both metrics. The shaded bands indicate the Bonferroni-Dunn critical difference relative to AnchorMoE at 𝛼 = 0.05 (CD = 2.563) and 𝛼 = 0.10 (CD = 2.308). All baselines fall outside these intervals.

<!-- image -->

Faithfulness metrics. On real data, where the true evidence is unknown, we evaluate two retention metrics. 𝐼 (20) is the test accuracy of a shared evaluator retrained on the top 20% most important time steps (with remaining steps masked). Gap measures the accuracy drop difference between most-relevant-first (MORF) and least-relevant-first (LERF) removals, with removed segments replaced by train-set means. On synthetic data, where the evidence is known, we report the Area Under the Precision-Recall Curve (AUPRC) over the full attribution ranking, alongside IoU@𝐾 and Precision@𝐾, where 𝐾 is the number of ground-truth patches. For all metrics, a higher value indicates better faithfulness.

## C Significance Test

We statistically validate the performance improvements in Table 1 via a critical difference (CD) analysis over the 18 UEA datasets [9].

Figure 7: Pairwise cosine similarity matrix of posterior anchors for evaluating anchor orthogonality. Each posterior anchor corresponds to a specific expert, computed as the routing-weighted centroid of the evidence tokens assigned to it. The low off-diagonal values indicate reduced expert redundancy, suggesting that different experts capture distinct evidence representations.

<!-- image -->

As shown in Figure 6, AnchorMoE significantly outperforms all nine competitors across the benchmark, with all baselines falling outside the critical difference threshold in both ACC and F1 panels. Specifically, the Friedman test rejects the null hypothesis of equal performance (𝑝 &lt; 0.01), with AnchorMoE achieving the lowest average rank on both ACC (1.42) and F1 (1.28). Given 10 methods, 18 datasets, and AnchorMoE as the control, the Bonferroni-Dunn critical difference is CD = 2.563 at 𝛼 = 0.05. This critical value is derived from the two-sided Bonferroni-corrected normal quantile for 𝑘 - 1 comparisons against the control.

## D Expert Diversity

To verify that DPAR mitigates expert redundancy, Figure 7 visualizes the pairwise cosine similarity 𝑆i,j = cos( ˜𝒂i, ˜𝒂j) between posterior anchors. The off-diagonal values remain consistently low, indicating that the experts avoid feature redundancy and encode distinct evidence directions. The resulting orthogonal separation is prominent on the Multi-Distractor dataset but less pronounced on the Composition-Context dataset, where some anchor pairs exhibit moderate similarity. The observed similarity aligns with the structural characteristics of Composition-Context dataset, as evidence is explicitly shared across regions.