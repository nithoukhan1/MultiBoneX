# Optional extension · Learning the added value of regional attention

Research proposal, 17 December 2026. This is a new exploratory branch following [the frozen-checkpoint checks](../results/phase12_attention/README.md). It has no training results. The existing confirmation draft remains separate.

## Question

Can attention help rank a positive image ahead of a negative one from the same anatomy beyond what equal pooling can achieve? The current model can get a good accuracy score by moving many scores across a decision boundary. Its spatial attention receives no direct objective for improving the ordering of positive versus negative examples relative to a simpler representation.

## Candidate mechanism

Keep the existing ConvNeXt-Tiny 7 × 7 backbone, anatomy head and eleven candidate embeddings. Let h_i be the 128-dimensional features at each of 49 positions. For candidate anatomy r compute the following.

- Uniform evidence is the average u of all h_i. A conditional classifier produces the baseline status logit b_r from u and the region embedding. Supervise this baseline directly on the known training region.
- The correction input is d_r = Σ_i (a_ri − 1/49) h_i, where a_ri is a normalized regional attention weight. This is exactly the attended feature minus the uniform feature. A small bounded correction c_r = C tanh(v_rᵀ d_r / C) uses a bias-free linear projection, so equal weights give exactly zero correction. A candidate-specific constant cannot enter via a bias term, though learned features can still encode shortcuts.
- The final status logit is s_r = b_r + c_r. Keep the original joint probability product and sum across regions for marginal status. One image is sufficient for inference.

During training draw positive and negative images from the same anatomy and distinct similarity families, as the existing sampler already does. For each pair calculate the positive-minus-negative score gap under three settings.

1. Use each image’s own regional map to get D_own.
2. Use uniform weights, equivalent to disabling the correction, to get D_uniform.
3. Exchange the two regional maps while keeping each image's features unchanged to get D_swap.

One candidate extra loss is max(0, m + stop_gradient(max(D_uniform, D_swap)) − D_own). For this loss alone, detach baseline logits, feature values and the correction readout parameters, backpropagating through the own-map scorers with detached feature inputs. Keep the ordinary anatomical, baseline status and corrected status losses fully trainable. A stronger comparison variant applies the auxiliary term only when the uniform baseline orders the pair incorrectly or with a small margin, to avoid increasing confidence on easy pairs. Choose one variant before training. A fixed exploratory starting point would use C = 1 logit, margin m = 0.1, auxiliary weight 0.1 and equal weighting of the two status losses. These values are choices to validate, not established settings.

This changes the training signal from ordinary ranking on final scores to feedback about the additional margin achieved by the original attention. A region-wide constant shift cancels within each same-region pair. The uniform reference prevents earning credit solely by degrading a swapped prediction. Detachment restricts direct gradients, but cannot rule out joint adaptation or spurious cues. A larger margin can reflect score scaling without better ranking. Evaluate performance on natural inputs.

## Experiment sequence

Keep the same split, batches, pretrained weights, 35-epoch cap, patience seven and seeds 17, 41 and 73. No official test access. Use descriptive paired family intervals and report each seed. Preserve 12B, the conventional references and both shared controls.

| Order | Experiment | New fits | Question |
|---|---|---:|---|
| 1 | Train the original 12B head with uniform pooling throughout | 3 | Does training without spatial weights retain the performance? |
| 2 | Centered correction and baseline supervision, no ranking loss | 3 | Does the architecture alone help? |
| 3 | Same correction with ordinary within-region pairwise ranking | 3 | Is a conventional ranking loss enough? |
| 4 | Same correction with ranking relative to uniform pooling only | 3 | Does an explicit reference matter? |
| 5 | Same correction with both uniform and exchanged-map references | 3 | Does the same-anatomy swap add measurable benefit? |

These are 15 optional new ConvNeXt-Tiny fits if pursued in full. Review the uniform baseline first. Before scaling, verify exact zero correction for uniform attention, correct pair ordering, disjoint families, no auxiliary gradients into the baseline or swapped path, normalized joint probabilities, reproducibility and checkpoint integrity. Track how often the swapped comparator exceeds uniform. If this rarely happens, the two-reference loss may reduce to the uniform-reference version.

Prioritize regional AUROC against 12B, plain ConvNeXt-Tiny and ordinary ranking. Report joint macro F1, accuracy, Brier, sensitivity, specificity, cost and per-region effects. Do not advance a complex method on the basis of a larger swap penalty alone. If a simple method performs as well, give that comparator full credit and preserve the controlled empirical study. A second-backbone replication would be a later decision.

## Prior art and scope

[Class-specific residual attention](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhu_Residual_Attention_A_Simple_but_Effective_Method_for_Multi-Label_Recognition_ICCV_2021_paper.pdf) already combines global and class-specific visual evidence. [Counterfactual Attention Learning](https://arxiv.org/abs/2108.08728) measures and optimizes attention effects. [Chraki et al., MIDL 2026](https://proceedings.mlr.press/v315/chraki26a.html) extend attention intervention to medical multiple-instance learning. [Yuan et al.](https://openaccess.thecvf.com/content/ICCV2021/papers/Yuan_Large-Scale_Robust_Deep_AUC_Maximization_A_New_Surrogate_Loss_and_ICCV_2021_paper.pdf) establish direct discrimination optimization in medical image classification. [MURA Fusion](https://github.com/srhn45/mura-fusion) describes anatomical specialization in public code.

The narrow novelty hypothesis concerns supervising a bounded anatomy-specific correction using within-region positive-negative margins against both a uniform reference and a matched map exchange. No priority claim is established. A focused search did not establish that this exact construction was previously evaluated on MultiBoneX. It cannot establish clinical validity, lesion localization or publication eligibility.
