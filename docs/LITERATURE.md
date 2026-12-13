# Evidence review and publication assessment

See the [dated protocol supplement](PROTOCOL_SUPPLEMENT.md) for the closest implementation, the additional comparator and checkpoint archiving.

**Search date:** 13 December 2026. **Scope:** targeted public literature review of musculoskeletal image classification, anatomy-conditioned evidence pooling and hierarchical MIL. Earlier searches in Crossref, Europe PMC and OpenAlex checked direct MultiBoneX use. The present mechanism review used web-indexed primary papers, conference records, PubMed/PMC and arXiv, with follow-up searches for method and author names. It is a scoping review. Coverage can miss unindexed work and different terminology.

### Search log

| Query family | Selection decision |
|---|---|
| MultiBoneX, dataset DOI, versioned filenames, joint classification | Count applications with experimental use of the assembled release. Index mirrors and upstream datasets do not establish use. |
| Fracture OR musculoskeletal radiograph + MIL, body-part attention, anatomical routing, weak labels | Prioritize actual implementations, image versus study supervision, and what the model pools. Follow HAMIL-Net from conference abstract to journal article. |
| Anatomy-guided/structured MIL, class queries, local pooling + chest X-ray, knee OA, attention | Include cross-domain architecture precedents even when disease and targets differ. |
| Reproducibility, labels, external wrist validation | Prioritize original resource documentation and reporting guidance. Refresh scholarly and engineering database searches before submission and record new inclusions. |

### Closest precedents and their implications

| Primary source | What overlaps | Remaining distinction or required comparison |
|---|---|---|
| [Ahmad et al., Diagnostics 2026](https://www.mdpi.com/2075-4418/16/17/2841) | Single X-ray, 11 body regions, 22 joint classes, B3 + CBAM, collapsed binary evaluation, Grad-CAM. V1 test accuracy 75.03%, macro-F1 73.45%. | Exact task precedent. Reimplement on V2 and label the resulting score as a matched V2 run. |
| [HAMIL-Net, Military Medicine 2023](https://pubmed.ncbi.nlm.nih.gov/37948284/) and [2022 RSNA abstract](https://archive.rsna.org/2022/92200000.html) | Hierarchical attention and MIL in orthopedic injuries. Multi-view study design. Conference report describes body-part discrimination and selection among views and regions. | Strongest musculoskeletal conceptual overlap. Our unit is one image with a global body-region label. Isolate the effect of the region on pooling within that image. A faithful multi-view reproduction requires reliable study/view linkage. |
| [ASH-MIL, Kim et al., September 2026 preprint](https://arxiv.org/abs/2609.33520) | Explicit anatomy-structured observation branches and hierarchical MIL for weakly supervised disease evidence. | Uses cardiac/pulmonary/agnostic branches and soft spatial priors inside chest images. Our 11 alternatives index which body part the entire radiograph shows and define a joint output distribution. Cite as a preprint. |
| [FAD-MIL, Scientific Reports 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13128927/) | Image-label training and local fracture features with dual-stream MIL. | Strong disease-specific baseline. Port its aggregation to the shared encoder, document deviations and call it an adaptation. |
| [Body-part-aware Xception–Swin, Journal of Imaging 2026](https://www.mdpi.com/2313-433X/12/7/298) | Body-part recognition followed by region-specific abnormality classification. | Test hard routing versus probabilistic combination and pre-pooling versus post-pooling anatomy. Published metrics use different populations. |
| [Chang and Lombaert, anatomically focused knee patches](https://shape.polymtl.ca/lombaert/MICCAI-ShapeMI-Chang-KL-Grading-2025.pdf) | Anatomy-specific patches for radiographic grading. | Fixed single-joint context motivates a comparison with selection learned solely from whole-image labels across body regions. |
| [Ilse et al., attention MIL](https://proceedings.mlr.press/v80/ilse18a.html) | Learned attention to pool unordered local instances using bag labels. | Establishes the generic shared-pooling control. |
| [AnaXNet](https://arxiv.org/abs/2105.09937) and [anatomy-guided weakly supervised localization](https://arxiv.org/abs/2206.12704) | Cross-domain precedents for anatomically structured finding prediction and spatial evidence. | Distinguish anatomy inside a chest image from the whole-image body-region label provided here. |
| [Kutbi et al., cross-region transfer](https://www.nature.com/articles/s41598-026-37516-9) | Evaluates how musculoskeletal abnormality classification varies across body regions. | Cross-region zero-shot transfer answers a separate question. This study evaluates supervised regions represented in development. |

### Verdict

One verified direct V1 application and no verified V2 application were found in the searches to date. V2 was released on 12 December 2026. Its recency makes this an especially weak basis for a priority claim. Generic anatomy-aware MIL, fracture MIL, joint classification and hierarchical attention have published precedents.

The defensible candidate contribution is a controlled test of **where body-region information enters the model**. Both competitors know anatomy and learn from the same labels. One combines patches first and uses anatomy in the decision head. The other uses anatomy to change relative patch contributions before pooling. Both use the same joint probability construction. The novelty lies in this narrow design and its evidence on single-image, multi-region status classification. The review did not establish that the precise implementation is globally unprecedented.

A Q2/Q3 applied imaging or biomedical computing journal is a reasonable target if the effect beats strong controls, has useful magnitude and uncertainty, survives split/encoding checks, and preferably transfers to an independent cohort. Architecture alone cannot support an acceptance probability. A null comparison supports a benchmark or negative finding only if the evaluation itself is informative. Verify the journal by ISSN in the [Master Journal List](https://mjl.clarivate.com/) and the required JCR year/category in [Journal Citation Reports](https://clarivate.com/academia-government/scientific-and-academic-research/research-funding-analytics/journal-citation-reports/). Check university policy about SCIE, category selection and date of eligibility. Use [CLAIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/) for reporting.
