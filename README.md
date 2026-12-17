# MultiBoneX classification study

**17 December 2026** · [Phase 13 results and decision](results/phase13/README.md) · [Kaggle instructions](docs/PHASE_13.md) · [Phase 12 results](results/phase12/README.md) · [Phases 09–11](results/cross_backbone/README.md) · [Proposed Phase 13 review](docs/PHASE_13_REVIEW.md). The official test remains closed.

**Working title**  
*Anatomy-Conditioned Multiple-Instance Learning for Joint Region and Abnormality-Status Classification on MultiBoneX V2*

One radiograph produces a distribution over 11 body regions and positive/negative status. The experiment asks whether using the candidate body region when pooling local features improves status discrimination within regions. Status follows the source labels in the release.

| Project record | Contents |
|---|---|
| [Study protocol](docs/STUDY_PLAN.md) | Motivation, architecture diagram, implementation, comparisons, evaluation and figures |
| [Protocol supplement](docs/PROTOCOL_SUPPLEMENT.md) | Closest public implementation, seventh baseline, training defaults and checkpoint archive |
| [Evidence review](docs/LITERATURE.md) | Dated searches, closest published work, claim boundaries and publication assessment |
| [Experiment operations](docs/RUNBOOK.md) | Directory conventions, GitHub and Kaggle handoff, saved versions, artifacts and verification |
| [Progress tracker](docs/TRACKER.md) | Completed work, next milestones and run ledger |

**Development stage**. Twenty-one development runs verified. See the [four-model comparison](results/wide/README.md) and [proposed confirmation plan](docs/CONFIRMATION_PLAN.md). The official test set remains closed. Use the [versioned dataset](https://doi.org/10.6084/m9.figshare.29936561.v2) and follow the originating providers’ terms.
