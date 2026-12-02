# Scripts index

All scripts live in this one folder because they import each other by module name and resolve data paths relative to the repository root. They are grouped here by role.

## Shared
| Script | Role |
|---|---|
| `rq2_core.py` | Model clients (Gemini, Anthropic), JSON extraction from model output, token cost accounting |
| `oai_client.py` | OpenAI compatible client for open weight models (Together, Fireworks, Groq and others) |

## Study 1: BRIGHT reranking

**Data preparation**
| Script | Role |
|---|---|
| `bright_hardpool_baseline.py` | Builds and freezes the Biology 100 document pools (gold documents plus TF–IDF hard negatives) |
| `build_split_pools.py` | Builds the pools for Earth Science, Psychology and Sustainable Living with the same construction |

**Ranking designs A/B/C/D**
| Script | Role |
|---|---|
| `bright_backbone.py` | Prompts for A (single pass) and D (anchor and edit), the Claude client, ranking repair and statistics helpers |
| `bright_finalize_measure.py` | Prompts for B (concept first) and C (alternative interpretation) |
| `bright_backbone_bc.py` | Adds B and C to the backbone comparison |
| `bright_clean_split.py` | **Main runner**: A/B/C/D on any domain and backbone, with failure logging, complete case analysis and model version capture |

**Baselines**
| Script | Role |
|---|---|
| `bright_bm25_baseline.py` | BM25 lexical reranker |
| `bright_crossencoder_baseline.py` | MS MARCO cross encoder reranker |

**Controls and ablations**
| Script | Role |
|---|---|
| `bright_ablation_haiku.py` | Component ablation of D (anchor, concept, surface) |
| `bright_selfconsistency_haiku.py` | Call matched control: repeating A as many times as D calls the model |
| `bright_anchor_visibility.py` | Whether D sees the anchor ranking, crossed with a correct or degraded anchor |

**Cross model panel**
| Script | Role |
|---|---|
| `model_precheck.py` | Small sample check before admitting a backbone to the panel |
| `panel_ad.py` | A versus D across the ten backbones |

**Analysis**
| Script | Role |
|---|---|
| `aggregate_haiku_reps.py` | Aggregates the five replicates across the four domains |
| `bright_headroom_analysis.py`, `bright_headroom_haiku.py` | Pre-registered headroom analysis |
| `bright_cost_profile.py` | Token cost and latency per design |
| `bright_error_capture.py` | Captures per query outputs for the error analysis |
| `sensitivity_cat5.py`, `sensitivity_cat5_human.py` | Error taxonomy sensitivity check (model labels and human labels) |

## Study 2: proposal to funding call matching

**Data**
| Script | Role |
|---|---|
| `build_study2_annotation.py` | Builds the blinded annotation package for the expert reference |

**Systems**
| Script | Role |
|---|---|
| `study2_match.py` | Shared matcher components and per pair matching |
| `study2_match_listwise.py` | Listwise A/B/C/D over each proposal's six calls (main Study 2 result) |
| `study2_decomposed.py` | Decomposed four agent matcher (System E) |
| `study2_dependency.py` | Information dependency probe (IND versus DEP) |
| `run_study2_rubric.sh` | Re-runs Study 2 with the frozen rubric |

**Scoring**
| Script | Role |
|---|---|
| `score_study2_listwise.py` | nDCG, Hit@1, MRR and weighted kappa against the expert |
| `score_study2_listwise_multiseed.py` | Aggregates listwise scores across seeds |
| `score_study2_unified.py` | One comparison across all Study 2 architectures |
| `score_study2_pairwise_reps.py` | Kappa across replicates for the pairwise arms |
| `score_study2_vs_human.py` | Agreement with the second human annotator |
| `bootstrap_study2_kappa.py` | Bootstrap 95% confidence intervals for kappa |

Earlier exploratory and superseded scripts are in [`../archive/`](../archive/README.md).
