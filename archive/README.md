# Archive: earlier exploratory work

These files are retained for provenance only. They are **not** used to produce any result reported in the dissertation.

| Area | Files |
|---|---|
| Horizon 2020 call matching (RQ1/RQ2 architecture experiments) | `scripts/rq1_*`, `scripts/rq2_*` (except `rq2_core.py`, which remains in the main pipeline), `docs/agentic_architecture_experiment_design.md` |
| CORDIS and EU Funding & Tenders data utilities | `clean_cordis_data.py`, `cordis_tfidf_poc.py`, `fetch_topic_*.py`, `audit_header_coverage.py`, `build_*` dataset builders, `run_leakage_audit.py`, `analyze_profile_ablation.py`, `diagnose_eval_sample.py`, `configs/experiment_config.json` |
| Retrieval prototypes | `retriever.py`, `retrieval_api.py` (FastAPI service), `rq2_single_agent_langgraph_baseline.py` (LangGraph), `non_agentic_toy_search_baseline.py`, `export_copilot_knowledge_file.py` |
| Other benchmarks probed and set aside | `trec_ct_*.py`, `build_trec_ct_*.py` (TREC Clinical Trials 2022), `musique_mvp.py` (MuSiQue) |
| Early BRIGHT proofs of concept | `bright_mvp.py`, `bright_concept_mvp.py`, `bright_domain_eval.py` |
| Superseded BRIGHT runs on earlier backbones (before the pinned `claude-haiku-4-5-20251001` primary) | `bright_competing_hypotheses.py`, `bright_ch_anchor.py`, `bright_backbone_bc.py`, `bright_final_stats.py`, `bright_ablation.py`, `bright_ablation_analysis.py`, `bright_backbone_gemini_clean.py`, `bright_headroom_bcd.py`, `orchestrate_headroom.py`, `run_headroom_domains.sh`, `run_split_AD.py`, `pooled_backbones.py`, `fixes_phase4.py`, `baseline_gain_correlation.py` |
| Addendum for queries outside the eligibility criterion (not reported) | `build_split_pools_addendum.py`, `run_split_addendum.py`, `run_biology_addendum.py`, `combine_addendum.py` |

Files were moved unchanged from `scripts/`, `configs/` and `docs/`; `docs/EXPERIMENT_FREEZE.md` §9 still documents the original frozen pipeline that some of them formed. relative paths and imports inside them assume their original locations.
