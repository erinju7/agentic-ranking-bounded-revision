# Archive: earlier exploratory work

These files are retained for provenance only. They are **not** used to produce any result reported in the dissertation.

| Area | Files |
|---|---|
| Horizon 2020 call matching (RQ1/RQ2 architecture experiments) | `scripts/rq1_*`, `scripts/rq2_*` (except `rq2_core.py`, which remains in the main pipeline), `docs/agentic_architecture_experiment_design.md` |
| CORDIS and EU Funding & Tenders data utilities | `clean_cordis_data.py`, `cordis_tfidf_poc.py`, `fetch_topic_*.py`, `audit_header_coverage.py`, `build_*` dataset builders, `run_leakage_audit.py`, `analyze_profile_ablation.py`, `diagnose_eval_sample.py`, `configs/experiment_config.json` |
| Retrieval prototypes | `retriever.py`, `retrieval_api.py` (FastAPI service), `rq2_single_agent_langgraph_baseline.py` (LangGraph), `non_agentic_toy_search_baseline.py`, `export_copilot_knowledge_file.py` |
| Other benchmarks probed and set aside | `trec_ct_*.py`, `build_trec_ct_*.py` (TREC Clinical Trials 2022), `musique_mvp.py` (MuSiQue) |
| Early BRIGHT proofs of concept | `bright_mvp.py`, `bright_concept_mvp.py`, `bright_domain_eval.py` |

Files were moved unchanged from `scripts/`, `configs/` and `docs/`; relative paths and imports inside them assume their original locations.
