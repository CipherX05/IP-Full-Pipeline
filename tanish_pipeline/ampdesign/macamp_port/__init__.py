"""MAC-AMP module 1 (property signals), module 2 (AI peer review) and the Stage-0 ranking score, ported into this project.

Upstream: https://github.com/CLMFAP/MAC-AMP_v1 (MIT licence, copy in LICENSE_MAC-AMP.txt). The clone is read-only; every file here says
which upstream file and function it comes from and what was changed. Files that are NOT ported (ours) are marked "OURS".

Ported (upstream names kept):
  mic_hill_mapping.py            utils/mic_hill_mapping.py                         Hill score Sa = 1 / (1 + MIC)
  evaluation_biopython.py        evaluation_biopython.py                           ProtParam summary
  predictor.py                   macrel_predictor/predictor.py                     Macrel AMP probability Sb (verbatim)
  evaluation_service.py          evaluation_service.py                             macrel_predict, toxinpred3_predict, omegafold_predict,
                                                                                    extract_plddt_from_pdb, foldseek_compare, foldseek_similarity_score,
                                                                                    predict_mic, predict_mic_score, compute_rewards (Stage 0), Evaluator
  area_chair_calculate_helper.py utils/area_chair_calculate_helper.py              Area Chair maths (verbatim)
  perplexity_helper.py           utils/perplexity_helper.py                        recomputes [Score_*] from the reviewer's tags (opt-in)
  discussion_agents.py           discussion_agents.py                              LLMWrapper (Ollama, Gemini), ExpertAgent, MetaReviewAgent, run_pipeline
  prompt/                        utils/prompt/*_en.txt, CoreWordList_en.json       AREA_CHAIR_AGENT_en.txt and CoreWordList_en.json byte for
                                                                                    byte; INDEPENDENT_REVIEWER_AGENT_en.txt with TWO edits
                                                                                    (27 Oct 2026, see discussion_agents.py header change 10):
                                                                                    "Chinese comment" -> "English comment", and one provision
                                                                                    about a missing Foldseek similarity

OURS (not upstream code):
  boundary.py        the single place where our pMIC (negative log10 of MIC in uM, HIGHER = MORE POTENT) is converted to upstream's
                     MIC in ug/mL (LOWER = better). Nothing inside the ported files converts anything.
  esmfold_structure.py   thin ESMFold structure predictor that returns pLDDT on upstream's 0-1 scale and writes PDB files.
  _macrel_runner.py      runs predictor.py inside a separate virtual environment (scikit-learn 1.2.2) because the pickled Macrel model
                         cannot be loaded by scikit-learn 1.8.

Upstream's released code cannot run as is (main_workflow.py imports modules that are not in the repo). Nothing here imports it.
"""
