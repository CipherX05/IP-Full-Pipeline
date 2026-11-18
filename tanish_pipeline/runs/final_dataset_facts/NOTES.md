# Facts about the final dataset (18 Nov 2026) - RUN record

Scripts as they were run, with their printed output and the numeric results. NUMBERS ONLY: no dataset file and no feature matrix is here
(`new_test_identity.csv` and the `X_*.npy` caches stayed in the session scratch folder). The scripts read the data from
`Full Pipeline/pMIC_split_Model_Datasets` and the OLD split from `IP/tool/Dataset` by absolute path, and the caches from that scratch folder, so they are
a record of what was executed, not a turnkey re-run.

- `f1a.py` (-> `f1a_out.txt`): overlap of the new TRAIN / TEST with the old ones, and old-vs-new labels.
- `f1b.py` (-> `f1b_out.txt`): nearest-TRAIN identity (project function `ampdesign.similarity.nearest`) of every TEST peptide, new split and old split.
- `f_extract.py`: the 1,190-column matrix with Pfeature's column names, cached outside the repo. `f1d_out.txt`: the columns by module.
- `f1c.py` (-> `f1c_out.txt`, `f1c_results.json`): 5 / 10 / 20-fold CV, test metrics from the SAVED models (no refit), bootstrap CI, identity-bin R2.
- `f2_selectkbest.py` (-> `f2_out.txt`, `f2_results.json`): the one SelectKBest(f_regression, k=100) test. Its settings and decision rule are in its header and were fixed before any CV number existed.
