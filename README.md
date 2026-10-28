# Antibacterial peptide design pipeline (Independent Project)

Agent-guided, VAE- and ESM2-based generation of antibacterial peptide candidates, built on the structure of MAC-AMP without reinforcement learning.
**Prototype.** Everything generated is a *computational candidate*: nothing has been synthesised or tested in a lab.

| Folder / file | What it is |
|---|---|
| [`tanish_pipeline/`](tanish_pipeline/README.md) | Our code: pMIC regressor, V1 (de novo VAE), V2 (seed-guided, frozen ESM2) and a random-edit baseline, the MAC-AMP port (tools + LLM review + Stage-0 score), scripts, tests, and the outputs of the runs (`runs/`). |
| [`MAC-AMP_v1-main/`](MAC-AMP_v1-main/README.md) | The upstream MAC-AMP code (Zhou et al., ICLR 2026, MIT licence), **unmodified**. Kept because two tests compare our port with its files. |
| [`CLAUDE.md`](CLAUDE.md) | Project context: decisions, open items, what is verified and what is not, and the numbers of every run. Read this first. |

## Not in this repository
* **The data.** The code expects the project's `Extracellular_Natural_TRAIN.csv` / `_TEST.csv` (columns `Sequence`, `pMIC`; 1,580 / 395 peptides, random split). Point `data:` in `tanish_pipeline/config.yaml` at your copy. The tests use synthetic toy data and need no files.
* **API keys.** The Gemini key is read from the environment variable `GEMINI_API_KEY` at call time and is never written to a file. Qwen runs locally through Ollama (`qwen3.5:9b`).
* **Model weights and structures.** ESM2 and ESMFold are downloaded by `transformers`; the 20 MB regressor of the V2-vs-random runs is rebuilt with `configs/repro_paac_soc_etr.yaml` (the Pfeature extraction needs the author's vendored Pfeature copy, see `tanish_pipeline/README.md`).

## Tests
```
pip install -r tanish_pipeline/requirements.txt
cd tanish_pipeline && python -m pytest tests
```
On the author's PC (Windows 11, Python 3.11.9, torch 2.6, transformers 5.5.3, 28 Oct 2026): 334 passed, 1 skipped (the skipped test needs the Pfeature copy).
