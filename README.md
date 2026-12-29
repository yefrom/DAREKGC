# DARE-KGC

DARE-KGC builds on [ProgKGC](https://github.com/0214ZhuangLi/ProgKGC) for knowledge graph completion. It trains a text dual encoder first, then incorporates one-hop graph structure.

- **DIRM** (called DRAM in the code) uses relation self-attention to enhance inverse queries before graph aggregation.
- **BRNQ** uses the enhanced queries to retrieve hard negatives from a FIFO queue of earlier inverse targets. It matches relations, excludes known training answers and ranks the remaining candidates by similarity. It is inactive at inference.


## Setup

Use Python 3.10 or 3.11, PyTorch >=2.2,<3, Transformers >=4.40,<4.50, NumPy >=1.23,<2 and tqdm >=4.62. Install a CUDA-compatible PyTorch build for full training. Run commands from the repository root.

```bash
git clone https://github.com/yefrom/DAREKGC.git
cd DAREKGC
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tests/smoke.py
```

WN18RR is preprocessed in `WN18RR/`. For FB15k-237, place `train.txt`, `valid.txt`, `test.txt`, `FB15k_mid2name.txt` and `FB15k_mid2description.txt` under `data/FB15k237/`, then run `python preprocess.py --task FB15k237`.

The offline CPU smoke test uses a tiny random BERT and synthetic triples. It checks both training phases, checkpoint loading and filtered forward/backward evaluation, not benchmark accuracy.

## Train and evaluate

The dataset files follow the [ProgKGC training scripts](https://github.com/0214ZhuangLi/ProgKGC/tree/4e1af60c877895d56cb241b1af1072db8dfa9485/scripts) with DIRM and optional BRNQ. The first run downloads BERT; use `--pretrained-model /path/to/bert` for a local copy. Seed 42 is an example.

```bash
bash scripts/train_dare.sh WN18RR @configs/wn18rr.args @configs/brnq.args --seed 42
bash scripts/train_dram.sh WN18RR @configs/wn18rr.args --seed 42
bash scripts/train_dare.sh FB15k237 @configs/fb15k237.args @configs/brnq.args --seed 42
bash scripts/eval.sh checkpoint/WN18RR_DARE/model_last.mdl WN18RR
```

With or without preset files, DIRM and one-hop aggregation start at epoch index 30 for WN18RR and 5 for FB15k-237 (zero-based). For shorter runs, set `--structure-start-epoch` below `--epochs`.

The WN18RR preset uses a batch size of 512. Append `--batch-size 768` to match the batch size reported in DARE-KGC.

For paired FB15k-237 runs use the same batch size and seed for both scripts (64/128/256/512; seeds 68/5/928). Use a separate `--model-dir` per run. The DIRM-only script takes no queue options. Default outputs are in `checkpoint/<task>_DARE/` or `checkpoint/<task>_DRAM/`; evaluation writes forward, backward and average metrics beside the selected checkpoint.

For a lower-memory start, omit the `@configs/...` files or override `--batch-size` and `--workers`. These changes are not equivalent to the reported runs. See `python main.py --help` for all options.
