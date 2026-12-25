# DARE-KGC

DARE-KGC builds on [ProgKGC](https://github.com/0214ZhuangLi/ProgKGC) for knowledge graph completion. It trains a text dual encoder first, then incorporates one-hop graph structure.

- **DIRM (DRAM in this code):** self-attention over relation embeddings builds a relation memory. Only inverse queries receive the residual update before graph aggregation. Both prediction directions are trained and evaluated.
- **BRNQ:** the full method retrieves hard negatives from historical target embeddings by matching the inverse relation, filtering known training facts and ranking candidates with the enhanced query.

**This release runs BASE + DIRM only.** BRNQ will be released separately. The commands below do not reproduce full DARE-KGC scores.

## Setup

Use Python 3.10 or 3.11 and a CUDA-compatible PyTorch installation for full training.

```bash
git clone https://github.com/yefrom/DAREKGC.git
cd DAREKGC
python -m pip install -r requirements.txt
```

WN18RR is preprocessed in `WN18RR/`. For FB15k-237, place `train.txt`, `valid.txt`, `test.txt`, `FB15k_mid2name.txt` and `FB15k_mid2description.txt` under `data/FB15k237/`, then run `python preprocess.py --task FB15k237`.

## Train and evaluate

```bash
bash scripts/train_dram.sh WN18RR
bash scripts/eval.sh checkpoint/WN18RR_DRAM_68/model_last.mdl WN18RR

bash scripts/train_dram.sh FB15k237
bash scripts/eval.sh checkpoint/FB15k237_DRAM_68/model_last.mdl FB15k237
```

| Dataset | Batch size | Epochs | Structure start (zero-based) | Learning rate |
| --- | ---: | ---: | ---: | ---: |
| WN18RR | 768 | 50 | 30 | 5e-5 |
| FB15k-237 | 512 | 10 | 5 | 1e-5 |

Defaults: `bert-base-uncased`, seed 68, two memory heads and residual weight 0.1. For a smaller run, append `--batch-size 64 --model-dir checkpoint/small` to training. Use `--pretrained-model PATH` for a local BERT directory.

Evaluation builds the graph and embedding cache from training triples only. Filtered ranking excludes other known answers across all splits. Graph reranking uses weight 0.05 (5 hops on WN18RR, 2 on FB15k-237). Forward, backward and average metrics are saved beside the checkpoint.
