# DARE-KGC

DARE-KGC builds on [ProgKGC](https://github.com/0214ZhuangLi/ProgKGC) for knowledge graph completion. It trains a text dual encoder first, then incorporates one-hop graph structure.

- **DIRM (DRAM in the code)** uses relation self-attention to enhance inverse queries before graph aggregation.
- **BRNQ** uses the enhanced queries to retrieve hard negatives from a FIFO queue of earlier inverse targets. It matches relations, excludes known training answers and ranks the remaining candidates by similarity. It is inactive at inference.

Both the full model and the DIRM-only ablation are implemented. This release does not include the authors' experiment settings or checkpoints.

## Setup

Use Python 3.10 or 3.11 and a CUDA-compatible PyTorch installation for full training.

```bash
git clone https://github.com/yefrom/DAREKGC.git
cd DAREKGC
python -m pip install -r requirements.txt
```

WN18RR is preprocessed in `WN18RR/`. For FB15k-237, place `train.txt`, `valid.txt`, `test.txt`, `FB15k_mid2name.txt` and `FB15k_mid2description.txt` under `data/FB15k237/`, then run `python preprocess.py --task FB15k237`.

## Usage

Run `python main.py --help` for the available arguments. Supply your own training options on the command line or in a local `@FILE` (one option and its value per line). Keep this file and checkpoints outside version control.

```bash
bash scripts/train_dare.sh WN18RR @/path/to/full.args
bash scripts/train_dram.sh WN18RR @/path/to/dirm.args
bash scripts/eval.sh /path/to/model_last.mdl WN18RR
```

Replace `WN18RR` with `FB15k237` for the other dataset. Omit queue options from the DIRM-only file. Evaluation builds the graph and cache from training triples and reports forward, backward and average filtered rankings.
