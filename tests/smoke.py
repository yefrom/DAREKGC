"""Offline CPU check of both training phases and filtered evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def tiny_inputs(folder):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    torch.manual_seed(42)
    words = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'inverse', 'links']
    names = [f'node{i}' for i in range(12)]
    words.extend(names)
    vocab = folder / 'vocab.txt'
    vocab.write_text('\n'.join(words) + '\n', encoding='utf-8')
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(folder)
    config = BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32)
    BertModel(config).save_pretrained(folder)
    entities = [dict(entity_id=n, entity=n + '_NN_1') for n in names]
    (folder / 'entities.json').write_text(json.dumps(entities), encoding='utf-8')
    for step, split in enumerate(('train', 'valid', 'test'), 1):
        triples = []
        for i, head in enumerate(names):
            tail = names[(i + step) % len(names)]
            triples.append(dict(head_id=head, head=head, relation='links', tail_id=tail, tail=tail))
        (folder / f'{split}.txt.json').write_text(json.dumps(triples), encoding='utf-8')


def check(folder, task, queue):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
               OMP_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    output = folder / task
    common = ['--task', task, '--data-dir', str(folder)]
    variant = ['@configs/brnq.args', '--use-brnq'] if queue else ['--no-use-brnq']
    subprocess.run([sys.executable, 'main.py', f'@configs/{task.lower()}.args',
                    *common, *variant, '--model-dir', str(output), '--pretrained-model',
                    str(folder), '--seed', '42', '--epochs', '2', '--workers', '0',
                    '--structure-start-epoch', '1', '--batch-size', '4'], cwd=ROOT, env=env, check=True)
    checkpoint = output / 'model_last.mdl'
    subprocess.run([sys.executable, 'evaluate.py', *common, '--eval-model-path',
                    str(checkpoint)], cwd=ROOT, env=env, check=True)
    report = output / f'metrics_test.txt.json_{checkpoint.name}.json'
    lines = report.read_text(encoding='utf-8').splitlines()
    for i, label in enumerate(('forward', 'backward', 'average')):
        prefix, payload = lines[i].split(': ', 1)
        scores = json.loads(payload)
        if prefix != f'{label} metrics' or not 0 < scores['mrr'] <= 1:
            raise ValueError(lines[i])
    print(f'{task} (BRNQ={queue}): training and bidirectional evaluation passed')


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tiny_inputs(folder)
        check(folder, 'WN18RR', False)
        check(folder, 'FB15k237', True)
