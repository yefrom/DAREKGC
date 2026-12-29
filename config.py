import os
import random
import torch
import argparse
import math
import shlex
import warnings

import torch.backends.cudnn as cudnn


class ArgumentParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, line):
        return shlex.split(line, comments=True)


parser = ArgumentParser(description='DARE-KGC: DIRM with optional BRNQ',
                        epilog='Training defaults are starter settings, not paper reproduction presets.',
                        allow_abbrev=False, fromfile_prefix_chars='@')
parser.add_argument('--task', choices=('WN18RR', 'FB15k237'), default='WN18RR')
parser.add_argument('--pretrained-model',
                    help='Model ID or local directory (training: bert-base-uncased; evaluation: checkpoint)')
parser.add_argument('--data-dir', help='Directory containing the preprocessed splits')
parser.add_argument('--model-dir', help='Checkpoint directory')
parser.add_argument('--eval-model-path', help='Checkpoint for filtered test ranking')
parser.add_argument('--batch-size', type=int, default=32)
parser.add_argument('--epochs', type=int, help='Training epochs (default: WN18RR 50, FB15k237 10)')
parser.add_argument('--structure-start-epoch', type=int,
                    help='Zero-based start of DIRM and one-hop GNN (default: WN18RR 30, FB15k237 5)')
parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--seed', type=int)
parser.add_argument('--workers', type=int, default=0)
parser.add_argument('--rerank-n-hop', type=int)
parser.add_argument('--neighbor-weight', type=float, default=0.0)
parser.add_argument('--use-amp', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--warmup', default=400, type=int, metavar='N',
                    help='warmup steps')
parser.add_argument('--max-to-keep', default=5, type=int, metavar='N',
                    help='max number of checkpoints to keep')
parser.add_argument('--grad-clip', type=float, default=10.0, metavar='N',
                    help='gradient clipping')
parser.add_argument('--dropout', type=float, default=0.1, metavar='N',
                    help='dropout in relation memory')
parser.add_argument('--t', type=float, default=0.05,
                    help='temperature parameter')
parser.add_argument('--eval-every-n-step', default=10000, type=int,
                    help='evaluate every n steps')
parser.add_argument('--pre-batch', type=int, default=0)
parser.add_argument('--pre-batch-weight', type=float, default=0.5,
                    help='the weight for logits from pre-batch negatives')
parser.add_argument('--max-num-tokens', type=int, default=50,
                    help='maximum number of tokens')
parser.add_argument('--lr-scheduler', default='linear', choices=['linear', 'cosine'],
                    help='Lr scheduler to use')
parser.add_argument('--wd', '--weight-decay', type=float, default=1e-4,
                    metavar='W', help='weight decay',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=20, type=int,
                    metavar='N', help='print frequency')
parser.add_argument('--relation-memory-weight', '--relation_memory_weight',
                    dest='relation_memory_weight', type=float, default=0.1,
                    help='residual weight for dynamic relation memory injection')
parser.add_argument('--relation-memory-heads', '--relation_memory_heads',
                    dest='relation_memory_heads', type=int, default=2,
                    help='attention heads used by dynamic relation memory')

parser.add_argument('--additive-margin', type=float, default=0.02)
parser.add_argument('--pooling', choices=['mean', 'cls', 'max'], default='mean')
parser.add_argument('--use-link-graph', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--use-self-negative', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--finetune-t', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--use-brnq', action=argparse.BooleanOptionalAction,
                    help='Include relation-matched historical negatives during training')
parser.add_argument('--brnq-size', type=int, help='FIFO capacity')
parser.add_argument('--brnq-topk', type=int, help='Maximum historical negatives per inverse query')
parser.add_argument('--brnq-weight', type=float, help='Scale applied to queue logits')
args = parser.parse_args()
wn = args.task == 'WN18RR'
args.is_test = bool(args.eval_model_path)
if args.workers < 0:
    parser.error('Use nonnegative workers.')
if args.neighbor_weight and (args.rerank_n_hop is None or args.rerank_n_hop < 1):
    parser.error('Graph reranking requires a positive --rerank-n-hop.')
if not args.is_test:
    # Evaluation inherits the model ID from the checkpoint unless explicitly overridden.
    if args.pretrained_model is None:
        args.pretrained_model = 'bert-base-uncased'
    if args.epochs is None:
        args.epochs = 50 if wn else 10
    if args.structure_start_epoch is None:
        args.structure_start_epoch = 30 if wn else 5
    positive = ['batch_size', 'epochs', 'lr', 'grad_clip', 't', 'max_num_tokens',
                'relation_memory_heads', 'relation_memory_weight']
    queue_defaults = {'brnq_size': 2048, 'brnq_topk': 32, 'brnq_weight': 0.5}
    if args.use_brnq:
        for key, value in queue_defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
        positive.extend(queue_defaults)
    elif any(getattr(args, k) is not None for k in queue_defaults):
        parser.error('Queue parameters require --use-brnq.')
    for k in positive:
        if not math.isfinite(getattr(args, k)) or getattr(args, k) <= 0:
            parser.error(f'{k} must be positive and finite.')
    if args.batch_size < 3 or args.pre_batch < 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error('Invalid batch size, pre-batch count, weight decay or dropout.')
    if not 0 <= args.structure_start_epoch < args.epochs:
        parser.error(f'--structure-start-epoch must be between 0 and {args.epochs - 1} '
                     f'for --epochs {args.epochs}.')

args.data_dir = args.data_dir or (args.task if wn else os.path.join('data', args.task))
args.train_path = os.path.join(args.data_dir, 'train.txt.json')
args.valid_path = os.path.join(args.data_dir, 'test.txt.json' if args.is_test else 'valid.txt.json')
for path in (args.train_path, args.valid_path, os.path.join(args.data_dir, 'entities.json')):
    if not os.path.isfile(path):
        parser.error(f'Missing {path}. Check --data-dir and preprocess the dataset.')
if args.is_test:
    if not os.path.isfile(args.eval_model_path):
        parser.error('Checkpoint not found')
    args.eval_model_path = os.path.abspath(args.eval_model_path)
else:
    variant = 'DARE' if args.use_brnq else 'DRAM'
    args.model_dir = args.model_dir or f'checkpoint/{args.task}_{variant}'
    os.makedirs(args.model_dir, exist_ok=True)

if args.seed is not None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cudnn.deterministic = True

if not torch.cuda.is_available():
    args.use_amp = False
    args.print_freq = 1
    warnings.warn('GPU is not available, set use_amp=False and print_freq=1')
