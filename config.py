import os
import random
import torch
import argparse
import warnings

import torch.backends.cudnn as cudnn

parser = argparse.ArgumentParser(description='DARE-KGC: inverse DRAM (BASE+DIRM)', allow_abbrev=False)
parser.add_argument('--task', choices=('WN18RR', 'FB15k237'), default='WN18RR')
parser.add_argument('--pretrained-model', default='bert-base-uncased',
                    help='Hugging Face model ID or local BERT directory')
parser.add_argument('--data-dir', help='Directory containing the preprocessed splits')
parser.add_argument('--model-dir', help='Checkpoint directory')
parser.add_argument('--eval-model-path', help='DRAM checkpoint for filtered test ranking')
parser.add_argument('--batch-size', type=int)
parser.add_argument('--epochs', type=int)
parser.add_argument('--structure-start-epoch', type=int, help='Zero-based start of DRAM and one-hop GNN')
parser.add_argument('--lr', type=float)
parser.add_argument('--seed', type=int, default=68)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--rerank-n-hop', type=int)
parser.add_argument('--neighbor-weight', type=float, default=0.05)
parser.add_argument('--use-amp', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--warmup', default=400, type=int, metavar='N',
                    help='warmup steps')
parser.add_argument('--max-to-keep', default=5, type=int, metavar='N',
                    help='max number of checkpoints to keep')
parser.add_argument('--grad-clip', default=10.0, type=float, metavar='N',
                    help='gradient clipping')
parser.add_argument('--dropout', default=0.1, type=float, metavar='N',
                    help='dropout on final linear layer')
parser.add_argument('--t', default=0.05, type=float,
                    help='temperature parameter')
parser.add_argument('--eval-every-n-step', default=10000, type=int,
                    help='evaluate every n steps')
parser.add_argument('--pre-batch-weight', default=0.5, type=float,
                    help='the weight for logits from pre-batch negatives')
parser.add_argument('--max-num-tokens', default=50, type=int,
                    help='maximum number of tokens')
parser.add_argument('--lr-scheduler', default='linear', choices=['linear', 'cosine'],
                    help='Lr scheduler to use')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=20, type=int,
                    metavar='N', help='print frequency')
parser.add_argument('--relation-memory-weight', '--relation_memory_weight',
                    dest='relation_memory_weight', default=0.1, type=float,
                    help='residual weight for dynamic relation memory injection')
parser.add_argument('--relation-memory-heads', '--relation_memory_heads',
                    dest='relation_memory_heads', default=2, type=int,
                    help='attention heads used by dynamic relation memory')

parser.set_defaults(pooling='mean', use_link_graph=True, use_self_negative=True,
                    finetune_t=True, additive_margin=0.02)
args = parser.parse_args()
wn = args.task == 'WN18RR'
args.is_test = bool(args.eval_model_path)
args.pre_batch = 0 if wn else 2
if args.batch_size is None:
    args.batch_size = 768 if wn else 512
if args.epochs is None:
    args.epochs = 50 if wn else 10
if args.structure_start_epoch is None:
    args.structure_start_epoch = 30 if wn else 5
if args.lr is None:
    args.lr = 5e-5 if wn else 1e-5
if args.rerank_n_hop is None:
    args.rerank_n_hop = 5 if wn else 2
if args.batch_size < 3 or args.workers < 0:
    parser.error('Use batch size >= 3 and nonnegative workers.')
if not args.is_test and not 0 <= args.structure_start_epoch < args.epochs:
    parser.error('The training schedule must include the DRAM stage.')
if args.relation_memory_weight <= 0 or args.relation_memory_heads < 1:
    parser.error('DRAM requires positive injection weight and attention head count.')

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
    args.model_dir = args.model_dir or f'checkpoint/{args.task}_DRAM_{args.seed}'
    os.makedirs(args.model_dir, exist_ok=True)

if args.seed is not None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cudnn.deterministic = True

if not torch.cuda.is_available():
    args.use_amp = False
    args.print_freq = 1
    warnings.warn('GPU is not available, set use_amp=False and print_freq=1')
