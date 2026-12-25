import os
import json
import tqdm
import torch

from time import time
from typing import List, Tuple
from dataclasses import dataclass, asdict

from config import args
from doc import load_data, Example
from predict import BertPredictor
from dict_hub import get_entity_dict, get_all_triplet_dict
from triplet import EntityDict
from rerank import rerank_by_graph
from logger_config import logger

# 添加内存管理设置
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'


def print_gpu_memory(stage=""):
    """打印所有GPU的内存使用情况"""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        for i in range(device_count):
            allocated = torch.cuda.memory_allocated(i) / 1024 ** 3
            reserved = torch.cuda.memory_reserved(i) / 1024 ** 3
            logger.info(f"{stage} - GPU {i}: 已分配={allocated:.2f}GB, 已缓存={reserved:.2f}GB")


def _setup_entity_dict() -> EntityDict:
    if args.task == 'wiki5m_ind':
        return EntityDict(entity_dict_dir=os.path.dirname(args.valid_path),
                          inductive_test_path=args.valid_path)
    return get_entity_dict()


entity_dict = _setup_entity_dict()
all_triplet_dict = get_all_triplet_dict()


@dataclass
class PredInfo:
    head: str
    relation: str
    tail: str
    pred_tail: str
    pred_score: float
    topk_score_info: str
    rank: int
    correct: bool


@torch.no_grad()
def compute_metrics(hr_tensor: torch.tensor,
                    entities_tensor: torch.tensor,
                    target: List[int],
                    examples: List[Example],
                    k=3, batch_size=None) -> Tuple:
    print_gpu_memory("compute_metrics开始")

    # 根据GPU数量动态调整batch size
    device_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if batch_size is None:
        base_batch_size = 32  # 保守的基础batch size
        batch_size = base_batch_size * max(1, device_count)

    logger.info(f"compute_metrics使用batch_size={batch_size}, GPU数量={device_count}")

    assert hr_tensor.size(1) == entities_tensor.size(1)
    total = hr_tensor.size(0)
    entity_cnt = len(entity_dict)
    assert entity_cnt == entities_tensor.size(0)
    target = torch.LongTensor(target).unsqueeze(-1).to(hr_tensor.device)
    topk_scores, topk_indices = [], []
    ranks = []

    mean_rank, mrr, hit1, hit3, hit10 = 0, 0, 0, 0, 0

    for start in tqdm.tqdm(range(0, total, batch_size), desc="计算metrics"):
        end = start + batch_size

        try:
            # batch_size * entity_cnt
            batch_score = torch.mm(hr_tensor[start:end, :], entities_tensor.t())
            assert entity_cnt == batch_score.size(1)
            batch_target = target[start:end]

            # re-ranking based on topological structure
            rerank_by_graph(batch_score, examples[start:end], entity_dict=entity_dict)

            # filter known triplets
            for idx in range(batch_score.size(0)):
                mask_indices = []
                cur_ex = examples[start + idx]
                gold_neighbor_ids = all_triplet_dict.get_neighbors(cur_ex.head_id, cur_ex.relation)
                if len(gold_neighbor_ids) > 10000:
                    logger.debug(
                        '{} - {} has {} neighbors'.format(cur_ex.head_id, cur_ex.relation, len(gold_neighbor_ids)))
                for e_id in gold_neighbor_ids:
                    if e_id == cur_ex.tail_id:
                        continue
                    mask_indices.append(entity_dict.entity_to_idx(e_id))
                if len(mask_indices) > 0:
                    mask_indices = torch.LongTensor(mask_indices).to(batch_score.device)
                    batch_score[idx].index_fill_(0, mask_indices, -1e4)

            batch_sorted_score, batch_sorted_indices = torch.sort(batch_score, dim=-1, descending=True)
            target_rank = torch.nonzero(batch_sorted_indices.eq(batch_target).long(), as_tuple=False)
            assert target_rank.size(0) == batch_score.size(0)

            for idx in range(batch_score.size(0)):
                idx_rank = target_rank[idx].tolist()
                assert idx_rank[0] == idx
                cur_rank = idx_rank[1]

                # 0-based -> 1-based
                cur_rank += 1
                mean_rank += cur_rank
                mrr += 1.0 / cur_rank
                hit1 += 1 if cur_rank <= 1 else 0
                hit3 += 1 if cur_rank <= 3 else 0
                hit10 += 1 if cur_rank <= 10 else 0
                ranks.append(cur_rank)

            topk_scores.extend(batch_sorted_score[:, :k].cpu().tolist())  # 移到CPU节省GPU内存
            topk_indices.extend(batch_sorted_indices[:, :k].cpu().tolist())

            # 清理中间变量
            del batch_score, batch_sorted_score, batch_sorted_indices

        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"compute_metrics内存不足，batch范围: {start}-{end}")
            print_gpu_memory("错误时")
            torch.cuda.empty_cache()
            raise e

        # 定期清理内存
        if start % (batch_size * 5) == 0:
            torch.cuda.empty_cache()

    metrics = {'mean_rank': mean_rank, 'mrr': mrr, 'hit@1': hit1, 'hit@3': hit3, 'hit@10': hit10}
    metrics = {k: round(v / total, 4) for k, v in metrics.items()}
    assert len(topk_scores) == total

    print_gpu_memory("compute_metrics结束")
    return topk_scores, topk_indices, metrics, ranks


def predict_by_split():
    print_gpu_memory("程序开始")

    if not args.eval_model_path:
        raise ValueError("Specify --eval-model-path for testing")
    assert os.path.exists(args.valid_path)
    assert os.path.exists(args.train_path)

    # 启用多GPU支持
    predictor = BertPredictor()
    predictor.load(ckt_path=args.eval_model_path, use_data_parallel=True)

    print_gpu_memory("模型加载完成")

    # Held-out facts are for filtered ranking, not graph features or cache entries.
    examples = load_data(args.train_path)

    print_gpu_memory("数据加载完成")

    # 清理内存后再初始化缓存
    torch.cuda.empty_cache()

    try:
        predictor.init_Dynamic_cache(examples)
        print_gpu_memory("缓存初始化完成")

        entity_tensor = predictor.predict_by_entities(entity_dict.entity_exs)
        print_gpu_memory("实体tensor预测完成")

    except torch.cuda.OutOfMemoryError as e:
        logger.error("初始化阶段内存不足")
        print_gpu_memory("错误时")
        raise e

    forward_metrics = eval_single_direction(predictor,
                                            entity_tensor=entity_tensor,
                                            eval_forward=True)
    backward_metrics = eval_single_direction(predictor,
                                             entity_tensor=entity_tensor,
                                             eval_forward=False)
    metrics = {k: round((forward_metrics[k] + backward_metrics[k]) / 2, 4) for k in forward_metrics}
    logger.info('Averaged metrics: {}'.format(metrics))

    prefix, basename = os.path.dirname(args.eval_model_path), os.path.basename(args.eval_model_path)
    split = os.path.basename(args.valid_path)
    with open('{}/metrics_{}_{}.json'.format(prefix, split, basename), 'w', encoding='utf-8') as writer:
        writer.write('forward metrics: {}\n'.format(json.dumps(forward_metrics)))
        writer.write('backward metrics: {}\n'.format(json.dumps(backward_metrics)))
        writer.write('average metrics: {}\n'.format(json.dumps(metrics)))


def eval_single_direction(predictor: BertPredictor,
                          entity_tensor: torch.tensor,
                          eval_forward=True,
                          batch_size=None) -> dict:
    start_time = time()
    examples = load_data(args.valid_path, add_forward_triplet=eval_forward, add_backward_triplet=not eval_forward)

    hr_tensor, _ = predictor.predict_by_examples(examples)
    hr_tensor = hr_tensor.to(entity_tensor.device)
    target = [entity_dict.entity_to_idx(ex.tail_id) for ex in examples]
    logger.info('predict tensor done, compute metrics...')

    # 根据GPU数量调整compute_metrics的batch_size
    device_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if batch_size is None:
        batch_size = 32 * max(1, device_count)

    topk_scores, topk_indices, metrics, ranks = compute_metrics(hr_tensor=hr_tensor,
                                                                entities_tensor=entity_tensor,
                                                                target=target,
                                                                examples=examples,
                                                                batch_size=batch_size)
    eval_dir = 'forward' if eval_forward else 'backward'
    logger.info('{} metrics: {}'.format(eval_dir, json.dumps(metrics)))

    pred_infos = []
    for idx, ex in enumerate(examples):
        cur_topk_scores = topk_scores[idx]
        cur_topk_indices = topk_indices[idx]
        pred_idx = cur_topk_indices[0]
        cur_score_info = {entity_dict.get_entity_by_idx(topk_idx).entity: round(topk_score, 3)
                          for topk_score, topk_idx in zip(cur_topk_scores, cur_topk_indices)}

        pred_info = PredInfo(head=ex.head, relation=ex.relation,
                             tail=ex.tail, pred_tail=entity_dict.get_entity_by_idx(pred_idx).entity,
                             pred_score=round(cur_topk_scores[0], 4),
                             topk_score_info=json.dumps(cur_score_info),
                             rank=ranks[idx],
                             correct=pred_idx == target[idx])
        pred_infos.append(pred_info)

    prefix, basename = os.path.dirname(args.eval_model_path), os.path.basename(args.eval_model_path)
    split = os.path.basename(args.valid_path)
    with open('{}/eval_{}_{}_{}.json'.format(prefix, split, eval_dir, basename), 'w', encoding='utf-8') as writer:
        writer.write(json.dumps([asdict(info) for info in pred_infos], ensure_ascii=False, indent=4))

    logger.info('Evaluation takes {} seconds'.format(round(time() - start_time, 3)))
    return metrics


if __name__ == '__main__':
    # 在程序开始时显示GPU信息
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        logger.info(f"检测到 {device_count} 张GPU:")
        for i in range(device_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
            logger.info(f"  GPU {i}: {gpu_name} (显存: {gpu_memory:.1f}GB)")

    predict_by_split()
