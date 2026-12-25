import torch
import json
import torch.backends.cudnn as cudnn

from config import args
from trainer import Trainer
from logger_config import logger

def main():
    if args.is_test:
        raise ValueError("Use evaluate.py for checkpoint evaluation")
    print("Training started...")
    ngpus_per_node = torch.cuda.device_count()
    cudnn.benchmark = args.seed is None

    logger.info("Use {} gpus for training".format(ngpus_per_node))

    trainer = Trainer(args, ngpus_per_node=ngpus_per_node)
    logger.info('Args={}'.format(json.dumps(args.__dict__, ensure_ascii=False, indent=4)))
    trainer.train_loop()


if __name__ == '__main__':
    main()
