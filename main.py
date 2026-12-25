import torch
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
    logger.info('Training %s', 'DARE-KGC' if args.use_brnq else 'BASE + DIRM')
    trainer.train_loop()


if __name__ == '__main__':
    main()
