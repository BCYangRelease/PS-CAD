import os
import sys
sys.path.append('./')

import torch
import time
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing

from src_pscad.data.config import *
from src_pscad.data.pscad_ssr_data import PSCADBooleanSSRDataset
from src_pscad.model.pretrain_utils import parser, misc
from src_pscad.model.pretrain_utils.logger import *
from src_pscad.model.pretrain_utils.config import *
from src_pscad.model.encoder import PointTransformerPretrained_31

from baseline.model.network import cos_schedule_with_warmup
from tensorboardX import SummaryWriter

# 2023-12-09，发现regression loss + 小学习率可以把模型的训练损失调到很小，然后再上bbox loss效果可能更好一点;
BATCH = 256
END_EPOCH = 80

def reconstruct(args, config, train_writer):
    logger = get_logger(name=args.log_name)

    # dataset
    dataset = PSCADBooleanSSRDataset(
        CAD_CMD_PATH, CAD_PCD_PATH, CAD_EXTPCD_PATH, start_idx=args.start_idx, end_idx=args.end_idx,
        random_pcd_mask=args.pcd_cluster, mode=args.mode, valid_pcd_pth=BOOLEAN_ALL_TRAIN_PATH,
        data_augmentation=True
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=True,
                                             pin_memory=True,
                                             batch_size=BATCH,
                                             num_workers=args.num_workers)
    # models
    pcd_enc = PointTransformerPretrained_31(config, task_mode='sub')
    pcd_enc.eval()

    # load pretrained model
    if args.weight != '':
        ckpt = torch.load(
            os.path.join(args.weight, 'checkpoint_boolean_{}.pt'.format(args.epoch_resume)), map_location='cpu')
        pcd_enc.load_state_dict(ckpt['boolean_enc'], strict=False)
        pcd_enc.finetune_last_layer(layer_num=3)
        START_EPOCH = ckpt['epoch']

    else:
        pcd_enc.load_model_from_ckpt('proj_log/pretrained/point-MAE.pth')
        pcd_enc.finetune_last_layer(layer_num=3)
        print_log('Training from scratch', logger=logger)
        START_EPOCH = 0  # 0

    if args.use_gpu:
        pcd_enc.to(args.device)

    iters = 0
    iter_per_epoch = len(dataset) // BATCH
    params = list(filter(lambda x: x.requires_grad, pcd_enc.parameters()))
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    scheduler = cos_schedule_with_warmup(optimizer, warmup_iteration=2000, max_iteration=END_EPOCH * iter_per_epoch)

    if args.weight != '':
        opt_state = ckpt["optimizer"]
        if args.use_gpu:
            for state in opt_state["state"].values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(args.device)
        optimizer.load_state_dict(opt_state)
        scheduler.load_state_dict(ckpt["scheduler"])

    print('Start training...')
    for epoch in range(START_EPOCH, END_EPOCH):
        for data in dataloader:
            # 准备数据
            pcd_full, pcd_ext, mop_label, cur_e, pcd_name = data
            pcd_full, pcd_ext, mop_label = pcd_full.cuda(), pcd_ext.cuda(), mop_label.cuda() - 1

            # 抽取特征
            mop_logits = pcd_enc(pcd_full, pcd_ext)
            mask_loss = F.cross_entropy(mop_logits, mop_label.to(torch.long))
            # logging
            if iters % 10 == 0:
                train_writer.add_scalar("Loss/mop", mask_loss, iters)
                print_log('[{:>3d}/{:>3d}] '
                            'modeling_operation_loss: {:>6.4f}, '
                    .format(
                    epoch, iters % iter_per_epoch,
                    mask_loss.cpu().item(),
                ), logger=logger)

            # Update model
            optimizer.zero_grad()
            mask_loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            scheduler.step()  # linear warm up to 1e-3
            iters += 1

        train_writer.flush()

        # # save model after n epoch
        if (epoch + 1) % 5 == 0:
            ckpt = {
                "epoch": epoch + 1,  # 下一个 epoch
                "iters": iters,  # 全局 iteration
                "boolean_enc": pcd_enc.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict()
            }
            ckpt_path = os.path.join(args.output, f'checkpoint_boolean_{epoch + 1}.pt')
            torch.save(ckpt, ckpt_path)

    train_writer.close()



def main():
    args = parser.get_args()
    args.use_gpu = torch.cuda.is_available()
    if args.use_gpu:
        torch.backends.cudnn.benchmark = True
        args.device = torch.device("cuda:0")

    # logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(args.output, f'{timestamp}_boolean.log')
    logger = get_root_logger(log_file=log_file, name=args.log_name)
    config = cfg_from_yaml_file(args.config)

    # batchsize, use config.total_bs
    log_args_to_file(args, 'args', logger=logger)
    log_config_to_file(config, 'config', logger=logger)
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        misc.set_random_seed(args.seed, deterministic=args.deterministic)  # seed + rank, for augmentation

    writer = SummaryWriter(log_dir=args.tfboard_path)
    torch.set_num_threads(args.num_workers + 2)
    reconstruct(args, config, train_writer=writer)


"""
目标：训练Modeling operation decoder,使用PointTransformerPretrained_31
"""
if __name__ == "__main__":
    main()