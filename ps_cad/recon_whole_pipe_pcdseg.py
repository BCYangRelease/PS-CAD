import os
import sys
sys.path.append('./')

import torch
import time
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing

from dataloader.config import *
from dataloader.dataset_final_pcd_stage1_cross import CADDataFinal_Stage1Cross
from baseline.pretrain_utils import parser, misc
from baseline.pretrain_utils.logger import *
from baseline.pretrain_utils.config import *
from baseline.model.pt_pretrained import PointTransformerPretrained_3

from baseline.model.network import cos_schedule_with_warmup
from tensorboardX import SummaryWriter


# 重新训练时的三个阶段对应三个scheduler，0--60epoch warmup + constant 1e-3; 61-90 epoch constant 9e-5; 91-end epoch
#   cosine annealing; loss分为两个阶段，0--30epoch应用regression loss，30--end epoch应用bbox loss
BATCH = 256
LOAD_EPOCH = 0  # if first train, no effect.
START_EPOCH = 0
END_EPOCH = 80
NUM_WORKERS = 16
WARMUP_ITERATION = 2000 # 2000



def segment(args, config, train_writer):
    logger = get_logger(name=args.log_name)

    # dataset
    dataset = CADDataFinal_Stage1Cross(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None,
        args.mode, is_training=True, start_idx=args.start_idx, end_idx=args.end_idx,
        random_pcd_mask=args.pcd_cluster, invalid_solid_uid_pth=None, invalid_pcd_step_pth=None,
        pre_ext_plane_param_pth=C_WHOLE_EXT_PLANE_PATH, pre_retain_label_pth=C_WHOLE_RETAIN_LABEL_FINE_PATH,
        train_task='sub', add_prompt_noise=True, valid_pcd_pth=C_VALID_CAD_PCD_PATH_1, data_augmentation=False
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=True,
                                             pin_memory=False,
                                             batch_size=BATCH,
                                             num_workers=NUM_WORKERS)
    # models
    pcd_enc = PointTransformerPretrained_3(config, task_mode='sub')  # task_mode不再有必要，可以随意指定

    if args.use_gpu:
        pcd_enc.to(args.device).eval()

    # load pretrained model
    if args.weight != '':
        # pcd_enc.load_model_from_ckpt('proj_log/pretrained/point-MAE.pth')  # os.path.join(args.weight, 'point-MAE.pth')
        pcd_enc.load_state_dict(
            torch.load(os.path.join(args.weight, 'pcd_enc_epoch_{}.pt'.format(LOAD_EPOCH))),
            strict=False
        )
        pcd_enc.finetune_last_layer(layer_num=3)
        print_log('Resume training from epoch {}'.format(START_EPOCH), logger=logger)
    else:
        pcd_enc.load_model_from_ckpt('proj_log/pretrained/point-MAE.pth')
        pcd_enc.finetune_last_layer(layer_num=3)
        print_log('Training from scratch', logger=logger)

    iters = 0
    iter_per_epoch = len(dataset) // BATCH

    params = list(filter(lambda x: x.requires_grad, pcd_enc.parameters()))
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    # NOTE:注意这里做过多次更改，现在的认识是，先用1e-3左右的训练，再用5e-6左右的微调
    scheduler = cos_schedule_with_warmup(optimizer, warmup_iteration=2000, max_iteration=(END_EPOCH - START_EPOCH) * iter_per_epoch)

    print('Start training...')
    for epoch in range(START_EPOCH, END_EPOCH):
        for data in dataloader:
            # 准备数据
            pcd_full, pcd_prev, inv_rot, inv_trn, inv_cen, inv_scl, cur_center, retain_label, pcd_name = data

            retain_label = retain_label.cuda()
            pcd_full, pcd_prev = pcd_full.cuda(), pcd_prev.cuda()
            inv_rot, inv_trn, inv_cen, inv_scl = inv_rot.to(torch.float32), inv_trn.to(torch.float32), \
                                                inv_cen.to(torch.float32), inv_scl.to(torch.float32)
            inv_rot, inv_trn, inv_cen, inv_scl = inv_rot.cuda(), inv_trn.cuda(), inv_cen.cuda(), inv_scl.cuda()
            cur_center = cur_center.cuda()

            # 保留，是否需要根据first step token，将第1步的那些结果去掉？因为第一步只有一个pcd_full，太容易判别了
            _, g = retain_label.shape
            not_first_step_token = torch.any(retain_label[:, (g//2):], dim=1) # b,1

            # 抽取点云特征
            if torch.rand(1) > 0.5:
                pcd_mask_logits = pcd_enc(pcd_full, pcd_prev)
            else:
                pcd_mask_logits = pcd_enc.re_forward(pcd_full, pcd_prev, inv_rot, inv_trn, inv_cen, inv_scl)
            # Compute losses
            valid_mask = not_first_step_token
            total_loss = F.cross_entropy(pcd_mask_logits[valid_mask], retain_label[valid_mask].to(torch.long))

            # logging
            if iters % 10 == 0:
                train_writer.add_scalar("Loss/Total", total_loss, iters)
                print_log('[{:>3d}/{:>3d}] '
                            'total_loss: {:>6.4f}, '
                    .format(
                    epoch, iters % iter_per_epoch,
                    total_loss.cpu().item()
                ), logger=logger)
                #

            # Update model
            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            scheduler.step()  # linear warm up to 1e-3
            iters += 1

        train_writer.flush()
        torch.cuda.empty_cache()

        # # save model after n epoch
        if (epoch + 1) % 10 == 0:
            torch.save(pcd_enc.state_dict(), os.path.join(args.output, 'pcd_enc_epoch_' + str(epoch + 1) + '.pt'))

    train_writer.close()



def main():
    args = parser.get_args()
    args.use_gpu = torch.cuda.is_available()
    if args.use_gpu:
        torch.backends.cudnn.benchmark = True
        args.device = torch.device("cuda:0")

    # logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(args.output, f'{timestamp}.log')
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
    torch.set_num_threads(NUM_WORKERS + 8)
    segment(args, config, train_writer=writer)


"""
目标：02f1599 Next, 训练一个point cloud segmentation模型，使用最新做的retain label；
"""
if __name__ == "__main__":
    main()
