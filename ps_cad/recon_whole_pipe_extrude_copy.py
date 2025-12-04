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
from baseline.model.pt_pretrained import PointTransformerPretrained_32

from ps_cad.model.decoder import ExtBaseDecoderV2_Cross
from baseline.model.network import cos_schedule_Lambda_warmup, get_custom_lr_scheduler
from baseline.model.network import ext_bbox_loss
from tensorboardX import SummaryWriter


# 重新训练时的三个阶段对应三个scheduler，0--60epoch warmup + constant 1e-3; 61-90 epoch constant 9e-5; 91-end epoch
#   cosine annealing; loss分为两个阶段，0--30epoch应用regression loss，30--end epoch应用bbox loss
BATCH = 256
LOAD_EPOCH = 0  # if first train, no effect.
START_EPOCH = 0
END_EPOCH = 250
NUM_WORKERS = 16
LR_EPOCH_MILESTONE_1 = 90 # 90
LR_EPOCH_MILESTONE_2 = 120 # 120
BBOX_EPOCH_MILESTONE = 220
WARMUP_ITERATION = 2000 # 2000
HYPER_PARAMETER = {
    'LOAD_EPOCH': LOAD_EPOCH, 'START_EPOCH': START_EPOCH, 'END_EPOCH': END_EPOCH, 'NUM_WORKERS': NUM_WORKERS,
    'LR_EPOCH_MILESTONE_1': LR_EPOCH_MILESTONE_1, 'LR_EPOCH_MILESTONE_2': LR_EPOCH_MILESTONE_2,
    'BBOX_EPOCH_MILESTONE': BBOX_EPOCH_MILESTONE, 'WARMUP_ITERATION': WARMUP_ITERATION
}

def get_latent_pcd_mask(pcd_mask, add_noise=True):
    # 如果发现pcd_mask全部为false，则随机给几个center的特征，并要求对应batch的extrude输出为全0 (终止)
    # pcd_mask shape=(b,g),retain的部分为1, 重叠的部分为0
    # NOTE: add_noise控制是否向 retain mask中加入噪声;
    b, g = pcd_mask.shape
    mask_token = torch.any(pcd_mask, dim=1)
    random_mask = torch.randint(low=0, high=20, size=pcd_mask.shape).to(pcd_mask.device)
    random_mask = torch.where(random_mask > 15, 1, 0).to(torch.bool)
    mask_add = (~mask_token).unsqueeze(-1).repeat(1, g)  # if false, no need to add random mask to support training
    # NOTE: 如果pcd_mask中的某个mask表示了第一步，则不需要添加random mask，否则需要;
    #   表示第一步的特点是, mask前半部分全为True,后半部分全为False
    if add_noise:
        pcd_full_mask = pcd_mask[:, :g // 2]
        first_step_token = torch.all(pcd_full_mask, dim=1)  # True为first_step_token, False为other_step_token,b,1
        mask_add = (~first_step_token).unsqueeze(-1).repeat(1, g)

    random_mask = torch.logical_and(random_mask, mask_add).to(torch.long)
    pcd_proc_mask = pcd_mask.to(torch.long) + random_mask
    pcd_proc_mask = pcd_proc_mask.to(torch.bool)
    return ~pcd_proc_mask, mask_token


def get_closest_patch_feat(cur_center, pcd, pcd_feat):
    """
    :param cur_center: prompt中的点的坐标, shape = (b,2,?,3)
    :param pcd: 点云, shape = (b,2N,33,3)
    :param pcd_feat: 点云特征, shape = (b,2N,384)
    找到cur_center中每个点距离最近的pcd，利用pcd的特征来近似表示cur_center中的该点特征；
    :return:
    """
    b, c, nc, D = cur_center.shape
    b, g, ng, _ = pcd.shape
    _, _, C = pcd_feat.shape
    cur_center = cur_center.view(b, -1, D)
    with torch.no_grad():
        c2p_dist = torch.cdist(cur_center, pcd[:, :, 0, :]) #b,nc*c,g
        c2p_min_dist, c2p_min_idx = torch.min(c2p_dist, dim=-1)  #b,nc*c
        c2p_min_idx = c2p_min_idx.unsqueeze(-1).expand(-1, -1, C)
        # 使用torch.gather获取cur_center_feat
        cur_center_feat = torch.gather(pcd_feat, dim=1, index=c2p_min_idx)
    cur_center_feat = cur_center_feat.view(b, c, nc, -1)
    return cur_center_feat


def reconstruct(args, config, train_writer):
    logger = get_logger(name=args.log_name)

    # dataset
    dataset = CADDataFinal_Stage1Cross(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None,
        args.mode, is_training=True, start_idx=args.start_idx, end_idx=args.end_idx,
        random_pcd_mask=args.pcd_cluster, invalid_solid_uid_pth=None, invalid_pcd_step_pth=None,
        pre_ext_plane_param_pth=C_WHOLE_NOISY_EXT_PLANE_PATH, pre_retain_label_pth=C_WHOLE_RETAIN_LABEL_FINE_1_PATH,
        train_task='main', add_prompt_noise=True, valid_pcd_pth=C_DEEPCAD_UNION_CAD_PCD_PATH_1
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=True,
                                             pin_memory=False,
                                             batch_size=BATCH,
                                             num_workers=NUM_WORKERS)
    # models
    pcd_enc = PointTransformerPretrained_32(config, task_mode='main')  # task_mode不再有必要，可以随意指定
    ext_dec = ExtBaseDecoderV2_Cross(args.mode, plane_prompt=True, step_prompt=False, prev_ext_prompt=False)

    if args.use_gpu:
        pcd_enc.to(args.device).eval()
        ext_dec.to(args.device).train()

    # load pretrained model
    if args.weight != '':
        incompatible = ext_dec.load_state_dict(
            torch.load(os.path.join(args.weight, 'ext_dec_epoch_{}.pt'.format(LOAD_EPOCH))),
            load_pos_embed=True,
            strict=False)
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

    pcd_finetune_param = list(filter(lambda x: x.requires_grad, pcd_enc.parameters()))
    params = list(ext_dec.parameters()) + pcd_finetune_param

    # NOTE: 第一套参数，训练前90个epoch
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    scheduler = get_custom_lr_scheduler(
        optimizer, total_iterations=(END_EPOCH - START_EPOCH) * iter_per_epoch,
        iteration_phase1=WARMUP_ITERATION, iterations_phase2=iter_per_epoch * (LR_EPOCH_MILESTONE_1 - START_EPOCH) - WARMUP_ITERATION,
        iterations_phase3=iter_per_epoch * (LR_EPOCH_MILESTONE_2 - LR_EPOCH_MILESTONE_1)
    )
    # scheduler = cos_schedule_Lambda_warmup(
    #     optimizer, warmup_iteration=2000, max_iteration=(END_EPOCH - START_EPOCH) * iter_per_epoch,
    #     milestone_iterations=[iter_per_epoch * LR_EPOCH_MILESTONE_1, iter_per_epoch * LR_EPOCH_MILESTONE_2]
    # )
    print('Start training...')
    print_log('Hyperparameters: ' + str(HYPER_PARAMETER), logger=logger)
    print_log('CMD Args: ' + str(args), logger=logger)
    for epoch in range(START_EPOCH, END_EPOCH):
        for data in dataloader:
            # 准备数据
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, retain_label,\
            pcd_full, pcd_prev, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data

            pixel, coord, sketch_mask, pixel_aug, coord_aug, ext, ext_mask = \
                cur_p.cuda(), cur_c.cuda(), cur_p_mask.cuda(), cur_p_aug.cuda(), cur_c_aug.cuda(), \
                cur_e.cuda(), cur_e_mask.cuda()
            retain_label = retain_label.cuda()
            pcd_full, pcd_prev = pcd_full.cuda(), pcd_prev.cuda()
            inv_rot, inv_trn, inv_cen, inv_scl = inv_rot.to(torch.float32), inv_trn.to(torch.float32), \
                                                inv_cen.to(torch.float32), inv_scl.to(torch.float32)
            inv_rot, inv_trn, inv_cen, inv_scl = inv_rot.cuda(), inv_trn.cuda(), inv_cen.cuda(), inv_scl.cuda()
            prev_e, prev_e_mask = prev_e.cuda(), prev_e_mask.cuda()
            cur_normal, cur_center, step = cur_normal.cuda(), cur_center.cuda(), step.cuda()

            # retain_label添加噪声
            _, g = retain_label.shape
            not_first_step_token = torch.any(retain_label[:, (g//2):], dim=1).unsqueeze(-1) # b,1
            latent_pcd_mask, end_p_token = get_latent_pcd_mask(retain_label, add_noise=True)

            # 抽取点云特征
            latent_pcd = pcd_enc(pcd_full, pcd_prev, ~not_first_step_token, latent_pcd_mask, out_add_pos=True)
            # cur_center_embedding = pcd_enc.pos_embed(cur_center)  # b,2,64,384
            # 抽取prompt特征
            cur_center_embedding = get_closest_patch_feat(cur_center, torch.cat([pcd_full, pcd_prev], dim=1), latent_pcd)

            if not torch.all(end_p_token):
                end_pixel_token = end_p_token.unsqueeze(-1)
                end_smask_token = torch.cat([
                    torch.zeros_like(end_pixel_token, dtype=torch.bool), (~end_pixel_token).repeat(1, ext.shape[1] - 1)
                ], dim=1)
                ext, ext_mask = ext * end_pixel_token.to(torch.int), torch.logical_or(ext_mask, end_smask_token)

            # 预测sequence参数
            ext_logits_0 = ext_dec(
                ext[:, :-1], latent_pcd, latent_pcd_mask, prev_ext=prev_e, prev_ext_mask=prev_e_mask,
                plane_prompt=(cur_normal[:, 0], cur_center_embedding[:, 0, ...]), step_prompt=step, mask_prompt=True
            )
            ext_logits_1 = ext_dec(
                ext[:, :-1], latent_pcd, latent_pcd_mask, prev_ext=prev_e, prev_ext_mask=prev_e_mask,
                plane_prompt=(cur_normal[:, 1], cur_center_embedding[:, 1, ...]), step_prompt=step, mask_prompt=True
            )

            # Compute losses
            valid_mask = (~ext_mask).reshape(-1)
            ext_pred_0 = ext_logits_0.reshape(-1, ext_logits_0.shape[-1])
            ext_pred_1 = ext_logits_1.reshape(-1, ext_logits_1.shape[-1])
            ext_gt = ext.reshape(-1)
            ext_loss = F.cross_entropy(ext_pred_0[valid_mask], ext_gt[valid_mask]) + \
                        F.cross_entropy(ext_pred_1[valid_mask], ext_gt[valid_mask])
            # NOTE: 如果是end ext，则bbox, mse loss没有意义，因此将end token mask掉;
            if not torch.all(end_p_token):
                ext_logits_0, ext_logits_1, ext, inv_rot = ext_logits_0[end_p_token], ext_logits_1[end_p_token], \
                                                           ext[end_p_token], inv_rot[end_p_token]
            ext_reg_loss = ext_bbox_loss(
                ext_logits_0, ext, inv_rot, epoch_cur=epoch, iter_cur=iters,
                epoch_reg_bbox_thres=(END_EPOCH - BBOX_EPOCH_MILESTONE)
            ) + ext_bbox_loss(
                ext_logits_1, ext, inv_rot, epoch_cur=epoch, iter_cur=iters,
                epoch_reg_bbox_thres=(END_EPOCH - BBOX_EPOCH_MILESTONE)
            )
            total_loss = ext_loss + ext_reg_loss # + sketch_loss +  sketch_reg_loss

            # logging
            if iters % 10 == 0:
                train_writer.add_scalar("Loss/Total", total_loss, iters)
                train_writer.add_scalar("Loss/ext", ext_loss, iters)
                train_writer.add_scalar("Loss/ext_reg", ext_reg_loss, iters)
                print_log('[{:>3d}/{:>3d}] '
                            'total_loss: {:>6.4f}, '
                            'ext_loss: {:>6.4f}, '
                            'ext_reg_loss: {:>6.4f} '
                    .format(
                    epoch, iters % iter_per_epoch,
                    total_loss.cpu().item(),
                    ext_loss.cpu().item(),
                    ext_reg_loss.cpu().item(),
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
            torch.save(ext_dec.state_dict(), os.path.join(args.output, 'ext_dec_epoch_' + str(epoch + 1) + '.pt'))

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
    reconstruct(args, config, train_writer=writer)


"""
目标：recon_whole_pipe_extrude.py的拷贝脚本，修改了数据集，pcd_cluster等，为了排查extrude decoder训练不好的原因；

+ 900f9b4 next修改
任务2-4，将pcd_retain mask的预测摘出来，不再连同ext sequence一同训练；pcd_retain mask加到pcd enc的MAE encode之中

"""
if __name__ == "__main__":
    main()

