import os
import sys
sys.path.append('./')

import torch
import time
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing

from src_pscad.data.config import *
from src_pscad.data.pscad_ssr_data import PSCADSketchSSRDataset
from src_pscad.model.pretrain_utils import parser, misc
from src_pscad.model.pretrain_utils.logger import *
from src_pscad.model.pretrain_utils.config import *
from src_pscad.model.encoder import PointTransformerPretrained_32

from src_pscad.reconstruction.train_extrude_ssr import get_closest_patch_feat
from src_pscad.model.decoder import SketchBaseDecoderV3_Cross
from src_pscad.model.network import get_custom_lr_scheduler, sketch_regression_loss_V3
from tensorboardX import SummaryWriter
# debug
from src_pscad.data.data_utils import write_ply, CADparser, write_obj_sample

# 训练时学习率变化分为三个阶段, 对应三种scheduling策略，与extrude training一致.
# loss额外应用坐标regression loss
BATCH = 192
END_EPOCH = 250
SKETCH_TOKEN_LEN = MAX_SKETCH
LR_EPOCH_MILESTONE_1 = 90 # 第一版是90
LR_EPOCH_MILESTONE_2 = 120 # 第一版是120
WARMUP_ITERATION = 2000


def get_latent_pcd_mask(t_pcd_retain_center, ext, retain_mask, add_noise=True):
    N_BITS = 6
    def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
        range_quantize = 2 ** n_bits - 1
        verts = verts.to(torch.float32)
        verts = verts * (max_range - min_range) / range_quantize + min_range
        return verts

    slack_var = torch.tensor([29, 33], device=t_pcd_retain_center.device)  # 如果不加噪声，bbox变小
    slack_var = dequantize(slack_var, N_BITS)
    bbox_xy_var = torch.tensor([-1, 1], dtype=torch.float32, device=t_pcd_retain_center.device)
    bbox_xy_var = bbox_xy_var + slack_var  # 1,2
    """
    使用ext param对latent pcd进行mask，属于当前ext bbox之外的结果全部舍弃
    :param t_pcd_retain_center: 变换后的点云，可以用pcd_enc.reforward返回的coord结果
    :param ext: 当前步骤的extrude param,需要获取其中的extrude value
    :return: latent_pcd_mask,将不属于当前extrude bbox的center点全部mask住
    """
    b, g, _ = t_pcd_retain_center.shape
    bbox_xy_var = bbox_xy_var[None, :, None].repeat(b, 1, 1)
    ext_value = dequantize(ext[:, 3:5] - EXT_PAD, n_bits=N_BITS)  # b,2
    ext_value = ext_value + slack_var.unsqueeze(0)
    ext_value = ext_value.unsqueeze(-1)
    bbox_ur = torch.cat([bbox_xy_var[:, 1], bbox_xy_var[:, 1], ext_value[:, 1, :] + 10.], dim=-1).unsqueeze(1)  # b,1,3
    bbox_dl = torch.cat([bbox_xy_var[:, 0], bbox_xy_var[:, 0], ext_value[:, 0, :] - 10.], dim=-1).unsqueeze(1)
    less_ur = torch.where(t_pcd_retain_center < bbox_ur, True, False)
    greater_dl = torch.where(t_pcd_retain_center > bbox_dl, True, False)
    in_bbox = torch.logical_and(less_ur, greater_dl)
    in_bbox = torch.all(in_bbox, dim=2)  # b,g, true为in_bbox, false为out of bbox

    cur_mask = torch.logical_and(in_bbox, retain_mask)
    # 对in_bbox中全部为False的mask转置
    mask_token = torch.any(cur_mask, dim=1)  # shape=b,     in_bbox全部为false时，mask_token对应的batch为false

    # NOTE: 对cur_mask添加噪声
    noise_mask = torch.randint(low=0, high=20, size=cur_mask.shape).to(cur_mask.device)
    noise_mask = torch.where(noise_mask > 15, 1, 0).to(torch.bool)

    cur_mask = torch.logical_or(cur_mask, noise_mask)
    # 对于cur_mask (b, g), retain center为True, mask掉的为False, 因此返回时取反
    # 对于mask_token (b), 存在retain的batch为True, 不存在retain的batch为False
    return ~cur_mask, mask_token


def transform_pcd(pcd_enc, pts, inv_rot, inv_trn, inv_cen, inv_scl):
    if len(pts.shape) == 4:
        splits = torch.split(pts, [1, pcd_enc.config.group_size], dim=2)
        center, neighborhood = splits[0].squeeze(2), splits[1]
    else:
        neighborhood, center = pcd_enc.group_divider(pts)

    # neighborhood变换后，重新根据neighborhood计算group中心点的位置
    neighborhood = neighborhood + center.unsqueeze(2)
    pcd_pad = torch.ones([*neighborhood.shape[:-1], 1], dtype=torch.float32, device=neighborhood.device)

    nei_ = torch.cat([neighborhood, pcd_pad], dim=-1).unsqueeze(-1) # bgn41
    nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_trn, nei_)
    nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_rot, nei_)

    nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_cen, nei_)
    nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_scl, nei_)
    nei_ = nei_.squeeze(-1)[..., :3].contiguous() # bgn3

    cen_ = torch.mean(nei_, dim=2) # bg3
    nei_ = nei_ - cen_.unsqueeze(2)
    re_pts = torch.concatenate([cen_.unsqueeze(2), nei_], dim=2)
    return re_pts, cen_


def reconstruct(args, config, train_writer):
    logger = get_logger(name=args.log_name)

    # dataset
    dataset = PSCADSketchSSRDataset(
        CAD_CMD_PATH, CAD_PCD_PATH, start_idx=args.start_idx, end_idx=args.end_idx,
        mode=args.mode, random_pcd_mask=args.pcd_cluster,
        pre_ext_plane_param_pth=NOISY_EXT_PLANE_PATH, pre_retain_label_pth=PCD_REF_LABEL_PATH,
        train_task='main', add_prompt_noise=True, valid_pcd_pth=CAD_ALL_TRAIN_PATH, data_augmentation=True
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=True,
                                             pin_memory=True,
                                             batch_size=BATCH,
                                             num_workers=args.num_workers,
                                             persistent_workers=True)
    # models
    pcd_enc = PointTransformerPretrained_32(config, task_mode='main')
    sketch_dec = SketchBaseDecoderV3_Cross(args.mode, plane_prompt=True, step_prompt=False)
    pcd_enc.eval()
    sketch_dec.train()

    # load pretrained model
    if args.weight != '':
        assert args.epoch_resume != 0, "Wrong parameter configuration. Epoch_resume: {}".format(args.epoch_resume)
        ckpt = torch.load(os.path.join(args.weight, 'checkpoint_sketch_{}.pt'.format(args.epoch_resume)), map_location="cpu")
        incompatible_ske_dec = sketch_dec.load_state_dict(ckpt["ske_dec"], strict=False)
        incompatible_pcd_enc = pcd_enc.load_state_dict(ckpt["ske_enc"], strict=False)
        pcd_enc.finetune_last_layer(layer_num=3)

        START_EPOCH = ckpt["epoch"]
        iters = ckpt["iters"]
        print_log('Resume training from epoch {}'.format(START_EPOCH), logger=logger)
        print_log('Unloaded network parameter: {}; {}'.format(incompatible_pcd_enc, incompatible_ske_dec),
                  logger=logger)
    else:
        assert args.epoch_resume == 0, "Wrong parameter configuration. Epoch_resume: {}".format(args.epoch_resume)
        pcd_enc.load_model_from_ckpt('proj_log/pretrained/point-MAE.pth')
        pcd_enc.finetune_last_layer(layer_num=3)
        print_log('Training from scratch', logger=logger)
        START_EPOCH = 0
        iters = 0

    if args.use_gpu:
        pcd_enc.to(args.device)  # 由于不微调batchnorm，因此就将mode一直设置为train吧
        sketch_dec.to(args.device)


    iter_per_epoch = len(dataset) // BATCH
    pcd_finetune_param = list(filter(lambda x: x.requires_grad, pcd_enc.parameters()))
    params = list(sketch_dec.parameters()) + pcd_finetune_param
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    scheduler = get_custom_lr_scheduler(
        optimizer, total_iterations=END_EPOCH * iter_per_epoch,
        iteration_phase1=WARMUP_ITERATION, iterations_phase2=iter_per_epoch * LR_EPOCH_MILESTONE_1 - WARMUP_ITERATION,
        iterations_phase3=iter_per_epoch * (LR_EPOCH_MILESTONE_2 - LR_EPOCH_MILESTONE_1)
    )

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
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, retain_label,\
            pcd_full, pcd_prev, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data

            pixel, coord, sketch_mask, pixel_aug, coord_aug, ext, ext_mask = \
                cur_p.cuda(), cur_c.cuda(), cur_p_mask.cuda().to(torch.bool), cur_p_aug.cuda(), cur_c_aug.cuda(), \
                cur_e.cuda(), cur_e_mask.cuda()
            # 将pixel, coord, sketch_mask, pixel_aug, coord_aug截断，序列长度限制在SKETCH_TOKEN_LEN之内
            pixel, coord, sketch_mask, pixel_aug, coord_aug = pixel[:, :SKETCH_TOKEN_LEN], coord[:, :SKETCH_TOKEN_LEN], \
                                                            sketch_mask[:, :SKETCH_TOKEN_LEN], pixel_aug[:, :SKETCH_TOKEN_LEN], \
                                                            coord_aug[:, :SKETCH_TOKEN_LEN]
            retain_label = retain_label.cuda()
            pcd_full, pcd_prev = pcd_full.cuda(), pcd_prev.cuda()
            inv_rot, inv_trn, inv_cen, inv_scl = inv_rot.to(torch.float32), inv_trn.to(torch.float32), \
                                                inv_cen.to(torch.float32), inv_scl.to(torch.float32)
            inv_rot, inv_trn, inv_cen, inv_scl = inv_rot.cuda(), inv_trn.cuda(), inv_cen.cuda(), inv_scl.cuda()
            cur_normal, cur_center, step = cur_normal.cuda(), cur_center.cuda(), step.cuda()

            # 对点云做变换
            re_pcd_full, re_pcdfull_cen = transform_pcd(pcd_enc, pcd_full, inv_rot, inv_trn, inv_cen, inv_scl)
            re_pcd_prev, re_pcdprev_cen = transform_pcd(pcd_enc, pcd_prev, inv_rot, inv_trn, inv_cen, inv_scl)
            re_cen = torch.cat([re_pcdfull_cen, re_pcdprev_cen], dim=1)

            # 准备特征的mask
            _, g = retain_label.shape
            not_first_step_token = torch.any(retain_label[:, (g // 2):], dim=1).unsqueeze(-1)  # b,1
            latent_pcd_mask, end_p_token = get_latent_pcd_mask(re_cen, ext, retain_label, add_noise=True) # 将gt_mask放进来，测试结果
            latent_pcd = pcd_enc(
                re_pcd_full, re_pcd_prev, ~not_first_step_token, latent_pcd_mask, out_add_pos=True
            )  # mask, shape=(b,g)
            # cur_center_embedding = pcd_enc.re_pos_embed(cur_center, inv_rot, inv_trn, inv_cen, inv_scl)  # b,2,64,384
            _, re_cur_plane = pcd_enc.re_pos_embed(
                cur_center, inv_rot, inv_trn, inv_cen, inv_scl, return_cen=True)  # b,2,64,384
            cur_center_embedding = get_closest_patch_feat(re_cur_plane, torch.cat([re_pcd_full, re_pcd_prev], dim=1), latent_pcd)

            if not torch.all(end_p_token):
                end_pixel_token = end_p_token.unsqueeze(-1)  # b,1
                end_smask_token = torch.cat([
                    torch.zeros_like(end_pixel_token, dtype=torch.bool), (~end_pixel_token).repeat(1, pixel.shape[1] - 1)
                ], dim=1)  # b,p,第1个token全0,后续token为end_pixel_token的取反
                pixel, pixel_aug, coord_aug, sketch_mask = pixel * end_pixel_token.to(torch.int), \
                                                           pixel_aug * end_pixel_token.to(torch.int), \
                                                           coord_aug * end_pixel_token.unsqueeze(-1).to(torch.int), \
                                                           torch.logical_or(sketch_mask, end_smask_token)

            # 预测sequence参数
            # cur_normal, b,2,3
            padding = torch.ones([*cur_normal.shape[:-1], 1], dtype=torch.float32, device=cur_normal.device)
            cur_normal_pad = torch.cat([cur_normal, padding], dim=-1).unsqueeze(-1) # b,2,4,1
            cur_normal_ = torch.einsum('bxy, bmyz->bmxz', inv_rot, cur_normal_pad)
            cur_normal_ = cur_normal_.squeeze(-1)[..., :3].contiguous()

            sketch_logits_0 = sketch_dec(
                pixel_aug[:, :-1], coord_aug[:, :-1, :], latent_pcd, latent_pcd_mask,
                plane_prompt=(cur_normal_[:, 0], cur_center_embedding[:, 0, ...]), step_prompt=step,
                mask_prompt=True
            )
            sketch_logits_1 = sketch_dec(
                pixel_aug[:, :-1], coord_aug[:, :-1, :], latent_pcd, latent_pcd_mask,
                plane_prompt=(cur_normal_[:, 1], cur_center_embedding[:, 1, ...]), step_prompt=step,
                mask_prompt=True
            )

            # Compute losses
            valid_mask = (~sketch_mask).reshape(-1)
            sketch_pred_0 = sketch_logits_0.reshape(-1, sketch_logits_0.shape[-1])
            sketch_pred_1 = sketch_logits_1.reshape(-1, sketch_logits_1.shape[-1])
            sketch_gt = pixel.reshape(-1)
            sketch_loss = F.cross_entropy(sketch_pred_0[valid_mask], sketch_gt[valid_mask]) + \
                          F.cross_entropy(sketch_pred_1[valid_mask], sketch_gt[valid_mask])

            if not torch.all(end_p_token):
                sketch_logits_0, sketch_logits_1, pixel = sketch_logits_0[end_p_token], \
                                                          sketch_logits_1[end_p_token], \
                                                          pixel[end_p_token]
            sketch_reg_loss = sketch_regression_loss_V3(sketch_logits_0, pixel, iters, loss_weight_start=1.0, loss_weight_end=5.0) + \
                              sketch_regression_loss_V3(sketch_logits_1, pixel, iters, loss_weight_start=1.0, loss_weight_end=5.0)
            total_loss = sketch_loss + sketch_reg_loss

            # logging
            if iters % 10 == 0:
                train_writer.add_scalar("Loss/Total", total_loss, iters)
                train_writer.add_scalar("Loss/ext", sketch_loss, iters)
                train_writer.add_scalar("Loss/ext_reg", sketch_reg_loss, iters)
                print_log('[{:>3d}/{:>3d}] '
                            'total_loss: {:>6.4f}, '
                            'sketch_loss: {:>6.4f}, '
                            'sketch_reg_loss: {:>6.4f} '
                    .format(
                    epoch, iters % iter_per_epoch,
                    total_loss.cpu().item(),
                    sketch_loss.cpu().item(),
                    sketch_reg_loss.cpu().item()
                ), logger=logger)

            # Update model
            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            scheduler.step()  # linear warm up to 1e-3
            iters += 1

        train_writer.flush()

        # # save model after n epoch
        if (epoch + 1) % 10 == 0:
            ckpt = {
                "epoch": epoch + 1,  # 下一个 epoch
                "iters": iters,  # 全局 iteration
                "ske_enc": pcd_enc.state_dict(),
                "ske_dec": sketch_dec.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict()
            }

            ckpt_path = os.path.join(args.output, f'checkpoint_sketch_{epoch + 1}.pt')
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
    log_file = os.path.join(args.output, f'{timestamp}_sketch.log')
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


# e.g --config src_pscad/model/encoder_config.yaml --exp_name 2025-12-19_test --start_idx 10000 --end_idx 12000
# --mode single --epoch_resume 150 --weight /nas1/yangbingchen2021/Projects/Work3_new/proj_log/2025-12-18_test_single
if __name__ == "__main__":
    main()