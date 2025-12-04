import os
import sys
import h5py
sys.path.append('./')
import torch
import time
import numpy as np
import torch.multiprocessing

from dataloader.config import *
from dataloader.dataset_final_pcd import CADRETAIN_LABEL_DATA as CADDataFinal_Stage1Cross
from baseline.pretrain_utils import parser, misc
from baseline.pretrain_utils.logger import *
from baseline.pretrain_utils.config import *

from tensorboardX import SummaryWriter
from tqdm import tqdm
# debug
from data_transform.data_stl2pc_h5 import write_ply
from baseline.utils import  CADparser, write_obj_sample

BATCH = 8 # 448
NUM_WORKERS = 2

@torch.inference_mode()
def reconstruct(args, config, train_writer):
    """
    基于h5保存的递进式point cloud(已经经过random sampling和KNN的数据)，比较点云的差异，计算pcd_retain在pcd_patch上的label
    :param args:
    :param config:
    :param train_writer:
    :return:
    """
    logger = get_logger(name=args.log_name)

    # dataset
    dataset = CADDataFinal_Stage1Cross(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None,
        args.mode, is_training=False, start_idx=args.start_idx, end_idx=args.end_idx,
        random_pcd_mask=0, invalid_solid_uid_pth=None, invalid_pcd_step_pth=None,
        valid_pcd_pth=C_VALID_CAD_PCD_PATH_1, data_augmentation=False
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=False,
                                             shuffle=False,
                                             pin_memory=False,
                                             batch_size=BATCH,
                                             num_workers=NUM_WORKERS)
    retain_labels, pcd_names = [], []
    for data in tqdm(dataloader):
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        normals_by_mode, _, step_one_hot, pcd_current_name, zero_token = data
        zero_token = zero_token.to(torch.bool).squeeze(1)

        # retain label: retain的部分label为1, mask的为0
        retain_label = torch.cat([
            torch.ones(pcd_full.shape[:2]), torch.zeros(pcd_prev.shape[:2])
        ], dim=1)
        zero_label = retain_label[zero_token].cpu().numpy()

        # 计算剩余batch的cdist
        pcd_full, pcd_prev = pcd_full[~zero_token].to(torch.float32), pcd_prev[~zero_token].to(torch.float32)
        b, g, _, _ = pcd_full.shape
        if b != 0:
            splits_f = torch.split(pcd_full, [1, 32], dim=2)
            center_f, neighborhood_f = splits_f[0], splits_f[1]
            neighborhood_f = (neighborhood_f + center_f).contiguous().view(b, -1, 3)
            splits_p = torch.split(pcd_prev, [1, 32], dim=2)
            center_p, neighborhood_p = splits_p[0], splits_p[1]
            neighborhood_p = (neighborhood_p + center_p).contiguous().view(b, -1, 3)

            neighborhood_f, neighborhood_p = neighborhood_f.cuda(), neighborhood_p.cuda()
            full_prev_dist = torch.cdist(neighborhood_f, neighborhood_p)
            min_tofull, min_full_idx = torch.min(full_prev_dist, dim=1)  # b,n
            min_toprev, min_prev_idx = torch.min(full_prev_dist, dim=2)  # b,n
            min_tofull, min_toprev = min_tofull * min_tofull, min_toprev * min_toprev

            retain_prev_token, retain_full_token = min_tofull > dataset.CHAMFER_DIST_THRES, \
                                                    min_toprev > dataset.CHAMFER_DIST_THRES
            retain_prev_token, retain_full_token = retain_prev_token.view(b, g, -1).to(torch.long), \
                                                   retain_full_token.view(b, g, -1).to(torch.long)
            retain_prev_token, retain_full_token = torch.sum(retain_prev_token, dim=-1), \
                                                   torch.sum(retain_full_token, dim=-1)
            prev_label, full_label = retain_prev_token > 0.8 * dataset.NUM_G, retain_full_token > 0.8 * dataset.NUM_G
            nzero_label = torch.cat([full_label, prev_label], dim=1).cpu().numpy()

            # 利用前后相减的办法，将idx split开，根据split中的cluster，排一个True和False的
            pcd_name = np.array(pcd_current_name)
            zero_token = zero_token.cpu().numpy()
            zero_pcd_names = pcd_name[zero_token]
            nzero_pcd_names = pcd_name[~zero_token]

            retain_labels.extend([zero_label, nzero_label])
            pcd_names.extend([zero_pcd_names, nzero_pcd_names])
        else:
            retain_labels.append(retain_label)
            pcd_name = np.array(pcd_current_name)
            pcd_names.append(pcd_name)

    retain_labels = np.vstack(retain_labels)
    pcd_names = np.hstack(pcd_names).astype('S12')
    with h5py.File('data_complete/whole_retain_label_80_20e-5.h5', 'w') as fp:
        fp.create_dataset(name='LABEL', data=retain_labels, chunks=True)
        fp.create_dataset(name='KEY', data=pcd_names)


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
    torch.set_num_threads(NUM_WORKERS + 4)
    reconstruct(args, config, train_writer=writer)


"""
目标：通过比较pcd_full和pcd_prev，获得pcd_ref的retain_label，以pcd_patch为基准存储；
命名方式, whole_retain_label_XX_YYYYY.h5
XX表示一个patch中百分之XX的点被retain，则该patch整体retain；YYYYY表示一个点（from pcd_full或pcd_prev）距离另一个点
（from pcd_prev或pcd_full）的最小距离大于YYYYY，则该点视为retain

XX越大，retain难度越高；YYYYY越大，retain难度越高；
"""
if __name__ == "__main__":
    main()