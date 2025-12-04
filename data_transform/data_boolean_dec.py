import os
import sys
sys.path.append('./')
import glob
import h5py
import torch
import argparse
import torch.nn.functional as F
from dataloader.config import *
import trimesh
import numpy as np

from trimesh.sample import sample_surface
from dataloader.dataset_search import CADModelingOperationData
from dataloader.dataset_final_pcd import CADDataFinal
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


def get_difference_op_steplist(args):
    """
    从C_CAD_ALL_PTH之中筛选boolean opeartion为difference的步骤，保存到文件中，default文件名称为
    whole_difference_operation.txt。
    """
    dataset = CADDataFinal(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, mode='single',
        is_training=False, start_idx=-20000, end_idx=-10000, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth=None, invalid_pcd_step_pth=None, valid_pcd_pth=C_DEEPCAD_CAD_PCD_PATH_1
    )  # 观察使用CAD_PRE_FPS是否有问题  'data/Point2Cyl_DeepCADSplit/test.txt'
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0, drop_last=False)

    with open('/data1/ybc2021/Projects/Work3_new/data_complete/difference_operation.txt', 'w') as f:
        f.write('000')
        for idx, data in tqdm(enumerate(dataloader)):
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain_, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data

            if cur_e[0, 9] != 3:
                f.write(pcd_name[0])



@torch.inference_mode()
def sample(args):
    """将train dataset修改成test dataset，因此不再有code"""
    # dataset
    dataset = CADModelingOperationData(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, mode = 'single',
        is_training = False, start_idx = args.start_idx, end_idx = args.end_idx, random_pcd_mask = 384,
        invalid_solid_uid_pth = None, invalid_pcd_step_pth = None, valid_pcd_pth = C_DEEPCAD_CAD_PCD_PATH_1
    )

    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0)

    fp = h5py.File(args.h5, 'w')
    NUM_G = 32
    for idx, data in tqdm(enumerate(dataloader)):
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full_dense, pcd_retain, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        normals_full, centers_full, step_one_hot, pcd_current_name = data

        data_uid = pcd_current_name[0].replace('/', '_')

        stl_pth = 'data_complete/cad_ours/{}/{}/{}_extrude.stl'.format(data_uid[:4], data_uid[:8], data_uid)
        mesh = trimesh.load_mesh(stl_pth)
        extrude_sample, _ = sample_surface(mesh, count=8192)

        center_ext_idx = np.random.choice(extrude_sample.shape[0], size=480, replace=False)
        center_ext = extrude_sample[center_ext_idx]
        model = NearestNeighbors(n_neighbors=NUM_G, leaf_size=NUM_G)
        model.fit(extrude_sample)
        nei_idxs_ext = model.kneighbors(center_ext, n_neighbors=NUM_G, return_distance=False)  # n_center, self.NUM_G
        nei_idxs_ext = nei_idxs_ext.reshape(-1)
        nei_ext = extrude_sample[nei_idxs_ext].reshape((-1, NUM_G, 3))
        center_ext = center_ext[:, np.newaxis, :]
        nei_ext = nei_ext - center_ext

        pcd_ext = np.concatenate([center_ext, nei_ext], axis=1)
        label = np.array([cur_e[0, 9]]) - 2
        fp['PCD_EXT/' + data_uid.replace('_', '/')] = pcd_ext
        fp['LABEL/' + data_uid.replace('_', '/')] = label

    fp.close()


"""
用于Boolean decoder的预测，需要保存每一步的extrude pcd，和对应的Boolean Feature；
"""
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=str, default=None, help="Input folder of the CAD obj (after normalization)")
    parser.add_argument("--mode", type=str, required=True, choices=['uncond', 'single', 'eval'],)
    parser.add_argument("--start_idx", type=int, default=10000)
    parser.add_argument("--end_idx", type=int, default=-1)
    args = parser.parse_args()

    torch.set_num_threads(4)
    # sample(args)
    get_difference_op_steplist(args)