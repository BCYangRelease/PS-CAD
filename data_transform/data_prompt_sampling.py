import os.path
import sys
import trimesh
sys.path.append('./')
import argparse
import open3d as o3d
import numpy as np
import h5py
from tqdm import tqdm
from plyfile import PlyData, PlyElement

import torch
from dataloader.config import *
from trimesh.sample import sample_surface
from dataloader.dataset_final_pcd import CADDataFinal
from dataloader.dataset import CAD_OBJ2ALIGED_STEP
from data_transform.data_stl2pc_h5 import write_ply
from sklearn.neighbors import NearestNeighbors

MIN_RATIO = 0.05
COS_THRESHOLD = 0.1
NUM_TRHEADS = 8
DEBUG_MODE = False
SAMPLED_EXT_P_NUM = 64


def debug_process_normal(pcd_database, pcd_normal, pcd_name, inv_mat_rot):
    """
    已知ransac提取平面的效果不是特别好，因为有太多的shape没法提取到合法的平面；因此，尝试利用normal的方式group pcd；
    :param pcd_database:
    :param pcd_normal:
    :param pcd_name:
    :param inv_mat_rot:
    :return:
    """
    assert isinstance(inv_mat_rot, np.ndarray), "Inv_mat_rot should be the ndarray."
    if isinstance(pcd_database, np.ndarray):
        pcd = pcd_database
    else:
        raise NotImplementedError
    assert pcd_normal.shape[0] == pcd.shape[0], 'The shape of pcd and pcd normal should be the same.'

    # extrude normal
    inv_mat_rot = inv_mat_rot[:, :3, :3]
    mat_rot = np.linalg.inv(inv_mat_rot)[0]  # 3,3
    unit_normal = np.array([0, 0, 1]).astype(np.float32)[:, np.newaxis]
    rot_normal = (mat_rot @ unit_normal)  # 3,1

    # 将rot_normal和pcd_normal做内积，将靠近正负1的部分 filter出来
    normal_dot = pcd_normal @ rot_normal  # n,1
    normal_norm = np.linalg.norm(rot_normal, axis=0) * np.linalg.norm(pcd_normal, axis=1)  # n
    normal_cos_sim = normal_dot[:, 0] / normal_norm  # n
    filter_upper_ext = 1 - normal_cos_sim < COS_THRESHOLD  # 正向的filter，和rot_normal同向
    filter_down_ext = normal_cos_sim + 1 < COS_THRESHOLD

    # get upper and down surface
    pcd_upper_ext = pcd[filter_upper_ext]
    pcd_down_ext = pcd[filter_down_ext]

    if DEBUG_MODE:
        dir_pth = 'result_further/debug_stage1/{}'.format(pcd_name)
        if not os.path.exists(dir_pth):
            os.mkdir(dir_pth)
        write_ply(pcd_upper_ext, filename=dir_pth + '/' + pcd_name + '_upper.ply')
        write_ply(pcd_down_ext, filename=dir_pth + '/' + pcd_name + '_down.ply')

    # sample upper plane prompt
    if pcd_upper_ext.shape[0] > SAMPLED_EXT_P_NUM:
        pcd_token = np.arange(pcd_upper_ext.shape[0])
        np.random.shuffle(pcd_token)
        sampled_upper_ext = pcd_upper_ext[pcd_token[:SAMPLED_EXT_P_NUM]]
    else:
        padding_num = SAMPLED_EXT_P_NUM - pcd_upper_ext.shape[0]
        if pcd_upper_ext.shape[0] == 0:
            print('No candidate points, must be filled with extrude center, cur_center_upper.')
            sampled_upper_ext = None
        else:
            pcd_upper_ext_cen = np.mean(pcd_upper_ext, axis=0, keepdims=True).repeat(padding_num, axis=0)
            sampled_upper_ext = np.vstack([pcd_upper_ext_cen, pcd_upper_ext])

    # sample down plane prompt
    if pcd_down_ext.shape[0] > SAMPLED_EXT_P_NUM:
        pcd_token = np.arange(pcd_down_ext.shape[0])
        np.random.shuffle(pcd_token)
        sampled_down_ext = pcd_down_ext[pcd_token[:SAMPLED_EXT_P_NUM]]
    else:
        padding_num = SAMPLED_EXT_P_NUM - pcd_down_ext.shape[0]
        if pcd_down_ext.shape[0] == 0:
            print('No candidate points, must be filled with extrude center, cur_center_down.')
            sampled_down_ext = None
        else:
            pcd_down_ext_cen = np.mean(pcd_down_ext, axis=0, keepdims=True).repeat(padding_num, axis=0)
            sampled_down_ext = np.vstack([pcd_down_ext_cen, pcd_down_ext])

    return sampled_upper_ext, sampled_down_ext, rot_normal



def debug_process_noisy_normal(pcd_database, pcd_normal, pcd_name, inv_mat_rot):
    NOISE_REPEAT = 5
    # 基本逻辑和无噪声的情况基本一致。填加噪声的方式，在upper 和down face上随机选取某一个点，基于该点进行KNN，neighbor的数量是face
    # 点数的1/4，不同次添加噪声基于不同的点做KNN即可。
    assert isinstance(inv_mat_rot, np.ndarray), "Inv_mat_rot should be the ndarray."
    if isinstance(pcd_database, np.ndarray):
        pcd = pcd_database
    else:
        raise NotImplementedError
    assert pcd_normal.shape[0] == pcd.shape[0], 'The shape of pcd and pcd normal should be the same.'

    # extrude normal
    inv_mat_rot = inv_mat_rot[:, :3, :3]
    mat_rot = np.linalg.inv(inv_mat_rot)[0]  # 3,3
    unit_normal = np.array([0, 0, 1]).astype(np.float32)[:, np.newaxis]
    rot_normal = (mat_rot @ unit_normal)  # 3,1

    # 将rot_normal和pcd_normal做内积，将靠近正负1的部分 filter出来
    normal_dot = pcd_normal @ rot_normal  # n,1
    normal_norm = np.linalg.norm(rot_normal, axis=0) * np.linalg.norm(pcd_normal, axis=1)  # n
    normal_cos_sim = normal_dot[:, 0] / normal_norm  # n
    filter_upper_ext = 1 - normal_cos_sim < COS_THRESHOLD  # 正向的filter，和rot_normal同向
    filter_down_ext = normal_cos_sim + 1 < COS_THRESHOLD

    # get upper and down surface
    pcd_upper_ext = pcd[filter_upper_ext]
    pcd_down_ext = pcd[filter_down_ext]

    # if DEBUG_MODE:
    #     dir_pth = 'result_further/debug_stage1/{}'.format(pcd_name)
    #     if not os.path.exists(dir_pth):
    #         os.mkdir(dir_pth)
    #     write_ply(pcd_upper_ext, filename=dir_pth + '/' + pcd_name + '_upper.ply')
    #     write_ply(pcd_down_ext, filename=dir_pth + '/' + pcd_name + '_down.ply')

    # sample upper plane prompt
    if pcd_upper_ext.shape[0] >= SAMPLED_EXT_P_NUM * 4:
        pcd_token = np.arange(pcd_upper_ext.shape[0])
        np.random.shuffle(pcd_token)
        centers = pcd_upper_ext[pcd_token[:NOISE_REPEAT-1]]  # 获得KNN的 center

        # KNN
        model = NearestNeighbors(n_neighbors=pcd_upper_ext.shape[0] // 4, leaf_size=pcd_upper_ext.shape[0] // 4)
        model.fit(pcd_upper_ext)
        nei_idxs_full = model.kneighbors(centers, n_neighbors=pcd_upper_ext.shape[0] // 4,
                                         return_distance=False)  # n_center, self.NUM_G
        nei_idxs_full = nei_idxs_full.reshape(-1)
        nei_full = pcd_upper_ext[nei_idxs_full].reshape((-1, pcd_upper_ext.shape[0] // 4, 3))

        # 从nei_full中采样prompt
        noisy_pcd_token = np.arange(nei_full.shape[1])
        np.random.shuffle(noisy_pcd_token)
        sampled_upper_ext = nei_full[:, noisy_pcd_token[:SAMPLED_EXT_P_NUM], :]

        # 从完整的face上采样;
        temp_sampled_upper_ext = pcd_upper_ext[pcd_token[:SAMPLED_EXT_P_NUM]][np.newaxis, ...]
        sampled_upper_ext = np.concatenate([temp_sampled_upper_ext, sampled_upper_ext], axis=0)

    elif SAMPLED_EXT_P_NUM <= pcd_upper_ext.shape[0] < SAMPLED_EXT_P_NUM * 4:
        pcd_token = np.arange(pcd_upper_ext.shape[0])
        sampled_upper_ext = []
        for i in range(NOISE_REPEAT):
            np.random.shuffle(pcd_token)
            temp_sampled_upper_ext = pcd_upper_ext[pcd_token[:SAMPLED_EXT_P_NUM]][np.newaxis, ...]
            sampled_upper_ext.append(temp_sampled_upper_ext)
        sampled_upper_ext = np.concatenate(sampled_upper_ext, axis=0)

    else:
        padding_num = SAMPLED_EXT_P_NUM - pcd_upper_ext.shape[0]
        if pcd_upper_ext.shape[0] == 0:
            print('No candidate points, must be filled with extrude center, cur_center_upper.')
            sampled_upper_ext = None
        else:
            pcd_upper_ext_cen = np.mean(pcd_upper_ext, axis=0, keepdims=True).repeat(padding_num, axis=0)
            sampled_upper_ext = np.vstack([pcd_upper_ext_cen, pcd_upper_ext])[np.newaxis, ...]
            sampled_upper_ext = np.repeat(sampled_upper_ext, NOISE_REPEAT, axis=0)

    # sample down plane prompt
    if pcd_down_ext.shape[0] >= SAMPLED_EXT_P_NUM * 4:
        pcd_token = np.arange(pcd_down_ext.shape[0])
        np.random.shuffle(pcd_token)
        centers = pcd_down_ext[pcd_token[:NOISE_REPEAT-1]]  # 获得KNN的 center

        # KNN
        model = NearestNeighbors(n_neighbors=pcd_down_ext.shape[0] // 4, leaf_size=pcd_down_ext.shape[0] // 4)
        model.fit(pcd_down_ext)
        nei_idxs_full = model.kneighbors(centers, n_neighbors=pcd_down_ext.shape[0] // 4,
                                         return_distance=False)  # n_center, self.NUM_G
        nei_idxs_full = nei_idxs_full.reshape(-1)
        nei_full = pcd_down_ext[nei_idxs_full].reshape((-1, pcd_down_ext.shape[0] // 4, 3))

        # 从nei_full中采样prompt
        noisy_pcd_token = np.arange(nei_full.shape[1])
        np.random.shuffle(noisy_pcd_token)
        sampled_down_ext = nei_full[:, noisy_pcd_token[:SAMPLED_EXT_P_NUM], :]

        # 从完整的face上采样;
        temp_sampled_down_ext = pcd_down_ext[pcd_token[:SAMPLED_EXT_P_NUM]][np.newaxis, ...]
        sampled_down_ext = np.concatenate([temp_sampled_down_ext, sampled_down_ext], axis=0)

    elif SAMPLED_EXT_P_NUM <= pcd_down_ext.shape[0] < SAMPLED_EXT_P_NUM * 4:
        pcd_token = np.arange(pcd_down_ext.shape[0])
        sampled_down_ext = []
        for i in range(NOISE_REPEAT):
            np.random.shuffle(pcd_token)
            temp_sampled_down_ext = pcd_down_ext[pcd_token[:SAMPLED_EXT_P_NUM]][np.newaxis, ...]
            sampled_down_ext.append(temp_sampled_down_ext)
        sampled_down_ext = np.concatenate(sampled_down_ext, axis=0)

    else:
        padding_num = SAMPLED_EXT_P_NUM - pcd_down_ext.shape[0]
        if pcd_down_ext.shape[0] == 0:
            print('No candidate points, must be filled with extrude center, cur_center_down.')
            sampled_down_ext = None
        else:
            pcd_down_ext_cen = np.mean(pcd_down_ext, axis=0, keepdims=True).repeat(padding_num, axis=0)
            sampled_down_ext = np.vstack([pcd_down_ext_cen, pcd_down_ext])[np.newaxis, ...]
            sampled_down_ext = np.repeat(sampled_down_ext, NOISE_REPEAT, axis=0)

    if DEBUG_MODE:
        dir_pth = 'result_further/debug_stage1/{}'.format(pcd_name)
        if not os.path.exists(dir_pth):
            os.mkdir(dir_pth)
        write_ply(sampled_upper_ext[0], filename=dir_pth + '/' + pcd_name + '_upper0.ply')
        write_ply(sampled_upper_ext[1], filename=dir_pth + '/' + pcd_name + '_upper1.ply')
        write_ply(sampled_down_ext[0], filename=dir_pth + '/' + pcd_name + '_down0.ply')
        write_ply(sampled_down_ext[1], filename=dir_pth + '/' + pcd_name + '_down1.ply')

    return sampled_upper_ext, sampled_down_ext, rot_normal



def process_all(args, start_idx, end_idx):
    dataset = CADDataFinal(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, 'single',
        is_training=False, start_idx=start_idx, end_idx=end_idx, random_pcd_mask=0,
        invalid_solid_uid_pth=None, invalid_pcd_step_pth=C_WRONG_CAD_PCD_PATH, valid_pcd_pth=None
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=False,
                                             shuffle=False,
                                             batch_size=1, # config.total_bs,
                                             num_workers=0)
    with h5py.File(args.h5, 'w') as fp:
        for idx, data in tqdm(enumerate(dataloader)):
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data
            data_uid = pcd_name[0].replace('/', '_')

            ext_stl_pth = os.path.join(
                'data_complete/cad_ours/{}/{}'.format(data_uid[:4], data_uid[:8]), '{}_extrude.stl'.format(data_uid)
            )
            ext = trimesh.load_mesh(ext_stl_pth)
            pcd_ext, ext_idx = sample_surface(ext, count=PCD_SAMPLE_POINTS * 2)
            pcd_ext_1, ext_idx_1 = sample_surface(ext, count=PCD_SAMPLE_POINTS * 2)
            pcd_ext = np.concatenate([pcd_ext, pcd_ext_1], axis=0)
            pcd_ext_n = ext.face_normals[ext_idx]
            pcd_ext_n_1 = ext.face_normals[ext_idx_1]
            pcd_ext_n = np.concatenate([pcd_ext_n, pcd_ext_n_1], axis=0)
            inv_rot = inv_rot.cpu().numpy()

            if args.process_mode == 'RANSAC':
                raise NotImplementedError
                # deprecated
                sampled_plane_pcds = debug_process_ransac(pcd_ext, data_uid, inv_rot)  # 64,3
                cur_center = cur_center.to(torch.float32) * 2 / 63. - 1
                if len(sampled_plane_pcds) == 0:
                    print('{} extracts 0 plane, pcd_name is {}'.format(idx, data_uid))
                    # 对于不容易提取平面的shape，将cur_center点重复64次，进行保存
                    cur_center = cur_center.cpu().numpy()
                    cur_center1, cur_center2 = np.repeat(cur_center[:, 0, :], SAMPLED_EXT_P_NUM, axis=0), \
                                                np.repeat(cur_center[:, 1, :], SAMPLED_EXT_P_NUM, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = cur_center1
                    fp['Plane_2/' + pcd_name[0]] = cur_center2

                elif len(sampled_plane_pcds) == 1:
                    print('{} extracts 1 plane, pcd_name is {}'.format(idx, data_uid))
                    cur_center = cur_center.cpu().numpy()
                    cur_center1, cur_center2 = np.repeat(cur_center[:, 0, :], SAMPLED_EXT_P_NUM, axis=0), \
                                                np.repeat(cur_center[:, 1, :], SAMPLED_EXT_P_NUM, axis=0)
                    plane_center = sampled_plane_pcds[0][-1, :][np.newaxis, :]

                    sub_vec1 = plane_center - cur_center[:, 0, :]
                    sub_vec2 = cur_center1 - cur_center[:, 1, :]
                    cos_sim = np.dot(sub_vec1[0], sub_vec2[0]) / (np.linalg.norm(sub_vec1[0]) * np.linalg.norm(sub_vec2[0]) + 1e-6)

                    if np.abs(cos_sim) < COS_THRESHOLD:
                        fp['Plane_1/' + pcd_name[0]] = sampled_plane_pcds[0]
                        fp['Plane_2/' + pcd_name[0]] = cur_center2
                    else:
                        fp['Plane_1/' + pcd_name[0]] = cur_center1
                        fp['Plane_2/' + pcd_name[0]] = sampled_plane_pcds[0]

                else:
                    plane_center1, plane_center2 = sampled_plane_pcds[0][-1, :][np.newaxis, :],\
                                                   sampled_plane_pcds[1][-1, :][np.newaxis, :]
                    cur_center = cur_center.cpu().numpy()

                    # 利用normal方向和center向量的夹角，判断平面的对应关系
                    sub_vec1 = plane_center1 - cur_center[:, 0, :]  # 1,3, 选取其中一个中心点，和cur_center0做差计算向量
                    sub_vec2 = cur_center[:, 0, :] - cur_center[:, 1, :]
                    cos_sim = np.dot(sub_vec1[0], sub_vec2[0]) / (np.linalg.norm(sub_vec1[0]) * np.linalg.norm(sub_vec2[0]) + 1e-6)

                    if np.abs(cos_sim) < COS_THRESHOLD:  # 若垂直，则说明plane_center1和cur_center0共面
                        fp['Plane_1/' + pcd_name[0]] = sampled_plane_pcds[0]
                        fp['Plane_2/' + pcd_name[0]] = sampled_plane_pcds[1]
                    else:
                        fp['Plane_1/' + pcd_name[0]] = sampled_plane_pcds[1]
                        fp['Plane_2/' + pcd_name[0]] = sampled_plane_pcds[0]

            elif args.process_mode == 'NORMAL':
                sampled_0, sampled_1, rot_normal = debug_process_normal(pcd_ext, pcd_ext_n, data_uid, inv_rot)
                cur_normal, cur_center = cur_normal.numpy(), cur_center.numpy()
                cur_normal_0, cur_normal_1 = cur_normal[:, 0, :], cur_normal[:, 1, :]
                dot = cur_normal_0 @ rot_normal
                norm = np.linalg.norm(cur_normal_0, axis=1) * np.linalg.norm(rot_normal, axis=0)
                cos_sim_rot_0 = dot / norm

                if cos_sim_rot_0 > 0:  # 和cur_normal_0正向，替代cur_center_0
                    if sampled_0 is None:
                        sampled_0 = cur_center[:, 0, :].repeat(SAMPLED_EXT_P_NUM, axis=0)
                    if sampled_1 is None:
                        sampled_1 = cur_center[:, 1, :].repeat(SAMPLED_EXT_P_NUM, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = sampled_0
                    fp['Plane_2/' + pcd_name[0]] = sampled_1
                else:
                    if sampled_0 is None:
                        sampled_0 = cur_center[:, 1, :].repeat(SAMPLED_EXT_P_NUM, axis=0)
                    if sampled_1 is None:
                        sampled_1 = cur_center[:, 0, :].repeat(SAMPLED_EXT_P_NUM, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = sampled_1
                    fp['Plane_2/' + pcd_name[0]] = sampled_0



def process_all_noisy(args, start_idx, end_idx):
    NOISE_REPEAT = 5
    # 加入noisy plane prompt，每一个pcd_name的数据扩充成原来的5倍，其中第一个是完整的prompt，后四个是部分缺失的prompt
    dataset = CADDataFinal(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, 'single',
        is_training=False, start_idx=start_idx, end_idx=end_idx, random_pcd_mask=0,
        invalid_solid_uid_pth=None, invalid_pcd_step_pth=C_WRONG_CAD_PCD_PATH, valid_pcd_pth=None
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=False,
                                             shuffle=False,
                                             batch_size=1, # config.total_bs,
                                             num_workers=0)
    start_write = False
    not_contained_in = []
    with h5py.File(args.h5, 'a') as fp:
        for idx, data in tqdm(enumerate(dataloader)):
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data
            data_uid = pcd_name[0].replace('/', '_')

            if data_uid == '00040376_000':
                start_write = True
            if not start_write:
                continue
            ext_stl_pth = os.path.join(
                'data_complete/cad_ours/{}/{}'.format(data_uid[:4], data_uid[:8]), '{}_extrude.stl'.format(data_uid)
            )
            try:
                ext = trimesh.load_mesh(ext_stl_pth)
            except ValueError:
                not_contained_in.append(data_uid + '\n')
                continue

            if 'Plane_1/' + pcd_name[0] in fp:
                continue

            pcd_ext, ext_idx = sample_surface(ext, count=PCD_SAMPLE_POINTS * 2)
            pcd_ext_1, ext_idx_1 = sample_surface(ext, count=PCD_SAMPLE_POINTS * 2)
            pcd_ext = np.concatenate([pcd_ext, pcd_ext_1], axis=0)
            pcd_ext_n = ext.face_normals[ext_idx]
            pcd_ext_n_1 = ext.face_normals[ext_idx_1]
            pcd_ext_n = np.concatenate([pcd_ext_n, pcd_ext_n_1], axis=0)
            inv_rot = inv_rot.cpu().numpy()

            if args.process_mode == 'NORMAL':
                sampled_0, sampled_1, rot_normal = debug_process_noisy_normal(pcd_ext, pcd_ext_n, data_uid, inv_rot)
                cur_normal, cur_center = cur_normal.numpy(), cur_center.numpy()
                cur_normal_0, cur_normal_1 = cur_normal[:, 0, :], cur_normal[:, 1, :]
                dot = cur_normal_0 @ rot_normal
                norm = np.linalg.norm(cur_normal_0, axis=1) * np.linalg.norm(rot_normal, axis=0)
                cos_sim_rot_0 = dot / norm

                if cos_sim_rot_0 > 0:  # 和cur_normal_0正向，替代cur_center_0
                    if sampled_0 is None:
                        sampled_0 = cur_center[:, 0, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_0 = sampled_0.repeat(NOISE_REPEAT, axis=0)
                    if sampled_1 is None:
                        sampled_1 = cur_center[:, 1, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_1 = sampled_1.repeat(NOISE_REPEAT, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = sampled_0
                    fp['Plane_2/' + pcd_name[0]] = sampled_1
                else:
                    if sampled_0 is None:
                        sampled_0 = cur_center[:, 1, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_0 = sampled_0.repeat(NOISE_REPEAT, axis=0)
                    if sampled_1 is None:
                        sampled_1 = cur_center[:, 0, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_1 = sampled_1.repeat(NOISE_REPEAT, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = sampled_1
                    fp['Plane_2/' + pcd_name[0]] = sampled_0

            else:
                raise NotImplementedError

    with open(args.h5.replace('.h5', '.txt'), 'w') as f:
        f.writelines(not_contained_in)



def process_test_noisy(args, start_idx, end_idx):
    # test / val.pkl 的prompt sampling，因为更换了加载数据集的方式，因此重新实现了代码;
    # TODO:需要保存normal也
    NOISE_REPEAT = 5
    dataset = CADDataFinal(
        CAD_TEST_PATH, 'data_complete/whole_placeholder_DeepCAD_test_pcd.h5', None, None, 'single',
        is_training=False, start_idx=start_idx, end_idx=end_idx, random_pcd_mask=0,
        invalid_solid_uid_pth=None, valid_pcd_pth=None
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=False,
                                             shuffle=False,
                                             batch_size=1, # config.total_bs,
                                             num_workers=0)
    with h5py.File(args.h5, 'a') as fp:
        for idx, data in tqdm(enumerate(dataloader)):
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data
            data_uid = pcd_name[0].replace('/', '_')

            ext_stl_pth = os.path.join(
                'data_complete/cad_ours/{}/{}'.format(data_uid[:4], data_uid[:8]), '{}_extrude.stl'.format(data_uid)
            )
            if not os.path.exists(ext_stl_pth):
                continue
            ext = trimesh.load_mesh(ext_stl_pth)
            pcd_ext, ext_idx = sample_surface(ext, count=PCD_SAMPLE_POINTS * 2)
            pcd_ext_1, ext_idx_1 = sample_surface(ext, count=PCD_SAMPLE_POINTS * 2)
            pcd_ext = np.concatenate([pcd_ext, pcd_ext_1], axis=0)
            pcd_ext_n = ext.face_normals[ext_idx]
            pcd_ext_n_1 = ext.face_normals[ext_idx_1]
            pcd_ext_n = np.concatenate([pcd_ext_n, pcd_ext_n_1], axis=0)
            inv_rot = inv_rot.cpu().numpy()

            if args.process_mode == 'NORMAL':
                sampled_0, sampled_1, rot_normal = debug_process_noisy_normal(pcd_ext, pcd_ext_n, data_uid, inv_rot)
                cur_normal, cur_center = cur_normal.numpy(), cur_center.numpy()
                cur_normal_0, cur_normal_1 = cur_normal[:, 0, :], cur_normal[:, 1, :]
                dot = cur_normal_0 @ rot_normal
                norm = np.linalg.norm(cur_normal_0, axis=1) * np.linalg.norm(rot_normal, axis=0)
                cos_sim_rot_0 = dot / norm

                if cos_sim_rot_0 > 0:  # 和cur_normal_0正向，替代cur_center_0
                    if sampled_0 is None:
                        sampled_0 = cur_center[:, 0, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_0 = sampled_0.repeat(NOISE_REPEAT, axis=0)
                    if sampled_1 is None:
                        sampled_1 = cur_center[:, 1, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_1 = sampled_1.repeat(NOISE_REPEAT, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = sampled_0
                    fp['Plane_2/' + pcd_name[0]] = sampled_1
                    fp['Normal_1/' + pcd_name[0]] = cur_normal_0
                    fp['Normal_2/' + pcd_name[0]] = cur_normal_1
                else:
                    if sampled_0 is None:
                        sampled_0 = cur_center[:, 1, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_0 = sampled_0.repeat(NOISE_REPEAT, axis=0)
                    if sampled_1 is None:
                        sampled_1 = cur_center[:, 0, :].repeat(SAMPLED_EXT_P_NUM, axis=0)[np.newaxis, ...]
                        sampled_1 = sampled_1.repeat(NOISE_REPEAT, axis=0)
                    fp['Plane_1/' + pcd_name[0]] = sampled_1
                    fp['Plane_2/' + pcd_name[0]] = sampled_0
                    fp['Normal_1/' + pcd_name[0]] = cur_normal_1
                    fp['Normal_2/' + pcd_name[0]] = cur_normal_0

            else:
                raise NotImplementedError



def prepare_test_pcdh5_placeholder():
    # 由于prompt sampling时并不真正需要h5提供数据支持，因此我们只是做一个假的placeholder dataset for test prompt sampling。
    test_dataset = CAD_OBJ2ALIGED_STEP(
        CAD_TEST_PATH, None, None, None,
        None, 'uncond', is_training=True, start_idx=-1, end_idx=-1, invalid_solid_uid_pth=None
    )
    dataloader = torch.utils.data.DataLoader(test_dataset, shuffle=False, batch_size=1, num_workers=0)

    with h5py.File('data_complete/placeholder_DeepCAD_test_pcd.h5', 'w') as fp:
        for idx, data in enumerate(dataloader):
            pixels, coords, sketch_mask, exts, ext_mask, pcd_name = data
            pcd_name = pcd_name[0]
            # 为了方便，将所有的pcd_name都默认有5步数据，每一步数据的shape都是 480,1,1
            for i in range(MAX_BOX * 3):
                pcd_step_name = pcd_name + '/' + str(i).zfill(3)
                fp['PCD/' + pcd_step_name] = np.zeros([480, 1, 1], dtype=np.float16)



# 目标6b35098 Next，适配数据集的prompt sampling
# (0)为DeepCAD数据的 prompt sampling提供若干不完整表达plane的prompt;
# (1)适配DeepCAD test / val split，实现函数 process_test_val()
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=str, default=None, help="Input folder of the CAD obj (after normalization)")
    parser.add_argument("--process_mode", type=str, default='NORMAL', help="How to filter out the candidated pcd.")
    args = parser.parse_args()

    # torch.set_num_threads(4)

    # NOTE:没有噪声的版本
    # process_all(args, start_idx=-1, end_idx=-1)

    # NOTE:带有噪声的版本
    # process_all_noisy(args, start_idx=-1, end_idx=-1)

    # NOTE:待用噪声的test的版本
    # 第一步要先做一个test dataset placeholder
    # prepare_test_pcdh5_placeholder()
    process_test_noisy(args, start_idx=-1, end_idx=-1)
