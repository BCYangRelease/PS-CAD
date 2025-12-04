import os
import open3d as o3d
import numpy as np
import torch

from dataloader.config import *
from data_transform.data_stl2pc_h5 import write_ply
from chamfer_distance import ChamferDistance


"""
在Inference stage常用的函数，集中放在此处，供其它module的代码引用。
Inference stage的代码为了调试方便，各自保留这些常用函数，不集中从此处引用。
"""
def sample_prompt_from_pcd(pcd_full, sample_size=64, debug=False, **kwargs):

    def process_one(pcd_database, pcd_name, sample_point_num=3, SEP=-2):
        pcd_o3d = o3d.geometry.PointCloud()
        if isinstance(pcd_database, np.ndarray):
            pcd = pcd_database
        else:
            pcd = pcd_database[pcd_name][:]  # N,3

        NUM_POINTS, LEAST_NUM_PLANE_PCD = pcd.shape[0], 128
        count = 0
        plane_list, normals, plane_pcds = [], [], []
        plane_num = 0  # 当前RANSAC的次数
        while count < NUM_POINTS - LEAST_NUM_PLANE_PCD and plane_num < (MAX_BOX + 1) * 2:
            # count < (1 - MIN_RATIO) * NUM_POINTS
            pcd_o3d.points = o3d.utility.Vector3dVector(pcd)
            w, index = pcd_o3d.segment_plane(
                distance_threshold=0.001, ransac_n=sample_point_num, num_iterations=800
            )

            count += len(index)
            plane_num += 1

            # 计算中心点和法向向量
            plane_center = np.mean(pcd[index], axis=0)
            if len(index) >= LEAST_NUM_PLANE_PCD:
                # debug mode
                plane_list.append((w, plane_center, pcd[index]))
                # standard mode
                normals.append(w[np.newaxis, :])
                # index做成ndarray，最后拼接起来
                plane_pcd = pcd[index]
                separate_token = np.array([[SEP, SEP, SEP]], dtype=float)
                plane_pcd = np.vstack([plane_pcd, separate_token])
                plane_pcds.append(plane_pcd)
            pcd = np.delete(pcd, index, axis=0)

        if len(normals) > 0:
            normals.append(np.array([[SEP - 1, SEP - 1, SEP - 1, SEP - 1]]))
            normals = np.concatenate(normals, axis=0).astype(np.float16)
            plane_pcds.append(np.array([[SEP - 1, SEP - 1, SEP - 1]]))
            plane_pcds = np.vstack(plane_pcds).astype(np.float16)
        else:
            normals = np.empty(1)
            plane_pcds = np.empty(1)

        return normals, plane_pcds, pcd_name.replace('/', '_'), SEP
    """
    :param pcd_full: torch.tensor(1, ..., 3)
    :param debug: 若true, 则输出对应plane的ply
    :return: 可以被prompt model处理的代码;
        normals_full: n,3;
        sampled_planes: n,64,3
    """
    pcd_full_arr = pcd_full.cpu().numpy()[0]
    if len(pcd_full_arr.shape) == 3:  # c,g,3
        pcd_full_cn_list = np.split(pcd_full_arr, indices_or_sections=[1, 33], axis=1)
        pcd_full_arr = pcd_full_cn_list[0] + pcd_full_cn_list[1]
        pcd_full_arr = pcd_full_arr.reshape((-1, 3))
    normals_full, planes_full, _, SEP = process_one(pcd_database=pcd_full_arr, pcd_name='', sample_point_num=3)
    if len(normals_full.shape) == 1:  # 没有检测到额外的plane prompt，结束重建
        return normals_full.astype(np.float32), planes_full.astype(np.float32), 0

    normals_full, planes_full = normals_full[:-1, :3], planes_full[:-1]
    SEP_tokens = np.all(planes_full == SEP, axis=1)
    SEP_tokens = np.where(SEP_tokens)[0]
    planes = np.split(planes_full, SEP_tokens + 1, axis=0)[:-1]
    sampled_planes = []
    plane_pcd_num = []
    for plane in planes:
        sampled_idx = np.random.choice(plane.shape[0] - 1, size=sample_size, replace=False)
        sampled_plane = plane[sampled_idx]
        sampled_planes.append(sampled_plane[np.newaxis, ...])  # 这些sampled_planes可能是各式各样的samples
        plane_pcd_num.append(plane.shape[0] - 1)
    sampled_planes = np.vstack(sampled_planes)

    # 由于大部分的平面法向都和坐标轴对齐，因此根据坐标轴方向筛选prompt
    if kwargs['filter']:
        xyz = np.eye(3)
        norm_normals_full = np.linalg.norm(normals_full, axis=1, keepdims=True)  # n,1
        dot_normals_xyz = normals_full @ xyz  # n,3
        cossim_normals_xyz = np.abs(dot_normals_xyz / norm_normals_full)  # n,3,表示和xyz轴的cos相似度
        align_token = np.any(cossim_normals_xyz > 0.98, axis=1) # n
        # if np.any(align_token):
        plane_idxes = np.arange(len(planes))
        sampled_plane_idxes = plane_idxes[align_token].tolist()
        temp_planes = [planes[i] for i in sampled_plane_idxes]
        planes = temp_planes
        normals_full, sampled_planes = normals_full[align_token], sampled_planes[align_token]

        # 尝试将normal和非常精确的normal对齐，看看是否会改善prompt的不确定性;
        standard_normals = xyz[np.newaxis, ...].repeat(align_token.shape[0], axis=0)
        rectified_normals_full = standard_normals[cossim_normals_xyz > 0.98]
    else:
        raise NotImplementedError


    if debug:
        step = kwargs['step']
        step_str = '000' + str(step)
        step_str = step_str[-3:]
        save_dir = kwargs['dir']
        for idx, plane_as in enumerate(zip(planes, sampled_planes)):
            plane, sampled_plane = plane_as
            write_ply(plane[:-1, :], os.path.join(save_dir, 'plane_{}_{}.ply'.format(step_str, idx)))
            # write_ply(sampled_plane, os.path.join(save_dir, 'samplane_{}_{}.ply'.format(step_str, idx)))

    return rectified_normals_full.astype(np.float32), sampled_planes.astype(np.float32), plane_pcd_num



def pairwise_chamfer_distance(ref_batch, recon_batch, hyper_param=4):
    cdist = ChamferDistance()
    dl, dr, idx1, idx2 = cdist(recon_batch, ref_batch)
    m_dl, m_dr = dl.mean(dim=1), dr.mean(dim=1)
    pairwise_func_result = (m_dl + hyper_param * m_dr) / (hyper_param * m_dl * m_dr * 1000)
    #   需要把m_dl和m_dr都乘上1000的系数;
    return pairwise_func_result, torch.argmax(pairwise_func_result).cpu().item()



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



def dilate_pcd(pcd_retain, pcd_full, pcd_prev, dilate_meter=0.02):
    # 执行逻辑，根据pcd_retain中的所有点和dialte_meter，将pcd_prev和pcd_full中和pcd_retain的距离小于dilate_meter的center纳入，
    # 并修改相应的retain_mask
    pcd_retain_ = pcd_retain.view(-1, 3) # c * 3
    center_full = pcd_full[0, :, 0, :]  # NUM_PCD_PATCH,3
    center_prev = pcd_prev[0, :, 0, :]
    r2f = torch.cdist(pcd_retain_, center_full) # n,NUM_PCD_PATCH
    r2p = torch.cdist(pcd_retain_, center_prev)
    min_f2r, _ = torch.min(r2f, dim=0)  # NUM_PCD_PATCH
    min_p2r, _ = torch.min(r2p, dim=0)  # NUM_PCD_PATCH
    full_dilate, prev_dilate = min_f2r <= dilate_meter, min_p2r <= dilate_meter
    return full_dilate[None, :], prev_dilate[None, :]



def DBScan_pcd_retain(pcd_retain, retain_mask_index, num_patch_thres=0.5, adapt_eps=0.045):
    """
    :param pcd_retain: pcd_retain = pcd_full_prev[retain_mask]，因此可以通过标定pcd_retain的index，来确定retain_mask的index
    :param retain_mask_index: pcd_retain是从pcd_full_prev中获取的，该变量记录了retain_mask中为true的index
    :return: 记录了新的retain_mask中true的index，新的retain_mask可能有多个.
    """
    # 判断patch是否属于某一个cluster的必要变量
    # 思路: 将聚类的bool值和r_index按行做内积，和r_index_threshold比较;大于等于的保留
    indexes = torch.arange(0, pcd_retain.shape[0])
    r_index = indexes[:, None].repeat(1, pcd_retain.shape[1]).numpy()  # n_pcd_retain,32
    r_index_threshold = indexes.numpy() * num_patch_thres * pcd_retain.shape[1]  # n_pcd_retain

    # 处理pcd_retain并聚类;
    pcd_retain = pcd_retain.view((-1, 3)).cpu().numpy()  # n_pcd_retain,3
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(pcd_retain)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
        labels = np.array(pcd_o3d.cluster_dbscan(eps=adapt_eps, min_points=10, print_progress=False))
    max_label = labels.max()  # -1的应该是指不属于任何一个聚类族的
    labels = labels.reshape(r_index.shape)

    # 统计index_i中每一个patch_index的数量，如果大于一半，则该patch被保留
    retain_patches = []
    for i in range(max_label + 1):
        cluster = (labels == i).astype(int)
        retain_patch = np.sum(r_index * cluster, axis=1) >= r_index_threshold
        retain_patch = torch.from_numpy(retain_patch).to(retain_mask_index.device)
        retain_patches.append(retain_mask_index[retain_patch].unsqueeze(0))

    return retain_patches



def get_closest_patch_feat(cur_center, pcd, pcd_feat):
    """
    :param cur_center: prompt中的点的坐标, shape = (b,?,3)
    :param pcd: 点云, shape = (1,2N,33,3)
    :param pcd_feat: 点云特征, shape = (b,2N,384)
    找到cur_center中每个点距离最近的pcd，利用pcd的特征来近似表示cur_center中的该点特征；
    :return:
    """
    b, nc, D = cur_center.shape
    _, g, ng, _ = pcd.shape
    _, _, C = pcd_feat.shape
    cur_center = cur_center.view(b, -1, D)
    pcd = pcd.expand(b, -1, -1, -1)
    pcd_feat = pcd_feat.expand(b, -1, -1)
    with torch.no_grad():
        c2p_dist = torch.cdist(cur_center, pcd[:, :, 0, :]) #b,nc*2,g
        c2p_min_dist, c2p_min_idx = torch.min(c2p_dist, dim=-1)  #b,nc*2
        c2p_min_idx = c2p_min_idx.unsqueeze(-1).expand(-1, -1, C)
        # 使用torch.gather获取cur_center_feat
        cur_center_feat = torch.gather(pcd_feat, dim=1, index=c2p_min_idx)
    cur_center_feat = cur_center_feat.view(b, nc, -1)
    return cur_center_feat
