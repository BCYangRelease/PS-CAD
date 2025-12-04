import json
import os
import sys
import datetime
sys.path.append('./')
import shutil
import glob
import torch
import h5py
import argparse
import torch.nn.functional as F

import trimesh
import numpy as np
import open3d as o3d
from trimesh.sample import sample_surface
from baseline.pretrain_utils.config import *

from dataloader.config import *
from dataloader.dataset import CAD_OBJ2ALIGED_STEP
from dataloader.dataset_final_pcd_stage1_cross import CADDataFinal_Stage1Cross, CADTestDataFinal_Stage1Cross
from baseline.model.pt_pretrained import PointTransformerPretrained_32, PointTransformerPretrained_3, PointTransformerPretrained_4
from ps_cad.model.prompt_selection import PromptSelectionDecoder

from data_transform.data_stl2pc_h5 import write_ply
from baseline.utils import CADparser, write_obj_sample, dequantize
from ps_cad.Inference_Utils.pcd_feat_mask import ChangeExtBoolean_1
from ps_cad.model.decoder import ExtBaseDecoderV2_Cross, SketchBaseDecoderV3_Cross
from ps_cad.Inference_Utils import render_to_stl, render_to_stl_batch, \
    get_extrude_latent_pcd_mask, get_sketch_latent_pcd_mask_v2
from post_process.Utils.post_ext import open3d_ext_ICP
from chamfer_distance import ChamferDistance
from baseline.pretrain_utils.logger import *


REFINE = True  # 是否使用post processing?
DEBUG_MODE = True
EXT_LOAD_EPOCH = 180 # 120
SKE_LOAD_EPOCH = 160 # 180
MOP_LOAD_EPOCH = 25
PSEG_LOAD_EPOCH = 70
PROMPT_LOAD_EPOCH = 80
CHAMFER_DIST_THRES = 1e-3
SOURCE_DATA_PTH = 'data_complete/cad_ours'  # 获取pcd的路径，提供一个可选项，是否根据数据集加载的pcd_name，读取mesh数据，自行采样点云
NUM_PCD_PATCH = 384

OUTLIERS_SHUFFER_THRES = 10  # 如果retain_mask中为true的部分小于5个，则认为是一个Outlier
QUANTIZATION_BIN = 0.03
SET_OP_DIST_THRES = 2e-4

HYPER_PARAMETER = {
    'refine': REFINE, 'debug': DEBUG_MODE, 'ext_load_epoch': EXT_LOAD_EPOCH, 'ske_load_epoch': SKE_LOAD_EPOCH,
    'mop_load_epoch': MOP_LOAD_EPOCH, 'pseg_load_epoch': PSEG_LOAD_EPOCH, 'prompt_load_epoch': PROMPT_LOAD_EPOCH,
    'chamfer_dist_thres': CHAMFER_DIST_THRES, 'source_data_pth': SOURCE_DATA_PTH, 'num_pcd_Patch': NUM_PCD_PATCH,
    'Outlier_thres': OUTLIERS_SHUFFER_THRES, 'quantization_bin': QUANTIZATION_BIN, 'set_op_dist': SET_OP_DIST_THRES,
}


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



def pairwise_chamfer_distance(ref_batch, recon_batch):
    cdist = ChamferDistance()
    dl, dr, idx1, idx2 = cdist(recon_batch, ref_batch)
    m_dl, m_dr = dl.mean(dim=1), dr.mean(dim=1)
    # pairwise_func_result = (m_dl + 2 * m_dr) / (2 * m_dl * m_dr * 1000)  # N, 分母上有1000是因为chamfer distance太小了
    pairwise_func_result = (m_dl + 4 * m_dr) / (4 * m_dl * m_dr * 1000)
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
    :param pcd: 点云, shape = (1,2N,33,3) or (b, 2N, 33, 3)
    :param pcd_feat: 点云特征, shape = (b,2N,384)
    找到cur_center中每个点距离最近的pcd，利用pcd的特征来近似表示cur_center中的该点特征；
    :return:
    """
    b, nc, D = cur_center.shape
    b_pc, g, ng, _ = pcd.shape
    _, _, C = pcd_feat.shape
    cur_center = cur_center.view(b, -1, D)
    if b_pc == 1:
        pcd = pcd.expand(b, -1, -1, -1)
        pcd_feat = pcd_feat.expand(b, -1, -1)
    else:
        assert b == b_pc, "the count of plane prompt and pcd is inconsistent."
    with torch.no_grad():
        c2p_dist = torch.cdist(cur_center, pcd[:, :, 0, :]) #b,nc,g
        c2p_min_dist, c2p_min_idx = torch.min(c2p_dist, dim=-1)  #b,nc
        c2p_min_idx = c2p_min_idx.unsqueeze(-1).expand(-1, -1, C)
        # 使用torch.gather获取cur_center_feat
        cur_center_feat = torch.gather(pcd_feat, dim=1, index=c2p_min_idx)
    cur_center_feat = cur_center_feat.view(b, nc, -1)
    return cur_center_feat



@torch.inference_mode()
def sample(args, config):
    """将train dataset修改成test dataset，因此不再有code"""
    # dataset
    dataset = CADTestDataFinal_Stage1Cross(
        CAD_TRAIN_PATH, CAD_PCD_PATH, args.mode,
        is_training=False, start_idx=1000, end_idx=2000, random_pcd_mask=NUM_PCD_PATCH
    )

    # 加载Fusion360 test数据，指定train_test.json路径，以及mesh数据存储路径
    test_data_name = {}
    with open('/data1/ybc2021/Datasets/r1.0.1/train_test.json', 'rb') as f:
        train_test_split_file = json.load(f)
        test_split = train_test_split_file['test']
        for s in test_split:
            cad_name = s.split('_')[0].zfill(12)
            cad_name = cad_name[-8:]
            if test_data_name.__contains__(cad_name):
                test_data_name[cad_name] += 1
            else:
                test_data_name[cad_name] = 0

    if args.ext_assist:
        # TODO: 将gt prompt引入;
        pass

    # CADParser
    dt = datetime.datetime.now()
    str_dt = dt.strftime("%y_%m_%d_%H_%M_%S")
    parser = CADparser(CAD_BIT)
    log_file = os.path.join(args.output, 'reconstruction_logging_{}.log'.format(str_dt))
    logger = get_root_logger(log_file=log_file, name='reconstruction')
    print_log('Argument: {}'.format(args), logger=logger)
    print_log(str(HYPER_PARAMETER), logger=logger)

    # load pred weights
    ext_dec = ExtBaseDecoderV2_Cross(
        args.mode, plane_prompt=True, step_prompt=False, prev_ext_prompt=False, plane_embedding_mode='Cross'
    ).eval()  # 注意train mode 和 eval mode的load state dict实现
    ext_dec.load_state_dict(
        torch.load(os.path.join(args.ext_weight, 'ext_dec_epoch_{}.pt'.format(EXT_LOAD_EPOCH))),
        load_pos_embed=True, strict=False
    )
    ext_dec.cuda().eval()
    sketch_dec = SketchBaseDecoderV3_Cross(args.mode, plane_prompt=True, step_prompt=False, plane_embedding_mode='Cross')  # 注意，2024-01-01之后的结果中step_prompt为False
    sketch_dec.load_state_dict(
        torch.load(os.path.join(args.ske_weight, 'sketch_dec_epoch_{}.pt'.format(SKE_LOAD_EPOCH))),
        strict=True
    )
    sketch_dec.cuda().eval()

    pcd_enc_extrude = PointTransformerPretrained_32(config, task_mode='main')
    pcd_enc_extrude.load_state_dict(torch.load(os.path.join(args.ext_weight, 'pcd_enc_epoch_{}.pt'.format(EXT_LOAD_EPOCH))))
    pcd_enc_extrude.cuda().eval()
    pcd_enc_sketch = PointTransformerPretrained_32(config, task_mode='main')
    pcd_enc_sketch.load_state_dict(torch.load(os.path.join(args.ske_weight, 'pcd_enc_epoch_{}.pt'.format(SKE_LOAD_EPOCH))))
    pcd_enc_sketch.cuda().eval()

    mop_dec = PointTransformerPretrained_4(config, task_mode='sub', FPS=False)
    mop_dec.load_state_dict((torch.load(os.path.join(args.mop_weight, 'pcd_enc_epoch_{}.pt'.format(MOP_LOAD_EPOCH)))))
    mop_dec.cuda().eval()
    pcd_seg = PointTransformerPretrained_3(config, task_mode='main', FPS=True)
    pcd_seg.load_state_dict((torch.load(os.path.join(args.pcdseg_weight, 'pcd_enc_epoch_{}.pt'.format(PSEG_LOAD_EPOCH)))))
    pcd_seg.cuda().eval()

    # prompt_select_dec = PromptSelectionDecoder(
    #     args.mode, plane_prompt=True, step_prompt=True, prev_ext_prompt=False, plane_embedding_mode='Linear'
    # ).eval()
    # prompt_select_dec.load_state_dict(
    #     torch.load(os.path.join(args.prompt_weight, 'prompt_dec_epoch_{}.pt'.format(PROMPT_LOAD_EPOCH))),
    #     load_pos_embed=True, strict=False
    # )
    # prompt_select_dec.cuda().eval()

    # debug list
    # debug_list = ['00021740', '00021822', '00021880', '00022047', '00022175']
    # 为了方便定位到某个具体的pcd shape重建，在这个文件中存储了test set names，利用name index进行定位；
    for idx, pcd_name in enumerate(test_data_name.keys()):
        # load data
        data_uid = pcd_name + '_000'
        cad_name = pcd_name
        # if pcd_name not in debug_list:
        #     continue
        input_stl_path = os.path.join('data_complete/cad_fusion_360', cad_name[:4], cad_name)
        if not os.path.exists(input_stl_path):
            continue
        else:
            print('Reconstruction of {} start, idx is {}.'.format(cad_name, idx))
        # 从mesh data中采样pcd_full
        stls = sorted(glob.glob(os.path.join(input_stl_path, '*_post.stl')))
        mesh_input = trimesh.load_mesh(stls[-1])
        # 将mesh挪到以原点为中心，并且将太大的mesh缩放到(-1, 1)之间
        vs = mesh_input.vertices
        xyz_max, xyz_min = np.max(vs, axis=0), np.min(vs, axis=0)
        max_len = np.max(xyz_max - xyz_min)
        if max_len < 0.8:
            scale = max_len / 0.8
        else:
            scale = 0.8 / max_len
        center_vs = np.mean(vs, axis=0)
        mesh_input.apply_translation(-0.5 * (xyz_max + xyz_min))
        mesh_input.apply_scale(scale)
        # some filter code;
        # if idx < 784: continue
        # if idx > 300: break
        # if data_uid[:8] not in debug_list:
        #     continue

        save_folder = os.path.join(args.output, data_uid[:8])
        if not os.path.exists(save_folder):
            os.mkdir(save_folder)
            os.mkdir(save_folder + '_spost')  # step-wise最终结果的保存路径;
        elif DEBUG_MODE:
            shutil.rmtree(save_folder)
            shutil.rmtree(save_folder + '_spost')
            os.mkdir(save_folder)
            os.mkdir(save_folder + '_spost')

        if DEBUG_MODE:
            mesh_input.export(os.path.join(save_folder, 'gt.stl'))
            mesh_input.export(os.path.join(save_folder + '_spost', 'gt.stl'))
        pcd_full, idx_full = sample_surface(mesh_input, count=PCD_SAMPLE_POINTS)
        # if DEBUG_MODE:  # 为了保存gt点云写的代码
        #     write_ply(pcd_full, os.path.join(save_folder + '_spost', 'gt.ply'))
        #     continue
        pcd_full = torch.from_numpy(pcd_full).unsqueeze(0).to(torch.float32)
        normal_full = mesh_input.face_normals[idx_full]
        pcd_full = pcd_full.cuda()
        prev_e = torch.zeros([1, MAX_EXT], dtype=torch.long).cuda()
        prev_e_mask = torch.zeros([1, MAX_EXT], dtype=torch.bool).cuda()
        # prev_e, prev_e_mask = prev_e.cuda(), prev_e_mask.cuda() # 1,MAX_EXT, 由于只接收000的pcd，因此prev_e和prev_e_mask都是固定并可以用的
        # normals_prompt, centers_prompt = normals_prompt.cuda(), centers_prompt.cuda()

        # 辅助重建需要的变量
        full_step = MAX_BOX
        # if full_step > 1: continue  # 只测试step为1的shape，观察它是否有类似00008510的重建情况;
        END_TOKEN = False
        temp_c = np.array([
            [5, 5], [4, 4], [5, 68], [4, 4], [68, 68], [4, 4], [68, 5], [4, 4], [3, 3], [2, 2], [1, 1], [0, 0]
        ])  # 1,n,2
        g = NUM_PCD_PATCH * 2

        # # 测试用，将pcd_full的中点挪到0,0,0
        # pcd_center = torch.mean(pcd_full, dim=1)  # 1,3
        # pcd_full = pcd_full - pcd_center

        # 初始数据准备
        pcd_retain = pcd_full.clone()  # 1,n,3
        nei_f, cen_f = pcd_seg.group_divider(pcd_full)
        pcd_full = torch.cat([cen_f.unsqueeze(2), nei_f], dim=2)
        retain_mask_f = torch.ones([1, pcd_full.shape[1]], dtype=torch.float32, device=pcd_full.device)
        retain_mask_p = torch.zeros([1, pcd_full.shape[1]], dtype=torch.float32, device=pcd_full.device)
        retain_mask = torch.cat([retain_mask_f, retain_mask_p], dim=1).to(torch.bool)
        print_log('Start reconstruction of shape {}'.format(data_uid[:-3]), logger=logger)
        pcd_prev = torch.zeros_like(pcd_full)

        # 初始化点云队列
        # pcd_full, pcd_prev: 1, 384,33,3
        # pcd_full_prev: 1, 768,32,3
        # pcd_retain: n,32,3
        # retain_mask: 1,768
        pcd_queue = [(pcd_full, pcd_prev, None, pcd_retain, retain_mask)]

        # step变量初始化
        s = 0  # s不再完全跟随for循环走
        for _ in range(full_step):
            """
            停止情况综述；
            (主要)到达步骤上限；队列中不再存在待重建点云；
            (特殊情况)
            + 如果没有提取到合法的Prompt
            + 如果没有提取到retain mask for extrude/ sketch sequence reconstruuction
            + 如果没有提取重建出合法的sketch或者extrude sequence
            这些情况下跳过目前重建的这一步，step 指示符回退一个，从队列中弹出新的点云进行重建；
            """
            if len(pcd_queue) == 0 or END_TOKEN:
                print_log(
                    'END reconstruction. END_TOKEN-{}, length of pcd_queue-{}.'.format(END_TOKEN, len(pcd_queue)),
                    logger=logger
                )
                break

            # 获取 step and step prompt，step prompt不起作用；
            step_str = '000' + str(s)
            shape_step_name = data_uid[:-3] + step_str[-3:] + '_param.obj'
            step_prompt = torch.zeros([1, MAX_BOX], dtype=torch.float32, device=pcd_full.device)
            step_prompt[0, 0] = 1

            # 队列弹出
            pop_pcds = pcd_queue.pop(0)
            pcd_full, pcd_prev, pcd_full_prev, pcd_retain, retain_mask = pop_pcds
            # NOTE: step0: 如果s的取值不为0，基于pcd_full,pcd_prev对pcd_retain做膨胀操作; 获取扩充后的pcd_retain 和 retain_mask
            if s != 0:
                f_dilate, p_dilate = dilate_pcd(pcd_retain, pcd_full, pcd_prev)
                retain_dilate = torch.cat([f_dilate, p_dilate], dim=1)
                retain_mask = torch.logical_or(retain_mask, retain_dilate)
                pcd_retain = pcd_full_prev[retain_mask]

            # not_first_step_token名义上和step有关，实际上是判断retain_mask的后半部分是否有True的部分，如果没有，
            #   latext_pcd的执行逻辑会发生一些变化；
            not_first_step_token = torch.any(retain_mask[:, (g // 2):], dim=1).unsqueeze(-1)
            if len(pcd_retain.shape) == 3:
                pcd_retain = pcd_retain.view(1, -1, 3)
            elif len(pcd_retain.shape) == 2:
                pcd_retain = pcd_retain.unsqueeze(0)
            else:
                return RuntimeError('Check pcd_retain shape, Invalid!')
            if DEBUG_MODE:
                save_pcd_retain = pcd_retain.cpu().numpy()[0]
                write_ply(
                    save_pcd_retain,
                    os.path.join(save_folder, 'retain_' + shape_step_name.replace('_param.obj', '.ply'))
                )

            # NOTE: step1: use ransac or gt plane prompt to get extrude sequence;
            sampled_normals, sampled_planes, _ = sample_prompt_from_pcd(
                pcd_retain, sample_size=32, debug=DEBUG_MODE, step=s, dir=save_folder, filter=True)
            if len(sampled_normals.shape) == 1:  # 如果没有plane prompt，跳过;
                print_log('we do not sample any valid prompts on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            if sampled_normals.shape[0] == 0:
                print_log('we filter all the prompts on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            sampled_normals, sampled_planes = torch.from_numpy(sampled_normals).cuda(), torch.from_numpy(sampled_planes).cuda()

            # NOTE: step1-0, if gt plane prompt assist, cat gt plane prompt to the sampled_normals, sampled_planes
            if args.ext_assist:
                pass

            # NOTE: step1-1, apply extrude reconstruction network
            latent_pcd_mask, continue_e_token = get_extrude_latent_pcd_mask(retain_mask)
            latent_pcd = pcd_enc_extrude.infer(pcd_full, pcd_prev, ~not_first_step_token, latent_pcd_mask, out_add_pos=True)
            cur_plane_embedding = get_closest_patch_feat(sampled_planes, torch.cat([pcd_full, pcd_prev], dim=1), latent_pcd)

            if not continue_e_token:
                print_log('Pcd_extrude_enc get none retain mask on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            # 根据prompt的数量repeat latent_pcd等变量;
            num_repeat = sampled_normals.shape[0]
            latent_pcd, latent_pcd_mask, prev_e_r, prev_e_mask_r, step_prompt = latent_pcd.repeat(num_repeat, 1, 1), \
                                                                     latent_pcd_mask.repeat(num_repeat, 1), \
                                                                     prev_e.repeat(num_repeat, 1), \
                                                                     prev_e_mask.repeat(num_repeat, 1), \
                                                                     step_prompt.repeat(num_repeat, 1)
            ext_sample_list, sampled_prompt_idx = ext_dec.sample_transform(
                latent_pcd, latent_pcd_mask, prev_ext=prev_e_r, prev_ext_mask=prev_e_mask_r,
                plane_prompt=(sampled_normals, cur_plane_embedding), step_prompt=step_prompt, top_k=1, top_p=0,
                return_plane_prompt=True
            )  # ext_sample 包含结尾的 end token (0)
            if len(ext_sample_list) == 0:
                print_log('Pcd_extrude_dec get no valid extrude sequence on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            # 保留重建成功的extrude
            sampled_exts = np.vstack(ext_sample_list).astype(int)  # n_sample,12
            sampled_prompt_idx = torch.from_numpy(sampled_prompt_idx).cuda().to(torch.long)  # n_sample
            latent_pcd, latent_pcd_mask, prev_e_r, prev_e_mask_r, step_prompt = latent_pcd[sampled_prompt_idx], \
                                                                     latent_pcd_mask[sampled_prompt_idx], \
                                                                     prev_e_r[sampled_prompt_idx], \
                                                                     prev_e_mask_r[sampled_prompt_idx], \
                                                                     step_prompt[sampled_prompt_idx]
            sampled_normals, sampled_planes, cur_plane_embedding = sampled_normals[sampled_prompt_idx], \
                                                    sampled_planes[sampled_prompt_idx], \
                                                    cur_plane_embedding[sampled_prompt_idx]

            # NOTE: step3: post process on extrude sequence if needed
            rotations, translations, scales, centers, ext_heights, refine_ext_params = [], [], [], [], [], {}
            # 将重建的extrude sequence解析
            for sample_ext, select_idx in zip(sampled_exts, sampled_prompt_idx):
                pred_se_data = dataset.parser.perform(sample_ext)[0]
                refine_ext_param = pred_se_data['extrude']
                rotations.append(refine_ext_param['R'])  # 9
                translations.append(refine_ext_param['T'])  # 3
                if refine_ext_param['S'] == 0.0:
                    scales.append(np.array(1e-6).astype(np.float32))
                else:
                    scales.append(refine_ext_param['S'])
                centers.append(refine_ext_param['C'])  # 2
                ext_heights.append(refine_ext_param['value'][np.newaxis, :])
                refine_ext_params[select_idx.item()] = refine_ext_param

                if DEBUG_MODE:
                    sample_ext = ChangeExtBoolean_1(sample_ext)
                    cad_obj = parser.perform(temp_c, sample_ext)
                    ext_param_pth = data_uid[:-3] + step_str[-3:] + '_{}_extrude_param.obj'.format(select_idx)
                    write_obj_sample(save_folder, cad_obj, ext_param_pth)
                    _, ext_output_path = render_to_stl(
                        save_folder, mode='custom', save_file_suffix='_{}_extrude_template.stl'.format(select_idx),
                        objs=[os.path.join(save_folder, ext_param_pth)], obj_idx=s - 1
                    )
                    os.remove(os.path.join(save_folder, ext_param_pth))

            if REFINE:
                sampled_propmt_num = sampled_prompt_idx.shape[0]
                valid_idxs = torch.ones(sampled_propmt_num * 2, dtype=torch.bool).cuda()
                for i, (sample_ext, sample_normal, select_idx) in enumerate(zip(sampled_exts, sampled_normals, sampled_prompt_idx)):
                    potent_ext_pth = data_uid[:-3] + step_str[-3:] + '_{}_extrude_template.stl'.format(select_idx)
                    if not os.path.exists(os.path.join(save_folder, potent_ext_pth)):
                        sample_ext = ChangeExtBoolean_1(sample_ext)
                        cad_obj = parser.perform(temp_c, sample_ext)
                        ext_param_pth = data_uid[:-3] + step_str[-3:] + '_{}_extrude_param.obj'.format(select_idx)
                        write_obj_sample(save_folder, cad_obj, ext_param_pth)
                        _, ext_output_path = render_to_stl(
                            save_folder, mode='custom', save_file_suffix='_{}_extrude_template.stl'.format(select_idx),
                            objs=[os.path.join(save_folder, ext_param_pth)], obj_idx=s-1
                        )
                        os.remove(os.path.join(save_folder, ext_param_pth))
                    else:
                        ext_output_path = os.path.join(save_folder, potent_ext_pth)
                    if ext_output_path is None:
                        print_log('There is a extrude template rendering error in '
                                  'step {}_shape {}, prompt idx {}.'.format(s, data_uid[:8], select_idx, logger=logger)
                                  )
                        refine_ext_params[select_idx.item() + sampled_propmt_num] = None
                        valid_idxs[select_idx.item() + sampled_propmt_num] = False
                        continue
                    mesh_ext = trimesh.load_mesh(ext_output_path)
                    pcd_cur_ext, idx_cur_ext = sample_surface(mesh_ext, count=PCD_SAMPLE_POINTS * 2)  # pcd_cur_ext: n,3
                    normal_cur_ext = mesh_ext.face_normals[idx_cur_ext]

                    evalue = cad_obj[0]['extrude']['value']
                    max_codist = (evalue[1] - evalue[0]) * 0.6
                    refine_ext_trans, upper_range_refine, down_range_refine, status = open3d_ext_ICP(
                        pcd_cur_ext, pcd_retain, normal_cur_ext, principal_normal=sample_normal[np.newaxis, :],
                        max_codist=max_codist
                    )
                    e_val_refine = np.hstack([upper_range_refine, down_range_refine])
                    cad_obj = parser.refine_ext_param(
                        cad_obj, translation=refine_ext_trans, scale=None, extrude_value=None, boolean_value=None
                    )
                    write_obj_sample(save_folder, cad_obj, ext_param_pth)
                    _, ext_output_path = render_to_stl(
                        save_folder, mode='custom', save_file_suffix='_{}_extrude_refine.stl'.format(select_idx + sampled_propmt_num),
                        objs=[os.path.join(save_folder, ext_param_pth)], obj_idx=s-1
                    )
                    os.remove(os.path.join(save_folder, ext_param_pth))
                    refine_ext_param = cad_obj[0]['extrude']
                    rotations.append(refine_ext_param['R'])  # 9
                    translations.append(refine_ext_param['T'])  # 3
                    if refine_ext_param['S'] == 0.0:
                        scales.append(np.array(1e-6).astype(np.float32))
                    else:
                        scales.append(refine_ext_param['S'])
                    centers.append(refine_ext_param['C'])  # 2
                    ext_heights.append(refine_ext_param['value'][np.newaxis, :])
                    refine_ext_params[select_idx.item() + sampled_propmt_num] = refine_ext_param

                    # 如果不是可视化检查REFINE的正确性，则删除ext_output_path, 即中间mesh
                    if not DEBUG_MODE: os.remove(ext_output_path)

                # 如果REFINE的话，是refine前后的extrude都将送入重建。这样需要sampled_prompt_idx倍增才可以。
                latent_pcd, latent_pcd_mask, prev_e_r, prev_e_mask_r, step_prompt = latent_pcd.repeat(2, 1, 1)[valid_idxs], \
                                                                                    latent_pcd_mask.repeat(2, 1)[valid_idxs], \
                                                                                    prev_e_r.repeat(2, 1)[valid_idxs], \
                                                                                    prev_e_mask_r.repeat(2, 1)[valid_idxs], \
                                                                                    step_prompt.repeat(2, 1)[valid_idxs]
                sampled_normals, sampled_planes, cur_plane_embedding = sampled_normals.repeat(2, 1)[valid_idxs], \
                                                                       sampled_planes.repeat(2, 1, 1)[valid_idxs], \
                                                                       cur_plane_embedding.repeat(2, 1, 1)[valid_idxs]
                sampled_exts = np.vstack([sampled_exts, sampled_exts])  # TODO: 第二个sampled_exts换成refine后的ext sequence
                sampled_exts = sampled_exts[valid_idxs.cpu().numpy()]
                next_sampled_prompt_idx = sampled_prompt_idx + sampled_propmt_num
                sampled_prompt_idx = torch.hstack([sampled_prompt_idx, next_sampled_prompt_idx])
                sampled_prompt_idx = sampled_prompt_idx[valid_idxs]

            # NOTE: step3-0: convert parsed extrude sequence to matrix, to aid sketch prediction
            # repeat relavant parameters to the same batch with pcd_full_t
            inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, _, _, _, _ = \
                dataset.transformation_matrix(rotations, translations, scales, centers)
            num_valid_mats = len(ext_heights)  # dataset.transformation_matrix将不足5个的mat pad到5个
            inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls = \
                np.vstack(inv_mat_rots[:num_valid_mats]).reshape([-1, 4, 4]),\
                np.vstack(inv_mat_trns[:num_valid_mats]).reshape([-1, 4, 4]), \
                np.vstack(inv_mat_cens[:num_valid_mats]).reshape([-1, 4, 4]), \
                np.vstack(inv_mat_scls[:num_valid_mats]).reshape([-1, 4, 4])
            inv_mat_rots = torch.from_numpy(inv_mat_rots).cuda().to(torch.float32)  # b,4,4
            inv_mat_trns = torch.from_numpy(inv_mat_trns).cuda().to(torch.float32)
            inv_mat_cens = torch.from_numpy(inv_mat_cens).cuda().to(torch.float32)
            inv_mat_scls = torch.from_numpy(inv_mat_scls).cuda().to(torch.float32)
            pcd_full_t = pcd_full.repeat(inv_mat_rots.shape[0], 1, 1, 1)
            pcd_prev_t = pcd_prev.repeat(inv_mat_rots.shape[0], 1, 1, 1)
            pcd_full_t, cen_full_t = transform_pcd(
                pcd_enc_sketch, pcd_full_t, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls
            )
            pcd_prev_t, cen_prev_t = transform_pcd(
                pcd_enc_sketch, pcd_prev_t, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls)
            retain_mask = retain_mask.repeat(pcd_full_t.shape[0], 1)

            # NOTE: step3-1: predict sketch and parse sequence to recognizable file
            # get sketch mask, sketch prompt embedding and latent_pcd_
            cen_t = torch.cat([cen_full_t, cen_prev_t], dim=1)
            ext_heights = np.concatenate(ext_heights, axis=0)
            latent_pcd_mask_, continue_p_token = get_sketch_latent_pcd_mask_v2(cen_t, ext_heights, retain_mask)
            if not torch.any(continue_p_token):
                print_log('Pcd_sketch_enc get none retain mask on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                # END_TOKEN = True
                continue

            # 利用continue_p_token filter latent_pcd_等需要送入pcd_enc_sketch, sketch_dec的变量
            latent_pcd_mask_, pcd_full_t, pcd_prev_t = latent_pcd_mask_[continue_p_token], \
                                                       pcd_full_t[continue_p_token], \
                                                       pcd_prev_t[continue_p_token]
            sampled_planes_, sampled_normals_, sampled_prompt_idx_ = sampled_planes[continue_p_token], \
                                                                     sampled_normals[continue_p_token], \
                                                                     sampled_prompt_idx[continue_p_token]
            inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls = inv_mat_rots[continue_p_token],\
                                                                     inv_mat_trns[continue_p_token],\
                                                                     inv_mat_cens[continue_p_token],\
                                                                     inv_mat_scls[continue_p_token]
            ## 不要忘记sampled_exts, refine_ext_params
            sampled_exts_ = sampled_exts[continue_p_token.cpu().numpy()]
            not_first_step_token = not_first_step_token.repeat(pcd_full_t.shape[0], 1)
            latent_pcd_ = pcd_enc_sketch.infer_batch(
                pcd_full_t, pcd_prev_t, ~not_first_step_token, latent_pcd_mask_, out_add_pos=True)

            # sketch plane prompt, cur_normal应该随着plane改变方向, 只能是(0,0,1)或者(0,0,-1)
            # sketch plane prompt的处理方式有两种，06-20版本之前，使用re_pos_embed；06-20版本改为使用get_closest_pcd_patch
            cur_plane_embedding_, sampled_planes_t = pcd_enc_sketch.re_pos_embed(
                sampled_planes_.unsqueeze(1), inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, return_cen=True
            )  # 06-20版本之前，用cur_plane_embedding_代替 _
            cur_plane_embedding_ = cur_plane_embedding_[:, 0, ...]
            # cur_plane_embedding_ = get_closest_patch_feat(sampled_planes_t[:, 0, ...], torch.cat([pcd_full_t, pcd_prev_t], dim=1), latent_pcd_)
            padding = torch.ones([*sampled_normals_.shape[:-1], 1], dtype=torch.float32, device=sampled_normals_.device)
            sampled_normals_pad = torch.cat([sampled_normals_, padding], dim=-1).unsqueeze(-1)  # b,4,1
            sampled_normals_ = torch.einsum('bxy, byz->bxz', inv_mat_rots, sampled_normals_pad)
            sampled_normals_ = sampled_normals_.squeeze(-1)[..., :3].contiguous()

            # 应用sketch decoder, sample sketch sequences, ext_sampled_idx标识了cad_samples和ext_sample_list中的对应关系;
            cad_samples_list, sampled_ext_idx = sketch_dec.sample_transform(
                latent_pcd_, latent_pcd_mask_, sampled_exts_, xy_plane_prompt=(sampled_normals_, cur_plane_embedding_),  # [:, 0, ...]
                step_prompt=step_prompt, top_k=1, top_p=0, return_ext_sample_idx=True
            )

            # 从cad_samples中筛选出重建完成的sketch，供后续perform
            if len(cad_samples_list) == 0:
                print_log('Pcd_sketch_dec get no valid sketch sequence on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue

            # 可视化pcd_retain_t，观察sketch decoder的geometric input是否正确;
            # if DEBUG_MODE:
            #     pcd_fullprev_t = torch.cat([pcd_full_t, pcd_prev_t], dim=1)
            #     cen_fullprev_t, nei_fullprev_t = torch.split(
            #         pcd_fullprev_t, split_size_or_sections=[1, pcd_enc_extrude.group_size], dim=2
            #     )
            #     retain_pcd_mask_ = ~latent_pcd_mask_
            #     for j, select_idx in enumerate(sampled_ext_idx):
            #         cen_retain_t, nei_retain_t = cen_fullprev_t[select_idx],\
            #                                      nei_fullprev_t[select_idx]
            #         # [retain_pcd_mask_[select_idx]]
            #         saved_nei_ = nei_retain_t + cen_retain_t
            #         saved_nei_ = saved_nei_.view(1, -1, 3).cpu().numpy()
            #         write_ply(
            #             saved_nei_[0], os.path.join(save_folder, 'transformed_pcd_{}_{}.ply'.
            #                                      format(step_str[-3:], select_idx))
            #         )

            # NOTE: step4 解析sketch-extrude cad_objs， render cad ext, 如果sketch 需要refine，接入;
            successful_recons = dict(pcd_exts=[], cad_objs=[], prompt_idxes=[])
            sampled_prompt_idx_ = sampled_prompt_idx_[sampled_ext_idx]  # 重新标识prompt 和 reconstrcted skeext sequence之间的关系
            for j, (cad_sample, select_idx) in enumerate(zip(cad_samples_list, sampled_prompt_idx_)):
                if cad_sample[0][0, 0] == 0:
                    print_log('The step {} of shape{}, prompt idx {} '
                              'reconstructs an empty sketch.'.format(s, data_uid[:8], select_idx), logger=logger)
                    continue
                try:
                    cad_obj = parser.inference_perform(cad_sample[0], cad_sample[1])
                    if len(cad_obj) == 0:
                        print_log('There is no performing in step {} of shape {}, '
                                  'prompt idx {}.'.format(s, data_uid[:8], select_idx), logger=logger)
                        continue
                except:
                    print_log('There is a performing error in step {} of shape {}, prompt idx {}.'
                          'attempt to only retain outer boundary'.format(s, data_uid[:8], select_idx), logger=logger)
                    sketch = cad_sample[0]
                    loop_End = np.where(sketch[:, 0] == 3)[0]
                    if sketch.shape[0] <= 5:
                        print_log('Sketch invalid in step {} of shape {}.'.format(s, data_uid[:8]), logger=logger)
                        continue
                    first_loop_sketch = np.split(sketch, loop_End + 1)[0]  # split sketch
                    first_loop_sketch = np.concatenate([first_loop_sketch, np.array([[2, 2], [1, 1], [0, 0]])])
                    try:
                        cad_obj = parser.inference_perform(first_loop_sketch, cad_sample[1])
                    except:
                        print_log(
                            'There is a performing error in outer loop of '
                            'step {}_shape {}, prompt idx {}.'.format(s, data_uid[:8], select_idx), logger=logger
                        )
                        continue

                cad_obj[0]['extrude'] = refine_ext_params[select_idx.item()]
                extske_param_pth = data_uid[:-3] + step_str[-3:] + '_{}_param_extske.obj'.format(select_idx)
                write_obj_sample(save_folder, cad_obj, extske_param_pth)
                _, extske_output_path = render_to_stl(
                    save_folder, mode='custom', save_file_suffix='_{}_extrude_sketch.stl'.format(select_idx),
                    objs=[os.path.join(save_folder, extske_param_pth)], obj_idx=s-1
                )  # 理论上, extske也是中间结果，如果不是DEBUG的话，应该删掉

                if extske_output_path is None:
                    print_log('There is a rendering error in '
                              'step {}_shape {}, prompt idx {}.'.format(s, data_uid[:8], select_idx, logger=logger)
                              )
                    continue

                if REFINE:
                    # TODO: NOT implement any post-processing here
                    ext_mesh = trimesh.load_mesh(extske_output_path)
                    pcd_ext, _ = sample_surface(ext_mesh, count=PCD_SAMPLE_POINTS)
                    pcd_ext = torch.from_numpy(pcd_ext).to(torch.float32).to(pcd_full.device)[None, ...]
                else:
                    ext_mesh = trimesh.load_mesh(extske_output_path)
                    pcd_ext, _ = sample_surface(ext_mesh, count=PCD_SAMPLE_POINTS)
                    pcd_ext = torch.from_numpy(pcd_ext).to(torch.float32).to(pcd_full.device)[None, ...]

                if not DEBUG_MODE:
                    os.remove(os.path.join(save_folder, extske_param_pth))
                    os.remove(extske_output_path)

                successful_recons['pcd_exts'].append(pcd_ext)
                successful_recons['cad_objs'].append(cad_obj)
                successful_recons['prompt_idxes'].append(select_idx)

            # NOTE: step5: boolean operation decoder
            if len(successful_recons['cad_objs']) == 0:
                print_log('There is no rendered extrusions for the step {}_shape {}. End.'.format(s, data_uid[:8]), logger=logger)
                continue

            pcd_exts = torch.cat(successful_recons['pcd_exts'], dim=0)
            cad_final_names = []
            if s != 0:
                # 对pcd_exts做random pcd sampling;

                mop_logits = mop_dec(pcd_full.repeat(len(pcd_exts), 1, 1, 1), pcd_exts)
                prob = F.softmax(mop_logits, dim=1)
                mop_idxes = torch.argmax(prob, dim=1) + 1  # b
                for cad_obj, mop_idx, select_idx in \
                        zip(successful_recons['cad_objs'], mop_idxes, successful_recons['prompt_idxes']):
                    cad_final_name = data_uid[:-3] + step_str[-3:] + '_{}_param_extske.obj'.format(select_idx)
                    cad_final_obj = parser.refine_ext_param(cad_obj, boolean_value=mop_idx.cpu().item())
                    write_obj_sample(save_folder, cad_final_obj, cad_final_name)
                    cad_final_names.append(os.path.join(save_folder, cad_final_name))

            else:
                for cad_obj, select_idx in zip(successful_recons['cad_objs'], successful_recons['prompt_idxes']):
                    cad_final_name = data_uid[:-3] + step_str[-3:] + '_{}_param_extske.obj'.format(select_idx)
                    cad_final_names.append(os.path.join(save_folder, cad_final_name))

            # NOTE: step6: choose the best prompt
            _, output_paths = render_to_stl_batch(save_folder, objs=cad_final_names)
            if len(output_paths) == 0:
                print_log('There are no available rendering in step {} of shape {}. The reconstruction stops'.format(s, data_uid[:8]), logger=logger)
                break

            # NOTE： step 6-0 learning based method (waiting for the implementation)
            # step 6-0
            # heuristics, by comparing the chamfer distance, with a specific designed function;
            #   +++ 令x= target point to reconstruction; y= reconstruction point to target; 设置函数为 (4x+y) / 4xy
            #       假设x=x0, y=y0; 我们希望：(1)当x小一点，会比y小一点有更好的效果；(2)xy都小是最好的，x或y小也不错，不希望xy都比较大
            #       该函数的目的主要是可以将"一看就不那么合理"的序列排除掉，理论上合理的序列之间的排序比较难说;
            pcd_curs = []
            successful_renders = dict(prompt_idxes=[])
            for output_path in output_paths:
                mesh_cur = trimesh.load_mesh(output_path)
                pcd_cur, _ = sample_surface(mesh_cur, count=PCD_SAMPLE_POINTS // 4 * (s+1))
                pcd_cur = torch.from_numpy(pcd_cur).unsqueeze(0).cuda().to(torch.float32)
                pcd_curs.append(pcd_cur)
                successful_renders['prompt_idxes'].append(int(output_path.split('_')[-2]))
            pcd_curs = torch.cat(pcd_curs, dim=0)
            pcd_fulls = nei_f + cen_f.unsqueeze(2)
            pcd_fulls = pcd_fulls.view(1, -1, 3).expand(pcd_curs.shape[0], -1, -1)
            pairwise_cdist_recon2full, best_recon_index = pairwise_chamfer_distance(pcd_curs, pcd_fulls)

            # step 6-1, pick the best current reconstruction, update ext, prev_ext_mask,
            best_prompt_idx = successful_renders['prompt_idxes'][best_recon_index]
            best_param_path, best_output_path =  data_uid[:-3] + step_str[-3:] + '_{}_param_extske.obj'.format(best_prompt_idx), \
                                            output_paths[best_recon_index]
            print_log('The rating of step-{}_shape-{}:'.format(s, data_uid[:-3]) + str(pairwise_cdist_recon2full.cpu().numpy()), logger=logger)
            print_log('The propmt_idxes of renders: ' + str(successful_renders['prompt_idxes']), logger=logger)
            print_log('The selected prompt idx in step-{}_shape-{} is {}'.format(s, data_uid[:-3], best_prompt_idx), logger=logger)

            best_ske_ext_path = best_param_path.replace('param_extske.obj', 'extrude_sketch.stl')
            shutil.copy(os.path.join(save_folder, best_param_path), os.path.join(save_folder, shape_step_name))
            shutil.copy(os.path.join(save_folder, best_param_path), os.path.join(save_folder + '_spost', shape_step_name))
            shutil.copy(os.path.join(save_folder, best_ske_ext_path), os.path.join(save_folder + '_spost', best_ske_ext_path))

            mesh = trimesh.load_mesh(best_output_path)
            mesh.export(os.path.join(save_folder + '_spost', best_output_path.split('/')[-1]))

            # prev_ext_numpy = prev_e[~prev_e_mask].cpu().numpy()
            # max_prompt_ext_arr = best_ske_ext[1]
            # prev_ext_numpy = np.hstack([prev_ext_numpy, max_prompt_ext_arr[:-1]])
            # prev_e_numpy, prev_e_mask_numpy = dataset.pad_ext(prev_ext_numpy)
            # prev_e, prev_e_mask = torch.from_numpy(prev_e_numpy).to(torch.long).cuda().unsqueeze(0), \
            #                     torch.from_numpy(prev_e_mask_numpy).to(torch.bool).cuda().unsqueeze(0)

            # NOTE: step 7 对pcd_full, pcd_prev做分割
            # NOTE: step 7-0, 获得pcd_retain，对pcd_retain做 DSBScan，将pcd_retain和retain_mask划分
            #  成多个分组，依次压入pcds_queue
            pcd_cur, _ = sample_surface(mesh, count=PCD_SAMPLE_POINTS)
            pcd_prev = torch.from_numpy(pcd_cur).unsqueeze(0).cuda().to(torch.float32)

            # 利用set operation处理;
            nei_p, cen_p = pcd_seg.group_divider(pcd_prev)
            comp_nei_p = (nei_p + cen_p.unsqueeze(2)).contiguous().view(1, -1, 3)
            comp_nei_f = (nei_f + cen_f.unsqueeze(2)).contiguous().view(1, -1, 3)
            comp_nei_f, comp_nei_p = comp_nei_f.cuda(), comp_nei_p.cuda()
            full_prev_dist = torch.cdist(comp_nei_f, comp_nei_p)
            min_tofull, min_full_idx = torch.min(full_prev_dist, dim=1)  # b,n
            min_toprev, min_prev_idx = torch.min(full_prev_dist, dim=2)  # b,n
            min_tofull, min_toprev = min_tofull * min_tofull, min_toprev * min_toprev
            # dataset.CHAMFER_DIST_THRES
            retain_prev_token, retain_full_token = min_tofull > SET_OP_DIST_THRES, \
                                                    min_toprev > SET_OP_DIST_THRES
            retain_prev_token, retain_full_token = retain_prev_token.view(1, NUM_PCD_PATCH, -1).to(torch.long), \
                                                   retain_full_token.view(1, NUM_PCD_PATCH, -1).to(torch.long)
            retain_prev_token, retain_full_token = torch.sum(retain_prev_token, dim=-1), \
                                                   torch.sum(retain_full_token, dim=-1)
            prev_label, full_label = retain_prev_token > 0.8 * dataset.NUM_G, retain_full_token > 0.8 * dataset.NUM_G
            retain_mask = torch.cat([full_label, prev_label], dim=1)

            # retain_prob, retain_mask, nei_f, nei_p, cen_f, cen_p = pcd_seg(pcd_full, pcd_prev)
            neighborhood = torch.cat([nei_f, nei_p], dim=1)
            center = torch.cat([cen_f, cen_p], dim=1)
            pcd_full = torch.cat([cen_f.unsqueeze(2), nei_f], dim=2)
            pcd_prev = torch.cat([cen_p.unsqueeze(2), nei_p], dim=2)

            pcd_full_prev = neighborhood + center.unsqueeze(2)
            pcd_retain = pcd_full_prev[retain_mask]  # ?,32,3
            retain_mask_idx = torch.arange(0, pcd_full_prev.shape[1]).to(pcd_full_prev.device)[None, :]
            if not torch.any(retain_mask):
                END_TOKEN = True
                print_log(
                    'We cannot find the any retained point cloud, the reconstruction will End.',
                    logger=logger
                )
                s += 1
                continue

            # NOTE: step-7-1, 做一个全为fals的retain_mask，利用scatter创建新的retain_mask
            r_retain_mask = torch.zeros_like(retain_mask)
            if s == 0:   # 如果是第一步，则自适应的确定一个聚类的最小阈值距离，暂时设置为pcd_x(yz)_max 的 1/8
                pcd_retain_xyz = pcd_retain.view(-1, 3) #
                xyz_min, _ = pcd_retain_xyz.min(dim=0)
                xyz_max, _ = pcd_retain_xyz.max(dim=0)
                max_dist = torch.max(xyz_max - xyz_min).cpu().item()
                adapt_eps = max_dist * 0.1
                adapt_eps = 3 * QUANTIZATION_BIN if adapt_eps > 3 * QUANTIZATION_BIN else adapt_eps

            pcd_retain_clusters = DBScan_pcd_retain(pcd_retain, retain_mask_idx[retain_mask], adapt_eps=adapt_eps)
            prev_pcd_cluster_num = len(pcd_queue)
            for scatter_index in pcd_retain_clusters:
                if scatter_index.shape[1] <= OUTLIERS_SHUFFER_THRES:
                    continue
                n_retain_mask = torch.scatter(r_retain_mask, dim=1, index=scatter_index,  value=1)
                n_pcd_retain = pcd_full_prev[n_retain_mask]
                pcd_queue.append((pcd_full, pcd_prev, pcd_full_prev, n_pcd_retain, n_retain_mask))
            print_log(
                'The length of the pcd queue number is {}, added number of pcd clusters is {}'.format(
                    len(pcd_queue), len(pcd_queue) - prev_pcd_cluster_num
                ), logger=logger
            )
            s += 1



"""
目标：02f1599 Next
从 DeepCAD_Inference_Ours_copy_prefsetop.py 修改而来，主要是更换了数据加载方式，使其可以适配 Fusion360 test split，
"""
if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--config", type=str, help="pcd encoder configuration", required=True)
    argparser.add_argument("--ext_weight", type=str, help="Pretrained Extrude CAD model", required=True)
    argparser.add_argument("--ske_weight", type=str, help="Pretrained Sketch CAD model", required=True)
    argparser.add_argument("--mop_weight", type=str, help="Pretrained MOP CAD model", required=True)
    argparser.add_argument("--pcdseg_weight", type=str, help="Pretrained pcd seg model", required=True)
    argparser.add_argument("--prompt_weight", type=str, help="Pretrained Prompt Selection model", required=True)
    argparser.add_argument("--output", type=str, help="Output folder to save the data", required=True)
    argparser.add_argument("--mode", type=str, required=True, choices=['uncond', 'single', 'eval'],)
    argparser.add_argument("--ext_assist", action='store_true', help='whether use gt extrude prompt.')
    argparser.add_argument("--ske_assist", action='store_true', help='whether use gt sketch sequence.')
    args = argparser.parse_args()

    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)

    torch.set_num_threads(4)
    config = cfg_from_yaml_file(args.config)
    sample(args, config)