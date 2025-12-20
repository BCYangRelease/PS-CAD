import os
import sys
import datetime
import json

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

from src_pscad.data.config import *
from src_pscad.data.base import CAD_OBJ2ALIGED_STEP
from src_pscad.data.data_utils import write_ply, CADparser, write_obj_sample, dequantize
from src_pscad.model.pretrain_utils.config import *
from src_pscad.model.pretrain_utils.logger import *
from src_pscad.model.encoder import PointTransformerPretrained_32, PointTransformerPretrained_31
from src_pscad.model.decoder import ExtBaseDecoderV2_Cross, SketchBaseDecoderV3_Cross
from src_pscad.reconstruction.inference_utils import *


POST_PROC = True  # 是否使用post processing?
DEBUG_MODE = True
EXT_LOAD_EPOCH = 180 # 120
SKE_LOAD_EPOCH = 160 # 180
BOP_LOAD_EPOCH = 25
PSEG_LOAD_EPOCH = 70
CHAMFER_DIST_THRES = 1e-3
NUM_PCD_PATCH = 384
OUTLIERS_SHUFFER_THRES = 10  # 如果pcd_ref_mask中为true的部分小于该数值，则认为是一个Outlier part, 不考虑重建它
SET_OP_DIST_THRES = 0.00025
QUANTIZATION_BIN = 0.03


HYPER_PARAMETER = {
    'POST_PROC': POST_PROC, 'debug': DEBUG_MODE, 'ext_load_epoch': EXT_LOAD_EPOCH, 'ske_load_epoch': SKE_LOAD_EPOCH,
    'BOP_LOAD_EPOCH': BOP_LOAD_EPOCH, 'pseg_load_epoch': PSEG_LOAD_EPOCH,
    'chamfer_dist_thres': CHAMFER_DIST_THRES, 'num_pcd_Patch': NUM_PCD_PATCH,
    'Outlier_thres': OUTLIERS_SHUFFER_THRES, 'quantization_bin': QUANTIZATION_BIN,
}  # 为了测试不同参数对于inference的影响，在每一次inference时，保存其hyperparameter;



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
    test_dataset = CAD_OBJ2ALIGED_STEP(CAD_CMD_PATH, None, start_idx=-1, end_idx=-1)
    # dataloader = torch.utils.data.Dataloader(test_dataset, shuffle=False, batch_size=1, num_workers=0)
    with open(DATA_SPLIT_PATH, 'r') as f:
        splits = json.load(f)
        test_pcd_names = [x.split('/')[1][:8] for x in splits['test']]

    if args.ext_assist:
        # 这是辅助模式，观察在将gt prompt引入后，模型的extrude和sketch重建能力;
        with h5py.File('data_complete/whole_ext_plane_test_noisy.h5', 'r') as fp:
            gtnormal1, gtnormal2 = fp['Normal_1'][:], fp['Normal_2'][:]
            gtplane1, gtplane2 = fp['Plane_1'][:], fp['Plane_2'][:]
            key = fp['KEY'][:].astype('U12')
        gtext_plane_key = {}
        for idx, k in enumerate(key):
            gtext_plane_key[k] = idx

    # CADParser
    dt = datetime.datetime.now()
    str_dt = dt.strftime("%y_%m_%d_%H_%M_%S")
    parser = CADparser(CAD_BIT)
    log_file = os.path.join(args.output, 'reconstruction_logging_{}.log'.format(str_dt))
    logger = get_root_logger(log_file=log_file, name='reconstruction')
    print_log('Argument: {}'.format(args), logger=logger)
    print_log(str(HYPER_PARAMETER), logger=logger)

    # load weights
    ckpt_ext = torch.load(os.path.join(args.weight, 'checkpoint_extrude_{}.pt'.format(EXT_LOAD_EPOCH)), map_location='cpu')
    ckpt_ske = torch.load(os.path.join(args.weight, 'checkpoint_sketch_{}.pt'.format(SKE_LOAD_EPOCH)), map_location='cpu')
    ckpt_bop = torch.load(os.path.join(args.weight, 'checkpoint_boolean_{}.pt'.format(BOP_LOAD_EPOCH)), map_location='cpu')

    ext_dec = ExtBaseDecoderV2_Cross(args.mode, plane_prompt=True, step_prompt=False, prev_ext_prompt=False)
    ext_dec.load_state_dict(ckpt_ext['ext_dec'], load_pos_embed=True, strict=True)
    ext_dec.cuda().eval()
    sketch_dec = SketchBaseDecoderV3_Cross(args.mode, plane_prompt=True, step_prompt=False, plane_embedding_mode='Cross')  # 注意，2024-01-01之后的结果中step_prompt为False
    sketch_dec.load_state_dict(ckpt_ske['ske_dec'], strict=True)
    sketch_dec.cuda().eval()
    pcd_enc_extrude = PointTransformerPretrained_32(config, task_mode='main')
    pcd_enc_extrude.load_state_dict(ckpt_ext['ext_enc'])
    pcd_enc_extrude.cuda().eval()
    pcd_enc_sketch = PointTransformerPretrained_32(config, task_mode='main')
    pcd_enc_sketch.load_state_dict(ckpt_ske['ske_enc'])
    pcd_enc_sketch.cuda().eval()
    mop_dec = PointTransformerPretrained_31(config, task_mode='sub', FPS=True)
    mop_dec.load_state_dict(ckpt_bop['boolean_enc'])
    mop_dec.cuda().eval()

    # 为了方便定位到某个具体的pcd shape重建，在这个文件中存储了test set names，利用name index进行定位；
    # for idx, data in enumerate(dataloader):
        # # load data
        # pixels, coords, sketch_mask, exts, ext_mask, pcd_name = data
        # data_uid = pcd_name[0] + '_000'
        # cad_name = pcd_name[0]

    for idx, pcd_name in enumerate(test_pcd_names):
        data_uid = pcd_name + '_000'
        cad_name = pcd_name

        # if data_uid[:8] not in debug_list:
        #     continue

        input_stl_path = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
        if not os.path.exists(input_stl_path):
            continue

        # 从mesh data中采样pcd_full
        input_mesh_pth = sorted(
            glob.glob(os.path.join('data_complete/cad_ours', data_uid[:4], data_uid[:8], '*_post.stl'))
        )
        mesh_input = trimesh.load_mesh(input_mesh_pth[-1])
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

        # 初始数据准备
        pcd_full, idx_full = sample_surface(mesh_input, count=PCD_SAMPLE_POINTS)
        pcd_full = torch.from_numpy(pcd_full).unsqueeze(0).to(torch.float32)
        pcd_full = pcd_full.cuda()
        prev_e = torch.zeros([1, MAX_EXT], dtype=torch.long).cuda()
        prev_e_mask = torch.zeros([1, MAX_EXT], dtype=torch.bool).cuda()
        pcd_ref = pcd_full.clone()  # 1,n,3
        nei_f, cen_f = mop_dec.group_divider(pcd_full)
        pcd_full = torch.cat([cen_f.unsqueeze(2), nei_f], dim=2)
        ref_mask_full = torch.ones([1, pcd_full.shape[1]], dtype=torch.float32, device=pcd_full.device)
        ref_mask_prev = torch.zeros([1, pcd_full.shape[1]], dtype=torch.float32, device=pcd_full.device)
        pcd_ref_mask = torch.cat([ref_mask_full, ref_mask_prev], dim=1).to(torch.bool)
        pcd_prev = torch.zeros_like(pcd_full)

        # 辅助重建需要的变量
        # pcd_full, pcd_prev: 1,n,33,3; pcd_full_prev: 1,2n,33,3;  pcd_ref: 1,n,33,3; pcd_ref_mask: 1,2n
        full_step, cur_step, END_TOKEN = MAX_BOX, 0, False
        pcd_queue = [(pcd_full, pcd_prev, None, pcd_ref, pcd_ref_mask)]  # 初始化点云队列
        print_log('Start reconstruction of {}, the data idx in the test set is {}.'.format(data_uid[:-3], idx),
                  logger=logger)

        for _ in range(full_step):
            """
            (主要) 停止情况综述；
            + 到达步骤上限 reaching full_step； 
            + 队列pcd_queue中不再存在待重建点云；
            
            (特殊情况) 这些情况下跳过目前重建的这一步，cur_step 指示符回退，从pcd_queue队列中弹出新的点云进行重建；
            + 如果没有提取到合法的plane prompt
            + 如果没有提取到pcd_ref mask for reconstruuction
            + 如果没有重建出合法的sketch或者extrude
            """
            if len(pcd_queue) == 0 or END_TOKEN:
                print_log(
                    'END reconstruction. END_TOKEN = {}, length of pcd_queue = {}.'.format(END_TOKEN, len(pcd_queue)),
                    logger=logger
                )
                break

            # 获取 step prompt and step prompt，不使用step prompt；
            step_str = '000' + str(cur_step)
            shape_step_name = data_uid[:-3] + step_str[-3:] + '_param.obj'
            step_prompt = torch.zeros([1, MAX_BOX], dtype=torch.float32, device=pcd_full.device)
            step_prompt[0, 0] = 1
            
            # 队列弹出
            pop_pcds = pcd_queue.pop(0)
            pcd_full, pcd_prev, pcd_full_prev, pcd_ref, pcd_ref_mask = pop_pcds


            """
            NOTE: step0: 如果cur_step的取值不为0，基于pcd_full,pcd_prev对pcd_ref做膨胀操作, 再获取pcd_ref_mask
            """
            if cur_step != 0:
                pcd_full_dilate_mask, pcd_prev_dilate_mask = dilate_pcd(pcd_ref, pcd_full, pcd_prev)
                pcd_ref_dilate_mask = torch.cat([pcd_full_dilate_mask, pcd_prev_dilate_mask], dim=1)
                pcd_ref_mask = torch.logical_or(pcd_ref_mask, pcd_ref_dilate_mask)
                pcd_ref = pcd_full_prev[pcd_ref_mask]

            # not_first_step_token名义上和cur_step有关，实际上是判断pcd_ref_mask的后半部分是否有True的部分，如果没有，
            #   latent_pcd的执行逻辑会发生一些变化；
            not_first_step_token = torch.any(pcd_ref_mask[:, NUM_PCD_PATCH:], dim=1).unsqueeze(-1)
            if len(pcd_ref.shape) == 3:
                pcd_ref = pcd_ref.view(1, -1, 3)
            elif len(pcd_ref.shape) == 2:
                pcd_ref = pcd_ref.unsqueeze(0)
            else:
                return RuntimeError('Check pcd_ref shape, Invalid!')
            
            if DEBUG_MODE:
                save_pcd_ref = pcd_ref.cpu().numpy()[0]
                write_ply(
                    save_pcd_ref,
                    os.path.join(save_folder + '_spost', 'retain_' + shape_step_name.replace('_param.obj', '.ply'))
                )


            """
            NOTE: step1: apply ransac or gt to get plane prompt;
            """
            sampled_normals, sampled_planes, _ = sample_prompt_from_pcd(
                pcd_ref, sample_size=32, debug=DEBUG_MODE, step=cur_step, dir=save_folder, filter=True)
            if len(sampled_normals.shape) == 1:  # 如果没有plane prompt，跳过;
                print_log('We do not sample any valid prompts on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            if sampled_normals.shape[0] == 0:
                print_log('We filter all the prompts on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            sampled_normals, sampled_planes = torch.from_numpy(sampled_normals).cuda(), torch.from_numpy(sampled_planes).cuda()

            # NOTE: step1-0, if gt plane prompt assist, concatenate gt plane prompt to the sampled_normals, sampled_planes
            if args.ext_assist:
                key = data_uid[:-3] + step_str[-3:]
                try:
                    value = gtext_plane_key[key]
                    plane1, plane2, normal1, normal2 = gtplane1[value][0:1], gtplane2[value][0:1], \
                                                       gtnormal1[value][0:1], gtnormal2[value][0:1]
                    max_normal = torch.from_numpy(np.concatenate([normal1, normal2])).cuda()
                    max_plane = torch.from_numpy(np.concatenate([plane1, plane2])).cuda()
                    sampled_normals = torch.cat([sampled_normals, max_normal], dim=0)
                    sampled_planes = torch.cat([sampled_planes, max_plane], dim=0)
                    if DEBUG_MODE:
                        max_plane_arr = max_plane.cpu().numpy()
                        write_ply(
                            max_plane_arr[0], os.path.join(save_folder, 'plane_gt_{}_0.ply'.format(step_str))
                        )
                        write_ply(
                            max_plane_arr[1], os.path.join(save_folder, 'plane_gt_{}_1.ply'.format(step_str))
                        )
                except KeyError:
                    print_log('No gt plane prompt on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                    pass


            """ 
            NOTE: step2, apply extrude reconstruction network
            """
            latent_pcd_mask, continue_e_token = get_extrude_latent_pcd_mask(pcd_ref_mask)
            latent_pcd = pcd_enc_extrude.infer(pcd_full, pcd_prev, ~not_first_step_token, latent_pcd_mask, out_add_pos=True)
            cur_plane_embedding = get_closest_patch_feat(sampled_planes, torch.cat([pcd_full, pcd_prev], dim=1), latent_pcd)
            if not continue_e_token:
                print_log('Pcd_extrude_enc get none retain mask on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
                
            # 根据prompt的数量repeat latent_pcd等变量; 保留重建成功的extrude
            num_repeat = sampled_normals.shape[0]
            latent_pcd, latent_pcd_mask, prev_e_r, prev_e_mask_r, step_prompt = \
                latent_pcd.repeat(num_repeat, 1, 1), \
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
                print_log('Extrude decoder does not predict any valid extrude sequences on shape step {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue
            sampled_exts = np.vstack(ext_sample_list).astype(int)  # n_sample,12
            sampled_prompt_idx = torch.from_numpy(sampled_prompt_idx).cuda().to(torch.long)  # n_sample
            latent_pcd, latent_pcd_mask, prev_e_r, prev_e_mask_r, step_prompt = \
                latent_pcd[sampled_prompt_idx], \
                latent_pcd_mask[sampled_prompt_idx], \
                prev_e_r[sampled_prompt_idx], \
                prev_e_mask_r[sampled_prompt_idx], \
                step_prompt[sampled_prompt_idx]
            sampled_normals, sampled_planes, cur_plane_embedding = \
                sampled_normals[sampled_prompt_idx], \
                sampled_planes[sampled_prompt_idx], \
                cur_plane_embedding[sampled_prompt_idx]


            """
            NOTE: step3: post process on extrude sequence if needed
            """
            # ext_param_dict: key: sampled_prompt_idx; value: extrusion parameters
            rotations, translations, scales, centers, ext_heights, ext_param_dict = [], [], [], [], [], {}
            # 将重建的extrude sequence解析
            template_sketch = np.array([
                [5, 5], [4, 4], [5, 68], [4, 4], [68, 68], [4, 4], [68, 5], [4, 4], [3, 3], [2, 2], [1, 1], [0, 0]
            ])  # 1,n,2
            sampled_propmt_num = sampled_prompt_idx.shape[0]
            valid_idxs = torch.ones(sampled_propmt_num, dtype=torch.bool).cuda()
            for sample_ext, select_idx in zip(sampled_exts, sampled_prompt_idx):
                pred_se_data = test_dataset.parser.perform(sample_ext)[0]
                sample_ext = ChangeExtBoolean_1(sample_ext)
                cad_obj = parser.perform(template_sketch, sample_ext)
                ext_param_pth = data_uid[:-3] + step_str[-3:] + '_{}_extrude_param.obj'.format(select_idx)
                write_obj_sample(save_folder, cad_obj, ext_param_pth)
                _, ext_output_path = render_to_stl(
                    save_folder, mode='custom', save_file_suffix='_{}_extrude_template.stl'.format(select_idx),
                    objs=[os.path.join(save_folder, ext_param_pth)], obj_idx=cur_step - 1
                )
                os.remove(os.path.join(save_folder, ext_param_pth))
                if ext_output_path is None:
                    print_log(
                        'There is a extrude template rendering error in '
                        'step {}_shape {}, prompt idx {}.'.format(cur_step, data_uid[:8], select_idx, logger=logger)
                    )
                    valid_idxs[select_idx.item()] = False
                    continue

                ext_param = pred_se_data['extrude']
                rotations.append(ext_param['R'])  # 9
                translations.append(ext_param['T'])  # 3
                if ext_param['S'] == 0.0:
                    scales.append(np.array(1e-6).astype(np.float32))
                else:
                    scales.append(ext_param['S'])
                centers.append(ext_param['C'])  # 2
                ext_heights.append(ext_param['value'][np.newaxis, :])
                ext_param_dict[select_idx.item()] = ext_param

                if not DEBUG_MODE: os.remove(ext_output_path)

            if not torch.any(valid_idxs):
                print_log('Extrude decoder get none valid extrusions on shape {}'.format(data_uid[:-3] + step_str[-3:]),
                          logger=logger)
                continue

            # NOTE: step3-0: convert parsed extrude sequence to matrix, to aid sketch prediction
            # repeat relavant parameters to the same batch with pcd_full_t
            inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, _, _, _, _ = \
                test_dataset.transformation_matrix(rotations, translations, scales, centers)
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
            pcd_ref_mask = pcd_ref_mask.repeat(pcd_full_t.shape[0], 1)

            # NOTE: step3-1: predict sketch and parse sequence to recognizable file
            # get sketch mask, sketch prompt embedding and latent_pcd_
            cen_t = torch.cat([cen_full_t, cen_prev_t], dim=1)
            ext_heights = np.concatenate(ext_heights, axis=0)
            latent_pcd_mask_, continue_p_token = get_sketch_latent_pcd_mask_v2(cen_t, ext_heights, pcd_ref_mask)
            if not torch.any(continue_p_token):
                print_log('Pcd_sketch_enc get none retain mask on shape {}'.format(data_uid[:-3] + step_str[-3:]),
                          logger=logger)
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
            sampled_exts_ = sampled_exts[continue_p_token.cpu().numpy()]
            not_first_step_token = not_first_step_token.repeat(pcd_full_t.shape[0], 1)
            latent_pcd_ = pcd_enc_sketch.infer_batch(
                pcd_full_t, pcd_prev_t, ~not_first_step_token, latent_pcd_mask_, out_add_pos=True)

            # sketch plane prompt的处理方式有两种，2024-06-20版本之前，使用re_pos_embed；2024-06-20版本改为使用get_closest_pcd_patch
            _, sampled_planes_t = pcd_enc_sketch.re_pos_embed(
                sampled_planes_.unsqueeze(1), inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, return_cen=True
            )  # 06-20版本之前，用cur_plane_embedding_代替 _, 截止TOG Review，综合表现最好的依然是05-09版本
            # cur_plane_embedding_ = cur_plane_embedding_[:, 0, ...]
            cur_plane_embedding_ = get_closest_patch_feat(sampled_planes_t[:, 0, ...], torch.cat([pcd_full_t, pcd_prev_t], dim=1), latent_pcd_)

            # 根据inv_mat_rots，对sampled_normals_做变换
            padding = torch.ones([*sampled_normals_.shape[:-1], 1], dtype=torch.float32, device=sampled_normals_.device)
            sampled_normals_t = torch.cat([sampled_normals_, padding], dim=-1).unsqueeze(-1)  # b,4,1
            sampled_normals_t = torch.einsum('bxy, byz->bxz', inv_mat_rots, sampled_normals_t).squeeze(-1)[..., :3].contiguous()

            # 应用sketch decoder, sample sketch sequences, sampled_ext_idx标识了cad_samples_list和sampled_exts_的对应关系;
            cad_samples_list, sampled_ext_idx = sketch_dec.sample_transform(
                latent_pcd_, latent_pcd_mask_, sampled_exts_, xy_plane_prompt=(sampled_normals_t, cur_plane_embedding_),  # cur_plane_embedding_[:, 0, ...]
                step_prompt=step_prompt, top_k=1, top_p=0, return_ext_sample_idx=True
            )

            # 从cad_samples中筛选出重建完成的sketch，供后续perform
            if len(cad_samples_list) == 0:
                print_log('Pcd_sketch_dec get no valid sketch sequence on shape {}'.format(data_uid[:-3] + step_str[-3:]), logger=logger)
                continue

            # 可视化pcd_full_t, pcd_prev_t，观察sketch decoder的geometric input是否正确;
            if DEBUG_MODE:
                pcd_full_prev_t = torch.cat([pcd_full_t, pcd_prev_t], dim=1)
                cen_full_prev_t, nei_full_prev_t = torch.split(
                    pcd_full_prev_t, split_size_or_sections=[1, pcd_enc_extrude.group_size], dim=2
                )
                for j, select_idx in enumerate(sampled_ext_idx):
                    cen_ref_t, nei_ref_t = cen_full_prev_t[select_idx], nei_full_prev_t[select_idx]
                    saved_nei_ref_t = nei_ref_t + cen_ref_t
                    saved_nei_ref_t = saved_nei_ref_t.view(1, -1, 3).cpu().numpy()
                    write_ply(
                        saved_nei_ref_t[0],
                        os.path.join(save_folder, 'transformed_pcd_{}_{}.ply'.format(step_str[-3:], select_idx))
                    )


            """
            NOTE: step4 解析sketch-extrude cad_objs， render cad model;
            """
            successful_recons = dict(pcd_exts=[], cad_objs=[], prompt_idxes=[])
            # 重新标识prompt, noraml 和 reconstrcted sketch extrude sequence之间的关系
            sampled_prompt_idx__ = sampled_prompt_idx_[sampled_ext_idx]
            sampled_normals__ = sampled_normals_[sampled_ext_idx]
            for j, (cad_sample, select_idx, sampled_normal__) in enumerate(zip(cad_samples_list, sampled_prompt_idx__, sampled_normals__)):
                if cad_sample[0][0, 0] == 0:
                    print_log('The step {} of shape{}, prompt idx {} '
                              'reconstructs an empty sketch.'.format(cur_step, data_uid[:8], select_idx), logger=logger)
                    continue
                try:
                    cad_obj = parser.inference_perform(cad_sample[0], cad_sample[1])
                    if len(cad_obj) == 0:
                        print_log('There is no performing in step {} of shape {}, '
                                  'prompt idx {}.'.format(cur_step, data_uid[:8], select_idx), logger=logger)
                        continue
                except:
                    print_log('There is a performing error in step {} of shape {}, prompt idx {}.'
                          'attempt to only retain outer boundary'.format(cur_step, data_uid[:8], select_idx), logger=logger)
                    sketch = cad_sample[0]
                    loop_End = np.where(sketch[:, 0] == 3)[0]
                    if sketch.shape[0] <= 5:
                        print_log('Sketch invalid in step {} of shape {}.'.format(cur_step, data_uid[:8]), logger=logger)
                        continue
                    first_loop_sketch = np.split(sketch, loop_End + 1)[0]  # split sketch
                    first_loop_sketch = np.concatenate([first_loop_sketch, np.array([[2, 2], [1, 1], [0, 0]])])
                    try:
                        cad_obj = parser.inference_perform(first_loop_sketch, cad_sample[1])
                    except:
                        print_log(
                            'There is a performing error in outer loop of '
                            'step {}_shape {}, prompt idx {}.'.format(cur_step, data_uid[:8], select_idx), logger=logger
                        )
                        continue

                extske_param_pth = data_uid[:-3] + step_str[-3:] + '_{}_extske_param.obj'.format(select_idx)
                write_obj_sample(save_folder, cad_obj, extske_param_pth)
                _, extske_output_path = render_to_stl(
                    save_folder, mode='custom', save_file_suffix='_{}_extrude_sketch.stl'.format(select_idx),
                    objs=[os.path.join(save_folder, extske_param_pth)], obj_idx=cur_step-1
                )

                if extske_output_path is None:
                    print_log(
                        'There is a rendering error in step {}_shape {}, prompt idx {}.'.format(cur_step, data_uid[:8], select_idx, logger=logger)
                    )
                    continue

                if POST_PROC:
                    # 对渲染的extrusion做 ICP, 调整相应的extrude参数;
                    mesh_ext = trimesh.load_mesh(extske_output_path)
                    pcd_ext, idx_pcd_ext = sample_surface(mesh_ext, count=PCD_SAMPLE_POINTS)
                    pcd_ext = torch.from_numpy(pcd_ext).to(torch.float32).to(pcd_full.device)[None, ...]
                    normal_ext = mesh_ext.face_normals[idx_pcd_ext]
                    value_ext = cad_obj[0]['extrude']['value']
                    max_codist = (value_ext[1] - value_ext[0]) * 0.6
                    refine_ext_trans, upper_range_refine, down_range_refine, status = open3d_ext_ICP(
                        pcd_ext, pcd_ref, normal_ext, principal_normal=sampled_normal__[np.newaxis, :],
                        max_codist=max_codist
                    )
                    cad_obj_pp = parser.refine_ext_param(
                        cad_obj, translation=refine_ext_trans, scale=None, extrude_value=None,
                        boolean_value=None
                    )
                    extske_param_pp_pth = data_uid[:-3] + step_str[-3:] + '_{}_extske_param.obj'.format(select_idx + len(cad_samples_list))
                    write_obj_sample(save_folder, cad_obj_pp, extske_param_pp_pth)
                    _, extske_pp_output_path = render_to_stl(
                        save_folder, mode='custom',
                        save_file_suffix='_{}_extrude_sketch.stl'.format(select_idx + len(cad_samples_list)),
                        objs=[os.path.join(save_folder, extske_param_pp_pth)], obj_idx=cur_step - 1
                    )
                    mesh_ext_pp = trimesh.load_mesh(extske_pp_output_path)
                    pcd_ext_pp, _ = sample_surface(mesh_ext_pp, count=PCD_SAMPLE_POINTS)
                    pcd_ext_pp = torch.from_numpy(pcd_ext_pp).to(torch.float32).to(pcd_full.device)[None, ...]
                    successful_recons['pcd_exts'].append(pcd_ext_pp)
                    successful_recons['cad_objs'].append(cad_obj_pp)
                    successful_recons['prompt_idxes'].append(select_idx + len(cad_samples_list))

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

            if len(successful_recons['cad_objs']) == 0:
                print_log('There is no rendered extrusions for the step {}_shape {}. End.'.format(cur_step, data_uid[:8]), logger=logger)
                continue
            pcd_exts = torch.cat(successful_recons['pcd_exts'], dim=0)


            """NOTE: step5: boolean operation decoder"""
            cad_final_names = []
            if cur_step != 0:
                # 对pcd_exts做random pcd sampling;
                mop_logits = mop_dec(pcd_full.repeat(len(pcd_exts), 1, 1, 1), pcd_exts)
                prob = F.softmax(mop_logits, dim=1)
                mop_idxes = torch.argmax(prob, dim=1) + 1  # b
                for cad_obj, mop_idx, select_idx in \
                        zip(successful_recons['cad_objs'], mop_idxes, successful_recons['prompt_idxes']):
                    cad_final_name = data_uid[:-3] + step_str[-3:] + '_{}_extske_param.obj'.format(select_idx)
                    cad_final_obj = parser.refine_ext_param(cad_obj, boolean_value=mop_idx.cpu().item())
                    write_obj_sample(save_folder, cad_final_obj, cad_final_name)
                    cad_final_names.append(os.path.join(save_folder, cad_final_name))

            else:
                for cad_obj, select_idx in zip(successful_recons['cad_objs'], successful_recons['prompt_idxes']):
                    cad_final_name = data_uid[:-3] + step_str[-3:] + '_{}_extske_param.obj'.format(select_idx)
                    cad_final_names.append(os.path.join(save_folder, cad_final_name))

            """NOTE: step6: choose the best prompt"""
            _, output_paths = render_to_stl_batch(save_folder, objs=cad_final_names)
            if len(output_paths) == 0:
                print_log(
                    'There are no available rendering in step {} of shape {}. The reconstruction stops'.
                        format(cur_step, data_uid[:8]), logger=logger
                )
                break

            pcd_curs = []
            successful_renders = dict(prompt_idxes=[])
            for output_path in output_paths:
                mesh_cur = trimesh.load_mesh(output_path)
                pcd_cur, _ = sample_surface(mesh_cur, count=PCD_SAMPLE_POINTS // 4 * (cur_step+1))
                pcd_cur = torch.from_numpy(pcd_cur).unsqueeze(0).cuda().to(torch.float32)
                pcd_curs.append(pcd_cur)
                successful_renders['prompt_idxes'].append(int(output_path.split('_')[-2]))
            pcd_curs = torch.cat(pcd_curs, dim=0)
            pcd_fulls = nei_f + cen_f.unsqueeze(2)
            pcd_fulls = pcd_fulls.view(1, -1, 3).expand(pcd_curs.shape[0], -1, -1)
            pairwise_cdist_recon2full, best_recon_index = pairwise_chamfer_distance(pcd_curs, pcd_fulls)

            # step 6-1, pick the best current reconstruction, update ext, prev_ext_mask,
            best_prompt_idx = successful_renders['prompt_idxes'][best_recon_index]
            best_param_path, best_output_path =  data_uid[:-3] + step_str[-3:] + '_{}_extske_param.obj'.format(best_prompt_idx), \
                                            output_paths[best_recon_index]
            print_log('The rating of step-{}_shape-{}:'.format(cur_step, data_uid[:-3]) + str(pairwise_cdist_recon2full.cpu().numpy()), logger=logger)
            print_log('The propmt_idxes of renders: ' + str(successful_renders['prompt_idxes']), logger=logger)
            print_log('The selected prompt idx in step-{}_shape-{} is {}'.format(cur_step, data_uid[:-3], best_prompt_idx), logger=logger)

            best_ske_ext_path = best_param_path.replace('extske_param.obj', 'extrude_sketch.stl')
            shutil.copy(os.path.join(save_folder, best_param_path), os.path.join(save_folder, shape_step_name))
            shutil.copy(os.path.join(save_folder, best_param_path), os.path.join(save_folder + '_spost', shape_step_name))
            shutil.copy(os.path.join(save_folder, best_ske_ext_path), os.path.join(save_folder + '_spost', best_ske_ext_path))

            mesh = trimesh.load_mesh(best_output_path)
            mesh.export(os.path.join(save_folder + '_spost', best_output_path.split('/')[-1]))


            """NOTE: step 7 对pcd_full, pcd_prev做分割"""
            # NOTE: step 7-0,
            pcd_cur, _ = sample_surface(mesh, count=PCD_SAMPLE_POINTS)
            pcd_prev = torch.from_numpy(pcd_cur).unsqueeze(0).cuda().to(torch.float32)
            nei_p, cen_p = mop_dec.group_divider(pcd_prev)
            comp_nei_p = (nei_p + cen_p.unsqueeze(2)).contiguous().view(1, -1, 3)
            comp_nei_f = (nei_f + cen_f.unsqueeze(2)).contiguous().view(1, -1, 3)
            comp_nei_f, comp_nei_p = comp_nei_f.cuda(), comp_nei_p.cuda()
            full_prev_dist = torch.cdist(comp_nei_f, comp_nei_p)
            min_tofull, min_full_idx = torch.min(full_prev_dist, dim=1)  # b,n
            min_toprev, min_prev_idx = torch.min(full_prev_dist, dim=2)  # b,n
            min_tofull, min_toprev = min_tofull * min_tofull, min_toprev * min_toprev

            ref_prev_token, ref_full_token = min_tofull > SET_OP_DIST_THRES, min_toprev > SET_OP_DIST_THRES
            ref_prev_token, ref_full_token = ref_prev_token.view(1, NUM_PCD_PATCH, -1).to(torch.long), \
                                                   ref_full_token.view(1, NUM_PCD_PATCH, -1).to(torch.long)
            ref_prev_token, ref_full_token = torch.sum(ref_prev_token, dim=-1), \
                                                   torch.sum(ref_full_token, dim=-1)
            ref_mask_prev, ref_mask_full = ref_prev_token > 0.8 * test_dataset.NUM_G, \
                                     ref_full_token > 0.8 * test_dataset.NUM_G
            ref_mask = torch.cat([ref_mask_full, ref_mask_prev], dim=1)
            neighborhood = torch.cat([nei_f, nei_p], dim=1)
            center = torch.cat([cen_f, cen_p], dim=1)
            pcd_full = torch.cat([cen_f.unsqueeze(2), nei_f], dim=2)
            pcd_prev = torch.cat([cen_p.unsqueeze(2), nei_p], dim=2)

            pcd_full_prev = neighborhood + center.unsqueeze(2)
            ref_mask_idx = torch.arange(0, pcd_full_prev.shape[1]).to(pcd_full_prev.device)[None, :]

            if not torch.any(ref_mask):
                END_TOKEN = True
                print_log(
                    'We cannot find the any retained point cloud, the reconstruction will End.',
                    logger=logger
                )
                cur_step += 1
                continue

            # step-7-1, 做一个全为false的ref_mask，利用scatter创建新的ref_mask
            r_ref_mask = torch.zeros_like(pcd_ref_mask)
            if cur_step == 0:   # 如果是第一步，则自适应的确定一个聚类的最小阈值距离，暂时设置为pcd_x(yz)_max 的 1/8
                pcd_retain_xyz = pcd_ref.view(-1, 3) #
                xyz_min, _ = pcd_retain_xyz.min(dim=0)
                xyz_max, _ = pcd_retain_xyz.max(dim=0)
                max_dist = torch.max(xyz_max - xyz_min).cpu().item()
                adapt_eps = max_dist * 0.1
                adapt_eps = 3 * QUANTIZATION_BIN if adapt_eps > 3 * QUANTIZATION_BIN else adapt_eps

            # step-7-2, 获得pcd_ref，对pcd_ref做DSBScan，将pcd_ref和ref_mask划分成多个部分，依次压入pcds_queue
            pcd_ref_clusters = DBScan_pcd_retain(pcd_ref, ref_mask_idx[pcd_ref_mask], adapt_eps=adapt_eps)
            prev_pcd_cluster_num = len(pcd_queue)
            for scatter_index in pcd_ref_clusters:
                if scatter_index.shape[1] <= OUTLIERS_SHUFFER_THRES:    continue
                n_ref_mask = torch.scatter(r_ref_mask, dim=1, index=scatter_index,  value=1)
                n_pcd_ref = pcd_full_prev[n_ref_mask]
                pcd_queue.append((pcd_full, pcd_prev, pcd_full_prev, n_pcd_ref, n_ref_mask))

            print_log(
                'The length of the pcd queue number is {}, added number of pcd clusters is {}'.format(
                    len(pcd_queue), len(pcd_queue) - prev_pcd_cluster_num
                ), logger=logger
            )
            cur_step += 1



if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--config", type=str, help="pcd encoder configuration", required=True)
    argparser.add_argument("--weight", type=str, help="Trained network", required=True)
    argparser.add_argument("--input", type=str, help="Trained network", default='/nas1/yangbingchen2021/Datasets/Work3/cad_ours')
    argparser.add_argument("--output", type=str, help="Output folder", required=True)
    argparser.add_argument("--mode", type=str, required=True, choices=['uncond', 'single', 'eval'],)
    argparser.add_argument("--ext_assist", action='store_true', help='whether use gt extrude prompt.')
    args = argparser.parse_args()

    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)

    torch.set_num_threads(4)
    config = cfg_from_yaml_file(args.config)
    sample(args, config)