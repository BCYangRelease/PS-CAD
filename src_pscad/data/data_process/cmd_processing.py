import glob
import os
import sys
import shutil
import h5py
import functools
import numpy as np
import torch
import argparse
import trimesh
import json
import pickle
sys.path.append('./')

from tqdm import tqdm
from multiprocessing import Pool
from trimesh.sample import sample_surface
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors
from src_pscad.evaluation.geometric_evaluation import pairwse_chamfer_dist

from src_pscad.data.config import *
from src_pscad.data.data_utils import write_ply
from src_pscad.data.base import CAD_OBJ2ALIGED_STEP
from src_pscad.data.pscad_data import PSCADBaseDataset, PointCloudReferenceLabel
from src_pscad.reconstruction.inference_utils import render_to_stl
from src_pscad.data.data_utils import change_extrude_boolean, CADparser, write_obj_sample, render_single_obj_to_mesh


MIN_RATIO = 0.05
COS_THRESHOLD = 0.1
NUM_TRHEADS = 8
DEBUG_MODE = False
SAMPLED_EXT_P_NUM = 64
CHAMFER_DIST_THRES = 0.00025
KEEP_RATIO =0.8



def save_h5_align_pre_rps_v1(project_folder, postfix='*_post.stl'):
    files = glob.glob(os.path.join(project_folder, postfix))
    if len(files) > 0:
        return_name, return_pc = [], []
        for file in files:
            compo = file.split('/')[-1].split('_')
            data_id = compo[0] + '_' + compo[1]
            mesh = trimesh.load_mesh(file)
            vertex, _ = sample_surface(mesh, count=PCD_SAMPLE_POINTS)

            idx = np.random.choice(vertex.shape[0], size=MMAX_PCD, replace=False)
            center = vertex[idx, :]
            model = NearestNeighbors(n_neighbors=32, leaf_size=32)
            model.fit(vertex)
            nei_idxs_full = model.kneighbors(center, n_neighbors=32, return_distance=False)  # n_center, self.NUM_G
            nei_idxs_full = nei_idxs_full.reshape(-1)
            nei_full = vertex[nei_idxs_full].reshape((-1, 32, 3))
            center = center[:, np.newaxis, :]
            nei_full = nei_full - center

            pcd_full = np.concatenate([center, nei_full], axis=1)
            del model

            return_name.append(np.array([data_id]))
            return_pc.append(pcd_full[np.newaxis, ...])

        return return_name, return_pc

    else:
        return None, None



def raster_cad(coord, ext):
    parser = CADparser(CAD_BIT)
    parsed_data = parser.perform(coord, ext)
    return parsed_data



def rendering_stl_from_cad_cmd(args):
    if not os.path.exists(args.output):
        os.makedirs(args.output)
    dataset = CAD_OBJ2ALIGED_STEP(CAD_CMD_PATH, None, -1, -1)
    dataloader = torch.utils.data.Dataloader(dataset, shuffle=False, batch_size=1, num_workers=0)

    for idx, data in tqdm(enumerate(dataloader), total=len(dataset)):
        pixel, coord, sketch_mask, ext, ext_mask, data_uid = data
        cad_name = str(data_uid[0])

        try:
            cad_obj = raster_cad(coord.detach().cpu().numpy()[0], ext.detach().cpu().numpy()[0])
            save_folder = os.path.join(args.output, cad_name[:4], cad_name)
            if not os.path.exists(save_folder):
                os.mkdir(save_folder)
            else:
                shutil.rmtree(save_folder)
                os.mkdir(save_folder)
            write_obj_sample(save_folder, cad_obj)
            cad_objs = sorted(glob.glob(os.path.join(save_folder, '*_param.obj')))
            for i in range(len(cad_objs)):
                cur_solid, ext_outpath = render_to_stl(
                    save_folder, mode='custom', objs=[cad_objs[i]], obj_idx=i - 1,
                    save_file_suffix='_extrude.stl'
                )
                del cur_solid
                if ext_outpath is None:
                    raise RuntimeError("Extrusion rendering error.")

            for i in range(len(cad_objs)):
                rendered_cad_objs = cad_objs[:(i+1)]
                cur_solid, all_outpath = render_to_stl(save_folder, mode='all', objs=rendered_cad_objs)
                del cur_solid
                if all_outpath is None:
                    raise RuntimeError("Sequence rendering error.")  # 使extrude可以成功，all依然会存在不合法的情况，报错139（shape没有厚度）

        except Exception as error_msg:
            print(error_msg)
            print('Raster gt {} failed. Idx is {}'.format(data_uid[0], idx))
            save_folder = os.path.join(args.output, cad_name[:4], cad_name)
            if os.path.exists(save_folder):
                shutil.rmtree(save_folder)
            continue



def renew_pcd(args):
    root_folder = args.output
    h5_pth = os.path.join(args.training_folder, 'DeepCAD_pcd_rps.h5')
    project_folders = []
    for i in range(100):
        split = '000' + str(i)
        folders = os.listdir(root_folder + '/' + split[-4:])
        project_folders += [os.path.join(root_folder, split[-4:], folder) for folder in folders]
    worker = functools.partial(save_h5_align_pre_rps_v1, postfix='*_post.stl')  # 通过指定postfix来保存不同的数据
    convert_iter = Pool(NUM_TRHEADS).imap(worker, project_folders)

    with h5py.File(h5_pth, 'w') as fp:
        all_names, all_pcds = [], []
        for msg in tqdm(convert_iter, total=len(project_folders)):
            names, pcs = msg
            if names is None:
                continue
            all_names.extend(names)
            all_pcds.extend(pcs)

            # 当累积超过一个阈值，写入并清空（避免爆内存）
            if len(all_pcds) > 5000:
                # 写 batch
                if 'PCD' not in fp:
                    pcd_ds = fp.create_dataset(
                        'PCD',
                        shape=(0, 480, 33, 3),
                        maxshape=(None, 480, 33, 3),
                        dtype=np.float16,
                        chunks=(1, 480, 33, 3)
                    )
                    key_ds = fp.create_dataset(
                        'KEY',
                        shape=(0,),
                        maxshape=(None,),
                        dtype='S12'
                    )

                # append
                batch_pcds = np.vstack(all_pcds).astype(np.float16)
                batch_keys = np.hstack(all_names).astype('S12')

                old = pcd_ds.shape[0]
                new = old + batch_pcds.shape[0]
                pcd_ds.resize((new, 480, 33, 3))
                key_ds.resize((new,))

                pcd_ds[old:new] = batch_pcds
                key_ds[old:new] = batch_keys

                all_pcds.clear()
                all_names.clear()

        if len(all_pcds) > 0:
            print('write last trunk')
            batch_pcds = np.vstack(all_pcds).astype(np.float16)
            batch_keys = np.hstack(all_names).astype('S12')

            old = pcd_ds.shape[0]
            new = old + batch_pcds.shape[0]
            pcd_ds.resize((new, 480, 33, 3))
            key_ds.resize((new,))

            pcd_ds[old:new] = batch_pcds
            key_ds[old:new] = batch_keys



def renew_training_list(args):
    valid_mstep_pth = os.path.join(args.training_folder, '(todo) valid_multi_step.txt')
    valid_sstep_pth = os.path.join(args.training_folder, '(todo) valid_single_step.txt')
    DeepCAD_training_pth = os.path.join(args.training_folder, '(all) DeepCAD_training_list_v2.txt')
    DeepCAD_split_pth = os.path.join(args.training_folder, 'DeepCAD_split.json')

    with open(DeepCAD_split_pth, 'r') as f:
        split = json.load(f)
        split_test = [x.split('/')[1][:8] for x in split['test']]

    if os.path.exists(valid_sstep_pth) and os.path.exists(valid_mstep_pth):
        with open(valid_mstep_pth, 'r') as f:
            valid_mstep = f.readlines()
            valid_mstep = [step.split(',')[0] for step in valid_mstep]
        with open(valid_sstep_pth, 'r') as f:
            valid_sstep = json.load(f)
        with open(DeepCAD_training_pth, 'w') as f:
            for train in valid_mstep:
                if train[:8] in split_test:
                    continue
                f.write(train)
                f.write('\n')
            for k, vs in valid_sstep.items():
                if 20 < int(k) < MAX_SKETCH:
                    for v in vs:
                        if v[:8] in split_test:
                            continue
                        f.write(v + '\n')

    else:
        pkl_pth = os.path.join(args.training_folder, 'DeepCAD_cad_cmd.pkl')
        dataset = PSCADBaseDataset(CAD_CMD_PATH, CAD_PCD_PATH, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
            mode='single', valid_pcd_pth=None, data_augmentation=False)
        dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0, drop_last=False)
        cad_parser = CADparser(CAD_BIT)

        with open(pkl_pth, 'rb') as f:
            raw_data = pickle.load(f)
        cad_rawcmds_pkl = {}
        for data_item in raw_data:
            cad_rawcmds_pkl[data_item['name']] = data_item

        sketch_len_dict = defaultdict(list)
        training_list = []
        inv_f = open(os.path.join(args.training_folder, '(todo) invalid_training_list.txt'), 'w')

        for data in tqdm(dataloader):
            prev_pixel_aug, prev_coords_aug, prev_pixel_mask, prev_ext, prev_ext_mask, \
            cur_pixel, cur_pixel_aug, cur_coords, cur_coords_aug, cur_pixel_mask, cur_ext, cur_ext_mask, \
            pcd_full, pcd_retain_, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, cad_name = data

            cad_key = cad_name[0][:8]
            cad_step_num = int(cad_name[0][-1])

            if cad_step_num > 0:
                save_folder = os.path.join(args.training_folder, 'cad_ours_test')
                gt_mesh_pth = os.path.join(args.output, '{}/{}/{}_00{}_extrude.stl'.format(
                    cad_key[:4], cad_key, cad_key, cad_step_num))

                cur_ext = cur_ext[0].cpu().numpy()
                cur_coords = cur_coords[0].cpu().numpy()
                sample_ext = change_extrude_boolean(cur_ext)
                try:
                    cad_obj = cad_parser.perform(cur_coords, sample_ext)
                except RuntimeError:
                    continue

                ext_param_pth = cad_key + '_00{}_cmd_extrude.obj'.format(cad_step_num)
                write_obj_sample(save_folder, cad_obj, ext_param_pth)
                _, ext_output_path = render_single_obj_to_mesh(
                    save_folder, obj=os.path.join(save_folder, ext_param_pth)
                )
                if ext_output_path is None:
                    os.remove(os.path.join(save_folder, ext_param_pth))
                    continue

                cmd_mesh = trimesh.load_mesh(ext_output_path)
                cmd_pcd, _ = sample_surface(cmd_mesh, count=8192)
                cmd_pcd = torch.from_numpy(cmd_pcd).to(torch.float32).cuda()
                gt_mesh = trimesh.load_mesh(gt_mesh_pth)
                gt_pcd, _ = sample_surface(gt_mesh, count=8192)
                gt_pcd = torch.from_numpy(gt_pcd).to(torch.float32).cuda()

                cd_gt_cmd = pairwse_chamfer_dist(gt_pcd, cmd_pcd)
                if cd_gt_cmd < 0.0002 or cur_ext[9] == 3:
                    training_list.append(
                        [cad_key + '/00{}'.format(cad_step_num), '000' + str(cur_ext[9])])
                    os.remove(ext_output_path)
                    os.remove(os.path.join(save_folder, ext_param_pth))
                else:
                    print(os.path.join(save_folder, ext_param_pth) + ' render different geometry.', file=inv_f)

            else:
                sketch_key = cur_pixel_mask.shape[1] - torch.sum(cur_pixel_mask)
                sketch_len_dict[sketch_key.item()].append(cad_key + '/000')

        with open(valid_mstep_pth, 'w') as f:
            for train in training_list:
                f.write(train[0])
                f.write(', ')
                f.write(train[1])
                f.write('\n')

        with open(valid_sstep_pth, 'w') as f:
            json.dump(sketch_len_dict, f)

        with open(DeepCAD_training_pth, 'w') as f:
            for train in training_list:
                if train[0][:8] in split_test:
                    continue
                f.write(train[0])
                f.write('\n')
            for k, vs in sketch_len_dict.items():
                if 20 < int(k) < MAX_SKETCH:
                    for v in vs:
                        if v[:8] in split_test:
                            continue
                        f.write(v + '\n')



def debug_process_noisy_normal(pcd_database, pcd_normal, pcd_name, inv_mat_rot):
    NOISE_REPEAT = 5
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
        dir_pth = 'debug_prompt_sampling/{}'.format(pcd_name)
        if not os.path.exists(dir_pth):
            os.mkdir(dir_pth)
        write_ply(sampled_upper_ext[0], filename=dir_pth + '/' + pcd_name + '_upper0.ply')
        write_ply(sampled_upper_ext[1], filename=dir_pth + '/' + pcd_name + '_upper1.ply')
        write_ply(sampled_down_ext[0], filename=dir_pth + '/' + pcd_name + '_down0.ply')
        write_ply(sampled_down_ext[1], filename=dir_pth + '/' + pcd_name + '_down1.ply')

    return sampled_upper_ext, sampled_down_ext, rot_normal



def convert_item2chunk(load_h5_pth, save_h5_pth):
    # 本代码中，其他方法保存的prompt h5文件有三级目录，分别是Center(Normal, Plane, ...)/pcd_name/pcd_step
    #   的平面数据，不同的平面之间利用_1/_2进行划分，所有数据用np.float16处理
    load_h5 = h5py.File(load_h5_pth, 'r')
    load_h5_name = load_h5_pth.split('/')[-1]
    datas = []
    data_names = []
    with h5py.File(save_h5_pth, 'w') as fp:
        for idx, key in enumerate(load_h5.keys()):
            for key_sec in load_h5[key].keys():
                for key_third in load_h5[key + '/' + key_sec].keys():
                    key_data = key + '/' + key_sec + '/' + key_third
                    data = load_h5[key_data][:]
                    datas.append(data[np.newaxis, ...])
                    data_names.append(key_sec + '_' + key_third)

            data_arr = np.vstack(datas).astype(np.float16)
            data_name_arr = np.hstack(data_names).astype('S12')
            fp.create_dataset(key, data=data_arr, chunks=True)
            if idx == 0:
                fp.create_dataset(name='KEY', data=data_name_arr)
            datas, data_names = [], []
    load_h5.close()



def renew_prompt(args, start_idx, end_idx):
    NOISE_REPEAT = 5
    prompt_h5_pth = os.path.join(args.training_folder, 'Sliced_DeepCAD_noisy_extrude_plane.h5')
    # 加入noisy plane prompt，每一个pcd_name的数据扩充成原来的5倍，其中第一个是完整的prompt，后四个是部分缺失的prompt
    dataset = PSCADBaseDataset(
        CAD_CMD_PATH, CAD_PCD_PATH, start_idx=start_idx, end_idx=end_idx, random_pcd_mask=MAX_PCD,
        valid_pcd_pth=None, data_augmentation=False
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=False,
                                             shuffle=False,
                                             batch_size=1, # config.total_bs,
                                             num_workers=0)
    start_write = False
    not_contained_in = []
    with h5py.File(prompt_h5_pth, 'a') as fp:
        for idx, data in tqdm(enumerate(dataloader)):
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain, inv_rot, inv_trn, inv_cen, inv_scl, \
            cur_normal, cur_center, step, pcd_name = data
            data_uid = pcd_name[0].replace('/', '_')

            ext_stl_pth = os.path.join(
                args.output,'{}/{}'.format(data_uid[:4], data_uid[:8]), '{}_extrude.stl'.format(data_uid)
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

    with open(prompt_h5_pth.replace('.h5', '.txt'), 'w') as f:
        f.writelines(not_contained_in)

    convert_item2chunk(prompt_h5_pth, save_h5_pth=prompt_h5_pth.replace('Sliced_', ''))



@torch.inference_mode()
def renew_point_cloud_reference(args):
    """
    :param args:
    :return:
    """

    # dataset
    dataset = PointCloudReferenceLabel(
        CAD_CMD_PATH, CAD_PCD_PATH, -1, -1, random_pcd_mask=0,
        valid_pcd_pth=None, data_augmentation=False
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=False,
                                             shuffle=False,
                                             pin_memory=False,
                                             batch_size=8,
                                             num_workers=2)
    retain_labels, pcd_names = [], []
    for data in tqdm(dataloader):
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        normals_by_mode, _, step_one_hot, pcd_current_name, zero_token = data
        zero_token = zero_token.to(torch.bool).squeeze(1)

        retain_label = torch.cat([
            torch.ones(pcd_full.shape[:2]), torch.zeros(pcd_prev.shape[:2])
        ], dim=1)
        zero_label = retain_label[zero_token].cpu().numpy()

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

            retain_prev_token, retain_full_token = min_tofull > CHAMFER_DIST_THRES, \
                                                    min_toprev > CHAMFER_DIST_THRES
            retain_prev_token, retain_full_token = retain_prev_token.view(b, g, -1).to(torch.long), \
                                                   retain_full_token.view(b, g, -1).to(torch.long)
            retain_prev_token, retain_full_token = torch.sum(retain_prev_token, dim=-1), \
                                                   torch.sum(retain_full_token, dim=-1)
            prev_label, full_label = retain_prev_token > KEEP_RATIO * dataset.NUM_G, \
                                      retain_full_token > KEEP_RATIO * dataset.NUM_G
            nzero_label = torch.cat([full_label, prev_label], dim=1).cpu().numpy()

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

    with h5py.File(os.path.join(args.training_folder, 'DeepCAD_pcd_ref_label_80_25e-4.h5'), 'w') as fp:
        fp.create_dataset(name='LABEL', data=retain_labels, chunks=True)
        fp.create_dataset(name='KEY', data=pcd_names)



@torch.inference_mode()
def extpcd_sample(args):
    source_pth = os.path.join(args.training_folder, '(todo) valid_multi_step.txt')
    boolean_trainglist_pth = os.path.join(args.training_folder, '(all) Boolean_training_list_v2.txt')
    save_h5_pth = os.path.join(args.training_folder, 'DeepCAD_boolean_extpcd_rps.h5')

    if not os.path.exists(boolean_trainglist_pth):
        btf = open(boolean_trainglist_pth, 'w')
        with open(source_pth, 'r') as f:
            sources = f.readlines()
            for source in sources:
                btf.write(source.split(',')[0] + '\n')
        btf.close()

    # dataset
    dataset = PSCADBaseDataset(
        CAD_CMD_PATH, CAD_PCD_PATH, -1, -1, mode = 'single', random_pcd_mask = MAX_PCD,
        valid_pcd_pth = boolean_trainglist_pth
    )

    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0)

    fp = h5py.File(save_h5_pth, 'w')
    NUM_G = 32
    for data in tqdm(dataloader):
        prev_p, prev_c, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_prev, inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, \
        cur_normal, cur_center, step_one_hot, pcd_current_name = data

        data_uid = pcd_current_name[0].replace('/', '_')

        stl_pth = os.path.join(args.output, '{}/{}/{}_extrude.stl'.format(data_uid[:4], data_uid[:8], data_uid))
        mesh = trimesh.load_mesh(stl_pth)
        extrude_sample, _ = sample_surface(mesh, count=PCD_SAMPLE_POINTS)

        center_ext_idx = np.random.choice(extrude_sample.shape[0], size=MMAX_PCD, replace=False)
        center_ext = extrude_sample[center_ext_idx]
        model = NearestNeighbors(n_neighbors=NUM_G, leaf_size=NUM_G)
        model.fit(extrude_sample)
        nei_idxs_ext = model.kneighbors(center_ext, n_neighbors=NUM_G, return_distance=False)  # n_center, self.NUM_G
        nei_idxs_ext = nei_idxs_ext.reshape(-1)
        nei_ext = extrude_sample[nei_idxs_ext].reshape((-1, NUM_G, 3))
        center_ext = center_ext[:, np.newaxis, :]
        nei_ext = nei_ext - center_ext

        pcd_ext = np.concatenate([center_ext, nei_ext], axis=1).astype(np.float16)
        label = np.array([cur_e[0, 9]]) - 2
        fp['PCD_EXT/' + data_uid.replace('_', '/')] = pcd_ext
        fp['LABEL/' + data_uid.replace('_', '/')] = label

    fp.close()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default='data_complete/cad_ours')
    parser.add_argument("--training_folder", type=str, default='data_training')
    args = parser.parse_args()
    torch.set_num_threads(4)

    # using cad command and data split to produce raw data (mesh)
    rendering_stl_from_cad_cmd(args)

    # construct training dataset
    print('Processing point cloud (pcd_full, pcd_prev).')
    renew_pcd(args)
    print('Point cloud done! Processing training steps.')
    renew_training_list(args)
    print('Training step list done! Processing training prompts.')
    renew_prompt(args, start_idx=-1, end_idx=-1)
    print('Prompts done! Processing point cloud reference (pcd_ref).')
    renew_point_cloud_reference(args)
    print('pcd_ref done! Processing step-wise extrusion.')
    extpcd_sample(args)
