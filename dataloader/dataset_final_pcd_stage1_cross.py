import glob
import os
import time
import numpy as np
import h5py
import torch.utils.data
import trimesh
import pickle
import random

from tqdm import tqdm
from trimesh.sample import sample_surface
from sklearn.neighbors import NearestNeighbors
from baseline.utils import EXTparser
from dataloader.config import *
from dataloader.dataset import CADData
from dataloader.dataset_final_pcd import CADDataFinal, CADDataFinal_Sketch
from scipy.spatial.distance import cdist

class CADDataFinal_Stage1Cross(CADDataFinal):
    def __init__(
        self, cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
        invalid_pcd_step_pth='data/Work3_debug/invalid_pcd_retain_fps_train.txt',
        valid_pcd_pth=None, data_augmentation=False,
        pre_ext_plane_param_pth=C_WHOLE_NOISY_EXT_PLANE_PATH,
        pre_retain_label_pth=C_WHOLE_RETAIN_LABEL_PATH,
        train_task='sub', add_prompt_noise=False
    ):
        """
        目前训练extrude, sketch decoder使用的数据集
        :param cad_path:
        :param pcd_path:
        :param plane_param_pth:
        :param pre_fps_pcd_pth: 该类的实现不支持使用pre_fps_pcd_pth
        :param mode:
        :param is_training:
        :param start_idx:
        :param end_idx:
        :param random_pcd_mask:
        :param invalid_solid_uid_pth:
        :param invalid_pcd_step_pth:
        :param valid_pcd_pth:
        :param data_augmentation:
        ===========Above same with the FATHER class=============

        :param pre_ext_plane_param_pth:  plane prompt 的保存文件，h5格式；
        :param pre_retain_label_pth:   retain label的保存文件，h5格式；
        :param train_task:  如果是训练sketch/extrude，则train_task设置为main，如果是训练pcd segmentation,则设置为sub
        :param add_prompt_noise:
        """
        assert pre_fps_pcd_pth is None, "In CADDataFinal_Stage1Cross, pre_fps_pcd_pth must be none"
        super().__init__(
            cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
            mode, is_training, start_idx, end_idx, random_pcd_mask,
            invalid_solid_uid_pth,
            invalid_pcd_step_pth,
            valid_pcd_pth, data_augmentation=data_augmentation
        )
        print(f'CADDataFinal_Stage1Cross = let CADDataFinal output pcd full and current constructed pcd(augmented).')
        self.task = train_task
        # self.CHAMFER_DIST_THRES = 6e-4
        self.NUM_G = 32

        if random_pcd_mask == 0:
            self.random_pcd_mask = MAX_PCD   # 因为对mesh采样时，采样了320个patch;
        else:
            self.random_pcd_mask = random_pcd_mask

        ext_plane_data = h5py.File(pre_ext_plane_param_pth, 'r')
        self.ext_plane1 = ext_plane_data['Plane_1'][:]
        self.ext_plane2 = ext_plane_data['Plane_2'][:]
        key = ext_plane_data['KEY'][:].astype('U12')
        self.ext_plane_key = {}
        for idx, k in enumerate(key):
            self.ext_plane_key[k] = idx
        del key
        ext_plane_data.close()

        retain_label = h5py.File(pre_retain_label_pth, 'r')
        self.retain_label = retain_label['LABEL'][:]
        key = retain_label['KEY'][:].astype('U12')
        self.retain_key = {}
        for idx, k in enumerate(key):
            self.retain_key[k] = idx
        del key
        retain_label.close()
        self.add_prompt_noise = add_prompt_noise
        if add_prompt_noise:
            self.prompt_aug_scale = 0.0025
            self.random_pick_idx = [0, 0, 0, 0, 0, 1, 1, 2, 3, 4]
        else:
            self.prompt_aug_scale = 0.0


    def noisy_prompt(self, clean_prompt, mode=0):
        if mode == 0: # 'A':
            return clean_prompt

        elif mode == 1:  # 'A+gaussian':
            # 向点云中加入gaussian noise, 均值为0，方差为0.0025的噪声点
            noise = np.random.normal(loc=0., scale=self.prompt_aug_scale, size=clean_prompt.shape[0] * 3)
            noise = noise.reshape((-1, 3))
            return clean_prompt + noise

        elif mode == 2:  # 'A+gaussian+cscale':
            # 以prompt的中点为中心，进行scale
            center = np.mean(clean_prompt, axis=0)
            diff_vec_plane1 = clean_prompt - center
            scale_factor = np.random.rand(diff_vec_plane1.shape[0]) * 0.2 + 0.8
            scale_factor = scale_factor[:, np.newaxis]
            aug_diff_1 = scale_factor * diff_vec_plane1
            plane1 = center + aug_diff_1
            noise = np.random.normal(loc=0., scale=self.prompt_aug_scale, size=clean_prompt.shape[0] * 3)
            noise = noise.reshape((-1, 3))
            return plane1 + noise

        # elif mode == 3:  # 'A+gaussian+rscale':
        #     # 随机以一个点为中心，进行scale，这里的scale_factor要更小更集中
        #     # TODO: 依然先不实现，一步一步观察结果
        #     rcenter_idx = np.random.randint(clean_prompt.shape[0], size=1)
        #     rcenter = clean_prompt[rcenter_idx]
        #     diff_vec_plane1 = clean_prompt - rcenter
        #     scale_factor = np.random.rand(diff_vec_plane1.shape[0]) * 0.1 + 0.1
        #     scale_factor = scale_factor[:, np.newaxis]
        #     aug_diff_1 = scale_factor * diff_vec_plane1
        #     plane1 = rcenter + aug_diff_1
        #     noise = np.random.normal(loc=0., scale=self.prompt_aug_scale, size=clean_prompt.shape[0] * 3)
        #     noise = noise.reshape((-1, 3))
        #     return plane1 + noise
        else:
            raise NotImplementedError


    def ext_orien_augmentation(self, pcd_full, pcd_prev, ext, normal, pcd_step, prompt):
        retain_aug = int(pcd_step > 0)
        p = np.random.rand(1)
        if 0 <= p < 0.5:
            return ext, pcd_full, pcd_prev, prompt
        else:
            ext_orientation = normal[0].reshape(-1)
            # 给orientation乘上一个系数，加到ext_trans上
            if np.sum(ext_orientation * ext_orientation) > 1:
                return ext, pcd_full, pcd_prev, prompt

            if 31 <= np.abs(np.sum(ext_orientation * ext[5:8])) <= 35:
                aug = np.random.randint(low=-12, high=12, size=1)
                aug_ext_trans = aug * ext_orientation.astype(int)  # sequence的增广
                aug_coord = aug_ext_trans * 2. / 63  # pcd的对应偏移
                aug_coord = aug_coord[np.newaxis, np.newaxis, :].astype(np.float32)
                ext[5:8] += aug_ext_trans
                if len(pcd_full.shape) == 3:
                    pcd_full[:, 0:1, :] += aug_coord
                    pcd_prev[:, 0:1, :] += aug_coord * retain_aug
                elif len(pcd_full.shape) == 2:
                    pcd_full += aug_coord
                    pcd_prev += aug_coord * retain_aug
                else:
                    raise NotImplementedError('Wrong pcd_full shape.')
                prompt = prompt + aug_coord

            return ext, pcd_full, pcd_prev, prompt


    def __getitem__(self, index):
        data_item = super().__getitem__(index)
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        normals_by_mode, planes_by_mode, step_one_hot, pcd_current_name = data_item

        # + pcd_full来源，CADData中通过self.pcd_data + pcd_full_name获取， shape=(n',33,3)
        # + pcd_prev 来源，CADDataFinal中通过self.pcd_data + pcd_prev_name获取，shape=(n',33,3)
        key = pcd_current_name.replace('/', '_')
        pcd_step = int(pcd_current_name[-3:])

        # NOTE: retain label and retain label augmentation；
        if pcd_current_name[-3:] == '000':
            if len(pcd_full.shape) == 2:
                raise NotImplementedError
            else:  # n,33,3
                # NOTE:  对pcd_full进行平移，平移距离是 ±1 * self.aug_scale，目的是当输入数据即使存在偏移，模型也可以近似重建；
                if self.aug_scale > 0:
                    translation_aug = 2 * (np.random.rand(3) - 0.5)  # -1 -- 1
                    translation_aug = translation_aug[np.newaxis, np.newaxis, :].astype(np.float32)
                    pcd_full[:, 0:1, :] += (translation_aug * self.aug_scale)
                pick_idx = np.random.choice(pcd_full.shape[0], size=self.random_pcd_mask, replace=False)
                pcd_full_proc = pcd_full[pick_idx]
                pcd_prev_proc = np.zeros([self.random_pcd_mask, self.NUM_G + 1, 3])
                label_full = np.ones(self.random_pcd_mask)
                label_prev = np.zeros(self.random_pcd_mask)
                retain_label = np.hstack([label_full, label_prev])

        else:
            if len(pcd_full.shape) == 2:
                raise NotImplementedError
            else:
                value = self.retain_key[key]
                retain_label = self.retain_label[value, ...]
                if self.aug_scale > 0 and np.any(retain_label.astype(bool)):
                    # NOTE: step 0: 对 pcd_prev做augmentation，使用retain_mask dilation的方式，这样和inference环境最相仿
                    splits_f, splits_p = np.split(pcd_full, [1, self.NUM_G + 1], axis=1), \
                                         np.split(pcd_prev, [1, self.NUM_G + 1], axis=1)
                    o_center_p, o_nei_p, o_center_f, o_nei_f = splits_p[0], splits_p[1], splits_f[0], splits_f[1] # n,32,3; n,1,3
                    center_p, nei_p, center_f, nei_f = o_center_p.copy(), o_nei_p.copy(), \
                                                       o_center_f.copy(), o_nei_f.copy()
                    nei_p, nei_f = nei_p + center_p, nei_f + center_f  # n,32,3
                    nei_fp = np.concatenate([nei_f, nei_p], axis=0)

                    # 根据retain_label和pcd_full, pcd_prev，获取pcd_retain
                    nei_r = nei_fp[retain_label.astype(bool)]  # ?,32,3
                    center_f, center_p, nei_r = center_f.reshape((-1, 3)), center_p.reshape((-1, 3)), nei_r.reshape((-1, 3))

                    # dilation，以pcd_retain为基准，将距离小于阈值的pcd_full, pcd_prev center纳入
                    f2r, p2r = cdist(center_f, nei_r), cdist(center_p, nei_r)  # n * (n*32)
                    min_f2r, min_p2r = np.min(f2r, axis=1), np.min(p2r, axis=1)  # n
                    tran_aug_scale = np.random.randint(low=1, high=4, size=1)  # 控制纳入强度
                    full_dilate, prev_dilate = min_f2r < tran_aug_scale * self.aug_scale, \
                                           min_p2r < tran_aug_scale * self.aug_scale
                    retain_dilate = np.hstack([full_dilate, prev_dilate])
                    retain_label = np.logical_or(retain_dilate, retain_label).astype(np.float32)

                    # NOTE: step 1: 对pcd prev和 pcd_full进行平移，平移距离是 ±1 * self.aug_scale，目的是当输入数据即使存在
                    #  偏移，模型也可以近似重建；
                    translation_aug = 2 * (np.random.rand(3) - 0.5)  # -1 -- 1
                    translation_aug = translation_aug[np.newaxis, np.newaxis, :].astype(np.float32)
                    o_center_f = o_center_f + translation_aug * self.aug_scale
                    o_center_p = o_center_p + translation_aug * self.aug_scale
                    pcd_full = np.concatenate([o_center_f, o_nei_f], axis=1)
                    pcd_prev = np.concatenate([o_center_p, o_nei_p], axis=1)

                r_prev_cluster, r_full_cluster = np.random.choice(pcd_prev.shape[0], size=self.random_pcd_mask,
                                                                  replace=False), \
                                                 np.random.choice(pcd_full.shape[0], size=self.random_pcd_mask,
                                                                  replace=False)
                pcd_full_proc, pcd_prev_proc = pcd_full[r_full_cluster], pcd_prev[r_prev_cluster]
                r_prev_cluster = r_prev_cluster + pcd_full.shape[0]
                retain_label = retain_label[np.hstack([r_full_cluster, r_prev_cluster])]

        # NOTE; propmt and prompt augmentation
        if 'single' in self.mode:
            key = pcd_current_name.replace('/', '_')
            value = self.ext_plane_key[key]
            plane1, plane2 = self.ext_plane1[value], self.ext_plane2[value]
            # plane augmentation, 计算plane1, plane2的中心点，然后计算plane点对中心点的向量;
            # 目标 6b35098 Next，实施更广泛，更普适的prompt noise
            if self.add_prompt_noise:
                noise_mode = np.random.randint(10, size=4)
                plane1_select, plane2_select = plane1[self.random_pick_idx[noise_mode[2]]], \
                                            plane2[self.random_pick_idx[noise_mode[3]]]
                plane1 = self.noisy_prompt(plane1_select, noise_mode[0] % 3)
                plane2 = self.noisy_prompt(plane2_select, noise_mode[1] % 3)
            if len(plane1.shape) == 3:
                raise RuntimeError('Please check your plane prompt input file, '
                                   'maybe you wrongly match the prompt and the noise option.')
            centers_by_mode = np.concatenate([plane1[np.newaxis, ...], plane2[np.newaxis, ...]], axis=0).astype(
                np.float32)

            # 因为data_augmentation引入了对点云的平移，所以对plane prompt也要做平移
            if self.aug_scale > 0 and np.any(retain_label.astype(bool)):
                centers_by_mode = centers_by_mode + translation_aug * self.aug_scale

            # 观察到extrude orientation上的extrude translation经常是33,引起了训练的bias，因此对pcd, prompt, cur_e
            # 沿着extrude orientation进行全局平移
            cur_e, pcd_full_proc, pcd_prev_proc, centers_by_mode = self.ext_orien_augmentation(
                pcd_full_proc, pcd_prev_proc, cur_e, normals_by_mode, pcd_step, centers_by_mode
            )

            # 对normals任意取反，模拟测试过程中normal方向并非朝shape外的情况;
            reverse_normal = 2 * np.random.randint(2, size=(2, 1)) - 1
            normals_by_mode = normals_by_mode * reverse_normal.astype(np.float32)

        elif self.mode == 'uncond':
            # 一般在测试阶段才使用 'uncond'，因此不需要考虑augmentation
            planes = []
            pcd_shape_name = pcd_current_name[:8]
            for i in range(MAX_BOX):
                step = '000' + str(i)
                key = pcd_shape_name + '_' + step[-3:]
                if self.ext_plane_key.__contains__(key):
                    value = self.ext_plane_key[key]
                    plane1, plane2 = self.ext_plane1[value], self.ext_plane2[value]
                    planes.extend([plane1[np.newaxis, ...], plane2[np.newaxis, ...]])
            centers_by_mode = np.concatenate(planes, axis=0).astype(np.float32)

        else:
            raise NotImplementedError

        if self.task == 'sub':
            return pcd_full_proc.astype(np.float32), pcd_prev_proc.astype(np.float32), \
                   inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls,\
                   centers_by_mode, retain_label, pcd_current_name.replace('/', '_')

        elif self.task == 'main':
            return prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
                cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, retain_label, \
                pcd_full_proc.astype(np.float32), pcd_prev_proc.astype(np.float32),\
                inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
                normals_by_mode, centers_by_mode, step_one_hot, pcd_current_name.replace('/', '_')



class CADDataFinal_Sketch_Stage1Cross(CADDataFinal_Stage1Cross, CADDataFinal_Sketch):
    def __init__(
        self, cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
        invalid_pcd_step_pth='data/Work3_debug/invalid_pcd_retain_fps_train.txt',
        pre_ext_plane_param_pth=WHOLE_EXT_PLANE_PATH,
        pre_retain_label_pth='data/Work3_debug/whole_stage1_retain_label.h5',
        train_task='sub', add_prompt_noise=False, valid_pcd_pth=None, data_augmentation=False
    ):
        super().__init__(
            cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
            mode, is_training, start_idx, end_idx, random_pcd_mask,
            invalid_solid_uid_pth, invalid_pcd_step_pth,
            pre_ext_plane_param_pth, pre_retain_label_pth,
            train_task, add_prompt_noise, valid_pcd_pth, data_augmentation
        )
        print(f'CADDataFinal_Sketch_Stage1Cross = CADDataFinal_Stage1Cross + CADDataFinal_Sketch')

    def __getitem__(self, index):
        return super().__getitem__(index)



class CADTestDataFinal_Stage1Cross(CADDataFinal):

    def __init__(self, cad_path, pcd_path,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
        invalid_pcd_step_pth='data/Work3_debug/invalid_pcd_retain_fps_train.txt',
        pre_ext_plane_param_pth=WHOLE_EXT_PLANE_PATH,
        solid_path='solid.pkl', profile_path='profile.pkl', loop_path='loop.pkl',
        valid_pcd_pth=None, data_augmentation=False
    ):
        """
        参数解释：相比于CADDataFinal_Stage1Cross，CADTestDataFinal_Stage1Cross中少了参数plane_param_pth, pre_fps_pcd_pth。这是
         两个deprecated参数。多了solid_path='solid.pkl', profile_path='profile.pkl', loop_path='loop.pkl'参数，这是因为
         CADTestDataFinal_Stage1Cross没有调用父类__init__方法；
         CADTestDataFinal_Stage1Cross同样不需要data_augmentation，因为只验证模型的能力
        :param cad_path:
        :param pcd_path:
        :param mode:
        :param is_training:
        :param start_idx:
        :param end_idx:
        :param random_pcd_mask:
        :param invalid_solid_uid_pth:
        :param invalid_pcd_step_pth:
        :param pre_ext_plane_param_pth:
        :param solid_path:
        :param profile_path:
        :param loop_path:
        :param valid_pcd_pth:
        :param data_augmentation: (deprecated)

        验证模型在训练集能力所用的数据集, 不需要考虑频繁IO调用h5 file的损耗时间, 因此使用更快的数据集加载方式，（相应的h5数据集不包含whole_）
        """
        self.mode = mode
        # Load data
        if pcd_path is not None:
            self.pcd_data = h5py.File(pcd_path, 'r')
        else:
            raise RuntimeError('pcd_path must not be none')
        with open(cad_path, 'rb') as f:
            cad_data = pickle.load(f)
        self.cad_path = cad_path
        print("Loading dataset...")
        if start_idx == -1 and end_idx == -1:
            cads = cad_data
        else:
            cads = cad_data[start_idx: end_idx]

        # 两种加载数据的格式，一种是依赖invalid_solid_uit_pth， solid.pkl, profile.pkl和loop.pkl筛选数据；
        # 另一种是依赖valid_pcd_pth筛选数据。两种操作互斥，以invalid_solid_uid_pth是否为空判断；
        self.data = []
        if invalid_solid_uid_pth is None:
            for cad in tqdm(cads): # [:1000]
                # Solid code
                cad_names = cad['name'].split('/')
                solid_uid = cad_names[-1]

                num_se = len(cad['cad_ext'])
                # skip multiple SE for reconstruct_uncond_single_PT.py
                if self.mode == 'single_debug' and num_se > 1: continue
                pixel_full, coord_full, ext_full = self.param2pix(cad)

                if len(ext_full) > MAX_EXT:
                    ext_full = np.hstack([ext_full[:MAX_EXT - 1], np.array([0])])
                    sketch_end = np.where(pixel_full == 1)[0]
                    pixel_full = pixel_full[:sketch_end[MAX_BOX - 1] + 1]
                    pixel_full = np.hstack([pixel_full, np.array([0])])
                    coord_full = coord_full[:sketch_end[MAX_BOX - 1] + 1, :]
                    coord_full = np.vstack([coord_full, np.array([[0, 0]])])
                    num_se = MAX_BOX
                    # 将数据处理到5步之内

                if len(pixel_full) > MAX_CAD:
                    continue
                # Pad data
                pixels, sketch_mask = self.pad_pixel(pixel_full)
                coords = self.pad_coord(coord_full)
                exts, ext_mask = self.pad_ext(ext_full)

                vec_data = {}
                vec_data['pixel'] = pixels
                vec_data['coord'] = coords
                vec_data['ext'] = exts
                vec_data['sketch_mask'] = sketch_mask
                vec_data['ext_mask'] = ext_mask
                vec_data['num_se'] = num_se
                vec_data['cad'] = cad
                vec_data['pcd_name'] = solid_uid
                self.data.append(vec_data)
        else:
            with open(solid_path, 'rb') as f:
                solid_data = pickle.load(f)
            self.solid_code = solid_data['content']
            with open(profile_path, 'rb') as f:
                profile_data = pickle.load(f)
            self.profile_code = profile_data['content']
            with open(loop_path, 'rb') as f:
                loop_data = pickle.load(f)
            self.loop_code = loop_data['content']

            self.solid_unique_num = solid_data['unique_num']
            self.profile_unique_num = profile_data['unique_num']
            self.loop_unique_num = loop_data['unique_num']

            invalid_solid_uid = []
            if invalid_solid_uid_pth is not None:
                with open(invalid_solid_uid_pth, 'r') as f:
                    cont = f.readline()
                    invalid_solid_uid = cont.split(',')[:-1]
            for cad in tqdm(cads): # [:1000]
                # Solid code
                cad_names = cad['name'].split('/')
                solid_uid = cad_names[-1]
                num_se = len(cad['cad_ext'])
                if solid_uid not in self.solid_code:
                    continue
                if invalid_solid_uid_pth is not None:
                    if solid_uid in invalid_solid_uid:
                        continue
                else:
                    raise NotImplementedError
                if self.mode == 'single_debug' and num_se > 1: continue # skip multiple SE for reconstruct_uncond_single_PT.py

                # Filter cad shape by hnc-cad code;
                sketchProfileCode = []
                sketchLoopCode = []
                valid = True
                for idx_se in range(num_se):
                    # Profile code
                    profile_uid = solid_uid + '_' + str(idx_se)
                    if profile_uid not in self.profile_code:
                        valid = False
                        continue
                    profile_code = self.profile_code[profile_uid] + self.loop_unique_num  # profile code index
                    sketchProfileCode.append(profile_code)

                    # LOOP code
                    loop_codes = []
                    num_loop = len(np.where(cad['cad_cmd'][idx_se] == 3)[0])
                    for idx_loop in range(num_loop):
                        loop_uid = profile_uid + '_' + str(idx_loop)
                        if loop_uid not in self.loop_code:
                            valid = False
                            continue
                        loop_code = self.loop_code[loop_uid]  # Loop code index
                        loop_codes.append(loop_code)
                    sketchLoopCode.append(loop_codes)

                if not valid:
                    continue

                # Global cad parameters
                pixel_full, coord_full, ext_full = self.param2pix(cad)

                if len(ext_full) > MAX_EXT:
                    ext_full = np.hstack([ext_full[:MAX_EXT - 1], np.array([0])])
                    sketch_end = np.where(pixel_full == 1)[0]
                    pixel_full = pixel_full[:sketch_end[MAX_BOX - 1] + 1]
                    pixel_full = np.hstack([pixel_full, np.array([0])])
                    coord_full = coord_full[:sketch_end[MAX_BOX - 1] + 1, :]
                    coord_full = np.vstack([coord_full, np.array([[0, 0]])])
                    num_se = MAX_BOX
                    # 将数据限制到5步之内，将5步之外的数据clip掉

                if len(pixel_full) > MAX_CAD:
                    continue

                # Pad data
                pixels, sketch_mask = self.pad_pixel(pixel_full)
                coords = self.pad_coord(coord_full)
                exts, ext_mask = self.pad_ext(ext_full)

                vec_data = {}
                vec_data['pixel'] = pixels
                vec_data['coord'] = coords
                vec_data['ext'] = exts
                vec_data['sketch_mask'] = sketch_mask
                vec_data['ext_mask'] = ext_mask
                vec_data['num_se'] = num_se
                vec_data['cad'] = cad
                vec_data['pcd_name'] = solid_uid
                self.data.append(vec_data)

        index2step, invalid_pcd_step, invalid_pcd_steps = [], 0, []
        if invalid_pcd_step_pth is not None:
            with open(invalid_pcd_step_pth, 'r') as f:
                temp_invalid_pcd_steps = f.readline().split(',')[:-1]
                invalid_pcd_steps = {}
                for t in temp_invalid_pcd_steps:
                    invalid_pcd_steps[t] = 1
        elif valid_pcd_pth is not None:
            valid_pcds = {}
            with open(valid_pcd_pth, 'r') as f:
                temp_valid_pcds = f.readlines()
            for x in temp_valid_pcds:
                valid_pcds[x[:-1]] = 1

        for idx, data_item in enumerate(self.data):
            num_se = data_item['num_se']
            pcd_name = data_item['pcd_name']
            for i in range(num_se):
                step = '000' + str(i)
                pcd_step = pcd_name + '/' + step[-3:]
                if invalid_pcd_step_pth is not None:
                    if invalid_pcd_steps.__contains__(pcd_step):    invalid_pcd_step += 1
                    else:   index2step.append((pcd_step, idx))
                elif valid_pcd_pth is not None:
                    if valid_pcds.__contains__(pcd_name):  index2step.append((pcd_step, idx))
                    elif valid_pcds.__contains__(pcd_step): index2step.append((pcd_step, idx))
                    else:      invalid_pcd_step += 1
                else:
                    raise NotImplementedError
        self.index2step = index2step

        # extrude parser
        self.parser = EXTparser(CAD_BIT)
        self.CHAMFER_DIST_THRES = 2e-4
        self.NUM_G = 32

        # sampling of extrude plane
        ext_plane_data = h5py.File(pre_ext_plane_param_pth, 'r')
        self.ext_plane1 = ext_plane_data['Plane_1'][:]
        self.ext_plane2 = ext_plane_data['Plane_2'][:]
        key = ext_plane_data['KEY'][:].astype('U12')
        self.ext_plane_key = {}
        for idx, k in enumerate(key):
            self.ext_plane_key[k] = idx
        del key
        ext_plane_data.close()

        if random_pcd_mask == 0:
            self.random_pcd_mask = MAX_PCD
        else:
            self.random_pcd_mask = random_pcd_mask

        self.is_training = is_training
        print(f'CADTestDataFinal_Stage1Cross step-wise data number: Filter: {len(self.index2step)}, '
              f'PCD Keep Ratio: {100*len(self.data)/len(cads):.2f}%')


    def transformation_matrix(self, rotations, translations, scales, centers):
        assert len(rotations) == len(translations), \
            "transformation matrix is not the same"
        num_se = len(rotations)

        row_pad = np.array([0, 0, 0, 1], dtype='float32')
        col_pad = np.zeros([3, 1], dtype='float32')
        row_pad_1 = np.eye(3, dtype='float32')
        mat_pad = np.eye(4, dtype='float32')

        inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls = [], [], [], []
        mat_rots, mat_trns, mat_cens, mat_scls = [], [], [], []
        for rotation, translation, scale, center in zip(rotations, translations, scales, centers):
            rotation = rotation.reshape([3, 3])
            temp = np.hstack([rotation, col_pad])
            mat_rot = np.vstack([temp, row_pad]).astype(np.float32)

            translation = translation[:, np.newaxis]
            temp = np.hstack([row_pad_1, translation])
            mat_trn = np.vstack([temp, row_pad])

            center = np.hstack([center, np.array(0, dtype='float32')])[:, np.newaxis]
            temp = np.hstack([row_pad_1, center])
            mat_cen = np.vstack([temp, row_pad])

            scale = np.copy(row_pad_1) * scale
            # scale[-1, -1] = 1
            temp = np.hstack([scale, col_pad])
            mat_scl = np.vstack([temp, row_pad])

            # inv_mat_rot = np.linalg.inv(mat_rot)
            # NOTE: 这里的代码是根据 render obj2B-rep的代码反着来的，render的时候，计算旋转矩阵的方式参考
            #   evaluation/utils.py get_transform(), 里面使用了transform.inverted()
            #   正变换的顺序: scale, center, rotation, translation
            #   逆变换的顺序: translation, rotation, center, scale
            inv_mat_rot = mat_rot
            inv_mat_trn = np.linalg.inv(mat_trn)
            inv_mat_cen = np.linalg.inv(mat_cen)
            inv_mat_scl = np.linalg.inv(mat_scl)

            inv_mat_rots.append(inv_mat_rot)
            inv_mat_trns.append(inv_mat_trn)
            inv_mat_cens.append(inv_mat_cen)
            inv_mat_scls.append(inv_mat_scl)

            real_mat_rot = np.linalg.inv(mat_rot)
            mat_rots.append(real_mat_rot)
            mat_trns.append(mat_trn)
            mat_cens.append(mat_cen)
            mat_scls.append(mat_scl)

        for _ in range(len(inv_mat_trns), MAX_BOX):  # 将不足的补齐（全0矩阵）
            inv_mat_rots.append(mat_pad.copy())
            inv_mat_trns.append(mat_pad.copy())
            inv_mat_cens.append(mat_pad.copy())
            inv_mat_scls.append(mat_pad.copy())

            mat_rots.append(mat_pad.copy())
            mat_trns.append(mat_pad.copy())
            mat_cens.append(mat_pad.copy())
            mat_scls.append(mat_pad.copy())

        return inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
            mat_rots, mat_trns, mat_cens, mat_scls


    def __len__(self):
        return len(self.index2step)


    def __getitem__(self, index):
        step = self.index2step[index]
        str_pcd_step, pcd_index = step
        vec_data = self.data[pcd_index]

        exts = vec_data['ext']
        pixels = vec_data['pixel'] # pixel是coord展开成一维
        coords = vec_data['coord']
        num_token = vec_data['num_se']
        pcd_full_step = '000' + str(num_token - 1)
        pcd_step = int(str_pcd_step[-3:])
        pcd_full_name = vec_data['pcd_name'] + '/' + pcd_full_step[-3:]
        pcd_current_name = vec_data['pcd_name'] + '/' + str_pcd_step[-3:]

        aug_xys = []
        for xy in vec_data['coord']:
            if xy[0] < SKETCH_PAD:
                aug_xys.append(xy - SKETCH_PAD)  # special END tokens
            else:
                new_xy = xy - SKETCH_PAD
                new_xy[0] = new_xy[0] + random.randint(-AUG_RANGE, +AUG_RANGE)
                new_xy[1] = new_xy[1] + random.randint(-AUG_RANGE, +AUG_RANGE)
                new_xy = np.clip(new_xy, a_min=0, a_max=2 ** CAD_BIT - 1)
                aug_xys.append(new_xy)
        coords_aug = np.vstack(aug_xys) + SKETCH_PAD

        # PIX augmentation
        aug_pix = []
        for xy in aug_xys:
            if xy[0] >= 0 and xy[1] >= 0:
                aug_pix.append(xy[1] * (2 ** CAD_BIT) + xy[0])
            else:
                aug_pix.append(xy[0])
        pixels_aug = np.hstack(aug_pix) + SKETCH_PAD
        pixels_aug, _ = self.pad_pixel(pixels_aug)
        coords_aug = self.pad_coord(coords_aug)

        # point cloud full
        pcd_full = self.pcd_data[pcd_full_name][:]

        # step0, parse extrude tokens
        se_datas = self.parser.perform(exts)
        rotations, translations, scales, centers, evs = [], [], [], [], []
        for se_data in se_datas:
            extrude_param = se_data['extrude']
            rotation = extrude_param['R']  # 9
            translation = extrude_param['T']  # 3
            scale = extrude_param['S']
            if scale == 0.0:
                scale = 1e-6
            center = extrude_param['C']  # 2
            ev = extrude_param['value']

            rotations.append(rotation)
            translations.append(translation)
            scales.append(scale)
            centers.append(center)
            evs.append(ev)

        # step1: get extrude matrix, 根据step,选出对应的inv_matrix
        inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        mat_rots, mat_trns, mat_cens, mat_scls = \
            self.transformation_matrix(rotations, translations, scales, centers)
        inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, mat_rot = inv_mat_rots[pcd_step], inv_mat_trns[pcd_step], \
            inv_mat_cens[pcd_step], inv_mat_scls[pcd_step], mat_rots[pcd_step]  # shape = 4,4

        # step2: split extrude, coord, pixel
        END = np.where(pixels == 0)[0][0]
        pixels, pixels_aug = pixels[:END], pixels_aug[:END]
        coords, coords_aug = coords[:END], coords_aug[:END]
        Sketch_end = np.where(pixels == 1)[0]
        pixels, pixels_aug = np.split(pixels, Sketch_end + 1)[:-1], np.split(pixels_aug, Sketch_end + 1)[:-1]
        coords, coords_aug = np.split(coords, Sketch_end + 1)[:-1], np.split(coords_aug, Sketch_end + 1)[:-1]
        END = np.where(exts == 1)[0]
        exts = np.split(exts,  END + 1)[:-1] # split extrudes

        # step3: rewrite extrude, merge and pad current and previous pixel, coord, extrude
        re_exts = []
        for i in range(num_token):
            temp_ext = self.unify_center_translation(
                np.copy(exts[i]), mat_cens[i], mat_rots[i], mat_trns[i]
            )
            re_exts.append(temp_ext)

        cur_p, cur_p_aug, cur_c, cur_c_aug = pixels[pcd_step], pixels_aug[pcd_step], \
                                             coords[pcd_step], coords_aug[pcd_step]
        cur_e = re_exts[pcd_step]
        single_pad = np.zeros(1).astype(int)
        double_pad = np.zeros([1, 2]).astype(int)
        cur_p, cur_p_aug, cur_c, cur_c_aug, cur_e = np.hstack([cur_p, single_pad]), np.hstack([cur_p_aug, single_pad]), \
                                                    np.vstack([cur_c, double_pad]), np.vstack([cur_c_aug, double_pad]), \
                                                    np.hstack([cur_e, single_pad])
        cur_p, cur_p_mask = self.pad_pixel(cur_p)
        cur_p_aug, _ = self.pad_pixel(cur_p_aug)
        cur_c = self.pad_coord(cur_c)
        cur_c_aug = self.pad_coord(cur_c_aug)
        cur_e, cur_e_mask = self.pad_ext(cur_e, total_len=EXT_SEQ + 1)

        if pcd_step == 0:
            single_placeholder = np.empty(0).astype(int)
            double_placeholder = np.empty([0, 2]).astype(int)
            prev_p, prev_p_aug, prev_c, prev_c_aug, prev_e = single_placeholder, single_placeholder, \
                                                             double_placeholder, double_placeholder, \
                                                             single_placeholder
        else:
            prev_p, prev_p_aug, prev_c, prev_c_aug, prev_e = \
                np.hstack(pixels[:pcd_step]), np.hstack(pixels_aug[:pcd_step]), \
                np.vstack(coords[:pcd_step]), np.vstack(coords_aug[:pcd_step]), np.hstack(re_exts[:pcd_step])
        prev_p, prev_p_mask = self.pad_pixel(prev_p)
        prev_p_aug, _ = self.pad_pixel(prev_p_aug)
        prev_c = self.pad_coord(prev_c)
        prev_c_aug = self.pad_coord(prev_c_aug)
        prev_e, prev_e_mask = self.pad_ext(prev_e)

        # step4, load current retain point cloud
        if pcd_step == 0:
            pcd_prev = np.zeros_like(pcd_full)  # 加载pcd_prev，如果是第0步，则啥也没有，第1步调用第0步的结果
        else:
            # 调用当前step的prev step;
            str_prev_step = '000' + str(pcd_step - 1)
            pcd_prev_name = vec_data['pcd_name'] + '/' + str_prev_step[-3:]
            pcd_prev = self.pcd_data[pcd_prev_name][:]

        # step5, load plane parameters
        mat_rots_arr = np.concatenate(mat_rots, axis=0).reshape((-1, 4, 4))
        mat_scls_arr = np.concatenate(mat_scls, axis=0).reshape((-1, 4, 4))
        mat_cens_arr = np.concatenate(mat_cens, axis=0).reshape((-1, 4, 4))
        mat_trns_arr = np.concatenate(mat_trns, axis=0).reshape((-1, 4, 4))


        z_normal = np.array([[0], [0], [1], [0]]).astype(np.float32)[np.newaxis, ...]
        normals_full = mat_rots_arr @ z_normal  # MAX_BOX,4,1
        normals_full = normals_full.repeat(2, axis=-1).transpose((0, 2, 1)).reshape((-1, 4))
        normals_full = normals_full[:, :3]

        center_1 = np.array([[0], [0], [evs[pcd_step][0]], [1]]).astype(np.float32)[np.newaxis, ...]
        center_2 = np.array([[0], [0], [evs[pcd_step][1]], [1]])

        center_1 = mat_trns_arr @ mat_rots_arr @ mat_cens_arr @ mat_scls_arr @ center_1
        center_2 = mat_trns_arr @ mat_rots_arr @ mat_cens_arr @ mat_scls_arr @ center_2
        planes_full = np.concatenate([center_1[:, np.newaxis, ...], center_2[:, np.newaxis, ...]], axis=1)
        planes_full = planes_full.reshape((-1, 4))
        planes_full = planes_full[:, :3]

        # step6, one-hot for step number
        step_one_hot = np.zeros(MAX_BOX, dtype=np.float32)
        step_one_hot[0] = 1
        # step_one_hot[pcd_step] = 1

        # step7, retain label
        if pcd_current_name[-3:] == '000':
            center_full_idx = np.random.choice(pcd_full.shape[0], size=self.random_pcd_mask, replace=False)
            center_full = pcd_full[center_full_idx]
            model = NearestNeighbors(n_neighbors=self.NUM_G, leaf_size=self.NUM_G)
            model.fit(pcd_full)
            nei_idxs_full = model.kneighbors(center_full, n_neighbors=self.NUM_G,
                                             return_distance=False)  # n_center, self.NUM_G
            nei_idxs_full = nei_idxs_full.reshape(-1)
            nei_full = pcd_full[nei_idxs_full].reshape((-1, self.NUM_G, 3))
            nei_full = nei_full - center_full[:, np.newaxis, :]
            del model
            pcd_full_proc = np.concatenate([center_full[:, np.newaxis, :], nei_full], axis=1)
            pcd_prev_proc = np.zeros([self.random_pcd_mask, self.NUM_G + 1, 3])
            label_full = np.ones(self.random_pcd_mask)
            label_prev = np.zeros(self.random_pcd_mask)
            retain_label = np.hstack([label_full, label_prev])
        else:
            pcd_full_pow = np.sum(pcd_full * pcd_full, axis=1, keepdims=True)
            pcd_prev_pow = np.sum(pcd_prev * pcd_prev, axis=1, keepdims=True).transpose((1, 0))
            dot_full_prev = pcd_full @ pcd_prev.transpose((1, 0))
            full_prev_dist = pcd_full_pow + pcd_prev_pow - 2 * dot_full_prev

            # axis=0 => 对于每一个prev点,离它最近的full点距离及对应index
            point_idx = np.arange(pcd_full.shape[0], dtype=int)
            min_tofull, min_full_idx = np.min(full_prev_dist, axis=0), np.argmin(full_prev_dist, axis=0)
            min_toprev, min_prev_idx = np.min(full_prev_dist, axis=1), np.argmin(full_prev_dist, axis=1)

            idx_retain_prev, idx_retain_full = point_idx[min_tofull > self.CHAMFER_DIST_THRES], \
                                               point_idx[min_toprev > self.CHAMFER_DIST_THRES]
            idx_filter_prev, idx_filter_full = point_idx[min_tofull <= self.CHAMFER_DIST_THRES], \
                                               point_idx[min_toprev <= self.CHAMFER_DIST_THRES]

            # 确定对于retain_prev, retain_full分别需要采样多少的center
            num_center_ret_prev, num_center_ret_full = len(idx_retain_prev) // self.NUM_G, \
                                                       len(idx_retain_full) // self.NUM_G
            num_center_fil_prev, num_center_fil_full = self.random_pcd_mask - num_center_ret_prev, \
                                                       self.random_pcd_mask - num_center_ret_full

            np.random.shuffle(idx_retain_prev)
            np.random.shuffle(idx_filter_prev)
            cen_ret_prev = idx_retain_prev[:num_center_ret_prev]
            cen_fil_prev = idx_filter_prev[:num_center_fil_prev]
            center_prev = np.vstack([pcd_prev[cen_ret_prev], pcd_prev[cen_fil_prev]])
            label_prev = np.hstack([np.ones(num_center_ret_prev), np.zeros(num_center_fil_prev)])
            model = NearestNeighbors(n_neighbors=self.NUM_G, leaf_size=self.NUM_G)
            model.fit(pcd_prev)
            nei_idxs_prev = model.kneighbors(center_prev, n_neighbors=self.NUM_G,
                                             return_distance=False)  # n_center, self.NUM_G
            nei_idxs_prev = nei_idxs_prev.reshape(-1)
            nei_prev = pcd_prev[nei_idxs_prev].reshape((-1, self.NUM_G, 3))
            nei_prev = nei_prev - center_prev[:, np.newaxis, :]
            del model

            np.random.shuffle(idx_retain_full)
            np.random.shuffle(idx_filter_full)
            cen_ret_full = idx_retain_full[:num_center_ret_full]
            cen_fil_full = idx_filter_full[:num_center_fil_full]
            center_full = np.vstack([pcd_full[cen_ret_full], pcd_full[cen_fil_full]])
            label_full = np.hstack([np.ones(num_center_ret_full), np.zeros(num_center_fil_full)])
            model = NearestNeighbors(n_neighbors=self.NUM_G, leaf_size=self.NUM_G)
            model.fit(pcd_full)
            nei_idxs_full = model.kneighbors(center_full, n_neighbors=self.NUM_G,
                                             return_distance=False)  # n_center, self.NUM_G
            nei_idxs_full = nei_idxs_full.reshape(-1)
            nei_full = pcd_full[nei_idxs_full].reshape((-1, self.NUM_G, 3))
            nei_full = nei_full - center_full[:, np.newaxis, :]
            del model

            pcd_full_proc = np.concatenate([center_full[:, np.newaxis, :], nei_full], axis=1)
            pcd_prev_proc = np.concatenate([center_prev[:, np.newaxis, :], nei_prev], axis=1)
            retain_label = np.hstack([label_full, label_prev])

        # step8, random sampling plane prompt
        planes = []
        pcd_shape_name = pcd_current_name[:8]
        for i in range(MAX_BOX):
            step = '000' + str(i)
            key = pcd_shape_name + '_' + step[-3:]
            if self.ext_plane_key.__contains__(key):
                value = self.ext_plane_key[key]
                plane1, plane2 = self.ext_plane1[value], self.ext_plane2[value]
            else:
                plane1 = planes_full[i * 2, :]
                plane1 = plane1[np.newaxis, :].repeat(64, axis=0)
                plane2 = planes_full[i * 2 + 1, :]
                plane2 = plane2[np.newaxis, :].repeat(64, axis=0)
            planes.extend([plane1[np.newaxis, ...], plane2[np.newaxis, ...]])

        centers_by_mode = np.concatenate(planes, axis=0).astype(np.float32)

        return prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
               cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, retain_label.astype(np.float32), \
               pcd_full_proc, pcd_prev_proc.astype(np.float32), inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, \
               normals_full, centers_by_mode, step_one_hot, pcd_current_name.replace('/', '_')



if __name__ == "__main__":
    from data_transform.data_stl2pc_h5 import write_ply
    from ps_cad.Inference_Utils.pcd_feat_mask import ChangeExtBoolean_1
    from ps_cad.Inference_Utils import render_to_stl
    from baseline.utils import CADparser, write_obj_sample
    # # NOTE: for CADDataFinal_Stage1
    dataset = CADDataFinal_Stage1Cross(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, 'single',
        is_training=False, start_idx=-20000, end_idx=-18000, random_pcd_mask=384,
        invalid_solid_uid_pth=None, invalid_pcd_step_pth=None,
        pre_ext_plane_param_pth=C_WHOLE_EXT_PLANE_PATH, pre_retain_label_pth=C_WHOLE_RETAIN_LABEL_FINE_1_PATH,
        train_task='main', add_prompt_noise=False, valid_pcd_pth=C_VALID_UNION_CAD_PCD_PATH, data_augmentation=True
    )  # 观察使用CAD_PRE_FPS是否有问题NOISY_
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0)
    sample = 0
    parser = CADparser(CAD_BIT)

    for idx, data in enumerate(dataloader):
        if idx > 20: break
        # pcd_full_proc, pcd_prev_proc, _, _, _, _, centers_by_mode, retain_label, pcd_name = data
        # data_uid = pcd_name[0].replace('/', '_')

        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, retain_label, \
        pcd_full_proc, pcd_prev_proc, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        normals_by_mode, centers_by_mode, step_one_hot, pcd_name = data
        data_uid = pcd_name[0].replace('/', '_')

        # if data_uid[:8] == '00009933':
        #     print()
        # else: continue
        # if data_uid[-3:] != '000':
        #     continue
        # else:
        #     sample += 1
        pcd_full_proc = pcd_full_proc.numpy()
        pcd_full_proc = np.split(pcd_full_proc, indices_or_sections=[1, 33], axis=2)
        pcd_full_center, pcd_full_nei = pcd_full_proc[0], pcd_full_proc[1]
        pcd_full = pcd_full_nei + pcd_full_center

        pcd_prev_proc = pcd_prev_proc.numpy()
        pcd_prev_proc = np.split(pcd_prev_proc, indices_or_sections=[1, 33], axis=2)
        pcd_prev_center, pcd_prev_nei = pcd_prev_proc[0], pcd_prev_proc[1]
        pcd_prev = pcd_prev_nei + pcd_prev_center

        label = retain_label.numpy().astype(bool)[0]
        pcd_retain = np.concatenate([pcd_full, pcd_prev], axis=1)[0]
        pcd_retain = pcd_retain[label]
        centers_by_mode = centers_by_mode.view(1, -1, 3).numpy()

        save_folder = 'result_debug/input_vis/{}'.format(data_uid[:-3])
        os.makedirs(save_folder, exist_ok=True)
        write_ply(pcd_full.reshape((-1, 3)), save_folder + '/' + data_uid + '_full.ply')
        write_ply(pcd_prev.reshape((-1, 3)), save_folder + '/' + data_uid + '_prev.ply')
        write_ply(pcd_retain.reshape((-1, 3)), save_folder + '/' + data_uid + '_retain.ply')
        write_ply(centers_by_mode[0], save_folder + '/' + 'verify_noisy_prompt' + data_uid + '_ext_plane.ply')

        cur_e = cur_e[0].cpu().numpy()
        cur_c = cur_c[0].cpu().numpy()
        sample_ext = ChangeExtBoolean_1(cur_e)
        cad_obj = parser.perform(cur_c, sample_ext)
        ext_param_pth = data_uid[:-3] + '_{}_extrude_param_aug.obj'.format(idx)
        write_obj_sample(save_folder, cad_obj, ext_param_pth)
        _, ext_output_path = render_to_stl(
            save_folder, mode='custom', save_file_suffix='_extrude_{}.stl'.format(idx),
            objs=[os.path.join(save_folder, ext_param_pth)]
        )