import glob
import os
import torch
import numpy as np
import h5py
import trimesh
from trimesh.sample import sample_surface

from ps_cad.Inference_Utils import render_to_stl
from baseline.utils import CADparser, write_obj_sample, dequantize
from baseline.utils import EXTparser
from dataloader.config import *
from dataloader.dataset import CADData as CADSingle


class CADDataFinal(CADSingle):
    # NOTE: 在stage0, stage1的训练中，务必保证pre_fps_pcd_pth不为None;
    #  在stage1_cross的训练中，务必保证pre_fps_pcd_pth为None
    def __init__(
        self, cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
        invalid_pcd_step_pth='data_complete/whole_pcd_rps_invalid.txt',
        valid_pcd_pth=None, data_augmentation=False
    ):
        # valid_pcd_pth='data/Point2Cyl_DeepCADSplit/train.txt'
        # invalid_pcd_step_pth='data/Work3_debug/invalid_pcd_retain_fps_train.txt',
        """
        :param cad_path: HNC-CAD准备的CAD序列数据
        :param pcd_path: CAD model 的点云采样结果
        :param pre_fps_pcd_pth: (deprecated) CAD model的最远点点云采样结果，由于该参数与pcd_path重复，因此不再传入该参数；
        :param mode: 决定数据的调用方式，若为uncond，则一次性调用一个CAD model的完整序列；
            若为single，则一次性调用一个CAD model的单步序列；
            若为single_debug，则只加载序列步骤数为1的CAD model
        :param is_training:
        :param start_idx: 在cad_path中，load start index
        :param end_idx: 在cad_path中，load end index
        :param random_pcd_mask: 控制从加载的点云中random pick 的pcd cluster数量
        :param invalid_solid_uid_pth: 以HNC-CAD给出的 codebook.pkl (solid.pkl, profile.pkl, loop.pkl)作为参照，
            给出code成功提取，但是无法进行pcd采样的数据名称列表；
        ===========Above same with the FATHER class=============

        :param invalid_pcd_step_pth: 与invalid_solid_uid_pth配合使用.对于既有pcd采样，又有code的数据，其某些步骤并不合法，
            例如存在某一步骤对应的数据过于细节，导致点云采样为空；设置invalid_pcd_step_pth将这些数据剔除；
        :param valid_pcd_pth: 我们设置了valid_pcd_pth; 这允许我们自由控制使用哪些数据训练，
            valid_pcd_pth是从可以成功采样pcd的CAD model名称列表中筛选的，
        :param plane_param_pth: (deprecated) cad model的平面参数，例如平面normal，center等，因为容易根据平面的采样点计算确定，因此
            不再传入该参数；
        :param data_augmentation: 控制了self.aug_scale参数是否为0，若data_augmentation为true，则数据会通过一些几何变换操作
            （平移、缩放等）增广

        + invalid_pcd_step_pth 最初设置的原因是，模型输入pcd_full + pcd_retain时，因为偶尔存在pcd retain的采样数量太少，无法提取特征。
          因为目前模型输入pcd_full + pcd_prev，该问题不存在了；
          invalid_pcd_step_pth 目前被 valid_pcd_pth取代；

        + valid_pcd_pth 支持两种模式:
            第一种是存储cad_name，一般包含多步cad model和一少部分随机选择的单步cad model；
            第二种形式是存储cad_name + step，最新的模型训练采用该形式的valid_pcd_pth；
        """
        if invalid_solid_uid_pth is None:
            print(f'You disabled invalid_solid_uid pth, which means you to process a more complete dataset,'
                  f' so the code path will be set None.')
            super(CADDataFinal, self).__init__(
                cad_path, pcd_path, None, None, None,
                mode, is_training, start_idx, end_idx, pre_fps_pcd_pth, random_pcd_mask,
                invalid_solid_uid_pth
            )
        else:
            # used for the HNC-CAD comparison;
            super(CADDataFinal, self).__init__(
                cad_path, pcd_path, 'solid.pkl', 'profile.pkl', 'loop.pkl',
                mode, is_training, start_idx, end_idx, pre_fps_pcd_pth, random_pcd_mask,
                invalid_solid_uid_pth
            )

        assert mode != 'cond', 'cond mode is not supported anymore.'
        data_slicing_token = invalid_pcd_step_pth is None or valid_pcd_pth is None
        assert data_slicing_token, "invalid_pcd_stap_pth and valid_pcd_pth cannot be both assigned a file pth."

        invalid_pcd_step = 0
        if invalid_pcd_step_pth is not None:
            with open(invalid_pcd_step_pth, 'r') as f:
                temp_invalid_pcd_steps = f.readline().split(',')[:-1]
                invalid_pcd_steps = {}
                for t in temp_invalid_pcd_steps:
                    invalid_pcd_steps[t] = 1

        elif valid_pcd_pth is not None:
            valid_pcds = {}
            # 显然，obj肯定不会比ply文件少，因此可以设置这样一个条件，如果pcd file为空的话，则认为是将数据全部加载;
            with open(valid_pcd_pth, 'r') as f:
                temp_valid_pcds = f.readlines()
            for x in temp_valid_pcds:
                valid_pcds[x[:-1]] = 1

        # step到shape的映射,因为模型训练的输入是pcd_full, pcd_cur,pcd_full通过CADData加载，使用了一套 getitem index,
        #  pcd_cur使用本类加载，使用另一套getitem index，两者需要建立正确的映射关系。
        index2step = []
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
                    # 查询h5时的操作，记录invalid_pcd_fps_step.txt时的操作，训练时不会进入该情况。
                    try:
                        _ = self.pre_fps_pcd['Center/' + pcd_step][:]
                        index2step.append((pcd_step, idx))
                    except:
                        invalid_pcd_steps.append(pcd_step + ',')
                        invalid_pcd_step += 1
        self.index2step = index2step
        # with open('data/Work3_debug/invalid_pcd_fps_step.txt', 'w') as f:
        #     f.writelines(invalid_pcd_steps)

        # 保存了每一个cad extrusion的上下平面信息(主要是plane_normal信息)，在getitem的时候一并返回
        self.plane_param_pth = plane_param_pth
        if plane_param_pth is not None:
            cad_plane_data = h5py.File(plane_param_pth, 'r')
            self.plane_param = cad_plane_data['PARAM'][:]
            key = cad_plane_data['KEY'][:].astype('U12')
            self.plane_param_key = {}
            for idx, k in enumerate(key):
                self.plane_param_key[k] = idx
            cad_plane_data.close()
            del key

        # extrude parser
        self.parser = EXTparser(CAD_BIT)
        print(f'CADDataFinal = CADData + transformation + plane + merge translation + step + retain pcd.')
        print(f'CADDataFinal filtered invalid pcd step {invalid_pcd_step} and total sample number is {len(self.index2step)}')
        self.cad_path = cad_path
        if data_augmentation:
            self.aug_scale = 0.015
        else:
            self.aug_scale = 0.0


    def unify_center_translation(self, ext, mat_cen, mat_rot, mat_trn):
        """
        将center和translation合并到一起，降低预测难度。
        由于render时还需要保留extrude的一般格式，因此将center固定为(0, 0)，
        也就是说，translation在不同step时会有不同的变化；
        """
        # 思路：将center看作是一个4x1的向量和sketch坐标中心点相加，这样center也可以看作
        #   是经rotation matrix处理的结果，将处理后的向量表达成需要translation的矩阵
        # NOTE: 由于quantize中使用了np.clip，导致一些
        negative_zero = np.array([[31. * 2 / 63 - 1]], dtype=np.float32)
        if ext[0] == 33 and ext[1] == 33:
            pass
        else:
            new_center = np.zeros([2], dtype=np.float32)
            new_translation = mat_cen[:, -1][:, np.newaxis] - negative_zero
            new_translation[2, 0] = 0.
            new_translation = mat_rot @ new_translation
            new_translation = new_translation.squeeze(1) + mat_trn[:, -1]
            token_translation = self.quantize(new_translation[:-1])
            ext[0: 2] = self.quantize(new_center) + EXT_PAD
            ext[5: 8] = token_translation + EXT_PAD
        return ext
        # 考虑到训练数据中基于extrude orientation的extrude 参数的bias（extrude height 和 translation），对这两个参数进行
        # 增广。为了更加彻底地去除bias，应该进行根本的增广。首先将extrude height中的(33, XXX)修改掉，去掉其中的33,
        # 注意对应的translation也要进行修改。之后再沿着extrude orientation平移几何输入和对应的translation值。
        # 注意增广后地数据依然不能超过(0 -- 63) + EXT_PAD
        # NOTE: 我认为这个没有必要，让一侧保持 31挺好的，这个bias显著降低了重建的难度；
        # p = np.random.rand(1) * int(self.is_training)
        # ext_height = np.copy(ext[3:5] - EXT_PAD)
        # if ext_height[0] != 31 and ext_height[1] != 31:
        #     return ext
        # if 0 <= p < 0.5:
        #     return ext
        # else:
        #     # 第一种增广:确定ext_height的变化范围,如果ext_height[0] == 31，应该将extrude_height往下移；如果ext_height[1] == 31，
        #     #  将extrude_height往上移
        #     if ext_height[0] == 31:
        #         aug = np.random.randint(-10, 0, size=1)
        #     if ext_height[1] == 31:
        #         aug = np.random.randint(0, 10, size=1)
        #     aug_coord = -1 * aug * 2. / 63 # 怀疑是quantize的时候的精度问题，给每一个aug_coord多加一点
        #     new_translation = mat_cen[:, -1][:, np.newaxis] - negative_zero
        #     new_translation[2, 0] = aug_coord
        #     new_translation = mat_rot @ new_translation
        #     new_translation = new_translation.squeeze(1) + mat_trn[:, -1]
        #     token_translation = self.quantize(new_translation[:-1])
        #     ext[5: 8] = token_translation + EXT_PAD
        #     ext[3: 5] += aug
        #     return ext_P


    def transformation_matrix(self, rotations, translations, scales, centers):
        assert len(rotations) == len(translations), \
            "transformation matrix is not the same"
        num_se = len(rotations)

        row_pad = np.array([0, 0, 0, 1], dtype='float32')
        col_pad = np.zeros([3, 1], dtype='float32')
        row_pad_1 = np.eye(3, dtype='float32')
        mat_pad = np.zeros([1, 4, 4], dtype='float32')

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


    def quantize(self, data, n_bits=CAD_BIT, min_range=-1.0, max_range=1.0):
        """Convert vertices in [-1., 1.] to discrete values in [0, n_bits**2 - 1]."""
        range_quantize = 2 ** n_bits - 1
        data_quantize = (data - min_range) * range_quantize / (max_range - min_range)
        # data_quantize = np.around(data_quantize)
        data_quantize = np.clip(data_quantize, a_min=0, a_max=range_quantize)  # clip values
        return data_quantize.astype('int32')


    def pad_center_normal(self, normals, centers):
        num_total = MAX_BOX * 2
        assert normals.shape[0] == centers.shape[0], "normals and centers have no same size."
        pad_num = num_total - normals.shape[0]
        padding_mask = np.array([0] * normals.shape[0] + [1] * pad_num)

        padding = np.zeros([pad_num, 3], dtype=np.float32)
        normals = np.concatenate([normals, padding], axis=0)
        centers = np.concatenate([centers, padding], axis=0).astype(int)
        return centers, normals, padding_mask


    def __len__(self):
        return len(self.index2step)


    def __getitem__(self, index):
        step = self.index2step[index]
        str_pcd_step, pcd_index = step
        pcd_step = int(str_pcd_step[-3:])
        data_item = super().__getitem__(pcd_index)
        pixels, coords, sketch_mask, pixels_aug, coords_aug, \
        exts, ext_mask, code, code_mask, pcd_full, placeholder = data_item

        # some point cloud related parameters
        vec_data = self.data[pcd_index]
        num_token = vec_data['num_se']
        pcd_full_step = '000' + str(num_token - 1)
        pcd_full_name = vec_data['pcd_name'] + '/' + pcd_full_step[-3:]
        pcd_current_name = vec_data['pcd_name'] + '/' + str_pcd_step[-3:]

        # step0, parse extrude tokens
        se_datas = self.parser.perform(exts)
        rotations, translations, scales, centers, evs = [], [], [], [], []
        for se_data in se_datas:
            extrude_param = se_data['extrude']
            rotation = extrude_param['R']  # 9
            translation = extrude_param['T']  # 3
            scale = extrude_param['S']
            if scale == 0.0:    scale = 1e-6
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
        # + 根据是否使用self.pre_fps_pcd来看，pcd_retain有两个含义。
        #   含义1: self.pre_fps_pcd为空时，pcd_retain表示 previous pcd，是目前论文中pipeline所需要的输入
        #   含义2: self.pre_fps_pcd不为空时,pcd_retain表示 retained pcd，是pcd_final 减去 previous pcd，是历史版本
        # 的尝试
        if pcd_step == 0:
            if self.pre_fps_pcd is None:
                pcd_retain = np.zeros_like(pcd_full)  # 第0步啥也没有，第1步调用第0步的结果
            else:
                pcd_retain = pcd_full
        else:
            if self.pre_fps_pcd is None:
                # NOTE: 使用pcd_path的数据集，数据按照CAD shape的构建步骤顺序存储，因此调用当前step的prev step;
                str_prev_step = '000' + str(pcd_step - 1)
                pcd_prev_name = vec_data['pcd_name'] + '_' + str_prev_step[-3:]
                value = self.pcd_data[pcd_prev_name]
                pcd_retain = self.pcd[value, ...]
                # str_prev_step = '000' + str(pcd_step - 1)
                # pcd_prev_name = vec_data['pcd_name'] + '/' + str_prev_step[-3:]
                # pcd_retain = self.pcd_data[pcd_prev_name][:]
            else:
                # NOTE: 调用当前step的retain pcd
                key = pcd_current_name.replace('/', '_')
                value = self.pre_fps_pcd[key]
                center, neighbor = self.pre_fps_pcd_center[value, ...], \
                                    self.pre_fps_pcd_nei[value, ...]
                # center, neighbor = self.pre_fps_pcd['Center/' + pcd_current_name][:], \
                #                    self.pre_fps_pcd['Neighbor/' + pcd_current_name][:]
                center = center[:, np.newaxis, :]
                if self.random_pcd_mask > 0:
                    picked = np.random.choice(center.shape[0], size=self.random_pcd_mask, replace=False)
                    center, neighbor = center[picked], neighbor[picked]
                pcd_retain = np.concatenate([center, neighbor], axis=1).astype(np.float32)

        # step5, load plane normals
        if self.plane_param_pth == WHOLE_CAD_PLANE_PATH:
            key = pcd_full_name.replace('/', '_')
            value = self.plane_param_key[key]
            plane_param = self.plane_param[value]
            normals = plane_param[:num_token * 2, 0, ...].copy()  # num_token*2,4
            centers = plane_param[:num_token * 2, 1, ...].copy()  # num_token*2,4

            # augmentation
            centers = self.quantize(centers) + EXT_PAD
            centers = centers + np.random.randint(-AUG_RANGE, AUG_RANGE, centers.shape)
            centers = np.clip(centers, 0, 2 ** CAD_BIT - 1)
            normals = normals + 0.02 * np.random.randn(*normals.shape).astype(np.float32)
            centers_full, normals_full, nc_mask = self.pad_center_normal(normals[:, :3], centers[:, :3])
            # get by step
            cur_normal, cur_center, nc_mask = normals_full[pcd_step * 2: (pcd_step + 1) * 2], \
                                              centers_full[pcd_step * 2: (pcd_step + 1) * 2], \
                                              nc_mask[pcd_step * 2: (pcd_step + 1) * 2]

        elif self.plane_param_pth is None:
            # normals_full用inv_rot和 (0,0,1)乘一下就得到了，适用于plane_param_pth不好获取的情况
            z_normal = np.array([[0], [0], [1], [0]]).astype(np.float32)
            normals_full = mat_rots[pcd_step] @ z_normal
            normals_full = normals_full.repeat(2 * MAX_BOX, axis=1).transpose((1, 0))
            normals_full = normals_full[:, :3]

            center_1 = np.array([[0], [0], [evs[pcd_step][0]], [1]])
            center_2 = np.array([[0], [0], [evs[pcd_step][1]], [1]])

            center_1 = mat_scls[pcd_step] @ center_1
            center_1 = mat_cens[pcd_step] @ center_1
            center_1 = mat_rots[pcd_step] @ center_1
            center_1 = mat_trns[pcd_step] @ center_1
            center_2 = mat_scls[pcd_step] @ center_2
            center_2 = mat_cens[pcd_step] @ center_2
            center_2 = mat_rots[pcd_step] @ center_2
            center_2 = mat_trns[pcd_step] @ center_2

            centers_full = np.concatenate([center_1, center_2], axis=1).transpose((1, 0))[:, :3]
            centers_full = centers_full[np.newaxis, :, :].repeat(MAX_BOX, axis=0)
            centers_full = centers_full.reshape((-1, 3))
            cur_normal, cur_center = normals_full[pcd_step * 2: (pcd_step + 1) * 2], \
                                     centers_full[pcd_step * 2: (pcd_step + 1) * 2]

        else:
            raise NotImplementedError

        # step6, one-hot for step number, just a placeholder now
        step_one_hot = np.zeros(MAX_BOX, dtype=np.float32)
        step_one_hot[0] = 1  # step_one_hot[pcd_step] = 1

        if self.mode == 'single':
            return prev_p, prev_c, prev_p_mask, prev_e, prev_e_mask, \
                   cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
                   pcd_full, pcd_retain, inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, \
                   cur_normal, cur_center, step_one_hot, pcd_current_name

        elif self.mode == 'uncond':

            return prev_p, prev_c, prev_p_mask, prev_e, prev_e_mask, \
                   cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
                   pcd_full, pcd_retain, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
                   normals_full, centers_full, step_one_hot, pcd_current_name

        elif self.mode == 'NLL_test_HNC':
            # 专门为了 HNC-CAD 测试NLL时加入的代码，不返回re_exts中的内容，而是返回exts中的内容
            cur_e = exts[pcd_step]
            if pcd_step == 0:
                prev_e = single_placeholder
            else:
                prev_e = np.hstack(exts[:pcd_step])
            cur_e, cur_e_mask = self.pad_ext(cur_e, total_len=EXT_SEQ + 1)
            prev_e, prev_e_mask = self.pad_ext(prev_e)
            return prev_p, prev_c, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain, inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, \
            cur_normal, cur_center, step_one_hot, pcd_current_name



class CADDataFinal_Sketch(CADDataFinal):
    # 为了方便继承，保留solid_path, profile_path, loop_path参数
    def __init__(
        self, cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
        invalid_pcd_step_pth='data/Work3_debug/invalid_pcd_retain_fps_train.txt',
        valid_pcd_pth=None, data_augmentation=False
    ):
        super().__init__(
            cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth, mode, is_training,
            start_idx, end_idx, random_pcd_mask,
            invalid_solid_uid_pth, invalid_pcd_step_pth, valid_pcd_pth, data_augmentation
        )
        print(f'CADDataFinal_Sketch = CADDataFinal + sketch outer loop sequence.')

    def __getitem__(self, index):
        data_item = super().__getitem__(index)
        if 'single' in self.mode:
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_retain, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
            cur_normal, cur_center, step_one_hot, pcd_current_name = data_item

            step = self.index2step[index]
            str_pcd_step, pcd_index = step
            pcd_step = int(str_pcd_step[-3:])

            len_cur_p = np.sum((~cur_p_mask).astype(int))
            if len_cur_p <= MAX_SKETCH:  # pcd_step == 0 and
                # 为了做好单步数据，第0步不进行outer loop数据的构造
                # 在sketch中不再使用step向量，如果长度小于MAX_EXT，统统返回完整版本的sketch
                return data_item

            else:
                # 对cur_p以face为单位分隔
                face_xys = []
                face_splits = np.where(cur_p == 2)[0] + 1
                if face_splits.shape[0] == 1:
                    loop_splits = np.where(cur_p == 3)[0] + 1
                    loop_p = np.split(cur_p, loop_splits)[0]
                    loop_p_aug = np.split(cur_p_aug, loop_splits)[0]
                    loop_c = np.split(cur_c, loop_splits)[0]
                    loop_c_aug = np.split(cur_c_aug, loop_splits)[0]

                    loop_ps = [loop_p, np.array([2, 1, 0])]
                    loop_cs = [loop_c, np.array([[2, 2], [1, 1], [0, 0]])]
                    loop_p_augs = [loop_p_aug, np.array([2, 1, 0])]
                    loop_c_augs = [loop_c_aug, np.array([[2, 2], [1, 1], [0, 0]])]

                else:
                    faces_c = np.split(cur_c, face_splits, axis=0)[:-1]
                    faces_c_aug = np.split(cur_c_aug, face_splits, axis=0)[:-1]
                    faces_p = np.split(cur_p, face_splits, axis=0)[:-1]
                    faces_p_aug = np.split(cur_p_aug, face_splits, axis=0)[:-1]

                    for face_idx, face_c in enumerate(faces_c):
                        xy_filter = face_c[:, 0] > 4
                        face_xy = face_c[xy_filter, :]
                        minx, maxx, miny, maxy = np.min(face_xy[:, 0]), np.max(face_xy[:, 0]), \
                                                np.min(face_xy[:, 1]), np.max(face_xy[:, 1])
                        face_xys.append((minx, miny, maxx, maxy))

                    # TODO:构建face_xys中的bbox关系,用暴力方法，时间复杂度 o(n^2)
                    face_outer = np.zeros([len(face_xys), 2])
                    for i, face_xy_i in enumerate(face_xys):
                        contain, contained = face_outer[i, 0], face_outer[i, 1]  # 分别表示包含某个bbox,被某个bbox包含
                        if contained != 0:  continue
                        for j, face_xy_j in enumerate(face_xys):
                            min_ix, min_iy, max_ix, max_iy = face_xy_i
                            min_jx, min_jy, max_jx, max_jy = face_xy_j
                            if i == j: continue
                            else:
                                # 判断是否相交，通过计算
                                inter_minx = min_ix if min_ix > min_jx else min_jx
                                inter_miny = min_iy if min_iy > min_jy else min_jy
                                inter_maxx = max_ix if max_ix < max_jx else max_jx
                                inter_maxy = max_iy if max_iy < max_jy else max_jy
                                if inter_minx >= inter_maxx or inter_miny >= inter_maxy:
                                    continue  # 不相交

                                union_minx = min_jx if min_ix > min_jx else min_ix
                                union_miny = min_jy if min_iy > min_jy else min_iy
                                union_maxx = max_jx if max_ix < max_jx else max_ix
                                union_maxy = max_jy if max_iy < max_jy else max_iy
                                # 判断是否存在重叠，若重叠，则外围坐标和某一个矩形的坐标完全重合
                                if union_minx - min_ix == 0 and union_miny - min_iy == 0 and \
                                    union_maxx - max_ix == 0 and union_maxy - max_iy == 0:
                                    face_outer[i, 0] = 1
                                    face_outer[j, 1] = 1
                                if union_minx - min_jx == 0 and union_miny - min_jy == 0 and \
                                    union_maxx - max_jx == 0 and union_maxy - max_jy == 0:
                                    face_outer[j, 0] = 1
                                    face_outer[i, 1] = 1

                    contained_s = np.where(face_outer[:, 1] == 0, True, False)
                    retained_face_idxs = np.arange(len(face_xys))[contained_s]
                    loop_ps, loop_p_augs, loop_cs, loop_c_augs = [], [], [], []
                    for face_idx in retained_face_idxs:
                        face_p, face_p_aug, face_c, face_c_aug = faces_p[face_idx], \
                                                                 faces_p_aug[face_idx], \
                                                                 faces_c[face_idx], \
                                                                 faces_c_aug[face_idx]
                        loop_splits = np.where(face_p == 3)[0] + 1
                        loop_p = np.split(face_p, loop_splits)[0]
                        loop_p_aug = np.split(face_p_aug, loop_splits)[0]
                        loop_c = np.split(face_c, loop_splits)[0]
                        loop_c_aug = np.split(face_c_aug, loop_splits)[0]

                        loop_ps.extend([loop_p, np.array([2])])
                        loop_cs.extend([loop_c, np.array([[2, 2]])])
                        loop_p_augs.extend([loop_p_aug, np.array([2])])
                        loop_c_augs.extend([loop_c_aug, np.array([[2, 2]])])

                    loop_ps.append(np.array([1, 0]))
                    loop_cs.append(np.array([[1, 1], [0, 0]]))
                    loop_p_augs.append(np.array([1, 0]))
                    loop_c_augs.append(np.array([[1, 1], [0, 0]]))

                cur_p_ret, cur_p_aug_ret, cur_c_ret, cur_c_aug_ret = np.hstack(loop_ps), \
                                                                np.hstack(loop_p_augs), \
                                                                np.vstack(loop_cs), \
                                                                np.vstack(loop_c_augs)
                cur_p_ret, cur_p_ret_mask = self.pad_pixel(cur_p_ret)
                cur_p_aug_ret, _ = self.pad_pixel(cur_p_aug_ret)
                cur_c_ret = self.pad_coord(cur_c_ret)
                cur_c_aug_ret = self.pad_coord(cur_c_aug_ret)

                return prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
                    cur_p_ret, cur_p_aug_ret, cur_c_ret, cur_c_aug_ret, cur_p_ret_mask, \
                    cur_e, cur_e_mask, \
                    pcd_full, pcd_retain, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
                    cur_normal, cur_center, step_one_hot, pcd_current_name

        else:
            return data_item



class CADTestDataFinal(CADDataFinal):
    # TODO: 为了快速调用，利用CAD_PCD_PATH等参数，需要重新实现类逻辑，建议后续代码使用dataset_final_pcd_stage1_cross.py中的
    #   CADTestDataFinal_Stage1Cross; 为了适配早期代码不得不使用本类的，等待之后空闲再添加
    def __init__(self, cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=False):
        # 完全继承CADDataFinal,没有任何改变；
        super().__init__(
            cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
            mode, is_training, start_idx, end_idx, random_pcd_mask
        )
        assert mode in ['uncond', 'single', 'single_debug'], \
            "uncond means load data in evaluation mode (with help), " \
            "single means load data step by step," \
            "single_debug means debug model, to indicate the saved model is for debug performance."



class CADRETAIN_LABEL_DATA(CADDataFinal):
    CHAMFER_DIST_THRES = 2e-4
    NUM_G = 32
    # 为了生成retain label而实现的数据集;
    def __getitem__(self, index):
        # 将pcd_full和pcd_prev之间的距离操作改成用tensor，看看速度会不会变快一点
        data_item = super().__getitem__(index)
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
        normals_by_mode, _, step_one_hot, pcd_current_name = data_item
        if pcd_current_name[-3:] == '000':
            return prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
                cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
                pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
                normals_by_mode, _, step_one_hot, pcd_current_name.replace('/', '_'), np.array([1])
        else:
            return prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
                cur_p, cur_p_aug, coords, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
                pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
                normals_by_mode, _, step_one_hot, pcd_current_name.replace('/', '_'), np.array([0])



# if __name__ == "__main__":
#     from data_transform.data_stl2pc_h5 import write_ply
#     from tqdm import tqdm
#
#     dataset = CADDataFinal(
#         C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, mode='single',
#         is_training=False, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
#         invalid_solid_uid_pth=None, invalid_pcd_step_pth=None, valid_pcd_pth=C_DEEPCAD_CAD_PCD_PATH_1
#     )  # 观察使用CAD_PRE_FPS是否有问题  'data/Point2Cyl_DeepCADSplit/test.txt'
#     dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=128, num_workers=8, drop_last=False)
#
#     valid_pcd_step_name = []
#     for idx, data in tqdm(enumerate(dataloader)):
#         # if idx > 100: break
#         prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
#         cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
#         pcd_full, pcd_retain_, inv_rot, inv_trn, inv_cen, inv_scl, \
#         cur_normal, cur_center, step, pcd_name = data
#
#         # NOTE: 辅助完成data_transform/data_stl2pc_h5.py的Work3，对第三部分的_valid_multi_step.txt中的数据做一个筛选，
#         #  只保留这些数据中union operation的步骤；
#         #  这个文件的目的是做一个尝试，看看是否只有union operation的数据也足够训练出来一个比较不错的extrude dec和 sketch dec；
#         #  如果不可以，那么需要考虑别的路子了；
#         union_op_mask = cur_e[:, 9] == 3
#         sample_idx = torch.arange(0, cur_e.shape[0], 1)
#         union_op_idx = sample_idx[union_op_mask].numpy().tolist()
#         union_op_pcd_step_name = np.array(pcd_name)[union_op_idx].tolist()
#         valid_pcd_step_name.extend(union_op_pcd_step_name)
#
#     with open(C_DEEPCAD_CAD_PCD_PATH_1.replace('_multi', '_unionop'), 'w') as f:
#         for k in valid_pcd_step_name:
#             f.write(k + '\n')


if __name__ == "__main__":
    from data_transform.data_stl2pc_h5 import write_ply
    from tqdm import tqdm
    from ps_cad.Inference_Utils.pcd_feat_mask import ChangeExtBoolean_1
    dataset = CADDataFinal(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None, mode='single',
        is_training=False, start_idx=-10000, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth=None, invalid_pcd_step_pth=None, valid_pcd_pth=C_DEEPCAD_CAD_PCD_PATH_1
    )  # 观察使用CAD_PRE_FPS是否有问题  'data/Point2Cyl_DeepCADSplit/test.txt'
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0, drop_last=False)
    parser = CADparser(CAD_BIT)

    valid_pcd_step_name = []
    for idx, data in tqdm(enumerate(dataloader)):
        if idx == 10:
            print()
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_retain_, inv_rot, inv_trn, inv_cen, inv_scl, \
        cur_normal, cur_center, step, pcd_name = data
        inv_rot = inv_rot.to(torch.float32)
        data_uid = pcd_name[0].replace('/', '_')
        splits = torch.split(pcd_full, [1, 32], dim=2)
        center_, neighborhood_ = splits[0], splits[1]
        neighborhood_ = neighborhood_ + center_

        # original pcd visualization
        save_folder = 'result_debug/input_vis/{}'.format(data_uid[:-3])
        os.makedirs(save_folder, exist_ok=True)
        nei_ = neighborhood_.view(1, -1, 3).cpu().numpy()
        write_ply(nei_[0], save_folder + '/' + data_uid + 'no_aug.ply')

        # augmentation ext sequence visualization
        cur_e = cur_e[0].cpu().numpy()
        cur_c = cur_c[0].cpu().numpy()
        sample_ext = ChangeExtBoolean_1(cur_e)
        cad_obj = parser.perform(cur_c, sample_ext)
        ext_param_pth = data_uid[:-3] + '_{}_extrude_param_aug.obj'.format(idx)
        write_obj_sample(save_folder, cad_obj, ext_param_pth)
        _, ext_output_path = render_to_stl(
            save_folder, mode='custom', save_file_suffix='_extrude_aug.stl',
            objs=[os.path.join(save_folder, ext_param_pth)]
        )
        # NOTE: sketch transformation evaluation
        # pcd_pad = torch.ones(
        #     [*neighborhood_.shape[:-1], 1],
        #     dtype=torch.float32, device=neighborhood_.device)
        #
        # nei_ = torch.cat([neighborhood_, pcd_pad], dim=-1).unsqueeze(-1) # bgn41
        # nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_trn, nei_)
        # nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_rot, nei_)
        #
        # nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_cen, nei_)
        # nei_ = torch.einsum('bxy,bmnyz->bmnxz', inv_scl, nei_)
        # nei_ = nei_.squeeze(-1)[..., :3].contiguous() # bgn3
        # nei_ = nei_.view(1, -1, 3).cpu().numpy()
        #
        # anchor_pt = np.array([[-1, -1, 0], [-1, 1, 0], [1, -1, 0], [1, 1, 0]], dtype=np.float32)
        # nei_ = np.concatenate([nei_[0], anchor_pt], axis=0)
        # write_ply(nei_, 'result_further/debug_stage1/' + data_uid + '_transform.ply')

    # NOTE: compare Point2cyl split with ours data
    # with open('data/Point2Cyl_DeepCADSplit/test.txt', 'r') as f:
    #     temp_valid_pcds = f.readlines()
    #     valid_pcds = [x[:-1] for x in temp_valid_pcds]
    #
    # point2Cyl_included = {}
    # for stp in dataset.index2step:
    #     pcd_step, idx = stp
    #     pcd_name = pcd_step[:8]
    #     if not point2Cyl_included.__contains__(pcd_name):
    #         point2Cyl_included[pcd_name] = 1
    #
    # included = list(point2Cyl_included.keys())
    # not_included = list(set(valid_pcds).difference(set(included)))
    # print()



