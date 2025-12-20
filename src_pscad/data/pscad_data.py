import glob
import os
import torch
import numpy as np
import h5py
import trimesh

from trimesh.sample import sample_surface
from src_pscad.data.config import *
from src_pscad.data.base import BaseDataset
from src_pscad.data.data_utils import CADparser, write_obj_sample, dequantize, EXTparser, change_extrude_boolean



class PSCADBaseDataset(BaseDataset):
    """PS-CAD使用的训练数据集基类"""
    def __init__(
        self, cad_path, pcd_path, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        mode='single', valid_pcd_pth=None, data_augmentation=False
    ):
        # valid_pcd_pth='data/Point2Cyl_DeepCADSplit/train.txt'
        """
        :param cad_path:
        :param pcd_path:
        :param start_idx:
        :param end_idx:
        :param random_pcd_mask: 控制从加载的点云中random pick 的pcd cluster数量
        ===========Above same with the FATHER class BaseDataset=============

        :param mode: 决定数据的调用方式，若为uncond，则一次性调用一个CAD model的完整序列；
            若为single，则一次性调用一个CAD model的单步序列；
            若为single_debug，则只加载序列步骤数为1的CAD model
        :param valid_pcd_pth: 我们设置了valid_pcd_pth; 这允许我们自由控制使用哪些数据训练，
            valid_pcd_pth是从可以成功采样pcd的CAD model名称列表中筛选的，
        :param data_augmentation: 控制了self.aug_scale参数是否为0，若data_augmentation为true，
            则数据会通过一些几何变换操作（平移、缩放等）增广

        + valid_pcd_pth 形式是 cad_name + step
        """
        super(PSCADBaseDataset, self).__init__(
            cad_path, pcd_path,  start_idx, end_idx, random_pcd_mask,
        )

        # solid和solid step之间的映射,因为模型训练的输入是pcd_full, pcd_ref, 
        #   pcd_full通过BaseDataset加载，pcd_ref使用本类加载，使用的__getitem__ 应采用不同的index，
        #   因此需要建立正确的映射关系。
        valid_pcds = {}
        if valid_pcd_pth is not None:
            print(f'PSCADBaseDataset receive training data list.')
            with open(valid_pcd_pth, 'r') as f:
                temp_valid_pcds = f.readlines()
            for x in temp_valid_pcds:
                valid_pcds[x[:-1]] = 1
        else:
            print(f'PSCADBaseDataset did not receive training data list. Will be used for other purposes.')

        index_solid2step = []
        for idx, data_item in enumerate(self.data):
            num_se = data_item['num_se']
            pcd_name = data_item['pcd_name']  # cad solid name, e.g. 00000007
            for i in range(num_se):
                step = '000' + str(i)
                pcd_step = pcd_name + '/' + step[-3:]
                if valid_pcd_pth is not None:
                    if valid_pcds.__contains__(pcd_step):
                        index_solid2step.append((pcd_step, idx))
                else:
                    index_solid2step.append((pcd_step, idx))
        self.index_solid2step = index_solid2step

        # extrude parser
        self.parser = EXTparser(CAD_BIT)
        self.cad_path = cad_path
        self.mode = mode
        print(f'PSCADBaseDataset load single step data {len(self.index_solid2step)}')
        if data_augmentation:
            self.aug_scale = 0.015
            self.pcd_aug = 0.0025
        else:
            self.aug_scale = 0.0
            self.pcd_aug = 0.0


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


    def transformation_matrix(self, rotations, translations, scales, centers):
        assert len(rotations) == len(translations),  "transformation matrix is not the same"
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
        return len(self.index_solid2step)


    def __getitem__(self, index):
        # 调用父类, 获得pcd_full, CAD command
        step = self.index_solid2step[index]
        str_pcd_step, pcd_index = step
        pcd_step = int(str_pcd_step[-3:])
        data_item = super().__getitem__(pcd_index)
        pixels, coords, sketch_mask, pixels_aug, coords_aug, \
        exts, ext_mask, pcd_full, placeholder = data_item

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
        inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, mat_rot = \
            inv_mat_rots[pcd_step], inv_mat_trns[pcd_step], \
            inv_mat_cens[pcd_step], inv_mat_scls[pcd_step], \
            mat_rots[pcd_step]  # shape = 4,4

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
        #   的尝试
        if pcd_step == 0:
            pcd_prev = np.zeros_like(pcd_full)
        else:
            # NOTE: 使用pcd_path的数据集，数据按照CAD shape的构建步骤顺序存储，因此调用当前step的prev step;
            str_prev_step = '000' + str(pcd_step - 1)
            pcd_prev_name = vec_data['pcd_name'] + '_' + str_prev_step[-3:]
            value = self.pcd_data[pcd_prev_name]
            pcd_prev = self.pcd[value, ...]

        # step5, calculate plane prompt normals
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

        # step6, one-hot for step number, just a placeholder now
        step_one_hot = np.zeros(MAX_BOX, dtype=np.float32)
        step_one_hot[0] = 1  # step_one_hot[pcd_step] = 1

        if self.mode == 'single':
            return prev_p, prev_c, prev_p_mask, prev_e, prev_e_mask, \
                   cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
                   pcd_full, pcd_prev, inv_mat_rot, inv_mat_trn, inv_mat_cen, inv_mat_scl, \
                   cur_normal, cur_center, step_one_hot, pcd_current_name

        elif self.mode == 'uncond':
            raise NotImplementedError



class PSCADSketchBaseDataset(PSCADBaseDataset):
    """为了在sketch decoder训练时提供比较合理的数据，实现了该类"""
    def __init__(
        self, cad_path, pcd_path, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        mode='single', valid_pcd_pth=None, data_augmentation=False
    ):
        super().__init__(
            cad_path, pcd_path, start_idx, end_idx, random_pcd_mask, mode,
            valid_pcd_pth, data_augmentation
        )
        print(f'PSCADSketchBaseDataset = PSCADBaseDataset + sketch outer loop.')

    def __getitem__(self, index):
        data_item = super().__getitem__(index)
        if 'single' in self.mode:
            prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
            cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
            pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
            cur_normal, cur_center, step_one_hot, pcd_current_name = data_item

            step = self.index_solid2step[index]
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
                    pcd_full, pcd_prev, inv_mat_rots, inv_mat_trns, inv_mat_cens, inv_mat_scls, \
                    cur_normal, cur_center, step_one_hot, pcd_current_name

        else:
            return data_item



class PointCloudReferenceLabel(PSCADBaseDataset):
    # 为了获取point cloud reference的label而实现的数据集;
    CHAMFER_DIST_THRES = 2e-4
    NUM_G = 32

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




if __name__ == "__main__":
    from ps_cad.Inference_Utils import render_to_stl
    from data_transform.data_stl2pc_h5 import write_ply
    from tqdm import tqdm
    from ps_cad.Inference_Utils.pcd_feat_mask import ChangeExtBoolean_1


    dataset = PSCADBaseDataset(
        CAD_CMD_PATH, CAD_PCD_PATH, start_idx=-10000, end_idx=-1, random_pcd_mask=MAX_PCD,
        valid_pcd_pth=None, data_augmentation=False
    )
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




