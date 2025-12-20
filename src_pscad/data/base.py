import torch
import numpy as np
import pickle
import random
import h5py
import sys

from src_pscad.data.config import *
from src_pscad.data.data_utils import EXTparser
from tqdm import tqdm


"""
__init__()
BaseDataset (基础类,返回CAD模型对应的执行指令、点云等) <===== CAD_OBJ2ALIGED_STEP (evaluation调用类)
    ||
PSCADBaseDataset <=== PSCADSketchBaseDataset (PSCAD训练基础类，CAD模型的执行指令，其中的单步执行指令、单步点云等)
    ||                              ||
PSCADSSRDataset    <=== PSCADSketchSSRDataset    (针对每一步数据抽取prompt，retain_label，进行augmentation)
"""


class BaseDataset(torch.utils.data.Dataset):
    """ BaseDataset,用于读取 CAD point cloud, 完整CAD command"""
    def __init__(self,
        cad_path, pcd_path, start_idx=0, end_idx=100, random_pcd_mask=MAX_PCD
    ):
        """
        :param cad_path: CAD command数据， e.g. DeepCAD_cad_cmd.pkl
        :param pcd_path: CAD point cloud 数据， e.g. DeepCAD_pcd_rps.h5
        :param start_idx: 数据起始index
        :param end_idx: 数据终止index
        :param random_pcd_mask: CAD point cloud 随机采样的等效概念，随机在读取的point cloud
            中选取point patch的数量
        """
        # Load data
        with open(cad_path, 'rb') as f:
            cad_data = pickle.load(f)

        if pcd_path is not None:
            pcd = h5py.File(pcd_path, 'r')  #
            self.pcd = pcd['PCD'][:]
            key = pcd['KEY'][:].astype('U12')
            self.pcd_data = {}
            for idx, k in enumerate(key):
                self.pcd_data[k] = idx
            pcd.close()
            del key
        else:
            self.pcd_data = None

        if random_pcd_mask == 0:
            self.random_pcd_mask = MMAX_PCD
        else:
            self.random_pcd_mask = random_pcd_mask

        # Find valid sequence data item in cad_path
        self.data = []
        print("Loading dataset...")
        if start_idx == -1 and end_idx == -1:
            cads = cad_data
        else:
            cads = cad_data[start_idx: end_idx]

        for cad in tqdm(cads):
            cad_names = cad['name'].split('/')
            solid_uid = cad_names[-1]
            num_se = len(cad['cad_ext'])
            # skip multiple SE for reconstruct_uncond_single_PT.py
            pixel_full, coord_full, ext_full = self.param2pix(cad)

            if len(ext_full) > MAX_EXT:
                # 将数据处理到 MAX_EXT 步之内
                ext_full = np.hstack([ext_full[:MAX_EXT - 1], np.array([0])])
                sketch_end = np.where(pixel_full == 1)[0]
                pixel_full = pixel_full[:sketch_end[MAX_BOX - 1] + 1]
                pixel_full = np.hstack([pixel_full, np.array([0])])
                coord_full = coord_full[:sketch_end[MAX_BOX - 1] + 1, :]
                coord_full = np.vstack([coord_full, np.array([[0, 0]])])
                num_se = MAX_BOX

            # Pad data
            if len(pixel_full) > MAX_CAD:
                continue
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

        print(f'BaseDataset Post-Filter: {len(self.data)}, Keep Ratio: {100 * len(self.data) / len(cads):.2f}%')
        print(f'BaseDataset receive CAD command path {cad_path}.')


    def param2pix_par(self, cmd_seq, param_seq, ext_seq):
        pixel_full = []
        coord_full = []
        ext_full = []

        for cmd, param, ext in zip(cmd_seq, param_seq, ext_seq):
            # Extrude
            ext_full.append(ext)
            ext_full.append(np.array([-1]))  # Add -1 for normal cad

            # Sketch
            coords = []
            pixels = []
            for cc, pp in zip(cmd, param):
                if cc == 6:  # circle
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(pp[4:6])
                    coords.append(pp[6:8])
                    coords.append(np.array([-1, -1]))
                elif cc == 5:  # arc
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(np.array([-1, -1]))
                elif cc == 4:  # line
                    coords.append(pp[0:2])
                    coords.append(np.array([-1, -1]))
                elif cc == 3:  # EoL
                    coords.append(np.array([-2, -2]))
                elif cc == 2:  # EoF
                    coords.append(np.array([-3, -3]))
                elif cc == 1:  # EoS
                    coords.append(np.array([-4, -4]))

            for xy in coords:
                if xy[0] < 0:
                    pixels.append(xy[0])
                else:
                    pixels.append(xy[1] * (2 ** CAD_BIT) + xy[0])

            pixel_full.append(pixels)
            coord_full.append(coords)

        ext_full.append(np.array([-2]))
        coord_full.append(np.array([-5, -5]))
        pixel_full += [-5]

        ext_full = np.hstack(ext_full) + EXT_PAD
        coord_full = np.vstack(coord_full) + SKETCH_PAD
        pixel_full = np.hstack(pixel_full) + SKETCH_PAD

        return pixel_full, coord_full, ext_full


    def param2pix(self, cad):
        pixel_full = []
        coord_full = []
        ext_full = []

        for cmd, param, ext in zip(cad['cad_cmd'], cad['cad_param'], cad['cad_ext']):
            # Extrude
            ext_full.append(ext)
            ext_full.append(np.array([-1]))  # Add -1 for normal cad

            # Sketch
            coords = []
            pixels = []
            for cc, pp in zip(cmd, param):
                if cc == 6:  # circle
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(pp[4:6])
                    coords.append(pp[6:8])
                    coords.append(np.array([-1, -1]))
                elif cc == 5:  # arc
                    coords.append(pp[0:2])
                    coords.append(pp[2:4])
                    coords.append(np.array([-1, -1]))
                elif cc == 4:  # line
                    coords.append(pp[0:2])
                    coords.append(np.array([-1, -1]))
                elif cc == 3:  # EoL
                    coords.append(np.array([-2, -2]))
                elif cc == 2:  # EoF
                    coords.append(np.array([-3, -3]))
                elif cc == 1:  # EoS
                    coords.append(np.array([-4, -4]))

            for xy in coords:
                if xy[0] < 0:
                    pixels.append(xy[0])
                else:
                    pixels.append(xy[1] * (2 ** CAD_BIT) + xy[0])

            pixel_full.append(pixels)
            coord_full.append(coords)

        ext_full.append(np.array([-2]))
        coord_full.append(np.array([-5, -5]))
        pixel_full += [-5]

        ext_full = np.hstack(ext_full) + EXT_PAD
        coord_full = np.vstack(coord_full) + SKETCH_PAD
        pixel_full = np.hstack(pixel_full) + SKETCH_PAD

        return pixel_full, coord_full, ext_full


    def pad_pixel(self, tokens):
        keys = np.ones(len(tokens))
        padding = np.zeros((MAX_CAD - len(tokens))).astype(int)
        seq_mask = 1 - np.concatenate([keys, padding]) == 1
        tokens = np.concatenate([tokens, padding], axis=0)
        return tokens, seq_mask


    def pad_coord(self, tokens):
        padding = np.zeros((MAX_CAD - len(tokens), 2)).astype(int)
        tokens = np.concatenate([tokens, padding], axis=0)
        return tokens


    def pad_ext(self, tokens, total_len=MAX_EXT):
        keys = np.ones(len(tokens))
        padding = np.zeros((total_len - len(tokens))).astype(int)
        seq_mask = 1 - np.concatenate([keys, padding]) == 1
        tokens = np.concatenate([tokens, padding], axis=0)
        return tokens, seq_mask


    def __len__(self):
        return len(self.data)


    def __getitem__(self, index):
        vec_data = self.data[index]
        sketch_mask = vec_data['sketch_mask']  # sketch_mask是pixel对应的mask
        exts = vec_data['ext']
        ext_mask = vec_data['ext_mask']
        pixels = vec_data['pixel']  # pixel是coord展开成一维
        coords = vec_data['coord']
        cad_name = vec_data['pcd_name']

        # pixel & coord augmentation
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
        num_token = vec_data['num_se']
        pcd_full_step = '000' + str(num_token - 1)
        pcd_full_name = vec_data['pcd_name'] + '/' + pcd_full_step[-3:]

        # 获取CAD shape的完整点云 (pcd_full)
        # pcd_data中的pcd_full是last step (e.g. 5步构建的CAD shape，pcd_full是004)
        key = pcd_full_name.replace('/', '_')
        value = self.pcd_data[key]
        pcd_full = self.pcd[value, ...]

        return pixels, coords, sketch_mask, pixels_aug, coords_aug, \
            exts, ext_mask, pcd_full.astype(np.float32), cad_name



class CAD_OBJ2ALIGED_STEP(BaseDataset):
    # 用于stl数据处理的data_transform/data_aligned_obj2step.py的数据集，为了产生和sequence对齐的step文件
    def __init__(
            self, cad_path, pcd_path=None, start_idx=-1, end_idx=-1,
            random_pcd_mask=MAX_PCD
    ):
        super().__init__(
            cad_path, pcd_path, start_idx, end_idx, random_pcd_mask
        )
        self.parser = EXTparser(CAD_BIT)
        self.NUM_G = 32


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


    def __getitem__(self, index):
        vec_data = self.data[index]
        sketch_mask = vec_data['sketch_mask']  # sketch_mask是pixel对应的mask
        # code = vec_data['code']
        # code_mask = vec_data['code_mask']
        exts = vec_data['ext']
        ext_mask = vec_data['ext_mask']
        pixels = vec_data['pixel']  # pixel是coord展开成一维
        coords = vec_data['coord']

        return pixels, coords, sketch_mask, exts, ext_mask, vec_data['pcd_name']



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    dataset = BaseDataset(CAD_CMD_PATH, CAD_PCD_PATH, start_idx=-1, end_idx=-1)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0, drop_last=False)

    print('Start traversal for debugging.')
    for data in tqdm(dataloader):
        pass

