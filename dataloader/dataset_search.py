import h5py
import numpy as np
import torch.utils.data
from dataloader.dataset_final_pcd import CADDataFinal
from dataloader.dataset_final_pcd_stage1_cross import CADTestDataFinal_Stage1Cross
from dataloader.config import *


# 预测Boolean operation的数据集
class CADModelingOperationData(CADDataFinal):
    def __init__(self, cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
        mode, is_training=True, start_idx=-1, end_idx=-1, random_pcd_mask=MAX_PCD,
        invalid_solid_uid_pth='data/Work3_debug/invalid_cad_ours.txt',
        invalid_pcd_step_pth='data/Work3_debug/invalid_pcd_retain_fps_train.txt',
        valid_pcd_pth=None,
        difference_pcd_pth='data_complete/whole_difference_operation.txt',
        difference_pcd_h5_pth=None, data_augmentation=False
    ):
        """

        :param cad_path:
        :param pcd_path:
        :param plane_param_pth:
        :param pre_fps_pcd_pth:
        :param mode:
        :param is_training:
        :param start_idx:
        :param end_idx:
        :param random_pcd_mask:
        :param invalid_solid_uid_pth:
        :param invalid_pcd_step_pth:
        :param valid_pcd_pth:
        :param difference_pcd_pth: 统计数据中包含difference opeartion的条目，只用这些条目进行训练
        :param difference_pcd_h5_pth:
        :param data_augmentation:
        """

        super(CADModelingOperationData, self).__init__(
            cad_path, pcd_path, plane_param_pth, pre_fps_pcd_pth,
            mode, is_training, start_idx, end_idx, random_pcd_mask,
            invalid_solid_uid_pth, invalid_pcd_step_pth, valid_pcd_pth, data_augmentation=data_augmentation
        )

        difference_pcd_2_step_idx = []
        difference_pcds = []
        with open(difference_pcd_pth, 'r') as f:
            temp_difference_pcds = f.readline().split('/')[:-1]
            for difference_pcd in temp_difference_pcds:
                difference_pcds.append(difference_pcd[3:])

        for idx, data_item in enumerate(self.index2step):
            str_pcd_step, step_idx = data_item
            pcd_name = str_pcd_step[:8]
            if pcd_name in difference_pcds:
                difference_pcd_2_step_idx.append(idx)

        self.difference_pcd_h5_pth = None
        if difference_pcd_h5_pth is not None:
            self.difference_pcd_h5_pth = difference_pcd_h5_pth
            ext_data = h5py.File(difference_pcd_h5_pth, 'r')
            self.ext_data = ext_data['PCD_EXT'][:]
            self.modeling_op = ext_data['LABEL'][:]
            key = ext_data['KEY'][:].astype('U12')
            self.ext_key = {}
            for idx, k in enumerate(key):
                self.ext_key[k] = idx
            del key
            ext_data.close()
        self.NUM_G = 32
        self.diff_step2idx = difference_pcd_2_step_idx
        print(f'CADModelingOperationData = CADDataFinal + fiter pcd with difference operations from self.index2step.')
        print(f'CADModelingOperationData filtered valid pcd step {len(self.diff_step2idx)} from total {len(self.index2step)}')
        self.orien_aug = np.array([
            [0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0],
            [0, 1, 1], [0, -1, 1], [0, -1, 1], [0, -1, -1], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
            [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0], [1, 1, 1], [-1, -1, -1]
        ])  # 分别沿xyz轴方向的单位法向量


    def __len__(self):
        return len(self.diff_step2idx)


    def __getitem__(self, index):
        idx_in_index2step = self.diff_step2idx[index]
        data = super().__getitem__(idx_in_index2step)
        prev_p_aug, prev_c_aug, prev_p_mask, prev_e, prev_e_mask, \
        cur_p, cur_p_aug, cur_c, cur_c_aug, cur_p_mask, cur_e, cur_e_mask, \
        pcd_full, pcd_prev, inv_rot, inv_trn, inv_cen, inv_scl, \
        normals_by_mode, _, step, pcd_name = data

        if self.difference_pcd_h5_pth is not None:
            data_uid = pcd_name.replace('/', '_')
            ext_data_idx = self.ext_key[data_uid]
            pcd_ext = self.ext_data[ext_data_idx]
            mop = self.modeling_op[ext_data_idx]

            splits = np.split(pcd_ext, [1, self.NUM_G + 1], axis=1)
            center_e, neighborhood_e = splits[0], splits[1]

            # 将pcd_ext进行增广,整体沿着某个法向方向偏移
            tran_aug_scale = np.random.rand(1) * 10 - 5
            orien_pick = np.random.randint(0, self.orien_aug.shape[0], size=1)
            trans = tran_aug_scale * self.orien_aug[orien_pick] * self.aug_scale
            center_e_aug = center_e + trans

            # 整体缩放系数
            scale_aug_scale = np.random.rand(1) * 10 - 5
            scale = 1 + scale_aug_scale * self.aug_scale
            # 计算pcd的中心点，作为缩放的基准点
            neighborhood_e_aug = neighborhood_e + center_e_aug
            center_ext_ = np.mean(neighborhood_e_aug.reshape((-1, 3)), axis=0) # 3
            center_e_aug = center_ext_ * (1 - scale) + center_e_aug * scale
            neighborhood_e_aug = center_ext_ * (1 - scale) + neighborhood_e_aug
            neighborhood_e_aug = neighborhood_e_aug - center_e_aug
            pcd_ext_aug = np.concatenate([center_e_aug, neighborhood_e_aug], axis=1)

            return pcd_full, pcd_ext_aug.astype(np.float32), mop, cur_e, pcd_name
        else:
            return data



if __name__ == "__main__":
    from data_transform.data_stl2pc_h5 import write_ply
    # dataset = CADModelingOperationTestData(
    #     CAD_TRAIN_PATH, CAD_PCD_PATH, CAD_PLANE_PATH, None,
    #     'single', is_training=True, start_idx=1000, end_idx=2000,
    #     random_pcd_mask=0, difference_pcd_h5_pth='data/Work3_debug/modeling.h5'
    # )
    dataset = CADModelingOperationData(
        C_CAD_ALL_PTH, C_WHOLE_CAD_PCD_PATH, None, None,
        'single', is_training=True, start_idx=10000, end_idx=20000,
        invalid_solid_uid_pth=None, invalid_pcd_step_pth=None, valid_pcd_pth=C_DEEPCAD_CAD_PCD_PATH_1,
        random_pcd_mask=384, difference_pcd_h5_pth='data_complete/whole_boolean.h5', data_augmentation=True
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=False,
                                             pin_memory=True,
                                             batch_size=1,
                                             num_workers=0)
    sample = 0
    for idx, data in enumerate(dataloader):
        if idx > 20: break
        pcd_full_proc, pcd_ext_proc, mop_label, cur_e, pcd_name = data
        data_uid = pcd_name[0].replace('/', '_')

        pcd_full_proc = pcd_full_proc.numpy()
        pcd_full_proc = np.split(pcd_full_proc, indices_or_sections=[1, 33], axis=2)
        pcd_full_center, pcd_full_nei = pcd_full_proc[0], pcd_full_proc[1]
        pcd_full = pcd_full_nei + pcd_full_center

        pcd_ext_proc = pcd_ext_proc.numpy()
        pcd_ext_proc = np.split(pcd_ext_proc, indices_or_sections=[1, 33], axis=2)
        pcd_ext_center, pcd_ext_nei = pcd_ext_proc[0], pcd_ext_proc[1]
        pcd_ext = pcd_ext_nei + pcd_ext_center

        # label = label.numpy().astype(bool)[0]
        # pcd_retain = np.concatenate([pcd_full, pcd_prev], axis=1)[0]
        # pcd_retain = pcd_retain[label]

        # centers_by_mode = centers_by_mode.view(1, -1, 3).numpy()
        write_ply(pcd_full.reshape((-1, 3)), 'result_debug/settle_mop_data_aug/' + data_uid + '_full.ply')
        write_ply(pcd_ext.reshape((-1, 3)), 'result_debug/settle_mop_data_aug/' + data_uid + '_ext.ply')
        # write_ply(pcd_retain.reshape((-1, 3)), 'result_further/debug_stage1/' + data_uid + '_retain.ply')
        # write_ply(centers_by_mode[0], 'result_further/debug_stage1/' + data_uid + '_ext_plane.ply')

    print(sample)