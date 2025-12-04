import h5py
import numpy as np

def convert_item2chunk(load_h5_pth, save_h5_pth):
    # 除了gt_plane_pc_cad_3_train.h5, 目前我的h5文件有三级目录，分别是Center(Normal, Plane, ...)/pcd_name/pcd_step
    # ransac数据，不同的平面之间利用-2进行划分，所有数据用np.float16处理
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
                    # if load_h5_name == 'ransac_pcd_retain_fps_train.h5':
                    #     if len(data.shape) == 1:  # 没有检测到平面的shape
                    #         continue
                    #     datas.append(data)
                    #     data_shape = data.shape
                    #     datas.append(np.ones([1, *data_shape[1:]]) * -2)
                    # else:
                    datas.append(data[np.newaxis, ...])
                    data_names.append(key_sec + '_' + key_third)

            data_arr = np.vstack(datas).astype(np.float16)
            data_name_arr = np.hstack(data_names).astype('S12')
            fp.create_dataset(key, data=data_arr, chunks=True)
            if idx == 0:
                fp.create_dataset(name='KEY', data=data_name_arr)
            datas, data_names = [], []
    load_h5.close()


def conver_item2chunk_ransac_plane(load_h5_pth, save_h5_pth):
    load_h5 = h5py.File(load_h5_pth, 'r')
    load_h5_name = load_h5_pth.split('/')[-1]
    centers, normals = [], []
    data_names = []
    with h5py.File(save_h5_pth, 'w') as fp:
        for key_sec in load_h5['Center'].keys():
            for key_third in load_h5['Center' + '/' + key_sec].keys():
                key_data = 'Center' + '/' + key_sec + '/' + key_third
                normal_data = 'Normal' + '/' + key_sec + '/' + key_third
                center = load_h5[key_data][:]
                normal = load_h5[normal_data][:]
                if len(center.shape) == 1:  # 没有检测到平面的shape
                    continue
                centers.append(center)
                centers.append(np.ones([1, *center.shape[1:]]) * -2)
                normals.append(normal)
                normals.append(np.ones([1, *normal.shape[1:]]) * -2)

                data_names.append(key_sec + '_' + key_third)

        cen_arr = np.vstack(centers).astype(np.float16)
        normal_arr = np.vstack(normals).astype(np.float16)
        data_name_arr = np.hstack(data_names).astype('S12')
        fp.create_dataset('Center', data=cen_arr, chunks=True)
        fp.create_dataset('Normal', data=normal_arr, chunks=True)
        fp.create_dataset(name='KEY', data=data_name_arr)
    load_h5.close()


def convert_item2chunk_gt_plane(load_h5_pth, save_h5_pth):
    # 除了gt_plane_pc_cad_3_train.h5 pc_cad_3_train.h5 两级目录处理
    # ransac数据，不同的平面之间利用-2进行划分，所有数据用np.float16处理
    load_h5 = h5py.File(load_h5_pth, 'r')
    load_h5_name = load_h5_pth.split('/')[-1]
    normals, centers = [], []
    data_names = []
    with h5py.File(save_h5_pth, 'w') as fp:
        for key_sec in load_h5.keys():
            for key_third in load_h5[key_sec].keys():
                key_data = key_sec + '/' + key_third
                data = load_h5[key_data][:]
                # todo: padding ot the same shape and concat (step*2,2,4,1) => (10,2,4,1), (center,normal,center,normal,...)
                pad_step = 10 - data.shape[0]
                pad = np.zeros([pad_step, 2, 4, 1])
                data = np.vstack([data, pad])
                normals.append(data)
                data_names.append(key_sec + '_' + key_third)

        normal_arr = np.concatenate(normals, axis=-1).astype(np.float16).transpose((3, 0, 1, 2))
        data_name_arr = np.hstack(data_names).astype('S12')
        fp.create_dataset(name="PARAM", data=normal_arr, chunks=(1, 5, 2, 4))
        fp.create_dataset(name='KEY', data=data_name_arr)
    load_h5.close()


def convert_item2chunk_prompt(load_h5_pths, save_h5_pth):
    # 当key为label时，取对角线的结果
    with h5py.File(save_h5_pth, 'w') as fp:
        data_arrs = {}
        data_name_arrs = []
        for lidx, load_h5_pth in enumerate(load_h5_pths):
            load_h5 = h5py.File(load_h5_pth, 'r')
            datas, data_names = [], []
            for idx, key in enumerate(load_h5.keys()):
                for key_sec in load_h5[key].keys():
                    key_data = key + '/' + key_sec
                    data = load_h5[key_data][:]
                    if key == 'Label' and data.shape[0] == data.shape[1]:  # label是对角线形式的
                        data = np.diag(data, 0)[:, np.newaxis]
                    datas.append(data)
                    sep = -2 * np.ones((1, *data.shape[1:]))
                    datas.append(sep)
                    data_names.append(key_sec)
                if lidx == 0:
                    data_arrs[idx] = [key, np.vstack(datas).astype(np.float16)]
                else:
                    data_arrs[idx].append(np.vstack(datas).astype(np.float16))
                if idx == 0:
                    data_name_arrs.append(np.hstack(data_names).astype('S12'))
                datas, data_names = [], []
            load_h5.close()

        for k, v in data_arrs.items():
            save_item = np.vstack(v[1:])
            fp.create_dataset(v[0], data=save_item, chunks=True)
        data_name_arrs = np.hstack(data_name_arrs)
        fp.create_dataset(name='KEY', data=data_name_arrs)



if __name__ == "__main__":
    # NOTE: 旧版数据集 将h5file中分散的数据组织成若干个大的chunk，方便一次性的加载到内存中
    # save_h5_pth = '/data1/ybc2021/Projects/Work3/data/Work3_debug/whole_stage0_modeling.h5'
    # convert_item2chunk(load_h5_pth=save_h5_pth.replace('whole_stage0_', ''), save_h5_pth=save_h5_pth)
    # convert_item2chunk(load_h5_pth=save_h5_pth.replace('whole_', ''), save_h5_pth=save_h5_pth)
    # convert_item2chunk_gt_plane(load_h5_pth=save_h5_pth.replace('whole_', ''), save_h5_pth=save_h5_pth)
    # fp = h5py.File(save_h5_pth, 'r')
    # normal = fp['Plane_1'][:]
    # pcd = fp['Plane_2'][:]
    # key = fp['KEY'][:]
    # fp.close()
    # normal_sep, center_sep = np.where(normal[:, 0] == -2)[0], np.where(pcd[:, 0] == -2)[0]
    # noise_normal = np.split(normal, normal_sep + 1, axis=0)[:-1]
    # noise_center = np.split(pcd, center_sep + 1, axis=0)[:-1]
    # print()

    # load_h5_pths = [
    #     '/data1/ybc2021/Projects/Work3/data/Work3_debug/stage2_prompt_selection_1.h5',
    #     '/data1/ybc2021/Projects/Work3/data/Work3_debug/stage2_prompt_selection_2.h5',
    #     '/data1/ybc2021/Projects/Work3/data/Work3_debug/stage2_prompt_selection_3.h5',
    #     '/data1/ybc2021/Projects/Work3/data/Work3_debug/stage2_prompt_selection_4.h5'
    # ]
    #
    # save_h5_pth = '/data1/ybc2021/Projects/Work3/data/Work3_debug/whole_stage2_prompt_train.h5'
    # convert_item2chunk_prompt(load_h5_pths, save_h5_pth)
    # convert_item2chunk_prompt(load_h5_pth, save_h5_pth)

    # NOTE: 新版数据集
    # save_h5_pth = '/data1/ybc2021/Projects/Work3/data_complete/whole_ext_plane.h5'
    save_h5_pth = '/data1/ybc2021/Projects/Work3_new/data_complete/whole_boolean.h5'
    convert_item2chunk(load_h5_pth=save_h5_pth.replace('whole_', ''), save_h5_pth=save_h5_pth)
    # fp = h5py.File(save_h5_pth, 'r')
    # # # normal = fp['Plane_1'][:]
    # # # pcd = fp['Plane_2'][:]
    # key = fp['KEY'][:]
    # fp.close()