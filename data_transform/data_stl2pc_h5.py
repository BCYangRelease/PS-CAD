import functools
import random

import trimesh
import os
import argparse
import numpy as np
import h5py
import open3d as o3d
import copy
import shutil

from pathlib import Path
from glob import glob
from trimesh.sample import sample_surface
from plyfile import PlyData, PlyElement
from multiprocessing import Pool
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors

NUM_FOLDERS = 100
SAMPLE_NUM = 4096
NUM_TRHEADS = 8

def read_ply(path):
    with open(path, 'rb') as f:
        plydata = PlyData.read(f)
        x = np.array(plydata['vertex']['x'])
        y = np.array(plydata['vertex']['y'])
        z = np.array(plydata['vertex']['z'])
        vertex = np.stack([x, y, z], axis=1)
    return vertex



def write_ply(points, filename, text=False):
    """ input: Nx3, write points to filename as PLY format. """
    points = [(points[i,0], points[i,1], points[i,2]) for i in range(points.shape[0])]
    vertex = np.array(points, dtype=[('x', 'f4'), ('y', 'f4'),('z', 'f4')])
    el = PlyElement.describe(vertex, 'vertex', comments=['vertices'])
    with open(filename, mode='wb') as f:
        PlyData([el], text=text).write(f)



def save_h5_align_pre_rps_v1(project_folder, postfix='*_post.stl'):
    files = glob(os.path.join(project_folder, postfix))
    if len(files) > 0:
        return_name, return_pc = [], []
        for file in files:
            compo = file.split('/')[-1].split('_')
            data_id = compo[0] + '_' + compo[1]
            mesh = trimesh.load_mesh(file)
            vertex, _ = sample_surface(mesh, count=SAMPLE_NUM * 2)

            idx = np.random.choice(vertex.shape[0], size=480, replace=False)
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



# NOTE: 该文件命名有错误，该文件的目的不是采样点云 (真正的采样点云的代码是step2ply.py)
#  目标参考__main__下方
#  2023-12-02: 最新的代码修改，把所有的点云放到一起;
if __name__ == "__main__":
    import pickle
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None, help="Input folder of the CAD obj (after normalization)")
    parser.add_argument("--h5", type=str, default=None, help="Input folder of the CAD obj (after normalization)")
    args = parser.parse_args()

    # 处理cad_obj中的文件树
    data_folder = Path(args.input)
    project_folders = []  # [data_complete/cad_ours/XXXX/XXXXYYYY]

    for idx in range(NUM_FOLDERS):
        cur_dir = data_folder / str(idx).zfill(4)
        sub_folders = os.listdir(str(cur_dir))
        project_folders += [os.path.join(cur_dir, x + '/') for x in sub_folders]

    # NOTE: Work3, 第一步，缺省
    # NOTE: Work3, 第二步，将pcd处理成h5文件，注意手动将报错的数据清洗一下l, 将train/val/tedt.pkl merge起来，(all.pkl)
    #  用于下一步操作
    project_folders = []
    for i in range(100):
        split = '000' + str(i)
        folders = os.listdir(args.input + '/' + split[-4:])
        project_folders += [os.path.join(args.input, split[-4:], folder) for folder in folders]
    worker = functools.partial(save_h5_align_pre_rps_v1, postfix='*_post.stl')  # 通过指定postfix来保存不同的数据
    convert_iter = Pool(NUM_TRHEADS).imap(worker, project_folders)
    with h5py.File(args.h5, 'w') as fp:

        all_names, all_pcds = [], []
        for msg in tqdm(convert_iter, total=len(project_folders)):
            names, pcs = msg[0], msg[1]
            if names is None:
                continue
            all_names.extend(names)
            all_pcds.extend(pcs)

        all_pcds = np.vstack(all_pcds).astype(np.float16)
        all_names = np.hstack(all_names).astype('S12')
        pcds = fp.create_dataset('PCD', data=all_pcds, chunks=(1, *all_pcds.shape[1:]))
        names = fp.create_dataset('KEY', data=all_names)

    with open('data/HNC_cad_data/model/train.pkl', 'rb') as f:
        train_cad_data = pickle.load(f)

    with open('data/HNC_cad_data/model/val.pkl', 'rb') as f:
        val_cad_data = pickle.load(f)
        train_cad_data.extend(val_cad_data)

    with open('data/HNC_cad_data/model/test.pkl', 'rb') as f:
        test_cad_data = pickle.load(f)
        train_cad_data.extend(test_cad_data)

    with open('data/HNC_cad_data/model/all.pkl', 'wb') as f:
        pickle.dump(train_cad_data, f)


    # NOTE: Work3, 第三步, 根据all.pkl和保存的pcd h5的对应关系，筛选非法数据; 该步分为三个部分，按照顺序执行；为了方便调试，可以在
    #  每个部分结束后查看该部分的保存结果
    pre_rps_pcd = h5py.File(args.h5, 'r')
    key = pre_rps_pcd['KEY'][:].astype('U12')
    pre_rps_pcd.close()

    # 第一部分-1，将all.pkl的key_list中不存在的 pcd step删掉; 写入invalid_pcd.txt，用于dataset中invalid_pcd_step_pth
    key_list = key.tolist()
    with open('data/HNC_cad_data/model/all.pkl', 'rb') as f:
        cad_data = pickle.load(f)

    all_cad_steps = []
    for cad in tqdm(cad_data):  # [:1000]
        # Solid code
        cad_names = cad['name'].split('/')
        solid_uid = cad_names[-1]
        steps = len(cad['cad_ext'])
        all_cad_steps.extend([solid_uid + '_' + '00{}'.format(i)[-3:] for i in range(steps)])

    invalids  = list(set(all_cad_steps).difference(set(key_list)))

    # 第一部分-2，
    #   key_list和all.pkl中都包含的pcd_name，可能存在step不一致的情况，因此根据 pcd h5文件中的pcd step将all.pkl中多出来的pcd step删掉；
    #   保存一个all_process.pkl
    #   为什么要这么做？因为提取pcd时，根据的是all.pkl中每一个数据的step。如果该step在key_list中不存在，提取pcd会报错；
    key_names = {}
    for k in key_list:
        pcd_name = k[:8]
        if key_names.__contains__(pcd_name):
            key_names[pcd_name] += 1
        else:
            key_names[pcd_name] = 1

    final_cad_data = []
    for cad in tqdm(cad_data):
        cad_names = cad['name'].split('/')
        solid_uid = cad_names[-1]
        steps = len(cad['cad_ext'])
        if key_names.__contains__(solid_uid):
            if key_names[solid_uid] != steps:
                retain_num_se = key_names[solid_uid]
                cad['cad_cmd'] = cad['cad_cmd'][:retain_num_se]
                cad['cad_param'] = cad['cad_param'][:retain_num_se]
                cad['cad_ext'] = cad['cad_ext'][:retain_num_se]
        final_cad_data.append(cad)

    with open('data/HNC_cad_data/model/all_processed.pkl', 'wb') as f:
        pickle.dump(final_cad_data, f)

    h5_file = args.h5
    with open(h5_file.replace('.h5', '_invalid.txt'), 'w') as f:
        for invalid in invalids:
            f.write(invalid.replace('_', '/') + ',')


    # 第二部分-1，用全集difference掉invalid.txt中的条目，并从剩下的数据中找到多步数据保存下来，
    # all_invalid_steps = supp_invalids.replace('/', '_').split(',')[:-1]
    # all_steps = []
    # for k in key:
    #     all_steps.append(k)
    #
    # all_valid_steps = list(set(all_steps).difference(set(all_invalid_steps)))
    # valid_cad_dict = {}
    # for valid_step in all_valid_steps:
    #     if valid_cad_dict.__contains__(valid_step[:8]):
    #         valid_cad_dict[valid_step[:8]] += 1
    #     else:
    #         valid_cad_dict[valid_step[:8]] = 1
    #
    # with open(h5_file.replace('.h5', '_valid_multi_step_singleprob_30.txt'), 'w') as f:
    #     for k, v in valid_cad_dict.items():
    #         if v > 1:
    #             f.write(k + '\n')
    #         else:
    #             prob = np.random.rand()
    #             if prob < 0.3:
    #                 f.write(k + '\n')

    # NOtE: 调用data_stl2pc_h5_tvtsplit.py，将_valid_multi_step_singleprob_XX.txt按照训练据集的需求划分

    # 第二部分-1 的_valid_multi_step.txt中的数据做一个筛选，只保留这些数据中union operation的步骤；
    #  这个代码没有在当前脚本中实现，实现位置： dataloader/dataset_final_pcd.py