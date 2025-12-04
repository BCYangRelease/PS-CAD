import trimesh
import os
from glob import glob

# 目标: 将fusion 360的数据做出来，放到data_complete中，命名为cad_fusion_360, 该数据是递进式的，因此没有extrude.stl数据
# 命名方式和cad_ours一致，数据的前4位建立文件夹，所有位连起来，前面补0成8位后建立次级文件夹；
if __name__ == "__main__":
    src_folder = '/data1/ybc2021/Datasets/r1.0.1/reconstruction'
    tgt_folder = '/data1/ybc2021/Projects/Work3/data_complete/cad_fusion_360'
    src_shapes_file = sorted(glob(os.path.join(src_folder, '*.obj')))
    src_shapes_dict = dict()
    for src_shape_file in src_shapes_file:
        shape_idx = src_shape_file.split('/')[-1].split('_')
        shape_name = '0000' + shape_idx[0]
        shape_name = shape_name[-8:]

        tgt_shape_folder = os.path.join(tgt_folder, shape_name[:4], shape_name)
        os.makedirs(tgt_shape_folder, exist_ok=True)
        if len(shape_idx) == 4:
            mesh = trimesh.load(src_shape_file)
            mesh.export(os.path.join(tgt_shape_folder, shape_name + '_' + shape_idx[-1].replace('.obj', '_post.stl')))
