import os
import json
from dataloader.config import *


# 目标：将 data_complete/whole_pcd_rps_valid_multi_step_singleprob_08.txt，这样的multi_step文件按照DeepCAD的train_val_test
#  划分筛选一下，以便做论文的对比实验
#  + 划分的原因是：我们的模型是在全体数据上进行训练，其中可能包含了来自DeepCAD train.val,test split的数据。为了公平的测试，需要避开
#    其中的test split;
if __name__ == "__main__":
    with open(C_VALID_CAD_PCD_PATH_1, 'r') as f:
        steps = f.readlines()

    # 将steps中属于test的部分删除掉即可
    pcd_names = {}
    for s in steps:
        pcd_names[s[:-1]] = 0

    with open('data/train_val_test_split.json') as f:
        data = json.load(f)

    for name in data['test']:
        pcd_n = name[5:]
        if pcd_names.__contains__(pcd_n):
            pcd_names[pcd_n] = 1

    with open(C_VALID_CAD_PCD_PATH_1.replace('valid_multi_step_', 'DeepCAD_multi_step_'), 'w') as f:
        for k, v in pcd_names.items():
            if v == 0:
                f.write(k + '\n')