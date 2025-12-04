import glob
import os
import random
import sys
import shutil

import numpy as np
import torch
import argparse
import trimesh

sys.path.append('./')
from tqdm import tqdm
from baseline.utils import CADparser, write_obj_sample
from trimesh.sample import sample_surface
from dataloader.config import *
from dataloader.dataset import CAD_OBJ2ALIGED_STEP
from ps_cad.Inference_Utils.visual_obj import render_to_stl
from evaluation.eval_cad_overall import _pairwise_CD


NUM_SAMPLE_POINTS = 8192
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)


def raster_cad(coord, ext):
    parser = CADparser(CAD_BIT)
    parsed_data = parser.perform(coord, ext)
    return parsed_data



def main(args):
    device = torch.device("cuda:0")
    """
    dataset部分：将点云data和HNC-CAD的data格式对齐。
    HNC-CAD data格式:
        CAD_TRAIN_PATH对应于cad command，是一个pickle文件，保存了一个字典。
            key: index(0000001, 0000002, ...); value {name: 在ABC中的名字, XXX}
        可以利用value中的name来筛选point cloud data;
    本函数进行数据合法性筛查。
    将sequence按照extrude-sketch step的方式 step-wise redner，保存成后缀为_extrude.stl的文件。
    若有无法render的情况，说明该sequence存在错误；筛掉
    在筛查时需要手动干预，因为代码可能返回139
    """
    dataset = CAD_OBJ2ALIGED_STEP(
        CAD_TEST_PATH, None, None, None,
        None, args.mode, is_training=True, start_idx=args.start_idx,
        end_idx=args.end_idx, invalid_solid_uid_pth=None
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=False,
                                             batch_size=1,
                                             num_workers=0)

    # Main training loop
    iters = 0
    print('Start verification or generation...')
    for idx, data in tqdm(enumerate(dataloader), total=len(dataset)):
        pixel, coord, sketch_mask, ext, ext_mask, data_uid = data
        cad_name = str(data_uid[0])

        # 手动干预部分
        # if cad_name != '00739126':
        #     continue
            # return 139 [4125, 7054]; 4125: 0051/00511214
        # if idx == 799:  # [704, 792, 794]:
        #     save_folder = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
        #     if not os.path.exists(save_folder):
        #         os.mkdir(save_folder)
        #     else:
        #         # 目前是generation版本的代码，为了保证数据的准确性，不管之前有无保留，都重新生成一次
        #         shutil.rmtree(save_folder)
        #     continue

        try:
            cad_obj = raster_cad(coord.detach().cpu().numpy()[0], ext.detach().cpu().numpy()[0])
            save_folder = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
            if not os.path.exists(save_folder):
                os.mkdir(save_folder)
            else:
                # 目前是generation版本的代码，为了保证数据的准确性，不管之前有无保留，都重新生成一次
                shutil.rmtree(save_folder)
                os.mkdir(save_folder)
            write_obj_sample(save_folder, cad_obj)
            cad_objs = sorted(glob.glob(os.path.join(save_folder, '*_param.obj')))
            for i in range(len(cad_objs)):
                cur_solid, ext_outpath = render_to_stl(
                    save_folder, mode='custom', objs=[cad_objs[i]], obj_idx=i-1,
                    save_file_suffix='_extrude.stl'
                )
                del cur_solid
                if ext_outpath is None:
                    raise RuntimeError("render error.")

        except Exception as error_msg:
            print(error_msg)
            print('Raster gt {} failed. Idx is {}'.format(data_uid[0], idx))
            save_folder = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
            if os.path.exists(save_folder):
                shutil.rmtree(save_folder)
            continue



def main1(args):
    """
    :param args:
    :return:
    可以将任何有CAD modeling sequence的文件转换成后缀为_post.stl的文件，并保存;
    若一个se sequence包含n步，该代码将保存n个mesh数据，第i个mesh表示0 - (i-1)步的se step
    前提，由于render to stl时常报错139，因此需要保证输入到本函数中的CAD modeling sequence合法，因此推荐先用main()筛选一遍;
    """

    dataset = CAD_OBJ2ALIGED_STEP(
        CAD_TEST_PATH, None, None, None,
        None, args.mode, is_training=True, start_idx=args.start_idx,
        end_idx=args.end_idx, invalid_solid_uid_pth=None
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=False,
                                             batch_size=1,
                                             num_workers=0)

    # Main training loop
    iters = 0
    print('Start verification or generation...')

    all_dists = []
    invalid_idx = []
    for idx, data in enumerate(dataloader):
        pixel, coord, sketch_mask, ext, ext_mask, data_uid = data
        cad_name = str(data_uid[0])

        # 即使extrude可以成功，all依然会存在不合法的情况，报错139（shape没有厚度），这是因为
        # 存在cut的情况，cut的两个shape，后一个shape把前一个shape完全减掉了;
        # if idx < 7622:
        #     continue
        try:
            save_folder = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
            if not os.path.exists(save_folder):
                continue  # 在extrude时被判断为不合法，没有这条数据，跳过
            print('{} start.'.format(cad_name))
            # 检查数据的合法性
            ext_shapes = sorted(glob.glob(os.path.join(save_folder, '*_extrude.stl')))
            cad_objs = sorted(glob.glob(os.path.join(save_folder, '*_param.obj')))
            if len(ext_shapes) != len(cad_objs):
                continue  # 理论上剩余的数据ext_shapes长度会和cad_objs相同，但是为了以防万一，还是设立这样一个判定

            for i in range(len(cad_objs)):
                rendered_cad_objs = cad_objs[:(i+1)]
                cur_solid, all_outpath = render_to_stl(save_folder, mode='all', objs=rendered_cad_objs)
                del cur_solid
                if all_outpath is None:
                    raise RuntimeError("render error.")  # 使extrude可以成功，all依然会存在不合法的情况，报错139（shape没有厚度）

            print('{} finish.'.format(idx))
            # NOTE: 保存结果时返回正确处理的数量
            # all_dists.append(idx)

        except Exception as error_msg:
            print(error_msg)
            print('Raster gt {} failed. Idx is {}'.format(data_uid[0], idx))
            save_folder = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
            if os.path.exists(save_folder):
                shutil.rmtree(save_folder)
            continue



def main2(args):
    """
    :param args:
    :return:
    校对每一个CAD model文件夹中都包含了合法的数据格式, 避免有些数据文件夹为空
    """
    dataset = CAD_OBJ2ALIGED_STEP(
        CAD_TEST_PATH, None, None, None,
        None, args.mode, is_training=True, start_idx=args.start_idx,
        end_idx=args.end_idx, invalid_solid_uid_pth=None
    )
    dataloader = torch.utils.data.DataLoader(dataset,
                                             drop_last=True,
                                             shuffle=False,
                                             batch_size=1,
                                             num_workers=0)

    # Main training loop
    iters = 0
    print('Start verification or generation...')

    all_dists = []
    invalid_idx = []
    for idx, data in tqdm(enumerate(dataloader), total=len(dataset)):
        pixel, coord, sketch_mask, ext, ext_mask, data_uid = data
        cad_name = str(data_uid[0])
        save_folder = os.path.join('data_complete/cad_ours', cad_name[:4], cad_name)
        if not os.path.exists(save_folder):
            continue

        cad_objs = sorted(glob.glob(os.path.join(save_folder, '*_param.obj')))
        if len(cad_objs) == 0:
            print("Folder {} is not generated by us and should be deleted.".format(cad_name))
            # shutil.rmtree(save_folder)


"""
这份代码将HNC-CAD的数据，即train_deduplicate.pkl, val.pkl, test.pkl中的sketch和extrude render成mesh；
这么做是因为sequence redner的mesh和实际的几何之间存在误差

由于test.pkl中存在太多的detail数据，参数之间的距离非常近，导致dequantize之后没法合法生成数据，脚本无法抛出exception，返回139直接退出；
我对这样的数据毫无办法，只能手动统计这些数据的idx。
在data_complete/cad_ours中，test 和 val set中的三维实体文件夹中会存在 para.obj文件

这是拿到HNC-CAD的param数据后处理的第一步
"""
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument("--device", type=str, help="CUDA device", required=True)
    parser.add_argument("--solid_code", type=str, default='solid.pkl')
    parser.add_argument("--profile_code", type=str, default='profile.pkl')
    parser.add_argument("--loop_code", type=str, default='loop.pkl')
    parser.add_argument("--mode", type=str, required=True, help='uncond | single | single_debug')
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=100)
    args = parser.parse_args()

    torch.set_num_threads(4)

    # NOTE: step0, 根据test.pkl / val.pkl 做extrude render，记住那些render出错的数据（没有建立文件夹，或者数据中的param.obj和stl数量不一致）
    # main(args)

    # NOTE: step1，根据step0的结果，将其中valid的数据做all step render；
    # main1(args)

    # NOTE: step2. cad_complete中存在一些test数据，本身不是由test.obj raster出来的，但是莫名其妙存在，删掉他们
    main2(args)