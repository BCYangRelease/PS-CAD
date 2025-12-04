import os
import sys
import datetime
sys.path.append('./')
import shutil
import glob
import torch
import h5py
import argparse
import torch.nn.functional as F

import trimesh
import numpy as np
import open3d as o3d
from trimesh.sample import sample_surface
from baseline.pretrain_utils.config import *

from dataloader.config import *
from dataloader.dataset import CAD_OBJ2ALIGED_STEP
from dataloader.dataset_final_pcd_stage1_cross import CADDataFinal_Stage1Cross, CADTestDataFinal_Stage1Cross
from baseline.model.pt_pretrained import PointTransformerPretrained_32, PointTransformerPretrained_3, PointTransformerPretrained_4
from ps_cad.model.prompt_selection import PromptSelectionDecoder

from data_transform.data_stl2pc_h5 import write_ply
from baseline.utils import CADparser, write_obj_sample, dequantize
from ps_cad.Inference_Utils.pcd_feat_mask import ChangeExtBoolean_1
from ps_cad.model.decoder import ExtBaseDecoderV2_Cross, SketchBaseDecoderV3_Cross
from ps_cad.Inference_Utils import render_to_stl, render_to_stl_batch, \
    get_extrude_latent_pcd_mask, get_sketch_latent_pcd_mask_v2
from post_process.Utils.post_ext import open3d_ext_ICP
from chamfer_distance import ChamferDistance
from baseline.pretrain_utils.logger import *



def get_one_step_reconstructions():
    pass


def save_to_


# 根据每一步的gt full和gt prev，采样不同的prompt，获取不同的single step reconstructions, 根据 bbox的 IoU计算 label，保存成h5文件
if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--config", type=str, help="pcd encoder configuration", required=True)
    argparser.add_argument("--ext_weight", type=str, help="Pretrained Extrude CAD model", required=True)
    argparser.add_argument("--ske_weight", type=str, help="Pretrained Sketch CAD model", required=True)
    argparser.add_argument("--mop_weight", type=str, help="Pretrained MOP CAD model", required=True)
    argparser.add_argument("--pcdseg_weight", type=str, help="Pretrained pcd seg model", required=True)
    argparser.add_argument("--prompt_weight", type=str, help="Pretrained Prompt Selection model", required=True)
    argparser.add_argument("--output", type=str, help="Output folder to save the data", required=True)
    argparser.add_argument("--mode", type=str, required=True, choices=['uncond', 'single', 'eval'],)
    argparser.add_argument("--ext_assist", action='store_true', help='whether use gt extrude prompt.')
    argparser.add_argument("--ske_assist", action='store_true', help='whether use gt sketch sequence.')
    args = argparser.parse_args()

    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)

    torch.set_num_threads(4)
    config = cfg_from_yaml_file(args.config)
    sample(args, config)