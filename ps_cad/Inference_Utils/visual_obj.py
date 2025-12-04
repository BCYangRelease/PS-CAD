import os
import sys

sys.path.append('./')
import argparse
from pathlib import Path
from evaluation.converter import OBJReTestConverter
from evaluation.geometry.obj_parser import OBJParser
from evaluation.utils import write_stl_file

from OCC.Extend.DataExchange import write_step_file
from OCC.Core.BRepCheck import BRepCheck_Analyzer

import signal
from contextlib import contextmanager


def find_files(folder, extension):
    return sorted([Path(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(extension)])


def render_to_stl(project_folder, mode='all', save_file_suffix=None, objs=None, obj_idx=-1):

    if mode == 'all':
        output_folder = project_folder
        if objs is not None:  # 如果mode设置成all,切objs不为none的话，注意objs的顺序
            param_objs = [Path(o) for o in objs]
        else:
            param_objs = find_files(project_folder, 'param.obj')
        if save_file_suffix is None:
            save_file_suffix = '_post.stl'
        extrude_idx = -1

    elif mode == 'extrude':
        raise NotImplementedError

    elif 'gt_prev' in mode:
        cad_ours_pth = 'data/cad_ours'
        # 将prev gt和目前的步骤组合起来
        shape_pth = mode.split('/')[1]
        shape_splits = shape_pth.split('_')
        shape_name, shape_step = shape_splits[0], int(shape_splits[1])
        shape_gt_param_objs = find_files(os.path.join(cad_ours_pth, shape_name), 'param.obj')
        param_objs = shape_gt_param_objs[:shape_step]
        param_objs.append(Path(os.path.join(project_folder, shape_pth)))
        extrude_idx = -1
        if save_file_suffix is None:
            save_file_suffix = '_post.stl'
        output_folder = os.path.join(project_folder, shape_name)

    else:
        # 一般是custom，单步extrusion可视化；
        if objs is not None:  # 为了专门可视化某一个param obj
            param_objs = [Path(o) for o in objs]
        else:
            raise NotImplementedError
        if len(param_objs) > 1:
            print('Warning, custom(extrude) only accepts one param for each execution.')
        output_folder = project_folder
        if save_file_suffix is None:
            save_file_suffix = '_extrude.stl'
        extrude_idx = obj_idx

    cur_solid = None
    for obj in param_objs:
        try:
            parser = OBJParser(obj)
            _, faces, meta_info = parser.parse_file(1.0)
            converter = OBJReTestConverter()
            ext_solid, _, _ = converter.parse_obj(faces, meta_info)
            set_op = meta_info["set_op"]

            if mode in ['custom']:  # 为了可视化单步extrude结果
                set_op = "NewBodyFeatureOperation"

            if set_op == "NewBodyFeatureOperation" or set_op == "JoinFeatureOperation":
                if cur_solid is None:
                    cur_solid = ext_solid
                else:
                    cur_solid = converter.my_op(cur_solid, ext_solid, 'fuse')
            elif set_op == "CutFeatureOperation":
                cur_solid = converter.my_op(cur_solid, ext_solid, 'cut')
            elif set_op == "IntersectFeatureOperation":
                cur_solid = converter.my_op(cur_solid, ext_solid, 'common')
            else:
                raise Exception("Unknown operation type")

            analyzer = BRepCheck_Analyzer(cur_solid)
            if not analyzer.IsValid():
                raise Exception("brep check failed")

            extrude_idx += 1

        except Exception as ex:
            msg = project_folder + ', ' +  str(ex)[:200]
            print(msg)
            return None, None

    try:
        stl_name = Path(output_folder).stem + '_' + str(extrude_idx).zfill(3) + save_file_suffix
        output_path = os.path.join(project_folder, stl_name)
        write_stl_file(cur_solid, output_path, linear_deflection=0.001, angular_deflection=0.5)

    except Exception as ex:
        msg = project_folder + ' ' + str(ex)[:500]
        print(msg)
        return None, None

    return cur_solid, output_path



def render_to_stl_batch(project_folder, save_file_suffix=None, objs=None):
    '''
    专门为了一次性render多个mesh而写的方法，和render_to_stl的model = 'all'时工作逻辑一致，不同之处在于objs在历史结果上针对objs中不同的
      current结果，给出不同的render；
    :param project_folder:
    :param save_file_suffix:
    :param objs: current step cad obj;
    :return:
    '''
    output_folder = project_folder
    prev_param_objs = find_files(project_folder, 'param.obj')
    if save_file_suffix is None:
        save_file_suffix = '_post.stl'
    extrude_idx = -1

    prev_solid = None
    cur_param_objs = [Path(o) for o in objs]
    for obj in prev_param_objs:
        try:
            parser = OBJParser(obj)
            _, faces, meta_info = parser.parse_file(1.0)
            converter = OBJReTestConverter()
            ext_solid, _, _ = converter.parse_obj(faces, meta_info)
            set_op = meta_info["set_op"]

            if set_op == "NewBodyFeatureOperation" or set_op == "JoinFeatureOperation":
                if prev_solid is None:   prev_solid = ext_solid
                else:       prev_solid = converter.my_op(prev_solid, ext_solid, 'fuse')
            elif set_op == "CutFeatureOperation":
                prev_solid = converter.my_op(prev_solid, ext_solid, 'cut')
            elif set_op == "IntersectFeatureOperation":
                prev_solid = converter.my_op(prev_solid, ext_solid, 'common')
            else:
                raise Exception("Unknown operation type")

            analyzer = BRepCheck_Analyzer(prev_solid)
            if not analyzer.IsValid():  raise Exception("brep check failed")
            extrude_idx += 1

        except Exception as ex:
            # 在render history mesh的时候不应该出问题
            msg = project_folder + ', ' +  str(ex)[:200]
            raise RuntimeError(msg)

    cur_solids, output_paths = [], []
    for cur_obj, cur_obj_pathname in zip(cur_param_objs, objs):
        try:
            parser = OBJParser(cur_obj)
            _, faces, meta_info = parser.parse_file(1.0)
            converter = OBJReTestConverter()
            ext_solid, _, _ = converter.parse_obj(faces, meta_info)
            set_op = meta_info["set_op"]

            if set_op == "NewBodyFeatureOperation" or set_op == "JoinFeatureOperation":
                if prev_solid is None:   cur_solid = ext_solid
                else:       cur_solid = converter.my_op(prev_solid, ext_solid, 'fuse')
            elif set_op == "CutFeatureOperation":
                cur_solid = converter.my_op(prev_solid, ext_solid, 'cut')
            elif set_op == "IntersectFeatureOperation":
                cur_solid = converter.my_op(prev_solid, ext_solid, 'common')
            else:
                raise Exception("Unknown operation type")

            analyzer = BRepCheck_Analyzer(cur_solid)
            if not analyzer.IsValid():  raise Exception("brep check failed")
            extrude_idx += 1

            cur_obj_file_name = cur_obj_pathname.split('/')[-1]
            output_path = os.path.join(project_folder, cur_obj_file_name.replace('_param_extske.obj', save_file_suffix))
            write_stl_file(cur_solid, output_path, linear_deflection=0.001, angular_deflection=0.5)
            cur_solids.append(cur_solid)
            output_paths.append(output_path)

        except Exception as ex:
            # 在render history mesh的时候不应该出问题
            msg = project_folder + ', ' +  str(ex)[:300]
            print(msg)

    return cur_solids, output_paths
