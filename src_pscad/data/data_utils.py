import os
import copy
import numpy as np
import math
import pdb

from pathlib import Path
from plyfile import PlyData, PlyElement
from collections import OrderedDict
from src_pscad.data.config import *
from src_pscad.geometry.obj_parser import OBJParser
from src_pscad.geometry.obj_converter import TestOBJReConverter
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.StlAPI import StlAPI_Writer
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh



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



def dequantize(verts, n_bits=6, min_range=-1, max_range=1):
    """Convert quantized vertices to floats."""
    range_quantize = 2 ** n_bits - 1
    verts = verts.astype('float32')
    verts = verts * (max_range - min_range) / range_quantize + min_range
    return verts


def rads_to_degs(rads):
    return 180 * rads / math.pi


def angle_from_vector_to_x(vec):
    assert vec.size == 2
    # We need to find a unit vector
    angle = 0.0

    l = np.linalg.norm(vec)
    uvec = vec / l

    # 2 | 1
    # -------
    # 3 | 4
    if uvec[0] >= 0:
        if uvec[1] >= 0:
            # Qadrant 1
            angle = math.asin(uvec[1])
        else:
            # Qadrant 4
            angle = 2.0 * math.pi - math.asin(-uvec[1])
    else:
        if vec[1] >= 0:
            # Qadrant 2
            angle = math.pi - math.asin(uvec[1])
        else:
            # Qadrant 3
            angle = math.pi + math.asin(-uvec[1])
    return angle


def find_arc_geometry(a, b, c):
    A = b[0] - a[0]
    B = b[1] - a[1]
    C = c[0] - a[0]
    D = c[1] - a[1]

    E = A * (a[0] + b[0]) + B * (a[1] + b[1])
    F = C * (a[0] + c[0]) + D * (a[1] + c[1])

    G = 2.0 * (A * (c[1] - b[1]) - B * (c[0] - b[0]))

    if G == 0:
        # 如果a,b,c三个点共线，则会出现这种情况；
        raise RuntimeError("zero G")

    p_0 = (D * E - B * F) / G
    p_1 = (A * F - C * E) / G

    center = np.array([p_0, p_1])
    radius = np.linalg.norm(center - a)

    angles = []
    for xx in [a, b, c]:
        angle = angle_from_vector_to_x(xx - center)
        angles.append(angle)

    ab = b - a
    ac = c - a
    cp = np.cross(ab, ac)
    if cp >= 0:
        start_angle_rads = angles[0]
        end_angle_rads = angles[2]
    else:
        start_angle_rads = angles[2]
        end_angle_rads = angles[0]

    return center, radius, start_angle_rads, end_angle_rads


ROT = np.array([[-1, -1, 0, 0, 0, 1, -1, 1, 0],
                [-1, 0, 0, 0, -1, 1, 0, 1, 1],
                [-1, 0, 0, 0, 0, 1, 0, 1, 0],
                [-1, 0, 0, 0, 1, 1, 0, 1, -1],
                [-1, 1, 0, 0, 0, 1, 1, 1, 0],
                [0, -1, 0, -1, 0, 1, -1, 0, -1],
                [0, -1, 0, 0, 0, 1, -1, 0, 0],
                [0, -1, 0, 1, 0, 1, -1, 0, 1],
                [0, 1, 0, -1, 0, 1, 1, 0, 1],
                [0, 1, 0, 0, 0, 1, 1, 0, 0],
                [0, 1, 0, 1, 0, 1, 1, 0, -1],
                [1, -1, 0, 0, 0, 1, -1, -1, 0],
                [1, 0, -1, 0, -1, 0, -1, 0, -1],
                [1, 0, -1, 0, 1, 0, 1, 0, 1],
                [1, 0, 0, 0, -1, -1, 0, 1, -1],
                [1, 0, 0, 0, -1, 0, 0, 0, -1],
                [1, 0, 0, 0, -1, 1, -1, -1, -1],
                [1, 0, 0, 0, -1, 1, 0, -1, -1],
                [1, 0, 0, 0, 0, 1, 0, -1, 0],
                [1, 0, 0, 0, 1, -1, 0, 1, 1],
                [1, 0, 0, 0, 1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1, 1, 0, -1, 1],
                [1, 0, 1, 0, -1, 0, 1, 0, -1],
                [1, 0, 1, 0, 1, 0, -1, 0, 1],
                [1, 1, 0, 0, 0, 1, 1, -1, 0]])


class CADparser:
    """ Parse into OBJ files """

    def __init__(self, bit):
        self.vertex_dict = OrderedDict()
        self.bit = bit

    def perform(self, sketches, extrudes):
        se_datas = []
        END = np.where(extrudes == 0)[0][0]
        extrudes = extrudes[:END]  # valid extrude

        END = np.where(extrudes == 1)[0]
        extrudes = np.split(extrudes, END + 1)[:-1]  # split extrudes

        END = np.where(sketches[:, 0] == 0)[0][0]
        sketches = sketches[:END]  # valid sketch

        END = np.where(sketches[:, 0] == 1)[0]
        sketches = np.split(sketches, END + 1)[:-1]  # split sketch

        # (2) Sequentially parse each pair of SE into obj
        for (sketch, extrude) in zip(sketches, extrudes):
            center = dequantize(extrude[0:2] - EXT_PAD, n_bits=self.bit,
                                min_range=-1, max_range=1)
            scale = dequantize(extrude[2] - EXT_PAD, n_bits=self.bit,
                               min_range=0, max_range=1)
            extrude_value = dequantize(extrude[3:5] - EXT_PAD, n_bits=self.bit,
                                       min_range=-EXTRUDE_R, max_range=EXTRUDE_R)
            extrude_T = dequantize(extrude[5:8] - EXT_PAD, n_bits=self.bit,
                                   min_range=-EXTRUDE_R, max_range=EXTRUDE_R)
            extrude_R = ROT[extrude[8] - EXT_PAD]
            extrude_op = extrude[9] - EXT_PAD
            extrude_param = {
                'value': extrude_value,
                'R': extrude_R,
                'T': extrude_T,
                'op': extrude_op,
                'S': scale,
                'C': center
            }

            sketch = sketch[:-1]
            extrude = extrude[:-1]

            faces = np.split(sketch, np.where(sketch[:, 0] == 2)[0] + 1)
            faces = faces[:-1]

            # Each face
            se_str = ""
            for face_idx, face in enumerate(faces):
                face_str = "face\n"
                face = face[:-1]
                loops = np.split(face, np.where(face[:, 0] == 3)[0] + 1)
                assert len(loops[-1]) == 0
                loops = loops[:-1]

                # Each loop
                for loop_idx, loop in enumerate(loops):
                    loop = loop[:-1]
                    curves = np.split(loop, np.where(loop[:, 0] == 4)[0] + 1)
                    assert len(curves[-1]) == 0
                    curves = curves[:-1]

                    loop_curves = []
                    for curve in curves:
                        curve = curve[:-1] - SKETCH_PAD  # remove padding ()
                        loop_curves.append(curve)

                    # Draw a single loop curves
                    next_loop_curves = loop_curves[1:]
                    next_loop_curves += loop_curves[:1]

                    cur_str = []
                    for cur, next_cur in zip(loop_curves, next_loop_curves):
                        self.obj_curve(cur, next_cur, cur_str, center, scale)

                    loop_string = ""
                    for cur in cur_str:
                        loop_string += f"{cur}\n"

                    if loop_idx == 0:
                        face_str += f"out\n{loop_string}\n"
                    else:
                        face_str += f"in\n{loop_string}\n"

                se_str += face_str

            vertex_str = self.convert_vertices()

            # (3) Convert extrusion parameters
            se_data = {'vertex': vertex_str, 'curve': se_str, 'extrude': extrude_param}
            se_datas.append(se_data)
            self.vertex_dict.clear()

        return se_datas

    def inference_perform(self, sketches, extrudes):
        """
        相比于perform，本函数用于inference的代码中（inference_integrate_cross_copy_1.py, inference_integrate_cross.py等）
        主要区别在于对sketch的合法性检查，如果一个loop中只有两个不同的点，那么一定不是一个合法的loop，如果extrude中存在一些Nan值
        :param sketches:
        :param extrudes:
        :return:
        """

        def find_cycles(graph):
            """
            :param graph: 根据cur_str，构建一个字典形式的有向图
            :return:
            """
            cycles = []
            visited = set()
            for start_node in graph:
                stack = [(start_node, [(start_node, -1, -1)])]
                while stack:
                    node, path = stack.pop()
                    visited.add(node)

                    for neighbor in graph[node]:
                        if neighbor[0] == start_node:
                            if len(path) > 2:
                                # 找到了一个环,并且只保留path大于2的结果，这样可以删除掉perform正常，
                                #  但是render不合法的环
                                cycle = path + [neighbor]
                                cycles.append(cycle[:])
                            if len(path) == 2:
                                # 如果两个curve都是直线，那是不行的，其他情况就鲁莽的认为可以吧
                                if not (path[1][2] == 'l' and neighbor[2] == 'l'):
                                    cycle = path + [neighbor]
                                    cycles.append(cycle[:])
                        if neighbor[0] not in visited:
                            stack.append((neighbor[0], path + [neighbor]))

            return cycles

        se_datas = []
        END = np.where(extrudes == 0)[0][0]
        extrudes = extrudes[:END]  # valid extrude

        END = np.where(extrudes == 1)[0]
        extrudes = np.split(extrudes, END + 1)[:-1]  # split extrudes

        END = np.where(sketches[:, 0] == 0)[0][0]
        sketches = sketches[:END]  # valid sketch

        END = np.where(sketches[:, 0] == 1)[0]
        sketches = np.split(sketches, END + 1)[:-1]  # split sketch

        # (2) Sequentially parse each pair of SE into obj
        for (sketch, extrude) in zip(sketches, extrudes):
            center = dequantize(extrude[0:2] - EXT_PAD, n_bits=self.bit,
                                min_range=-1, max_range=1)
            scale = dequantize(extrude[2] - EXT_PAD, n_bits=self.bit,
                               min_range=0, max_range=1)
            extrude_value = dequantize(extrude[3:5] - EXT_PAD, n_bits=self.bit,
                                       min_range=-EXTRUDE_R, max_range=EXTRUDE_R)
            extrude_T = dequantize(extrude[5:8] - EXT_PAD, n_bits=self.bit,
                                   min_range=-EXTRUDE_R, max_range=EXTRUDE_R)
            extrude_R = ROT[extrude[8] - EXT_PAD]
            extrude_op = extrude[9] - EXT_PAD
            extrude_param = {
                'value': extrude_value,
                'R': extrude_R,
                'T': extrude_T,
                'op': extrude_op,
                'S': scale,
                'C': center
            }

            sketch = sketch[:-1]
            extrude = extrude[:-1]

            faces = np.split(sketch, np.where(sketch[:, 0] == 2)[0] + 1)
            faces = faces[:-1]

            # Each face
            se_str = ""
            for face_idx, face in enumerate(faces):
                face_str = "face\n"
                face = face[:-1]
                loops = np.split(face, np.where(face[:, 0] == 3)[0] + 1)
                assert len(loops[-1]) == 0
                loops = loops[:-1]

                # Each loop
                for loop_idx, loop in enumerate(loops):
                    loop = loop[:-1]
                    curves = np.split(loop, np.where(loop[:, 0] == 4)[0] + 1)
                    assert len(curves[-1]) == 0
                    curves = curves[:-1]

                    loop_curves = []
                    for curve in curves:
                        curve = curve[:-1] - SKETCH_PAD  # remove padding ()
                        loop_curves.append(curve)

                    # Draw a single loop curves
                    next_loop_curves = loop_curves[1:]
                    next_loop_curves += loop_curves[:1]

                    cur_str, cur_graph = [], {}
                    for cur, next_cur in zip(loop_curves, next_loop_curves):
                        self.inference_obj_curve(cur, next_cur, cur_str, center, scale)

                    loop_string = ""
                    retain_cur_str = []
                    for idx, cur in enumerate(cur_str):
                        # 对cur_str进行合法性规划，主要实现的功能有;
                        #   (1)如果出现两个点a->b->a的环，去掉；
                        #   (2)如果出现一个点a->a的环，去掉；
                        # loop_string += f"{cur}\n"
                        # TODO: 进行到这里，根据cur_str构建dict形式的有向图，有向图的key是vertex index，value是
                        #   list，每一个元素是一个元组，(vertex_index, cur_index)，其中cur_index表示key和该节点
                        #   的连线属于哪一个curve;
                        # TODO: 如果一个curve是一个圆，则基本不会出错，直接推出；
                        #   如果是一个line或者arc，将它们都简化为起始点到终止点的连线；
                        tokens = cur.split(' ')
                        if tokens[0] == 'c':
                            retain_cur_str = cur_str
                            cur_graph = {}
                            break  # 如果loop中出现圆，则认为cur_str是合法的，cur_graph置为空，退出检测;
                        elif tokens[0] == 'l':
                            start_token, end_token = tokens[1], tokens[2]
                        elif tokens[0] == 'a':
                            start_token, end_token = tokens[1], tokens[-1]
                        if cur_graph.__contains__(start_token):
                            cur_graph[start_token].append((end_token, idx, tokens[0]))
                        else:
                            cur_graph[start_token] = [(end_token, idx, tokens[0])]

                    cur_cycles = find_cycles(cur_graph)
                    if len(cur_cycles) != 0:
                        # 找到最大范围的cycle，其中包含的curve就是loop
                        max_cycle_len, max_cycle_idx = -1, -1
                        for idx, cur_cycle in enumerate(cur_cycles):
                            if len(cur_cycle) > max_cycle_len:
                                max_cycle_idx = idx
                        for elem in cur_cycles[max_cycle_idx]:
                            start_node, str_lino, _ = elem
                            if str_lino != -1:
                                retain_cur_str.append(cur_str[str_lino])

                    for retain_cur in retain_cur_str:
                        loop_string += f"{retain_cur}\n"

                    if loop_idx == 0:
                        face_str += f"out\n{loop_string}\n"
                    else:
                        face_str += f"in\n{loop_string}\n"

                se_str += face_str

            vertex_str = self.convert_vertices()

            # (3) Convert extrusion parameters
            se_data = {'vertex': vertex_str, 'curve': se_str, 'extrude': extrude_param}
            se_datas.append(se_data)
            self.vertex_dict.clear()

        return se_datas

    def obj_curve(self, curve, next_curve, cur_str, _center_, _scale_):
        if len(curve) == 4:  # Circle
            p1 = dequantize(curve[0], n_bits=self.bit, min_range=-SKETCH_R, max_range=SKETCH_R) * _scale_ + _center_
            p2 = dequantize(curve[1], n_bits=self.bit, min_range=-SKETCH_R, max_range=SKETCH_R) * _scale_ + _center_
            p3 = dequantize(curve[2], n_bits=self.bit, min_range=-SKETCH_R, max_range=SKETCH_R) * _scale_ + _center_
            p4 = dequantize(curve[3], n_bits=self.bit, min_range=-SKETCH_R, max_range=SKETCH_R) * _scale_ + _center_
            center = np.asarray([0.5 * (p1[0] + p2[0]), 0.5 * (p3[1] + p4[1])])
            radius = (np.linalg.norm(p1 - p2) + np.linalg.norm(p3 - p4)) / 4.0
            center_idx = self.save_vertex(center[0], center[1], 'p')
            radius_idx = self.save_vertex(radius, 0.0, 'r')
            cur_str.append(f"c {center_idx} {radius_idx}")

        elif len(curve) == 2:  # Arc
            start_v = dequantize(curve[0], n_bits=self.bit, min_range=-SKETCH_R,
                                 max_range=SKETCH_R) * _scale_ + _center_
            mid_v = dequantize(curve[1], n_bits=self.bit, min_range=-SKETCH_R, max_range=SKETCH_R) * _scale_ + _center_
            end_v = dequantize(next_curve[0], n_bits=self.bit, min_range=-SKETCH_R,
                               max_range=SKETCH_R) * _scale_ + _center_
            center, _, _, _ = find_arc_geometry(start_v, mid_v, end_v)
            center_idx = self.save_vertex(center[0], center[1], 'p')
            start_idx = self.save_vertex(start_v[0], start_v[1], 'p')
            mid_idx = self.save_vertex(mid_v[0], mid_v[1], 'p')
            end_idx = self.save_vertex(end_v[0], end_v[1], 'p')
            cur_str.append(f"a {start_idx} {mid_idx} {center_idx} {end_idx}")

        elif len(curve) == 1:  # Line
            start_v = dequantize(curve[0], n_bits=self.bit, min_range=-SKETCH_R,
                                 max_range=SKETCH_R) * _scale_ + _center_
            end_v = dequantize(next_curve[0], n_bits=self.bit, min_range=-SKETCH_R,
                               max_range=SKETCH_R) * _scale_ + _center_
            start_idx = self.save_vertex(start_v[0], start_v[1], 'p')
            end_idx = self.save_vertex(end_v[0], end_v[1], 'p')
            cur_str.append(f"l {start_idx} {end_idx}")

        else:
            raise RuntimeError('Invalid curve type.')

    def inference_obj_curve(self, curve, next_curve, cur_str, _center_, _scale_):
        # 相比于obj_curve，处理其中可能返回的圆弧RuntimeError
        try:
            self.obj_curve(curve, next_curve, cur_str, _center_, _scale_)
        except RuntimeError as e:
            if str(e) == 'zero G':
                start_v = dequantize(curve[0], n_bits=self.bit, min_range=-SKETCH_R,
                                     max_range=SKETCH_R) * _scale_ + _center_
                mid_v = dequantize(curve[1], n_bits=self.bit, min_range=-SKETCH_R,
                                   max_range=SKETCH_R) * _scale_ + _center_
                end_v = dequantize(next_curve[0], n_bits=self.bit, min_range=-SKETCH_R,
                                   max_range=SKETCH_R) * _scale_ + _center_
                start_idx = self.save_vertex(start_v[0], start_v[1], 'p')
                mid_idx = self.save_vertex(mid_v[0], mid_v[1], 'p')
                end_idx = self.save_vertex(end_v[0], end_v[1], 'p')
                cur_str.append(f"l {start_idx} {mid_idx}")
                cur_str.append(f"l {mid_idx} {end_idx}")
            else:
                raise e

    def save_vertex(self, h_x, h_y, text):
        unique_key = f"{text}:x{h_x}y{h_y}"
        index = 0
        for key in self.vertex_dict.keys():
            # Vertex location already exist in dict
            if unique_key == key:
                return index
            index += 1
        # Vertex location does not exist in dict
        self.vertex_dict[unique_key] = [h_x, h_y]
        return index

    def convert_vertices(self):
        """ Convert all the vertices to .obj format """
        vertex_strings = ""
        for pt in self.vertex_dict.values():
            # e.g. v 0.123 0.234 0.345 1.0
            vertex_string = f"v {pt[0]} {pt[1]}\n"
            vertex_strings += vertex_string
        return vertex_strings

    def refine_ext_param(self, se_datas, translation=None, scale=None, extrude_value=None, boolean_value=None):
        # 对单步se_data进行refine
        assert len(se_datas) == 1, 'Refinement only support one step sketch extrude param.'
        se_data = copy.deepcopy(se_datas[0])
        if translation is None:
            pass
        else:
            ori_translation = se_data['extrude']['T']
            se_data['extrude']['T'] = ori_translation + translation

        if scale is None:
            pass
        else:
            ori_scale = se_data['extrude']['S']
            se_data['extrude']['S'] = ori_scale * (1 + scale)

        if extrude_value is None:
            pass
        else:
            ori_e_val = se_data['extrude']['value']
            if isinstance(extrude_value, np.ndarray):
                refine_val = extrude_value
            else:
                refine_val = np.array([extrude_value[0], extrude_value[1]])
            se_data['extrude']['value'] = ori_e_val + refine_val

        if boolean_value is None:
            pass
        else:
            se_data['extrude']['op'] = boolean_value

        return [se_data]


class EXTparser:
    def __init__(self, bit):
        self.vertex_dict = OrderedDict()
        self.bit = bit

    def perform(self, extrudes):
        se_datas = []
        END = np.where(extrudes == 0)[0][0]
        extrudes = extrudes[:END]  # valid extrude

        END = np.where(extrudes == 1)[0]
        extrudes = np.split(extrudes, END + 1)[:-1]  # split extrudes

        for extrude in extrudes:
            center = dequantize(extrude[0:2] - EXT_PAD, n_bits=self.bit,
                                min_range=-1, max_range=1)
            scale = dequantize(extrude[2] - EXT_PAD, n_bits=self.bit,
                               min_range=0, max_range=1)
            extrude_value = dequantize(extrude[3:5] - EXT_PAD, n_bits=self.bit,
                                       min_range=-EXTRUDE_R, max_range=EXTRUDE_R)
            extrude_T = dequantize(extrude[5:8] - EXT_PAD, n_bits=self.bit,
                                   min_range=-EXTRUDE_R, max_range=EXTRUDE_R)
            extrude_R = ROT[extrude[8] - EXT_PAD]
            extrude_op = extrude[9] - EXT_PAD
            extrude_param = {'value': extrude_value,
                             'R': extrude_R,
                             'T': extrude_T,
                             'op': extrude_op,
                             'S': scale,
                             'C': center}
            # (3) Convert extrusion parameters
            se_data = {'extrude': extrude_param}
            se_datas.append(se_data)
        return se_datas


class SKETCHparser:
    def __init__(self, bit):
        self.vertex_dict = OrderedDict()
        self.bit = bit

    def perform(self, sketches):
        # 根据sketch sequence,以loop为单位解析出用于snake算法的轮廓
        """
        :param sketches:
        :return:
            LPSS: 以loop为单位，每一个loop的点组成一个序列
            LCURS: 以curve为代为，每一个curve的点组成一个序列
        """
        END = np.where(sketches[:, 0] == 0)[0][0]
        sketches = sketches[:END]  # valid sketch

        END = np.where(sketches[:, 0] == 1)[0]
        sketches = np.split(sketches, END + 1)[:-1]  # split sketch

        LPSS = []  # loop_point_seqs
        SCURS = []  # 目的是为了adapt to 写入.obj文件, 写成两层结构，一个face对应一个元素
        for sketch in sketches:
            sketch = sketch[:-1]
            faces = np.split(sketch, np.where(sketch[:, 0] == 2)[0] + 1)
            faces = faces[:-1]

            # Each face
            for face_idx, face in enumerate(faces):
                face = face[:-1]
                loops = np.split(face, np.where(face[:, 0] == 3)[0] + 1)
                assert len(loops[-1]) == 0
                loops = loops[:-1]

                FACE_CURS = []
                # Each loop
                for loop_idx, loop in enumerate(loops):
                    loop = loop[:-1]
                    curves = np.split(loop, np.where(loop[:, 0] == 4)[0] + 1)
                    assert len(curves[-1]) == 0
                    curves = curves[:-1]

                    loop_curves = []
                    loop_point_seq = []  # point sequences
                    for curve in curves:
                        curve_token = curve[-1]
                        curve = curve[:-1] - SKETCH_PAD  # remove padding
                        loop_curves.append(curve)
                        loop_point_seq.extend(curve)

                    LPSS.append(loop_point_seq)
                    FACE_CURS.append(loop_curves)

                SCURS.append(FACE_CURS)

        # TODO: 建立一个良好的从point sequence到SCURS的映射关系，方便优化完的point重新塞到SCURS的拓扑中
        #   目前是用LPSS，但是这个也不太方便
        return LPSS, SCURS


def parse3d(point3d):
    x = point3d['x']
    y = point3d['y']
    z = point3d['z']
    return str(x) + ' ' + str(y) + ' ' + str(z)


def parse3d_sample(point3d):
    x = point3d[0]
    y = point3d[1]
    z = point3d[2]
    return str(x) + ' ' + str(y) + ' ' + str(z)


def write_obj(file, curve_strings, curve_count, vertex_strings, vertex_count, extrude_info, refP_info):
    """Write an .obj file with the curves and verts"""

    with open(file, "w") as fh:
        # Write Meta info
        fh.write("# WaveFront *.obj file\n")
        fh.write(f"# Vertices: {vertex_count}\n")
        fh.write(f"# Curves: {curve_count}\n")
        fh.write("# ExtrudeOperation: " + extrude_info['set_op'] + "\n")
        fh.write("\n")

        # Write vertex and curve
        fh.write(vertex_strings)
        fh.write("\n")
        fh.write(curve_strings)
        fh.write("\n")

        # Write extrude value
        extrude_string = 'Extrude '
        for value in extrude_info['extrude_values']:
            extrude_string += str(value) + ' '
        fh.write(extrude_string)
        fh.write("\n")

        # Write refe plane value
        p_orig = parse3d(refP_info['pt']['origin'])
        x_axis = parse3d(refP_info['pt']['x_axis'])
        y_axis = parse3d(refP_info['pt']['y_axis'])
        z_axis = parse3d(refP_info['pt']['z_axis'])
        fh.write('T_origin ' + p_orig)
        fh.write("\n")
        fh.write('T_xaxis ' + x_axis)
        fh.write("\n")
        fh.write('T_yaxis ' + y_axis)
        fh.write("\n")
        fh.write('T_zaxis ' + z_axis)


def write_obj_sample(save_folder, data, pre_obj_name=None):
    for idx, write_data in enumerate(data):
        if pre_obj_name is None:
            obj_name = Path(save_folder).stem + '_' + str(idx).zfill(3) + "_param.obj"
            obj_file = Path(save_folder) / obj_name
        else:
            obj_file = Path(save_folder) / pre_obj_name
        extrude_param = write_data['extrude']
        vertex_strings = write_data['vertex']
        curve_strings = write_data['curve']

        """Write an .obj file with the curves and verts"""
        if extrude_param['op'] == 1:  # 'add'
            set_op = 'NewBodyFeatureOperation'
        elif extrude_param['op'] == 2:  # 'cut'
            set_op = 'CutFeatureOperation'
        elif extrude_param['op'] == 3:  # 'cut'
            set_op = 'IntersectFeatureOperation'

        with open(obj_file, "w") as fh:
            # Write Meta info
            fh.write("# WaveFront *.obj file\n")
            fh.write("# ExtrudeOperation: " + set_op + "\n")
            fh.write("\n")

            # Write vertex and curve
            fh.write(vertex_strings)
            fh.write("\n")
            fh.write(curve_strings)
            fh.write("\n")

            # Write extrude value
            extrude_string = 'Extrude '
            for value in extrude_param['value']:
                extrude_string += str(value) + ' '
            fh.write(extrude_string)
            fh.write("\n")

            # Write refe plane value
            p_orig = parse3d_sample(extrude_param['T'])
            x_axis = parse3d_sample(extrude_param['R'][0:3])
            y_axis = parse3d_sample(extrude_param['R'][3:6])
            z_axis = parse3d_sample(extrude_param['R'][6:9])

            fh.write('T_origin ' + p_orig)
            fh.write("\n")
            fh.write('T_xaxis ' + x_axis)
            fh.write("\n")
            fh.write('T_yaxis ' + y_axis)
            fh.write("\n")
            fh.write('T_zaxis ' + z_axis)
            fh.write("\n")


def write_stl_file(a_shape, filename, mode="ascii", linear_deflection=0.001, angular_deflection=0.5):
    """ export the shape to a STL file
    Be careful, the shape first need to be explicitely meshed using BRepMesh_IncrementalMesh
    a_shape: the topods_shape to export
    filename: the filename
    mode: optional, "ascii" by default. Can either be "binary"
    linear_deflection: optional, default to 0.001. Lower, more occurate mesh
    angular_deflection: optional, default to 0.5. Lower, more accurate_mesh
    """
    if a_shape.IsNull():
        raise AssertionError("Shape is null.")
    if mode not in ["ascii", "binary"]:
        raise AssertionError("mode should be either ascii or binary")
    if os.path.isfile(filename):
        print("Warning: %s file already exists and will be replaced" % filename)
    # first mesh the shape
    mesh = BRepMesh_IncrementalMesh(a_shape, linear_deflection, False, angular_deflection, True)
    #mesh.SetDeflection(0.05)
    mesh.Perform()
    if not mesh.IsDone():
        raise AssertionError("Mesh is not done.")

    stl_exporter = StlAPI_Writer()
    if mode == "ascii":
        stl_exporter.SetASCIIMode(True)
    else:  # binary, just set the ASCII flag to False
        stl_exporter.SetASCIIMode(False)
    stl_exporter.Write(a_shape, filename)

    if not os.path.isfile(filename):
        raise IOError("File not written to disk.")


def render_single_obj_to_mesh(save_folder, file_suffix='', obj=None):
    """
    将单步cad command渲染成mesh
    调用示例:
        render_single_obj_to_mesh(saved_folder, file_suffix='_aug', obj=os.path.join(save_folder, ext_param_pth))
    """
    try:
        parser = OBJParser(Path(obj))
        _, faces, meta_info = parser.parse_file(1.0)
        converter = TestOBJReConverter()
        cur_solid, _, _ = converter.parse_obj(faces, meta_info)
        analyzer = BRepCheck_Analyzer(cur_solid)
        if not analyzer.IsValid():
            raise Exception("brep check failed")

    except Exception as ex:
        msg = '{}, '.format(obj) + str(ex)
        print(msg)
        return None, None

    try:
        stl_name = Path(obj).stem + file_suffix + '.stl'
        output_path = os.path.join(save_folder, stl_name)
        write_stl_file(cur_solid, output_path, linear_deflection=0.001, angular_deflection=0.5)

    except Exception as ex:
        msg = save_folder + ', ' + str(ex)
        print(msg)
        return None, None

    return cur_solid, output_path


def change_extrude_boolean(ext):
    """将extrude的倒数第二位改成union operation (token=3) """
    new_ext = np.copy(ext)
    new_ext[9] = 3
    return new_ext