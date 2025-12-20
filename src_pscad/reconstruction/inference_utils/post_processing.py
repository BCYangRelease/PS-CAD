import numpy as np
import torch
import open3d as o3d



def open3d_ext_ICP(
        pcd_ext, pcd_retain, normal_ext, normal_retain=None, principal_normal=None, debug=False,
        COS_THRESHOLD=0.04, max_codist=0.035
):

    def ICP_implementation(source, target, target_normal, mode='p2point', MAX_CODIST=0.035):
        source_o3d, target_o3d = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
        source_o3d.points = o3d.utility.Vector3dVector(source)
        target_o3d.points = o3d.utility.Vector3dVector(target)
        trans_init = np.identity(4, dtype=float)

        if mode == 'p2point':
            icp_result = o3d.pipelines.registration.registration_icp(
                source_o3d, target_o3d, max_correspondence_distance=MAX_CODIST,
                init=trans_init,
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
            )
        elif mode == 'p2plane':
            target_o3d.normals = o3d.utility.Vector3dVector(target_normal)
            icp_result = o3d.pipelines.registration.registration_icp(
                source_o3d, target_o3d, max_correspondence_distance=MAX_CODIST,
                init=trans_init,
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
            )
        else:
            raise NotImplementedError

        result_transform_mat = icp_result.transformation
        return result_transform_mat


    def pcd_transformation(mat, pcd):
        if len(pcd.shape) == 2:
            pcd = pcd[..., np.newaxis]
        pcd_pad = np.ones_like(pcd)[:, 0:1, :]
        t_pcd = np.concatenate([pcd, pcd_pad], axis=1)
        t_pcd = np.einsum('xy, byz->bxz', mat, t_pcd)
        return t_pcd[:, :3, 0]


    def normal_transformation(mat, normal):
        if len(normal.shape) == 2:
            normal = normal[..., np.newaxis]
        t_normal = np.einsum('xy, byz->bxz', mat[:3, :3], normal)
        return t_normal[:, :, 0]

    """
    利用ICP算法对extrude point cloud 和 pcd_retain配准。使用open3d已有的配准算法 PointToPoint(), PointToPlane()
    实现方式: 获取extrude pcd中的上下底面；与pcd retain配准。
    :param pcd_ext: np.ndarray([n,3])
    :param pcd_retain: torch.tensor([1,n,3])
    :param normal_ext: torch.tensor([1,n,3])
    :param normal_retain:
    :param principal_normal: ext的朝向normal，根据extrude sequence rotation param确定;
    :param debug:
    :param COS_THRESHOLD: principal normal和 ext normal的误差允许范围。
    :return:
    """
    if max_codist > 0.18:
        max_codist = 0.18  # 设置一个阈值上限
    if max_codist < 0.035:
        max_codist = 0.035  # 设置一个阈值下限
    if isinstance(principal_normal, torch.Tensor):
        principal_normal = principal_normal.cpu().numpy()  # 1,3
    if isinstance(normal_retain, torch.Tensor):
        normal_retain = normal_retain.cpu().numpy()[0]
    if isinstance(pcd_retain, torch.Tensor):
        pcd_retain = pcd_retain.cpu().numpy()[0]

    norm_ne = np.linalg.norm(normal_ext, axis=1)
    norm_pne = np.linalg.norm(principal_normal, axis=1)
    normal_dot = normal_ext @ principal_normal.transpose((1, 0))  # n,1
    normal_cos_sim = normal_dot[:, 0] / (norm_pne * norm_ne)
    filter_upper_ext = 1 - normal_cos_sim < COS_THRESHOLD  # 正向的filter，和rot_normal同向
    filter_down_ext = normal_cos_sim + 1 < COS_THRESHOLD

    pcd_upext = pcd_ext[filter_upper_ext]
    pcd_doext = pcd_ext[filter_down_ext]
    normal_upext = normal_ext[filter_upper_ext]
    normal_doext = normal_ext[filter_down_ext]

    # 将pcd_upext和pcd_doext concat起来，与pcd_retain进行 PointToPlane配准, 该配准距离表示ext整体的平移距离
    pcd_facext = np.vstack([pcd_upext, pcd_doext])
    normal_faceext = np.vstack([normal_upext, normal_doext])
    trans_rev_token = pcd_facext.shape[0] > pcd_retain.shape[0] * 2
    if trans_rev_token:
        icp_result = ICP_implementation(pcd_retain, pcd_facext, normal_faceext, mode='p2point', MAX_CODIST=max_codist)
        icp_result = np.linalg.inv(icp_result)
    else:
        icp_result = ICP_implementation(pcd_facext, pcd_retain, normal_retain, mode='p2point', MAX_CODIST=max_codist)

    status = True
    # 如果icp_result中的旋转变换和extrusion normal之间的夹角超过了30度，则考虑丢弃该变换；
    # 利用icp_upresult对pcd_facext变换。
    # 判断上下底面的法向是否大于0，若大于0，则平移结果就是上下底面平移的平均值；若小于0，则平移结果是，
    #   上底面到下底面的值，下底面到上底面的值的平均；
    t_pcd_faceext = pcd_transformation(icp_result, pcd_facext)
    t_normal_upext = normal_transformation(icp_result, normal_upext)
    t_normal_doext = normal_transformation(icp_result, normal_doext)
    # 因为t_normal_upext和normal_upext一一对应，所以直接乘即可
    dot_normal_up, dot_normal_do = np.mean(np.sum(t_normal_upext * normal_upext, axis=1)), \
                                   np.mean(np.sum(t_normal_doext * normal_doext, axis=1))
    if dot_normal_up > 0:
        refine_ext_trans = t_pcd_faceext[:(t_pcd_faceext.shape[1] // 2), :] - pcd_facext[:(pcd_facext.shape[1] // 2), :]
        refine_ext_trans = np.mean(refine_ext_trans, axis=0)  # 3
    else:
        refine_ext_trans = t_pcd_faceext[:(t_pcd_faceext.shape[1] // 2), :] - pcd_facext[(pcd_facext.shape[1] // 2):, :]
        refine_ext_trans = np.mean(refine_ext_trans, axis=0)  # 3

    # 分别对pcd_upext, pcd_doext进行配准，
    pcd_upext = pcd_upext + refine_ext_trans[np.newaxis, :]
    if trans_rev_token:
        icp_upresult = ICP_implementation(pcd_retain, pcd_upext, normal_upext, mode='p2point', MAX_CODIST=0.035)
        icp_upresult = np.linalg.inv(icp_upresult)
    else:
        icp_upresult = ICP_implementation(pcd_upext, pcd_retain, normal_retain, mode='p2point', MAX_CODIST=0.035)
    t_pcd_upext = pcd_transformation(icp_upresult, pcd_upext)
    refine_extup_trans = np.mean(t_pcd_upext - pcd_upext, axis=0)

    pcd_doext = pcd_doext + refine_ext_trans[np.newaxis, :]
    if trans_rev_token:
        icp_doresult = ICP_implementation(pcd_retain, pcd_doext, normal_doext, mode='p2point', MAX_CODIST=0.035)
        icp_doresult = np.linalg.inv(icp_doresult)
    else:
        icp_doresult = ICP_implementation(pcd_doext, pcd_retain, normal_retain, mode='p2point', MAX_CODIST=0.035)
    t_pcd_doext = pcd_transformation(icp_doresult, pcd_doext)
    refine_extdo_trans = np.mean(t_pcd_doext - pcd_doext, axis=0)

    upper_range_refine = refine_extup_trans @ principal_normal.transpose((1, 0))
    upper_range_refine = upper_range_refine / norm_pne
    down_range_refine = refine_extdo_trans @ principal_normal.transpose((1, 0))
    down_range_refine = down_range_refine / norm_pne

    if debug:
        # 利用transformation矩阵变换点云，看看是不是因为transformation矩阵不可以忽略的问题？
        return refine_ext_trans, upper_range_refine, down_range_refine, status, \
               t_pcd_faceext, np.vstack([pcd_upext, pcd_doext]), np.vstack([t_pcd_upext, t_pcd_doext])
    return refine_ext_trans, upper_range_refine, down_range_refine, status
