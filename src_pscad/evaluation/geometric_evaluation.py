import torch
from chamfer_distance import ChamferDistance


def pairwse_chamfer_dist(pcd1, pcd2):
    """
    pcd1: (N, 3)
    pcd2: (M, 3)
    Returns: scalar chamfer distance
    """
    chamfer = ChamferDistance()

    # 增加 batch 维度
    if len(pcd1.shape) == 2:
        pcd1 = pcd1.unsqueeze(0)   # (1, N, 3)
        pcd2 = pcd2.unsqueeze(0)   # (1, M, 3)
    else:
        assert pcd1.shape[0] == pcd2.shape[0], \
            "Wrong batch number when evaluating chamfer distance between two point clouds"

    dl, dr, _, _ = chamfer(pcd1, pcd2)

    cd = dl.mean() + dr.mean()
    return cd