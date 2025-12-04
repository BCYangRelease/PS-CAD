import os
import torch
import numpy as np
import pathlib
import argparse
import matplotlib.pyplot as plt
import trimesh

# Util function for loading meshes
from tqdm import tqdm
from glob import glob
from pytorch3d.io import load_objs_as_meshes, load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    FoVPerspectiveCameras, look_at_view_transform, look_at_rotation,
    RasterizationSettings, MeshRenderer, MeshRasterizer, BlendParams,
    SoftSilhouetteShader, SoftPhongShader, PointLights, TexturesVertex
)


def load_mesh(fn, device, normalize=True):
    mesh = trimesh.load_mesh(fn)
    if normalize:
        vs = mesh.vertices
        xyz_max, xyz_min = np.max(vs, axis=0), np.min(vs, axis=0)
        max_len = np.max(xyz_max - xyz_min)
        if max_len < 1:
            scale = 1.
        else:
            scale = 1 / max_len
        center_vs = np.mean(vs, axis=0)
        mesh.apply_translation(-1 * center_vs)
        mesh.apply_scale(scale)
    verts, faces = torch.from_numpy(mesh.vertices).float(), torch.from_numpy(mesh.faces)
    verts_rgb = torch.ones_like(verts)[None]  # (1, V, 3)
    textures = TexturesVertex(verts_features=verts_rgb.to(device))
    mesh = Meshes(
        verts=[verts.to(device)],
        faces=[faces.to(device)],
        textures=textures
    )

    return mesh


def render_stl_pytorch3d(input_filename, output_filename, device):
    mesh = load_mesh(input_filename, device=device)

    # Initialize a perspective camera.
    cameras = FoVPerspectiveCameras(device=device)

    # We will also create a Phong renderer. This is simpler and only needs to render one face per pixel.
    raster_settings = RasterizationSettings(
        image_size=256,
        blur_radius=0.0,
        faces_per_pixel=1,
    )
    # We can add a point light in front of the object.
    lights = PointLights(device=device, location=((0.0, 0.0, -3.0),))
    phong_renderer = MeshRenderer(
        rasterizer=MeshRasterizer(
            cameras=cameras,
            raster_settings=raster_settings
        ),
        shader=SoftPhongShader(device=device, cameras=cameras, lights=lights)
    )
    # Select the viewpoint using spherical angles
    distance = 3  # distance from camera to the object
    elevation = 50.0  # angle of elevation in degrees
    azimuth = 0.0  # No rotation so the camera is positioned on the +Z axis.

    # Get the position of the camera based on the spherical angles
    R, T = look_at_view_transform(distance, elevation, azimuth, device=device)

    # Render the mesh providing the values of R and T.
    image_ref = phong_renderer(meshes_world=mesh, R=R, T=T).squeeze()
    image_ref = image_ref.cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.grid(False)

    ax.imshow(image_ref[..., :3])
    fig.savefig(output_filename)
    plt.close()
    # plt.grid(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, required=True, help="Input folder of stl files")
    p.add_argument("--output_dir", type=str, required=True, help="Output folder of PNG files")
    p.add_argument("--device", type=str, required=True, help='Cuda device')
    p.add_argument("--width", type=int, default=384, help="Width of image")
    p.add_argument("--height", type=int, default=384, help="Height of image")

    args = p.parse_args()
    print(torch.cuda.is_available())
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda:0")

    files = []
    cad_folders = sorted(glob(args.input_dir + '/*/'))
    for folder in cad_folders:
        input_path = pathlib.Path(folder)
        files.append(sorted(input_path.glob("*.stl"))[-1])

    # files = files[1000:2000] # debug only (* remove *)

    output_path = pathlib.Path(args.output_dir)
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)

    # for fn in tqdm(files):
    #     shape = read_step_file(str(fn))
    #     render(shape, output_path.joinpath(fn.stem + ".png"), args.width, args.height)
    for fn in tqdm(files):
        render_stl_pytorch3d(fn, output_path.joinpath(fn.stem + ".png"), device=device)


if __name__ == "__main__":
    main()
