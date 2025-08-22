# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from estimater import *
from datareader import *
import argparse
import time 
import numpy as np
import open3d as o3d
import json
from scipy.spatial.transform import Rotation as R
# # Replace these file paths with your actual file locations
# POINT_CLOUD_FILE = 'pcd_145422070656.npy'
# CAMERA_EXTRINSIC_FILE = '/home/ryding/repo/hand_eye_calibration_new/xarm_calib/camera_extrinsic_front_view.json'
# # Load point cloud data from .npy file
# point_cloud_data = np.load(POINT_CLOUD_FILE)
# print("Point cloud shape:", point_cloud_data.shape)
# # Convert to Open3D point cloud
# pcd = o3d.geometry.PointCloud()
# pcd.points = o3d.utility.Vector3dVector(point_cloud_data[:, :3])
# pcd.colors = o3d.utility.Vector3dVector(point_cloud_data[:, 3:])
# vis_pcd = pcd

if __name__=='__main__':
  parser = argparse.ArgumentParser()
  code_dir = os.path.dirname(os.path.realpath(__file__))
  parser.add_argument('--mesh_file', type=str, default=f'{code_dir}/demo_data/mustard2/mesh/textured_simple.obj')
  parser.add_argument('--test_scene_dir', type=str, default=f'{code_dir}/demo_data/mustard2') 
  parser.add_argument('--est_refine_iter', type=int, default=5)
  parser.add_argument('--track_refine_iter', type=int, default=2)
  parser.add_argument('--debug', type=int, default=2)
  parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug')
  args = parser.parse_args()

  set_logging_format()
  set_seed(0)

  mesh = trimesh.load(args.mesh_file)

  debug = args.debug
  debug_dir = args.debug_dir #+ str(time.time())
  # os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

  to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
  bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

  scorer = ScorePredictor()
  refiner = PoseRefinePredictor()
  glctx = dr.RasterizeCudaContext()
  est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer, refiner=refiner, debug_dir=debug_dir, debug=debug, glctx=glctx)
  logging.info("estimator initialization done")

  reader = YcbineoatReader(video_dir=args.test_scene_dir, shorter_side=None, zfar=np.inf)
  
  for i in range(len(reader.color_files)):
    logging.info(f'i:{i}')
    color = reader.get_color(i)
    depth = reader.get_depth(i) # depth:(0.0,2.0) for foundationpose / depth:(0.0,0.064) for foundationpose
   
    if i==0:
      mask = reader.get_mask(0).astype(bool)
      # breakpoint()
      pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)

      if debug>=3:
        m = mesh.copy()
        m.apply_transform(pose)
        m.export(f'{debug_dir}/model_tf.obj')
        xyz_map = depth2xyzmap(depth, reader.K)
        valid = depth>=0.001
        pcd = toOpen3dCloud(xyz_map[valid], color[valid])
        # import pdb; pdb.set_trace()
        o3d.io.write_point_cloud(f'{debug_dir}/scene_complete.ply', pcd)
        # o3d.io.write_point_cloud('tmp_scene_complete.ply', pcd)
    else:
      pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=args.track_refine_iter)
    # breakpoint()
    # transform camera coordinate from right-bottom to center
    # pose[0, 3] = pose[0, 3] + reader.K[0, -1] / 2000
    # pose[1, 3] = pose[1, 3] + reader.K[1, -1] / 2000
    os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
    np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4,4))
    if i == 0:
      np.savetxt(f'/home/yisha/workspace/finger_motor/{i}.txt', pose.reshape(4,4))

    if debug>=1:
      center_pose = pose@np.linalg.inv(to_origin)
      # breakpoint()
      # center_pose[:3,3] = np.float64(0.0)
      vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
      vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=reader.K, thickness=3, transparency=0, is_input_rgb=True)
      cv2.imshow('1', vis[...,::-1])
      cv2.waitKey(1)


    if debug>=2:
      os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
      imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis)
      
    if debug == -1:
      # convert pcd
      # center_pose = pose@np.linalg.inv(to_origin)
      # center_pose = pose
      # vis_pts = np.array(vis_pcd.points)
      # homo_pts = np.concatenate((vis_pts, np.ones((vis_pts.shape[0],1))), axis=-1)
      # breakpoint()
      # vis_pts = (center_pose@homo_pts.T).T[:,:3]
      # # align_K = reader.K
      # # align_K[-1,0] = align_K[0,0] * 0.5
      # # align_K[-1,1] = align_K[1,1] * 0.5
      # projected_vis_pts = (reader.K@vis_pts.T).T
      # vis_pcd_transformed = o3d.geometry.PointCloud()
      # vis_pcd_transformed.points = o3d.utility.Vector3dVector(np.array(projected_vis_pts)) #
      # vis_pcd_transformed.colors = o3d.utility.Vector3dVector(np.array(vis_pcd.colors))
      # # vis_pcd.points = vis_pts
      pcd_path = "/home/yisha/workspace/FoundationPose/debug/scene_complete.ply"
      vis_pcd = o3d.io.read_point_cloud(pcd_path)
      camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
      camera_frame.transform(pose)
      camera_frame_ori = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
      
      o3d.visualization.draw_geometries([vis_pcd, camera_frame, camera_frame_ori], # _transformed, camera_frame, camera_frame_ori
                                  window_name='Point Cloud under right-top-corner camera coordinate',
                                  width=800,
                                  height=600,
                                  point_show_normal=False)
      
      
      

