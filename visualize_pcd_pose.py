import numpy as np
import open3d as o3d
import json
from scipy.spatial.transform import Rotation as R
from get_pcd import get_point_cloud as gpc
# camera serial device
CAMERA_NAME = "145422070656"
# Fetch the point cloud and color data
vertices, colors = gpc()
pcd = np.hstack((vertices, colors))
POINT_CLOUD_FILE = 'pcd_'+CAMERA_NAME+'.npy'
# np.save(POINT_CLOUD_FILE, pcd)

# CAMERA_EXTRINSIC_FILE = '/home/ryding/repo/hand_eye_calibration_new/xarm_calib/camera_extrinsic_front_view.json'
# Load point cloud data from .npy file
point_cloud_data = np.load(POINT_CLOUD_FILE)
print("Point cloud shape:", point_cloud_data.shape)
# Convert to Open3D point cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(point_cloud_data[:, :3])
pcd.colors = o3d.utility.Vector3dVector(point_cloud_data[:, 3:])
# Optional: Estimate normals if needed for better visualization
# pcd.estimate_normals()
# Load camera extrinsic parameters from json file
# with open(CAMERA_EXTRINSIC_FILE, 'r') as f:
#     extrinsic_data = json.load(f)
# Assuming 'extrinsic' key contains the 4x4 matrix
# extrinsic_matrix = np.array(extrinsic_data['extrinsic'])
# print("Extrinsic matrix:\n", extrinsic_matrix)
# pose_matrix = np.array([[9.721153974533081055e-01, -4.300779104232788086e-02, 2.305263578891754150e-01, -2.753374166786670685e-02], 
#                                 [2.295170277357101440e-01, 3.761438131332397461e-01, -8.976848125457763672e-01, -2.416213899850845337e-01],
#                                 [-4.810369014739990234e-02, 9.255625605583190918e-01, 3.755261600017547607e-01, 7.006834149360656738e-01],
#                                 [0.0, 0.0, 0.0, 1.0]])
c2base = np.array([[ 0.01049477, -0.96580299,  0.25902946,  0.33297735],
       [-0.99989306, -0.01251735, -0.00616056,  0.04416434],
       [ 0.00919182, -0.25893755, -0.96584976,  0.63340519],
       [ 0.        ,  0.        ,  0.        ,  1.        ]])
c2ee = np.array([[-0.01106385, -0.99964285,  0.02432601,  0.07624674],
       [ 0.99967782, -0.01161345, -0.02256943, -0.03747215],
       [ 0.02284388,  0.02406847,  0.99944928, -0.09101364],
       [ 0.        ,  0.        ,  0.        ,  1.        ]])
o2c = np.loadtxt("/home/yisha/workspace/FoundationPose/debug/ob_in_cam/0.txt")

Rpi = np.eye(4)
Rpi[1, 1] = -1
Rpi[2, 2] = -1
o2c = o2c @ Rpi

pose = np.array([[ 0.99997632,  0.00519851, -0.00103783,  0.30795008],
       [ 0.00520189, -0.99997147,  0.00327728,  0.00111634],
       [-0.00102077, -0.0032826 , -0.99999409,  0.48532968],
       [ 0.        ,  0.        ,  0.        ,  1.        ]])
R90 = np.array([[0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0]])
R_trans90 = o2c[:3, :3] @ R90

o_pose = np.eye(4)
o_pose[:3, :3] = R_trans90
o_pose[:3, 3] = o2c[:3, 3]

# coordinate ee and finger
# target_pose = pose.copy()
c2base = np.dot(pose, c2ee)
o2base = np.dot(c2base, o_pose)
M_TE = np.array([[1.0, 0.0, 0.0, 0.0],
                 [0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.15],
                 [0.0, 0.0, 0.0, 1.0]])
# target_pose[:3, 3] = o2base[:3, 3]
target_pose = o2base @ np.linalg.inv(M_TE)
# test_pose = c2ee.copy()
# theta = np.pi / 2
# Rz_theta = np.array([[np.cos(theta), -np.sin(theta), 0.0, 0.0],
#                      [np.sin(theta), np.cos(theta), 0.0, 0.0],
#                      [0.0, 0.0, 1.0, 0.0],
#                      [0.0, 0.0, 0.0, 1.0]])

# test_pose = test_pose @ Rz_theta




# Mo = np.dot(np.dot(pose, c2ee), o2c)
# Mee = pose.copy()
# x_o = Mo[:3, 0]
# x_ee = Mee[:3, 0]
# cos_theta = np.dot(x_o, x_ee) / np.linalg.norm(x_o) * np.linalg.norm(x_ee)
# theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
# Rpi2 = np.eye(4)
# Rpi2[0, 0] = -1
# Rpi2[1, 1] = -1
# if theta > np.pi / 2:
#     o2c =  o2c @ Rpi2 
# breakpoint()
# Create coordinate frame for the camera pose
camera_frame_base = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
camera_frame_ee = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
camera_frame_o = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
camera_frame_targetpose = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
original_camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
# Apply the extrinsic transformation to the camera frame
# apriltag_R =  np.array ([0.46754587,-0.41416165,-0.0920513] )
# apriltag_T =  np.array ([-0.0565344, -0.03092177, 0.52419313])
# rotation = R.from_euler('xyz', apriltag_R).as_matrix()
# transformation = np.eye(4)
# transformation[:3, :3] = rotation
# transformation[:3, 3] = apriltag_T
# camera_frame.transform(extrinsic_matrix@transformation)
# print(extrinsic_matrix@transformation)
# gl2cv = np.eye(4)
# gl2cv[0, 0] = -1.0
# gl2cv[1, 1] = -1.0
# gl2cv[2, 2] = 1.0
# pose_matrix = gl2cv @ pose_matrix
# camera_frame.transform(pose_matrix)
# pcd = pcd.transform(extrinsic_matrix)
# Visualize
# K = np.array([[651.01037598,   0.0        , 646.37719727],
#        [  0.0        , 651.01037598, 355.53024292],
#        [  0.0        ,   0.0        ,   1.0]])

# pose_matrix = pose_matrix @ K
# pose_matrix = np.linalg.inv(K) @ pose_matrix
# camera_frame.transform(pose_matrix)

# Kp = np.eye(4)
# Kp[:3, :3] = np.linalg.inv(K)
# pose_matrix = Kp @ pose_matrix

# pose_matrix[0, 3] = pose_matrix[0, 3] + K[0, -1] / 2000
# pose_matrix[1, 3] = pose_matrix[1, 3] + K[1, -1] / 2000
# pose_matrix[0, 3] = pose_matrix[0, 3] + (1280 - K[0, -1]) / 2000
# pose_matrix[1, 3] = pose_matrix[1, 3] + (720 - K[1, -1]) / 2000
# breakpoint()
# rx = (np.max(point_cloud_data[:, 0]) - np.min(point_cloud_data[:, 0])) / 1280
# ry = (np.max(point_cloud_data[:, 1]) - np.min(point_cloud_data[:, 1])) / 720
# # pose_matrix[0, 3] = pose_matrix[0, 3] + K[0, -1] * rx / 2
# # pose_matrix[1, 3] = pose_matrix[1, 3] + K[1, -1] * ry / 2
# pose_matrix[0, 3] = pose_matrix[0, 3] + K[0, -1] * 3 * 1e-6
# pose_matrix[1, 3] = pose_matrix[1, 3] + K[1, -1] * 3 * 1e-6
# z = 5.389449596405029297e-01
# x_d = K[0, 2] * z / K[0, 0]
# y_d = K[1, 2] * z / K[1, 1]
# pose_matrix[0, 3] = pose_matrix[0, 3] + K[0, -1] * rx / 2
# pose_matrix[1, 3] = pose_matrix[1, 3] + K[1, -1] * ry / 2
# pose_matrix[0, 3] = pose_matrix[0, 3]
# pose_matrix[1, 3] = pose_matrix[1, 3]
camera_frame_base.transform(np.linalg.inv(c2base))
camera_frame_ee.transform(np.linalg.inv(c2ee))
camera_frame_o.transform(o2c)
camera_frame_targetpose.transform(np.linalg.inv(c2base) @ target_pose)
# print(pose_matrix)
# projected_vis_pts = np.array(pcd.points)
# projected_vis_pts = np.concatenate((projected_vis_pts, np.ones((projected_vis_pts.shape[0],1))),axis=-1)
# projected_vis_pts = (pose_matrix@projected_vis_pts.T).T[:,:3]
# projected_vis_pts = (K@projected_vis_pts.T).T
# pcd.points = o3d.utility.Vector3dVector(np.array(projected_vis_pts))
o3d.visualization.draw_geometries([pcd, camera_frame_ee, camera_frame_base, camera_frame_targetpose], # camera_frame_o, , camera_frame_targetpose,original_camera_frame, camera_frame_targetpose
                                  window_name='Point Cloud with Camera Extrinsics',
                                  width=800,
                                  height=600,
                                  point_show_normal=False)