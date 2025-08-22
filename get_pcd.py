import pyrealsense2 as rs
import numpy as np
import open3d as o3d

CAMERA_NAME = "145422070656"
# CAMERA_NAME = "f1370545"

def get_point_cloud():
    # Configure depth and color streams
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(CAMERA_NAME)
    config.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 360, rs.format.rgb8, 30)
    # Start streaming
    
    align_to = rs.stream.color
    align = rs.align(align_to)
    
    profile = pipeline.start(config)
    
    threshold_filter = rs.threshold_filter(min_dist=0.15, max_dist=1.5)
    try:
        # Skip initial frames for auto-exposure adjustment
        for _ in range(5):
            pipeline.wait_for_frames()
        # Wait for a new set of frames
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        
        depth_frame = threshold_filter.process(depth_frame)

        # Check if frames are valid
        if not depth_frame or not color_frame:
            print("Failed to get frames.")
            return None, None
        # Create point cloud object and map it to the color frame
        pc = rs.pointcloud()
        pc.map_to(color_frame)
        points = pc.calculate(depth_frame)
        # Convert to numpy arrays
        vertices = np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1, 3)
        colors = np.asanyarray(color_frame.get_data()).reshape(-1, 3) 
        colors = colors[:, ::-1]  # BGR to RGB
        colors = (colors / 255.0)
        
        profile = color_frame.get_profile()
        video_stream = profile.as_video_stream_profile()
        intrinsics = video_stream.get_intrinsics()
        
        print(intrinsics)
        profile = pipeline.get_active_profile()
        rgb_intrinsics_raw = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        # breakpoint()
        return vertices, colors
    finally:
        pipeline.stop()
# Fetch the point cloud and color data
vertices, colors = get_point_cloud()

pcd = np.hstack((vertices, colors))

np.save('pcd_'+CAMERA_NAME+'.npy', pcd)

# print(colors.shape, vertices.shape)
# if vertices is not None:
#     # Create an Open3D PointCloud object and visualize
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(vertices)
#     pcd.colors = o3d.utility.Vector3dVector(colors)
#     o3d.visualization.draw_geometries([pcd], window_name="RealSense Point Cloud")