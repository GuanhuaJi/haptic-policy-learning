import os
import h5py
import numpy as np
import argparse
from tqdm import tqdm
from PIL import Image
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

'''
Unified script to convert robomimic HDF5 demonstrations directly to LeRobotDataset format.
Supports both state-based and image-based modes.
No intermediate merge step needed - converts directly from original demo files.

Action space:
- Default: [x, y, z, ax, ay, az, gripper] (7D) - axis-angle representation (RAW)
- With --quaternion: [x, y, z, qx, qy, qz, qw, gripper] (8D) - quaternion representation

Output structure:
- observation.state (16D): Consolidated robot state
  [eef_pos(3), eef_quat(4), gripper_qpos(2), joint_pos(7)]
- observation.environment_state (42D): Consolidated object states
  [cross(7), cube(7), cylinder(7), bin(7), cup(7), plate(7)]
  Each object: [pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w]
'''

# === Language instruction mappings ===
DEMO_FILE_TO_INSTRUCTION = {
    'demo_00_highres.hdf5': "place the cross into the bin",
    'demo_01_highres.hdf5': "place the cross into the cup",
    'demo_02_highres.hdf5': "place the cross into the plate",
    'demo_10_highres.hdf5': "place the cube into the bin",
    'demo_11_highres.hdf5': "place the cube into the cup",
    'demo_12_highres.hdf5': "place the cube into the plate",
    'demo_20_highres.hdf5': "place the cylinder into the bin",
    'demo_21_highres.hdf5': "place the cylinder into the cup",
    'demo_22_highres.hdf5': "place the cylinder into the plate",
}








def axis_angle_to_quaternion(axis_angle):
    """
    Convert axis-angle representation to quaternion.
    
    Args:
        axis_angle: numpy array of shape (..., 3) representing axis-angle
                   The magnitude is the angle, direction is the axis
    
    Returns:
        quaternion: numpy array of shape (..., 4) in format [qx, qy, qz, qw]
    """
    original_shape = axis_angle.shape
    axis_angle_flat = axis_angle.reshape(-1, 3)
    
    # Use scipy's Rotation to convert
    rot = R.from_rotvec(axis_angle_flat)
    quat = rot.as_quat()  # Returns [qx, qy, qz, qw]
    
    return quat.reshape(original_shape[:-1] + (4,))


def quaternion_multiply(q1, q2):
    """
    Multiply two quaternions: result = q1 * q2.
    
    Args:
        q1: First quaternion, shape (..., 4) in format [qx, qy, qz, qw]
        q2: Second quaternion, shape (..., 4) in format [qx, qy, qz, qw]
    
    Returns:
        Product quaternion, shape (..., 4) in format [qx, qy, qz, qw]
    """
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    
    return np.stack([x, y, z, w], axis=-1)


def quaternion_inverse(q):
    """
    Compute quaternion inverse (conjugate for unit quaternions).
    
    Args:
        q: Quaternion, shape (..., 4) in format [qx, qy, qz, qw]
    
    Returns:
        Inverse quaternion, shape (..., 4)
    """
    # For unit quaternions, inverse = conjugate = [-qx, -qy, -qz, qw]
    q_inv = q.copy()
    q_inv[..., :3] = -q_inv[..., :3]  # Negate x, y, z components
    return q_inv


def canonicalize_quaternion(q):
    """
    Ensure quaternion has positive w component (canonical form).
    Since q and -q represent the same rotation, we enforce w >= 0.
    
    Args:
        q: Quaternion, shape (..., 4) in format [qx, qy, qz, qw]
    
    Returns:
        Canonicalized quaternion with w >= 0
    """
    # If w < 0, negate the entire quaternion to make w > 0
    q_canon = q.copy()
    negative_w_mask = q[..., 3] < 0
    q_canon[negative_w_mask] = -q_canon[negative_w_mask]
    return q_canon


def transform_to_relative_coordinates(eef_pos, eef_quat, obj_data):
    """
    Transform object pose from world frame to robot EEF frame.
    
    Args:
        eef_pos: End-effector position in world frame, shape (..., 3)
        eef_quat: End-effector quaternion in world frame, shape (..., 4) [qx, qy, qz, qw]
        obj_data: Object data in world frame, shape (..., 7) [pos(3), quat(4)]
    
    Returns:
        Object data in EEF frame, shape (..., 7) [pos_rel(3), quat_rel(4)]
    """
    # Extract object position and quaternion
    obj_pos = obj_data[..., :3]  # (T, 3)
    obj_quat = obj_data[..., 3:7]  # (T, 4)
    
    # Transform position: relative_pos = obj_pos - eef_pos
    pos_relative = obj_pos - eef_pos
    
    # Transform orientation: quat_relative = eef_quat_inv * obj_quat
    eef_quat_inv = quaternion_inverse(eef_quat)
    quat_relative = quaternion_multiply(eef_quat_inv, obj_quat)
    
    # Canonicalize quaternion to have w >= 0 (removes q/-q ambiguity)
    quat_relative = canonicalize_quaternion(quat_relative)
    
    # Concatenate back to 7D
    return np.concatenate([pos_relative, quat_relative], axis=-1)

def plot_action_conversion_check(input_dir, demo_files, num_demos=5):
    """
    Plot axis-angle and quaternion time series for first few demos to verify conversion.
    Creates individual plots for each demo and saves them in a folder.
    
    Args:
        input_dir: Directory containing demo HDF5 files
        demo_files: List of demo files
        num_demos: Number of demos to plot (default: 5)
    """
    print("\n" + "="*80)
    print("Plotting axis-angle to quaternion conversion for verification")
    print("="*80)
    
    # Create output directory for plots
    output_dir = 'action_conversion_plots'
    os.makedirs(output_dir, exist_ok=True)
    
    demo_count = 0
    
    for demo_file_idx, demo_file in enumerate(demo_files):
        if demo_count >= num_demos:
            break
            
        filepath = os.path.join(input_dir, demo_file)
        
        with h5py.File(filepath, 'r') as f:
            demo_keys = list(f['data'].keys())
            
            for demo_key in demo_keys:
                if demo_count >= num_demos:
                    break
                
                demo = f[f'data/{demo_key}']
                actions = demo['actions'][:]  # Shape: (T, 7) - [x, y, z, ax, ay, az, gripper]
                
                # Extract axis-angle part
                axis_angle = actions[:, 3:6]  # (T, 3)
                
                # Convert to quaternion
                quaternions = axis_angle_to_quaternion(axis_angle)  # (T, 4)
                
                T = len(actions)
                timesteps = np.arange(T)
                
                # Create a new figure for this demo
                fig, axes = plt.subplots(2, 1, figsize=(12, 8))
                
                # Plot axis-angle
                axes[0].plot(timesteps, axis_angle[:, 0], 'r-', linewidth=2, label='ax', alpha=0.8)
                axes[0].plot(timesteps, axis_angle[:, 1], 'g-', linewidth=2, label='ay', alpha=0.8)
                axes[0].plot(timesteps, axis_angle[:, 2], 'b-', linewidth=2, label='az', alpha=0.8)
                axes[0].set_xlabel('Timestep', fontsize=12)
                axes[0].set_ylabel('Value', fontsize=12)
                axes[0].set_title(f'Demo {demo_count} ({demo_file}/{demo_key}) - Axis-Angle Representation', 
                                fontsize=13, fontweight='bold')
                axes[0].grid(True, alpha=0.3)
                axes[0].legend(loc='upper right', fontsize=10)
                
                # Plot quaternions
                axes[1].plot(timesteps, quaternions[:, 0], 'r-', linewidth=2, label='qx', alpha=0.8)
                axes[1].plot(timesteps, quaternions[:, 1], 'g-', linewidth=2, label='qy', alpha=0.8)
                axes[1].plot(timesteps, quaternions[:, 2], 'b-', linewidth=2, label='qz', alpha=0.8)
                axes[1].plot(timesteps, quaternions[:, 3], 'm-', linewidth=2, label='qw', alpha=0.8)
                axes[1].set_xlabel('Timestep', fontsize=12)
                axes[1].set_ylabel('Value', fontsize=12)
                axes[1].set_title(f'Demo {demo_count} ({demo_file}/{demo_key}) - Quaternion Representation', 
                                fontsize=13, fontweight='bold')
                axes[1].grid(True, alpha=0.3)
                axes[1].legend(loc='upper right', fontsize=10)
                
                plt.tight_layout()
                
                # Save plot
                output_plot = os.path.join(output_dir, f'demo_{demo_count:02d}_{demo_file.replace(".hdf5", "")}_{demo_key}.png')
                plt.savefig(output_plot, dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                print(f"  ✓ Demo {demo_count}: Saved plot to {output_plot}")
                
                demo_count += 1
    
    print(f"\n✓ All plots saved to: {output_dir}/")
    print("="*80 + "\n")


def print_hdf5_structure(group, prefix=""):
    """Recursively print the structure of an HDF5 group/dataset"""
    for key in group.keys():
        item = group[key]
        if hasattr(item, 'keys'):  # It's a group
            print(f"{prefix}{key}/ (group)")
            print_hdf5_structure(item, prefix + "  ")
        else:  # It's a dataset
            print(f"{prefix}{key} (dataset) - shape: {item.shape}, dtype: {item.dtype}")

def convert_robomimic_to_lerobot(
    input_dir,
    output_root,
    repo_id,
    mode='state',
    fps=20,
    demo_files=None,
    action_convert_to_quaternion=False,
    use_relative_coordinates=False,
    filter_spatial_half_objects=False,
):
    """
    Convert robomimic demonstrations directly to LeRobotDataset.
    Keeps all data RAW without preprocessing.
    
    Args:
        input_dir: Directory containing the original demo HDF5 files
        output_root: Root directory for output LeRobotDataset
        repo_id: Repository ID for the dataset
        mode: 'state' or 'image'
        fps: Frames per second
        demo_files: List of demo files to process (None = all files)
        action_convert_to_quaternion: If True, convert action axis-angle to quaternion (7D->8D)
                              If False (default), keep original axis-angle (7D)
        use_relative_coordinates: If True, transform object poses to be relative to robot EEF
                                 If False (default), keep absolute world coordinates
    """
    
    if demo_files is None:
        demo_files = sorted(DEMO_FILE_TO_INSTRUCTION.keys())
    
    # Validate files exist
    for demo_file in demo_files:
        filepath = os.path.join(input_dir, demo_file)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Demo file not found: {filepath}")
    
    print("="*80)
    action_info = "quaternion (8D)" if action_convert_to_quaternion else "axis-angle (7D)"
    coord_info = "relative to EEF" if use_relative_coordinates else "absolute world"
    print(f"Converting Robomimic to LeRobot - Mode: {mode}, Action: {action_info}")
    print("="*80)
    print(f"Input directory: {input_dir}")
    print(f"Output: {output_root}")
    print(f"Files to process: {len(demo_files)}")
    print(f"Convert to quaternion: {action_convert_to_quaternion}")
    print(f"Object coordinates: {coord_info}")
    print("="*80)
    
    # Plot axis-angle to quaternion conversion for first 5 demos (if converting)
    if action_convert_to_quaternion:
        plot_action_conversion_check(input_dir, demo_files, num_demos=5)
    
    # Infer dimensions from first demo
    first_file = os.path.join(input_dir, demo_files[0])
    with h5py.File(first_file, 'r') as f:
        first_demo = list(f['data'].keys())[0]
        demo = f[f'data/{first_demo}']
        
        # check what is in the demo

        
        print(f"Structure of demo '{first_demo}':")
        print_hdf5_structure(demo)
        print("\n" + "="*50 + "\n")
                

        # Get shapes from actual data
        # Action shape depends on whether we convert axis-angle to quaternion
        if action_convert_to_quaternion:
            # Converted action: [x, y, z, qx, qy, qz, qw, gripper] (8D)
            action_shape = (8,)
        else:
            # Original action: [x, y, z, ax, ay, az, gripper] (7D)
            action_shape = (7,)
        
        eef_pos_shape = demo['obs/robot0_eef_pos'][0].shape  # (3,)
        eef_quat_shape = demo['obs/robot0_eef_quat'][0].shape  # (4,)
        gripper_qpos_shape = demo['obs/robot0_gripper_qpos'][0].shape  # (2,)
        joint_pos_shape = demo['obs/robot0_joint_pos'][0].shape  # (7,)
        
        # Calculate consolidated dimensions
        # Robot state: eef_pos(3) + eef_quat(4) + gripper_qpos(2) + joint_pos(7) = 16
        robot_state_dim = eef_pos_shape[0] + eef_quat_shape[0] + gripper_qpos_shape[0] + joint_pos_shape[0]
        
        # Environment state: 6 objects * 7 dimensions each = 42
        # Each object has 7 dimensions: pos(3) + quat(4)
        single_object_shape = (7,)
        num_objects = 6  # cross, cube, cylinder, bin, cup, plate
        environment_state_dim = num_objects * single_object_shape[0]
        
        if mode == 'image':
            agentview_image = demo['obs/agentview_image'][0]
            robot0_eye_in_hand_image = demo['obs/robot0_eye_in_hand_image'][0]
            agentview_shape = agentview_image.shape
            robot0_eye_in_hand_shape = robot0_eye_in_hand_image.shape
    
    # Define features based on mode - consolidate into clean state and environment_state
    # Robot state: eef_pos + eef_quat + gripper_qpos + joint_pos
    # Environment state: all 6 objects (cross, cube, cylinder, bin, cup, plate)
    if mode == 'state':
        # Action feature definition depends on conversion mode
        if action_convert_to_quaternion:
            action_feature = {"dtype": "float32", "shape": action_shape, "names": ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper"]}
        else:
            action_feature = {"dtype": "float32", "shape": action_shape, "names": ["x", "y", "z", "ax", "ay", "az", "gripper"]}
        
        # Robot state names: eef_pos(3) + eef_quat(4) + gripper_qpos(2) + joint_pos(7)
        robot_state_names = [
            "eef_pos_x", "eef_pos_y", "eef_pos_z",
            "eef_quat_x", "eef_quat_y", "eef_quat_z", "eef_quat_w",
            "gripper_pos_0", "gripper_pos_1",
            "joint_pos_0", "joint_pos_1", "joint_pos_2", "joint_pos_3", "joint_pos_4", "joint_pos_5", "joint_pos_6"
        ]
        
        # Environment state names: 6 objects * 7 dimensions each
        environment_state_names = []
        object_names = ["cross", "cube", "cylinder", "bin", "cup", "plate"]
        for obj_name in object_names:
            environment_state_names.extend([
                f"{obj_name}_pos_x", f"{obj_name}_pos_y", f"{obj_name}_pos_z",
                f"{obj_name}_quat_x", f"{obj_name}_quat_y", f"{obj_name}_quat_z", f"{obj_name}_quat_w"
            ])
        
        features = {
            "action": action_feature,
            "observation.state": {"dtype": "float32", "shape": (robot_state_dim,), "names": robot_state_names},
            "observation.environment_state": {"dtype": "float32", "shape": (environment_state_dim,), "names": environment_state_names},
        }
    else:  # image mode
        # Action feature definition depends on conversion mode
        if action_convert_to_quaternion:
            action_feature = {"dtype": "float32", "shape": action_shape, "names": ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper"]}
        else:
            action_feature = {"dtype": "float32", "shape": action_shape, "names": ["x", "y", "z", "ax", "ay", "az", "gripper"]}
        
        # Robot state names: eef_pos(3) + eef_quat(4) + gripper_qpos(2) + joint_pos(7)
        robot_state_names = [
            "eef_pos_x", "eef_pos_y", "eef_pos_z",
            "eef_quat_x", "eef_quat_y", "eef_quat_z", "eef_quat_w",
            "gripper_pos_0", "gripper_pos_1",
            "joint_pos_0", "joint_pos_1", "joint_pos_2", "joint_pos_3", "joint_pos_4", "joint_pos_5", "joint_pos_6"
        ]
        
        # Environment state names: 6 objects * 7 dimensions each
        environment_state_names = []
        object_names = ["cross", "cube", "cylinder", "bin", "cup", "plate"]
        for obj_name in object_names:
            environment_state_names.extend([
                f"{obj_name}_pos_x", f"{obj_name}_pos_y", f"{obj_name}_pos_z",
                f"{obj_name}_quat_x", f"{obj_name}_quat_y", f"{obj_name}_quat_z", f"{obj_name}_quat_w"
            ])
        
        features = {
            "action": action_feature,
            "observation.images.agentview": {"dtype": "image", "shape": agentview_shape, "names": ["height", "width", "channels"]},
            "observation.images.robot0_eye_in_hand": {"dtype": "image", "shape": robot0_eye_in_hand_shape, "names": ["height", "width", "channels"]},
            "observation.state": {"dtype": "float32", "shape": (robot_state_dim,), "names": robot_state_names},
            "observation.environment_state": {"dtype": "float32", "shape": (environment_state_dim,), "names": environment_state_names},
        }
    
    # Create dataset
    output_path = os.path.join(output_root, repo_id)
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_path,
        fps=fps,
        features=features,
        use_videos=(mode == 'image')
    )
    
    # Process each demo file
    total_episodes = 0
    for demo_file in demo_files:
        filepath = os.path.join(input_dir, demo_file)
        instruction = DEMO_FILE_TO_INSTRUCTION[demo_file]
        
        print(f"\nProcessing {demo_file}: '{instruction}'")
        
        with h5py.File(filepath, 'r') as f:
            demo_keys = list(f['data'].keys())
            print(f"  Found {len(demo_keys)} demonstrations")
            
            object = ["cross", "cube", "cylinder"]
            container = ["bin", "cup", "plate"]
            target_object = object[0]
            target_container = container[0]
            for obj in object:
                if obj in instruction:
                    target_object = obj
                    break
            for container in container:
                if container in instruction:
                    target_container = container
                    break
            
            dict_pose = {
                target_object: [],
                target_container: [],
            }
            
            count = 0
            for demo_key in tqdm(demo_keys, desc=f"  Converting {demo_file}"):
                count += 1
                # if count > 10:
                #     break
                demo = f[f'data/{demo_key}']
                
                
                # Load all raw data
                actions_raw = demo['actions'][:]  # (T, 7): [x, y, z, ax, ay, az, gripper]
                eef_pos = demo['obs/robot0_eef_pos'][:]
                
                
                
                eef_quat = demo['obs/robot0_eef_quat'][:]
                gripper_qpos = demo['obs/robot0_gripper_qpos'][:]
                joint_pos = demo['obs/robot0_joint_pos'][:]
                objects = demo['obs/object'][:]  # (T, 42) - all 6 objects
                
                
                
                # Conditionally convert action from axis-angle to quaternion
                if action_convert_to_quaternion:
                    # Convert: [x, y, z, ax, ay, az, gripper] (7D) -> [x, y, z, qx, qy, qz, qw, gripper] (8D)
                    pos_action = actions_raw[:, 0:3]  # (T, 3)
                    axis_angle_action = actions_raw[:, 3:6]  # (T, 3)
                    gripper_action = actions_raw[:, 6:7]  # (T, 1)
                    
                    quat_action = axis_angle_to_quaternion(axis_angle_action)  # (T, 4)
                    actions = np.concatenate([pos_action, quat_action, gripper_action], axis=1)  # (T, 8)
                else:
                    # Keep original axis-angle representation: [x, y, z, ax, ay, az, gripper] (7D)
                    actions = actions_raw
                
                # Split objects into individual named objects
                # Object array layout: [cross(7), cube(7), cylinder(7), bin(7), cup(7), plate(7)]
                cross = objects[:, 0:7]
                cube = objects[:, 7:14]
                cylinder = objects[:, 14:21]
                bin_obj = objects[:, 21:28]
                cup = objects[:, 28:35]
                plate = objects[:, 35:42]
                
                # # Filter out episodes where target object's x-axis position is < 0 (spatial half filtering)
                # if filter_spatial_half_objects:
                #     if 'cross' in instruction and cross[0, 0] < 0:
                #         continue
                #     if 'cube' in instruction and cube[0, 0] < 0:
                #         continue
                #     if 'cylinder' in instruction and cylinder[0, 0] < 0:
                #         continue
                    
                if filter_spatial_half_objects:
                    # the object will be initialized in [-0.25, -0.02]
                    if 'cross' in instruction and cross[0, 1] < -0.135:
                        continue
                    if 'cube' in instruction and cube[0, 1] < -0.135:
                        continue
                    if 'cylinder' in instruction and cylinder[0, 1] < -0.135:
                        continue
                    
                if 'cross' == target_object:
                    dict_pose['cross'].append(cross[:1,:])
                if 'cube' == target_object:
                    dict_pose['cube'].append(cube[:1,:])
                if 'cylinder' == target_object:
                    dict_pose['cylinder'].append(cylinder[:1,:])
                if 'bin' == target_container:
                    dict_pose['bin'].append(bin_obj[:1,:])
                if 'cup' == target_container:
                    dict_pose['cup'].append(cup[:1,:])
                if 'plate' == target_container:
                    dict_pose['plate'].append(plate[:1,:])
                
                # Transform to relative coordinates if requested
                if use_relative_coordinates:
                    cross = transform_to_relative_coordinates(eef_pos, eef_quat, cross)
                    cube = transform_to_relative_coordinates(eef_pos, eef_quat, cube)
                    cylinder = transform_to_relative_coordinates(eef_pos, eef_quat, cylinder)
                    bin_obj = transform_to_relative_coordinates(eef_pos, eef_quat, bin_obj)
                    cup = transform_to_relative_coordinates(eef_pos, eef_quat, cup)
                    plate = transform_to_relative_coordinates(eef_pos, eef_quat, plate)
                
                T = len(actions)
                
                # Load images if in image mode
                if mode == 'image':
                    agentview_images = demo['obs/agentview_image'][:]
                    robot0_eye_in_hand_images = demo['obs/robot0_eye_in_hand_image'][:]
                
                # Convert each timestep - consolidate into clean state vectors
                for t in range(T):
                    if mode == 'state':
                        # Consolidate robot state: eef_pos + eef_quat + gripper_qpos + joint_pos
                        robot_state = np.concatenate([
                            eef_pos[t],      # (3,)
                            eef_quat[t],     # (4,)
                            gripper_qpos[t], # (2,)
                            joint_pos[t]     # (7,)
                        ])  # Total: (16,)
                        
                        # Consolidate environment state: all 6 objects
                        environment_state = np.concatenate([
                            cross[t],     # (7,)
                            cube[t],      # (7,)
                            cylinder[t],  # (7,)
                            bin_obj[t],   # (7,)
                            cup[t],       # (7,)
                            plate[t]      # (7,)
                        ])  # Total: (42,)
                        
                        frame = {
                            "action": actions[t].astype(np.float32),
                            "observation.state": robot_state.astype(np.float32),
                            "observation.environment_state": environment_state.astype(np.float32),
                            "task": instruction,  # e.g., "place the cross into the bin"
                        }
                    else:  # image mode
                        # Keep images at original resolution (no resizing)
                        agentview_img = Image.fromarray(agentview_images[t])
                        robot0_eye_in_hand_img = Image.fromarray(robot0_eye_in_hand_images[t])
                        
                        # Consolidate robot state: eef_pos + eef_quat + gripper_qpos + joint_pos
                        robot_state = np.concatenate([
                            eef_pos[t],      # (3,)
                            eef_quat[t],     # (4,)
                            gripper_qpos[t], # (2,)
                            joint_pos[t]     # (7,)
                        ])  # Total: (16,)
                        
                        # Consolidate environment state: all 6 objects
                        environment_state = np.concatenate([
                            cross[t],     # (7,)
                            cube[t],      # (7,)
                            cylinder[t],  # (7,)
                            bin_obj[t],   # (7,)
                            cup[t],       # (7,)
                            plate[t]      # (7,)
                        ])  # Total: (42,)
                        
                        frame = {
                            "action": actions[t].astype(np.float32),
                            "observation.images.agentview": agentview_img,
                            "observation.images.robot0_eye_in_hand": robot0_eye_in_hand_img,
                            "observation.state": robot_state.astype(np.float32),
                            "observation.environment_state": environment_state.astype(np.float32),
                            "task": instruction,  # e.g., "place the cross into the bin"
                        }
                    
                    ds.add_frame(frame)
                
                ds.save_episode()
                total_episodes += 1
               
            for key in dict_pose.keys():
                dict_pose[key] = np.concatenate(dict_pose[key], axis=0)
            
            
            plt.figure(figsize=(10, 10))
            plt.plot(dict_pose[target_object][:, 0], dict_pose[target_object][:, 1], 'r.')
            plt.plot(dict_pose[target_container][:, 0], dict_pose[target_container][:, 1], 'b.')
            plt.ylim(-0.3, 0.3)
            if filter_spatial_half_objects:
                plt.savefig(f'images/{target_object}_{target_container}_pose_half_spatial_filtering.png')
            else:
                plt.savefig(f'images/{target_object}_{target_container}_pose_full_spatial.png')
            plt.close()
            
    
    print("\n" + "="*80)
    print(f"✓ Conversion complete!")
    print(f"Total episodes: {total_episodes}")
    print(f"Output saved to: {output_path}")
    print("="*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert robomimic HDF5 demonstrations directly to LeRobotDataset. "
                    "By default, keeps original axis-angle representation (7D). "
                    "Use --quaternion to convert axis-angle to quaternion (7D->8D)."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing the original demo HDF5 files",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="lerobot_dataset",
        help="Root directory for output LeRobotDataset",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Repository ID for the dataset (e.g., 'cg_l2_state_raw')",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=['state', 'image'],
        default='state',
        help="Conversion mode: 'state' or 'image' (default: state)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Frames per second (default: 20)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=['all', 'only-00', 'L', 'S', 'diag','L2','Sfull','diagmid','diagcorner'],
        default='all',
        help="Strategy to use for task selection (default: all)",
    )
    parser.add_argument(
        "--customized_task",
        type=str,
        default=None,
        help="Customized task combinations as comma-separated pairs (e.g., '00,01,10' for [[0,0],[0,1],[1,0]])",
    )
    parser.add_argument(
        "--action_convert_to_quaternion",
        action="store_true",
        help="Convert action from axis-angle to quaternion representation (7D->8D). By default, keeps axis-angle (7D).",
    )
    parser.add_argument(
        "--relative_coordinates",
        action="store_true",
        help="Transform object poses to be relative to robot EEF frame. By default, uses absolute world coordinates.",
    )
    parser.add_argument(
        "--filter_spatial_half_objects",
        action="store_true",
        help="Filter out episodes where the target object's x-axis position is < 0 (spatial half filtering). "
             "By default, all episodes are included regardless of object positions.",
    )
    
    args = parser.parse_args()
    
    # all, only-00, L, S, diag
    # object_A_index = {"cross": 0, "cube": 1, "cylinder": 2}
    # object_B_index = {"bin": 0, "cup": 1, "plate": 2}
    strategy_dict = {
        "all":[[0,0],[0,1],[0,2],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2]],
        "only-00":[[0,1],[0,2],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2]],
        "L":[[0,0],[0,1],[0,2],[1,0],[2,0]],
        "S":[[0,0],[0,1],[1,1],[1,2],[2,2]],
        "diag":[[0,0],[1,1],[2,2]],
        "L2":[[0,1],[1,0],[1,1],[1,2],[2,1]],
        "Sfull":[[0,0],[0,1],[1,1],[1,2],[2,2],[2,0]],
        "diagmid":[[0,0],[1,1],[2,2],[0,1]],
        "diagcorner":[[0,0],[1,1],[2,2],[0,2]],
    }
    
    # rest of combinations
    # "L2": [[0,0],[0,2],[2,0],[2,2]]
    # "Sfull":[[0,2],[1,0],[2,1]]
    # "diagmid":[[0,2],[1,0],[1,2],[2,0],[2,1]]
    # "diagcorner":[[0,1],[1,0],[1,2],[2,0],[2,1]]
    
    # Handle customized task input
    if args.customized_task is not None:
        # Parse input like "00,01,10" into [[0,0],[0,1],[1,0]]
        task_pairs = args.customized_task.split(',')
        file_list = []
        for pair in task_pairs:
            if len(pair) == 2 and pair.isdigit():
                file_list.append([int(pair[0]), int(pair[1])])
            else:
                raise ValueError(f"Invalid task pair format: '{pair}'. Expected format: two digits like '00', '01', '10', etc.")
    else:
        file_list = strategy_dict[args.strategy]
        
        
    
    demo_files = []
    for file in file_list:
        demo_files.append(f'demo_{file[0]}{file[1]}_highres.hdf5')
    
        
        
    convert_robomimic_to_lerobot(
        input_dir=args.input_dir,
        output_root=args.output_root,
        repo_id=args.repo_id,
        mode=args.mode,
        fps=args.fps,
        demo_files=demo_files,
        action_convert_to_quaternion=args.action_convert_to_quaternion,  # Default False, True if --quaternion flag
        use_relative_coordinates=args.relative_coordinates,  # Default False, True if --relative_coordinates flag
        filter_spatial_half_objects=args.filter_spatial_half_objects,  # Default False, True if --filter_spatial_half_objects flag
    )

