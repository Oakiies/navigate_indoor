import cv2
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
from pathlib import Path
import localize_version2 as loc
import navigation as nav
import build_topology as top

# Configuration
DEFAULT_FLOOR_ID = 'floor5'
DEFAULT_DATA_DIR = Path('map_data/result_floor5_6')
DEFAULT_KEYFRAMES_DIR = DEFAULT_DATA_DIR / 'keyframes'
DEFAULT_PCA_MODEL_PATH = DEFAULT_DATA_DIR / 'pca_model.pkl'
DEFAULT_FLOOR_PLAN_PATH = Path('map/floor5.jpg')
DEFAULT_JSON_MAP_PATH = Path('json_map/floor5.json')


def _find_h_matrix_path(data_dir):
    candidates = sorted(data_dir.glob('H_matrix*_offset.npy'))
    if candidates:
        return candidates[0]
    return None


def _descriptor_filename_for_mode(retrieval_mode):
    return 'global_descriptors_cosplace.npy' if retrieval_mode == 'cosplace' else 'global_descriptors.npy'


def _resolve_pca_model_path(data_dir, retrieval_mode):
    preferred = data_dir / ('pca_model_cosplace.pkl' if retrieval_mode == 'cosplace' else 'pca_model.pkl')
    if preferred.exists():
        return preferred

    # Do not reuse NetVLAD PCA for CosPlace descriptors (dimension mismatch risk).
    if retrieval_mode == 'cosplace':
        return preferred

    fallback = data_dir / 'pca_model.pkl'
    return fallback if fallback.exists() else preferred


def _sync_loc_module_paths(data_dir, keyframes_dir, pca_model_path, floor_plan_path, retrieval_mode='netvlad'):
    loc.DATA_DIR = data_dir
    loc.KEYFRAMES_DIR = keyframes_dir
    loc.PCA_MODEL_PATH = pca_model_path
    loc.FLOOR_PLAN_PATH = floor_plan_path
    loc.RETRIEVAL_BACKBONE = retrieval_mode
    loc.GLOBAL_DESC_PATH = data_dir / _descriptor_filename_for_mode(retrieval_mode)
    loc.GLOBAL_DESC_FALLBACK_PATH = data_dir / 'global_descriptors.npy'
    loc.COSPLACE_DESC_FALLBACK_PATH = data_dir / 'global_descriptors_cosplace.npy'
    loc.NETVLAD_CENTROIDS_PATH = data_dir / 'netvlad_centroids.npy'

class Localizer:
    def __init__(self, floor_id=DEFAULT_FLOOR_ID, data_dir=None, floor_plan_path=None, json_map_path=None, matching_mode='orb', retrieval_mode=None):
        self.floor_id = floor_id
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.requested_matching_mode = matching_mode
        self.matching_mode = matching_mode
        self.retrieval_mode = (retrieval_mode or getattr(loc, 'RETRIEVAL_BACKBONE', 'netvlad')).strip().lower()
        if self.retrieval_mode not in {'netvlad', 'cosplace'}:
            self.retrieval_mode = 'netvlad'

        preferred_keyframes_dir = self.data_dir / ('keyframes_superpoint' if matching_mode == 'superpoint' else 'keyframes')
        if matching_mode == 'superpoint' and not preferred_keyframes_dir.exists():
            print(f"Warning: {preferred_keyframes_dir} not found. Falling back to ORB keyframes.")
            self.matching_mode = 'orb'
            preferred_keyframes_dir = self.data_dir / 'keyframes'

        self.keyframes_dir = preferred_keyframes_dir
        self.pca_model_path = _resolve_pca_model_path(self.data_dir, self.retrieval_mode)
        self.floor_plan_path = Path(floor_plan_path) if floor_plan_path is not None else DEFAULT_FLOOR_PLAN_PATH
        self.json_map_path = Path(json_map_path) if json_map_path is not None else DEFAULT_JSON_MAP_PATH

        # Keep localize_version2 module-level paths aligned with the selected floor.
        _sync_loc_module_paths(self.data_dir, self.keyframes_dir, self.pca_model_path, self.floor_plan_path, self.retrieval_mode)

        print(f"Initializing Navigation System for {self.floor_id} ({self.matching_mode}, retrieval={self.retrieval_mode})...")
        self.K = loc.load_camera_intrinsics(self.data_dir)
        self.mappoint_dict = loc.load_mappoints(self.data_dir)
        self.database = loc.load_keyframe_database(self.keyframes_dir)
        self.pca_model = loc.load_pca_model(self.pca_model_path)
        
        # Apply PCA to database if model exists
        if self.pca_model:
            print("Applying PCA to database...")
            self.database['global_descriptors'] = loc.apply_pca(self.database['global_descriptors'], self.pca_model)
            # Inject PCA model into the module so functions can use it
            loc.pca_model = self.pca_model
            
        self.floor_config = None
        self.H_matrix = None
        
        config_path = self.data_dir / 'floor_algin_offset_config.json'
        h_matrix_path = _find_h_matrix_path(self.data_dir)
        
        if config_path.exists():
            with open(config_path, 'r') as f: self.floor_config = json.load(f)
        if h_matrix_path and h_matrix_path.exists():
            self.H_matrix = np.load(h_matrix_path)

        # Load global retrieval model (NetVLAD / CosPlace)
        self.retrieval_model = None
        self.netvlad_model = None  # backward-compatible alias
        if loc.USE_NETVLAD:
            try:
                self.retrieval_model = loc.load_global_retrieval_model(self.retrieval_mode)
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self.retrieval_model = self.retrieval_model.to(device)
            except Exception as e:
                print(f"Warning: {self.retrieval_mode} load failed: {e}")
                if self.retrieval_mode == 'cosplace':
                    print('Falling back to NetVLAD retrieval model.')
                    self.retrieval_mode = 'netvlad'
                    self.pca_model_path = _resolve_pca_model_path(self.data_dir, self.retrieval_mode)
                    _sync_loc_module_paths(self.data_dir, self.keyframes_dir, self.pca_model_path, self.floor_plan_path, self.retrieval_mode)
                    self.retrieval_model = loc.load_global_retrieval_model(self.retrieval_mode)
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    self.retrieval_model = self.retrieval_model.to(device)

                    # Re-load and apply NetVLAD PCA after fallback if available.
                    self.pca_model = loc.load_pca_model(self.pca_model_path)
                    loc.pca_model = self.pca_model
                    if self.pca_model is not None:
                        print('Applying NetVLAD PCA after fallback...')
                        self.database['global_descriptors'] = loc.apply_pca(self.database['global_descriptors'], self.pca_model)

        self.netvlad_model = self.retrieval_model

        # Safety check: retrieval descriptor dimension must match database descriptors.
        db_descs = self.database.get('global_descriptors')
        if self.retrieval_model is not None and isinstance(db_descs, np.ndarray) and db_descs.ndim == 2 and db_descs.shape[0] > 0:
            db_dim = int(db_descs.shape[1])
            probe_image = None
            if self.keyframes_dir.exists():
                for kf_dir in sorted(self.keyframes_dir.iterdir()):
                    if not kf_dir.is_dir():
                        continue
                    candidate = kf_dir / 'image.jpg'
                    if not candidate.exists():
                        candidate = kf_dir / 'image.png'
                    if candidate.exists():
                        probe_image = candidate
                        break

            if probe_image is not None:
                try:
                    probe_desc = loc.extract_global_features(probe_image, self.retrieval_model)
                    if self.pca_model is not None:
                        probe_desc = loc.apply_pca(
                            np.asarray(probe_desc, dtype=np.float32).reshape(1, -1),
                            self.pca_model
                        ).reshape(-1)
                    probe_dim = int(np.asarray(probe_desc).shape[0])
                    if probe_dim != db_dim:
                        print('\n' + '!' * 60)
                        print(f'WARNING: Retrieval descriptor dimension mismatch for {self.floor_id}.')
                        print(f'  model={self.retrieval_mode} => {probe_dim} dims, database => {db_dim} dims')
                        if self.retrieval_mode == 'cosplace':
                            print('  CosPlace descriptors are missing or incompatible. Run: py -3 extract_cosplace_features.py')
                        print('  Disabling global retrieval model for this localizer (ORB retrieval fallback only).')
                        print('!' * 60 + '\n')
                        self.retrieval_model = None
                        self.netvlad_model = None
                except Exception as probe_exc:
                    print(f'Warning: Retrieval descriptor probe failed: {probe_exc}')

        # Load Navigation Graph
        print("Loading Topology Graph...")
        self.G, self.nodes = top.load_graph(self.json_map_path, verbose=False)
        
        
        # [NEW] Compatibility Check: ORB vs SuperPoint
        use_hloc = self.matching_mode == 'superpoint'
        if len(self.database['descriptors']) > 0:
            # Check first valid descriptor
            for desc in self.database['descriptors']:
                if desc is not None and len(desc) > 0:
                    dim = desc.shape[1]
                    if dim == 32:
                        print("\n" + "!"*60)
                        print("WARNING: Map uses ORB descriptors (32-dim). Disabling SuperPoint/SuperGlue.")
                        print("System will use ORB fallback.")
                        print("!"*60 + "\n")
                        self.matching_mode = 'orb'
                        use_hloc = False
                    break
        
        self.superpoint_extractor = None
        self.superglue_matcher = None

        if use_hloc:
            # [NEW] Load hloc models (SuperPoint + SuperGlue)
            print("Loading hloc models (SuperPoint + SuperGlue)...")
            try:
                import hloc_wrapper
                device = 'cuda' if loc.torch.cuda.is_available() else 'cpu'
                self.superpoint_extractor = hloc_wrapper.HlocExtractor(
                    max_keypoints=2048,
                    keypoint_threshold=0.005,
                    device=device
                )
                self.superglue_matcher = hloc_wrapper.HlocMatcher(
                    match_threshold=0.2,
                    device=device
                )
                print(f"hloc models loaded on {device}")
            except Exception as e:
                print(f"Failed to load hloc models: {e}")
                print("Falling back to ORB.")

    def localize(self, image_input):
        """
        Localize a single image (Path or Numpy Array).
        Returns:
            result (dict): Localization result
            xy_map (tuple): (x, y) coordinates on the floor plan map (pixels)
        """
        img_name = Path(image_input).name if isinstance(image_input, (str, Path)) else "frame_buffer"
        print(f"\n--- Localizing: {img_name} ---")
        
        _sync_loc_module_paths(self.data_dir, self.keyframes_dir, self.pca_model_path, self.floor_plan_path, self.retrieval_mode)

        # Ensure PCA model is set in module global scope just in case
        loc.pca_model = self.pca_model
        
        # Load floor plan size for sanity check
        floor_plan_size = None
        if self.floor_plan_path.exists():
             img = cv2.imread(str(self.floor_plan_path))
             if img is not None:
                 floor_plan_size = img.shape[:2]

        result = loc.localize_image(
            image_input,
            self.database,
            self.mappoint_dict,
            self.K,
            floor_config=self.floor_config,
            netvlad_model=self.retrieval_model,
            superpoint_extractor=self.superpoint_extractor,  # [NEW]
            superglue_matcher=self.superglue_matcher,  # [NEW]
            H_matrix=self.H_matrix,
            top_k=20, # [UPDATE] Increased search space
            reproj_threshold=12.0,
            min_inliers=8, # [UPDATE] Stricter check to prevent off-map drift
            min_inlier_ratio=0.16,
            max_median_reproj_error=9.0,
            floor_plan_size=floor_plan_size,
            verbose=False,
            debug_mode=getattr(self, 'debug_mode', False),  # [NEW] Pass debug mode
            allow_orb_fallback=False,
            allow_keyframe_fallback=False
        )
        
        xy_map = None
        if result['success']:
            pos_3d = result['pose']['position']
            # Project to map
            xy_map = loc.project_to_floor_plan(pos_3d, self.H_matrix, self.floor_config)
            
            print(f"Success!")
            print(f"   Position 3D: {pos_3d}")
            if xy_map is not None:
                print(f"   Map Coordinates: ({xy_map[0]:.1f}, {xy_map[1]:.1f})")
            if 'theta' in result['pose']:
                print(f"   Orientation: {result['pose']['theta']:.1f} degrees")
        else:
            print("Localization Failed.")
        
        if isinstance(result, dict):
            result['matching_mode'] = self.matching_mode
            result['requested_matching_mode'] = self.requested_matching_mode
            result['keyframes_dir'] = str(self.keyframes_dir)
            result['floor_id'] = self.floor_id
            result['retrieval_mode'] = self.retrieval_mode
        
        return result, xy_map

    def navigate(self, start_xy, target_room_name):
        """
        Calculate path from start_xy (pixels) to target_room_name
        """
        if start_xy is None:
            return None, None
            
        pixel_x, pixel_y = start_xy
        
        # 1. Snap to nearest node (Graph coords are usually same scale as map pixels in new JSON)
        # Assuming scale = 1.0 based on build_topology.py
        scale = 1.0 
        graph_x = pixel_x / scale
        graph_y = pixel_y / scale
        
        start_node, dist = nav.find_nearest_node(self.G, self.nodes, graph_x, graph_y)
        
        # 2. Find target node
        end_node = nav.get_node_by_name(self.nodes, target_room_name)
        
        if not end_node:
            print(f"Error: Target '{target_room_name}' not found.")
            return None, None
            
        # 3. Compute Path
        path_nodes = nav.find_path(self.G, start_node, end_node)
        
        if not path_nodes:
            print("Error: No path found.")
            return None, None
            
        return path_nodes, end_node

    def visualize(self, image_path, result, xy_map, path_nodes=None, target_room=None, output_file='localize_single_result.png'):
        if not result['success'] or xy_map is None:
            return

        img_name = Path(image_path).name
        x, y = xy_map
        user_yaw = result['pose'].get('theta', 0)
        
        floor_plan = cv2.cvtColor(cv2.imread(str(self.floor_plan_path)), cv2.COLOR_BGR2RGB)
        h, w = floor_plan.shape[:2]
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        ax.imshow(floor_plan)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        
        # 1. Plot Path
        bearing_text = ""
        bearing = None
        
        # Convert v2 theta (0=Down) to Matplotlib theta (0=Right)
        # Relation: plt_theta = 90 - v2_theta
        viz_yaw = 90 - user_yaw
        
        if path_nodes:
            path_coords = nav.get_path_coordinates(self.nodes, path_nodes, scale=1.0)
            px, py = zip(*path_coords)
            ax.plot(px, py, color='lime', linewidth=4, alpha=0.8, label='Path')
            
            # Connect User to Path Start (Visual Snap)
            if len(px) > 0:
                ax.plot([x, px[0]], [y, py[0]], color='lime', linestyle='--', linewidth=2, alpha=0.6)
            
            # Calculate bearing to next node (or target)
            if len(path_nodes) > 1:
                next_node = self.nodes[path_nodes[1]]
                target_x, target_y = next_node['x'], next_node['y']
            else:
                # Arrived / Single node
                target_x, target_y = self.nodes[path_nodes[0]]['x'], self.nodes[path_nodes[0]]['y']
                
            # Angle from Current Pixel to Target Pixel
            # Note: With ax.set_ylim(h, 0), Y increases downwards.
            # atan2(dy, dx) -> 0=Right, 90=Down. Matches Matplotlib angle space.
            bearing = math.degrees(math.atan2(target_y - y, target_x - x))
            
            # Relative turn
            # Both bearing and viz_yaw are now in the same coordinate space (0=Right, 90=Down)
            relative_turn = bearing - viz_yaw
            # Normalize to [-180, 180]
            relative_turn = (relative_turn + 180) % 360 - 180
            
            direction_str = "Straight"
            if relative_turn > 20: direction_str = "Turn Right"
            elif relative_turn < -20: direction_str = "Turn Left"
            
            bearing_text = f"\nNav: {direction_str} ({abs(relative_turn):.0f}°)"

        # 2. Plot User Position & FOV
        # FOV Wedge (User Orientation) - Softer
        fov = 60
        wedge = patches.Wedge(
            (x, y), 60,
            viz_yaw - fov/2, viz_yaw + fov/2,
            color='#00BCD4', alpha=0.3
        )
        ax.add_patch(wedge)
        
        # User Dot - Modern GPS Style
        # Layer 1: Glow Halo
        ax.scatter(x, y, s=1200, c='#007AFF', alpha=0.15, marker='o', zorder=3, label='_nolegend_')
        # Layer 2: White Border
        ax.scatter(x, y, s=400, c='white', marker='o', edgecolors='none', zorder=4, label='_nolegend_')
        # Layer 3: Blue Core
        ax.scatter(x, y, s=200, c='#007AFF', marker='o', edgecolors='none', zorder=5, label='You')
        
        # 3. Plot Walking Direction Arrow (Red with Shadow)
        if bearing is not None:
             # Configuration for "Smaller & Gap"
             gap_from_user = 10      # Distance from center to arrow tail
             arrow_len = 20          # Length of the arrow (Previously 100)
             head_w = 20             # Head Width (Previously 25)
             head_l = 20             # Head Length
             
             rad = math.radians(bearing)
             cos_b = math.cos(rad)
             sin_b = math.sin(rad)
             
             # Calculate Start Point (Tail) - create gap
             start_x = x + gap_from_user * cos_b
             start_y = y + gap_from_user * sin_b
             
             # Deltas for Arrow Vector
             dx = arrow_len * cos_b
             dy = arrow_len * sin_b
             
             # Shadow (Offset)
             ax.arrow(start_x+3, start_y+3, dx, dy, 
                      head_width=head_w, head_length=head_l, width=5,
                      fc='black', ec='none', alpha=0.2, zorder=5)

             # Main Arrow
             # Note: Points to the 'next_node' (steps), not necessary final destination, 
             # so user walks along the path.
             ax.arrow(start_x, start_y, dx, dy, 
                      head_width=head_w, head_length=head_l, width=5,
                      fc='#FF3B30', ec='white', linewidth=1.5, zorder=6, label='Walk This Way')

        # Title
        title_text = f"Loc: {img_name} ({x:.0f}, {y:.0f})\nYaw: {viz_yaw:.0f}°" + bearing_text
        if target_room:
             title_text += f" -> To {target_room}"
             
        ax.set_title(title_text, fontsize=14, fontweight='bold', bbox=dict(facecolor='white', alpha=0.8))
        ax.legend(loc='lower right')
        ax.axis('off')
        
        plt.savefig(output_file, bbox_inches='tight', dpi=150)
        print(f"Visualization saved to {output_file}")
        plt.close()

if __name__ == "__main__":
    # Create the localizer
    app = Localizer()
    
    while True:
        print("\n--- Navigation App ---")
        img_input = input("Enter image path (or 'q' to quit): ").strip()
        
        if img_input.lower() == 'q':
            break
            
        img_input = img_input.replace('"', '').replace("'", "")
        
        if not img_input:
             # Default for testing
            test_images = list(Path('test4').glob('*.jpg'))
            if not test_images: test_images = list(Path('test3').glob('*.jpg'))
            
            if test_images:
                img_path = test_images[9] if len(test_images) > 9 else test_images[0]
                print(f"Using test image: {img_path}")
            else:
                print("No images found.")
                continue
        else:
            img_path = Path(img_input)
            
        if not img_path.exists():
            print("File not found.")
            continue
            
        # 1. Localize
        result, xy = app.localize(img_path)
        
        if result['success']:
            # 2. Ask for destination
            dest = input("Enter destination room (e.g. 509) [Enter for 535]: ").strip()
            if not dest: dest = "535"
            
            # 3. Compute Path
            path, end_node_id = app.navigate(xy, dest)
            target_name = app.nodes[end_node_id]['name'] if end_node_id else dest
            
            # 4. Visualize
            app.visualize(img_path, result, xy, path_nodes=path, target_room=target_name)
        else:
            print("Cannot navigate because localization failed.")
