# Cell 1: Imports และ Config
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.transform import Rotation
from tqdm import tqdm
import json
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import netvlad
import time # [NEW] Timer
import pickle
import pickle
try:
    import hloc_wrapper  # [NEW] hloc SuperPoint + SuperGlue
except ImportError as e:
    print("\n" + "!"*60)
    print(f"CRITICAL ERROR: Could not import 'hloc_wrapper'.")
    print(f"Details: {e}")
    print("Mssing dependencies? Try running: pip install -r requirements.txt")
    print("!"*60 + "\n")
    raise e

try:
    import hloc
except ImportError as e:
    print("\n" + "!"*60)
    print(f"CRITICAL ERROR: Could not import 'hloc'.")
    print("Ensure the 'hloc' folder is in the same directory as this script.")
    print("Missing 'packaging' module? Try: pip install packaging")
    print("!"*60 + "\n")
    raise e

DATA_DIR = Path('d:/webanv/result_floor5_6')
KEYFRAMES_DIR = DATA_DIR / 'keyframes'
TEST_DIR = Path('test3')
FLOOR_PLAN_PATH = Path('map/floor5.jpg')

# Retrieval backend: netvlad (default) or cosplace
RETRIEVAL_BACKBONE = os.getenv('RETRIEVAL_BACKBONE', 'netvlad').strip().lower()
if RETRIEVAL_BACKBONE not in {'netvlad', 'cosplace'}:
    RETRIEVAL_BACKBONE = 'netvlad'

GLOBAL_DESC_FILENAME = 'global_descriptors_cosplace.npy' if RETRIEVAL_BACKBONE == 'cosplace' else 'global_descriptors.npy'
PCA_MODEL_FILENAME = 'pca_model_cosplace.pkl' if RETRIEVAL_BACKBONE == 'cosplace' else 'pca_model.pkl'
PCA_MODEL_PATH = DATA_DIR / PCA_MODEL_FILENAME

# PnP Parameters
RANSAC_REPROJ_THRESHOLD = 12.0
RANSAC_ITERATIONS = 2000
MIN_INLIERS = 8

# Retrieval Parameters
TOP_K_RETRIEVAL = 20
USE_NETVLAD = True
GLOBAL_DESC_PATH = DATA_DIR / GLOBAL_DESC_FILENAME
GLOBAL_DESC_FALLBACK_PATH = DATA_DIR / 'global_descriptors.npy'
COSPLACE_DESC_FALLBACK_PATH = DATA_DIR / 'global_descriptors_cosplace.npy'
NETVLAD_CENTROIDS_PATH = DATA_DIR / 'netvlad_centroids.npy'

# [NEW] hloc Parameters
USE_SUPERPOINT = True  # ใช้ SuperPoint แทน ORB
USE_SUPERGLUE = True  # ใช้ SuperGlue แทน BFMatcher

print(f"Data Directory: {DATA_DIR}")
print(f"Keyframes Directory: {KEYFRAMES_DIR}")

# Cell 2: Load Database (Keyframes, Descriptors, MapPoints)

def load_camera_intrinsics(data_dir): 
    # โหลด Camera Intrinsic Matrix จาก camera.yaml ใช้ใน solvePnP เเละ projectPoints
    camera_path = data_dir / 'camera.yaml'
    with open(camera_path, 'r') as f:
        lines = f.read().strip().split('\n')
        camera = {}
        for l in lines[1:]:
            if ':' in l:
                parts = l.split(':')
                camera[parts[0].strip()] = float(parts[1].strip())
    
    K = np.array([
        [camera['Camera.fx'], 0, camera['Camera.cx']],
        [0, camera['Camera.fy'], camera['Camera.cy']],
        [0, 0, 1]
    ], dtype=np.float64)
    return K

def load_mappoints(data_dir):
    """โหลด 3D MapPoints จาก mappoints.npy"""
    mappoints_raw = np.load(data_dir / 'mappoints.npy')
    # Format: [id, x, y, z, ...]
    mappoint_dict = {int(row[0]): row[1:4] for row in mappoints_raw}
    return mappoint_dict

def load_keyframe_pose(pose_path):
    """
    โหลด Pose (Tcw 4x4 matrix) จาก pose.txt
    Returns: R (3x3), t (3,), position (3,) - camera center in world

    ใช้หาตำแหน่งและทิศทางของกล้อง
    ตอนที่ keyframe นั้นถูกบันทึกไว้ ระหว่างขั้นตอน Mapping หรืออาจมองว่า
    ภาพ keyframe นี้ ถูกถ่ายจากจุดไหน และหันไปทางไหน ในโลก 3D
    """
    if not pose_path.exists():
        return None, None, None
    
    with open(pose_path, 'r') as f:
        lines = f.readlines()
    
    # Skip comment line, parse 4x4 matrix
    matrix_lines = [l.strip() for l in lines if not l.startswith('#') and l.strip()]
    if len(matrix_lines) < 4:
        return None, None, None
    
    Tcw = np.array([[float(x) for x in line.split()] for line in matrix_lines[:4]])
    
    R = Tcw[:3, :3]
    t = Tcw[:3, 3]
    # Camera center in world coordinates: C = -R^T * t 
    position = -R.T @ t
    
    return R, t, position

def load_keyframe_database(keyframes_dir):
    """
    โหลดข้อมูล Keyframe ทั้งหมด:
    - Descriptors สำหรับ Image Retrieval
    - Keypoints สำหรับ 2D-3D Matching
    - MapPoint IDs สำหรับเชื่อมโยง 2D ↔ 3D
    - Poses สำหรับ Fallback Localization ⭐ NEW
    """
    keyframe_dirs = sorted([d for d in keyframes_dir.iterdir() if d.is_dir()])
    
    database = {
        'keyframe_ids': [],
        'descriptors': [],
        'keypoints': [],
        'mappoint_ids': [],
        'keypoint_scores': [],
        'global_descriptors': [],  # สำหรับ Image Retrieval
        'poses': []  # ⭐ NEW: สำหรับ Fallback
    }
    
    print(f"Loading {len(keyframe_dirs)} keyframes...")
    
    for kf_dir in tqdm(keyframe_dirs):
        kf_id = int(kf_dir.name)
        
        # Load local descriptors
        desc = np.load(kf_dir / 'descriptors.npy')
        kpts = np.load(kf_dir / 'keypoints.npy')
        mp_ids = np.load(kf_dir / 'mappoint_ids.npy')
        score_path = kf_dir / 'keypoint_scores.npy'
        if score_path.exists():
            kp_scores = np.load(score_path).astype(np.float32)
        else:
            kp_scores = np.ones(len(kpts), dtype=np.float32)
        
        # ⭐ NEW: Load pose
        pose_path = kf_dir / 'pose.txt'
        R, t, position = load_keyframe_pose(pose_path)
        
        database['keyframe_ids'].append(kf_id)
        database['descriptors'].append(desc)
        database['keypoints'].append(kpts)
        database['mappoint_ids'].append(mp_ids)
        database['keypoint_scores'].append(kp_scores)
        database['poses'].append({'R': R, 't': t, 'position': position})
        
        # สร้าง Global Descriptor: ค่าเฉลี่ยของ local descriptors
        if len(desc) > 0:
            global_desc = np.mean(desc, axis=0)
        else:
            global_desc = np.zeros(desc.shape[1] if len(desc.shape) > 1 else 256)
        database['global_descriptors'].append(global_desc)
    
    # Load global descriptors from the selected retrieval backbone
    descriptor_path = _resolve_global_descriptor_path()
    if USE_NETVLAD and descriptor_path.exists():
        source_name = 'CosPlace' if 'cosplace' in descriptor_path.name.lower() else 'NetVLAD'
        print(f"Loading {source_name} descriptors from {descriptor_path}")
        retrieval_descs = np.load(descriptor_path, allow_pickle=True).item()

        # Override global_descriptors in database
        valid_count = 0
        for i, kf_id in enumerate(database['keyframe_ids']):
            kf_name = f"{kf_id:04d}"
            if kf_name in retrieval_descs:
                database['global_descriptors'][i] = retrieval_descs[kf_name]
                valid_count += 1

        print(f"   Mapped {valid_count}/{len(database['keyframe_ids'])} {source_name} descriptors")
    
    # Count keyframes with valid poses
    valid_poses = sum(1 for p in database['poses'] if p['position'] is not None)
    print(f"   Loaded {valid_poses}/{len(database['keyframe_ids'])} keyframe poses for fallback")
            
    database['global_descriptors'] = np.array(database['global_descriptors'], dtype=np.float32)
    
    print(f"Loaded {len(database['keyframe_ids'])} keyframes")

    return database

def load_pca_model(path):
    """Load PCA model for descriptor whitening"""
    if not path.exists():
        print(f"PCA model not found at {path}")
        return None
    
    with open(path, 'rb') as f:
        pca = pickle.load(f)
    print(f"Loaded PCA model: {pca.n_components_} components")
    return pca

def apply_pca(descriptors, pca):
    """Apply PCA transform and L2 normalization"""
    if pca is None:
        return descriptors
    
    # PCA Transform (includes whitening if trained with whiten=True)
    transformed = pca.transform(descriptors)
    
    # L2 Normalize again after PCA (important for Cosine Similarity)
    # Note: sklearn PCA with whitening does not output L2 normalized vectors
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    normalized = transformed / (norms + 1e-7)
    
    return normalized

# Load data
if __name__ == "__main__":
    # Load data
    K = load_camera_intrinsics(DATA_DIR)
    mappoint_dict = load_mappoints(DATA_DIR)
    # Load data
    K = load_camera_intrinsics(DATA_DIR)
    mappoint_dict = load_mappoints(DATA_DIR)
    database = load_keyframe_database(KEYFRAMES_DIR)
    
    # Load and Apply PCA
    pca_model = load_pca_model(PCA_MODEL_PATH)
    
    if pca_model is not None:
        print("Applying PCA to database descriptors...")
        database['global_descriptors'] = apply_pca(database['global_descriptors'], pca_model)
        print(f"Database descriptors shape: {database['global_descriptors'].shape}")

    print(f"\nCamera Intrinsics K:")
    print(K)
    print(f"\nTotal MapPoints: {len(mappoint_dict)}")

    # [NEW] Compatibility Check: ORB vs SuperPoint
    if len(database['descriptors']) > 0:
        sample_desc = database['descriptors'][0]
        # Check dimensionality
        # ORB is usually 32 bytes (uint8) -> loaded as (N, 32)
        # SuperPoint is 256 floats -> loaded as (N, 256)
        
        _, dim = sample_desc.shape
        print(f"\n[Check] Map descriptor dimension: {dim}")
        
        if USE_SUPERPOINT and dim == 32:
            print("!"*60)
            print("WARNING: Incompatibility Detected!")
            print("The loaded map uses ORB descriptors (dim=32), but USE_SUPERPOINT is True.")
            print("SuperGlue cannot match SuperPoint features (256) with ORB (32).")
            print(">> AUTOMATICALLY DISABLING hloc (SuperPoint/SuperGlue) to prevent crash.")
            print(">> System will use ORB (fallback).")
            print("To use hloc, you must rebuild the map using SuperPoint features.")
            print("!"*60)
            USE_SUPERPOINT = False
            USE_SUPERGLUE = False
            
        elif not USE_SUPERPOINT and dim == 256:
             print("!"*60)
             print("WARNING: Map uses SuperPoint (256), but USE_SUPERPOINT is False.")
             print(">> Enable USE_SUPERPOINT to match correctly.")
             print("!" * 60)

# Cell 3: Step 1 - Image Retrieval

def get_reference_image_size_from_intrinsics(K):
    """
    Infer reference image size from intrinsic principal point.
    For standard calibrated cameras, width ~= 2*cx and height ~= 2*cy.
    """
    if K is None:
        return None

    try:
        width = int(round(float(K[0, 2]) * 2.0))
        height = int(round(float(K[1, 2]) * 2.0))
    except Exception:
        return None

    if width <= 0 or height <= 0:
        return None

    return (width, height)


def resize_query_image(image, target_size):
    """
    Resize query image to target_size=(width, height) if needed.
    """
    if image is None or target_size is None:
        return image

    target_w, target_h = int(target_size[0]), int(target_size[1])
    if target_w <= 0 or target_h <= 0:
        return image

    src_h, src_w = image.shape[:2]
    if src_w == target_w and src_h == target_h:
        return image

    is_downscale = target_w < src_w or target_h < src_h
    interp = cv2.INTER_AREA if is_downscale else cv2.INTER_LINEAR
    return cv2.resize(image, (target_w, target_h), interpolation=interp)


def extract_features(image_input, superpoint_extractor=None, target_size=None):
    """
    Extract local features from query image
    Args:
        image_input: Path (str/Path) or Numpy Array (BGR/Gray)
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input), cv2.IMREAD_GRAYSCALE)
        if img is None:
             raise ValueError(f"Cannot load image: {image_input}")
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 3:
            img = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
        else:
            img = image_input
    else:
        raise ValueError("Invalid input type for extract_features")
    
    img = resize_query_image(img, target_size)

    if USE_SUPERPOINT and superpoint_extractor is not None:
        # ใช้ SuperPoint (hloc)
        kpts, descriptors, scores = superpoint_extractor.extract(img)
        if descriptors is None or len(kpts) == 0:
            return None, None, None, img
        # Return: kpts (N,2), desc (N,256) float32, scores (N,), img
        return kpts, descriptors, scores, img
    else:
        # ใช้ ORB detector (fallback)
        orb = cv2.ORB_create(nfeatures=2000)
        keypoints, descriptors = orb.detectAndCompute(img, None)
        
        if descriptors is None:
            return None, None, None, img
        
        # Convert keypoints to array
        kpts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        scores = np.ones(len(kpts), dtype=np.float32)  # Dummy scores for ORB
        
        return kpts, descriptors.astype(np.uint8), scores, img

def load_netvlad_model():
    """Load NetVLAD model with centroids"""
    print("Loading NetVLAD model...")
    model = netvlad.get_model(pretrained=True)

    if NETVLAD_CENTROIDS_PATH.exists():
        centroids = np.load(NETVLAD_CENTROIDS_PATH)
        model.net_vlad.centroids = torch.nn.Parameter(
            torch.from_numpy(centroids).float()
        )
        model.net_vlad._init_params()
        print(f"Loaded NetVLAD centroids from {NETVLAD_CENTROIDS_PATH}")
    else:
        print("Warning: NetVLAD centroids not found! Model may not work correctly.")

    model._retrieval_backend = 'netvlad'
    model._input_size = (480, 640)
    model.eval()
    return model


def load_cosplace_model():
    """Load CosPlace model (local checkpoint first, then torch.hub)."""
    print("Loading CosPlace model...")
    errors = []
    model = None

    ckpt_env = os.getenv('COSPLACE_WEIGHTS_PATH', '').strip()
    if ckpt_env:
        ckpt_path = Path(ckpt_env)
        if ckpt_path.exists():
            try:
                model = torch.jit.load(str(ckpt_path), map_location='cpu')
                print(f"Loaded CosPlace TorchScript from {ckpt_path}")
            except Exception as exc:
                errors.append(f"torch.jit.load failed: {exc}")
                try:
                    payload = torch.load(str(ckpt_path), map_location='cpu')
                    if isinstance(payload, torch.nn.Module):
                        model = payload
                        print(f"Loaded CosPlace nn.Module checkpoint from {ckpt_path}")
                    else:
                        errors.append('checkpoint is not torch.nn.Module (state_dict needs model code)')
                except Exception as inner_exc:
                    errors.append(f"torch.load failed: {inner_exc}")

    if model is None:
        hub_attempts = [
            ('get_trained_model', {'backbone': 'ResNet50', 'fc_output_dim': 2048}),
            ('get_trained_model', {'backbone': 'ResNet18', 'fc_output_dim': 512}),
            ('cosplace_r50_2048', {'pretrained': True}),
            ('cosplace_r18_512', {'pretrained': True}),
        ]
        for fn_name, kwargs in hub_attempts:
            try:
                model = torch.hub.load('gmberton/cosplace', fn_name, **kwargs)
                print(f"Loaded CosPlace via torch.hub: {fn_name}")
                break
            except Exception as exc:
                errors.append(f"torch.hub {fn_name} failed: {exc}")

    if model is None:
        raise RuntimeError('Unable to load CosPlace model. ' + ' | '.join(errors[:4]))

    model._retrieval_backend = 'cosplace'
    model._input_size = (320, 320)
    model.eval()
    return model


def load_global_retrieval_model(backbone=None):
    mode = (backbone or RETRIEVAL_BACKBONE or 'netvlad').strip().lower()
    if mode == 'cosplace':
        return load_cosplace_model()
    return load_netvlad_model()


def _global_transform_for_model(model):
    backend = getattr(model, '_retrieval_backend', RETRIEVAL_BACKBONE)
    input_size = getattr(model, '_input_size', (320, 320) if backend == 'cosplace' else (480, 640))
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def extract_global_features(image_path, model):
    """Extract global descriptor (NetVLAD or CosPlace) for a single image."""
    transform = _global_transform_for_model(model)

    if isinstance(image_path, (str, Path)):
        img = Image.open(image_path).convert('RGB')
    elif isinstance(image_path, np.ndarray):
        img_rgb = cv2.cvtColor(image_path, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img_rgb)
    else:
        raise ValueError("Invalid input for extract_global_features")

    device = next(model.parameters()).device
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        desc = model(img_tensor)
        if isinstance(desc, (tuple, list)):
            desc = desc[0]
        if not torch.is_tensor(desc):
            desc = torch.as_tensor(desc)
        if desc.ndim > 2:
            desc = torch.flatten(desc, 1)
        if desc.ndim == 1:
            desc = desc.unsqueeze(0)
        desc = desc.detach().cpu().numpy().reshape(-1).astype(np.float32)

    norm = np.linalg.norm(desc)
    if norm > 1e-7:
        desc = desc / norm
    return desc


def _resolve_global_descriptor_path():
    preferred = GLOBAL_DESC_PATH
    if preferred.exists():
        return preferred

    # Keep descriptor source consistent with selected retrieval backbone.
    # Avoid cross-backbone fallback (e.g., CosPlace model with NetVLAD descriptors).
    return preferred


def _mappoint_id_set_from_array(mp_ids):
    if mp_ids is None:
        return set()
    arr = np.asarray(mp_ids).reshape(-1)
    if arr.size == 0:
        return set()
    valid = arr[arr >= 0]
    if valid.size == 0:
        return set()
    return set(int(value) for value in np.unique(valid))


def _jaccard_set_overlap(a, b):
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _paper_style_covisibility_rerank(sim_scores, database, top_k=15):
    total = int(sim_scores.shape[0])
    if total <= 0:
        return []

    g1_size = min(max(top_k, 8), total)
    expanded_size = min(max(g1_size * 3, g1_size + 6), total)
    neighborhood_size = min(5, max(1, expanded_size - 1))

    sorted_indices = np.argsort(sim_scores)[::-1]
    g1_indices = [int(idx) for idx in sorted_indices[:g1_size]]
    expanded_indices = [int(idx) for idx in sorted_indices[:expanded_size]]
    g1_index_set = set(g1_indices)

    candidate_sets = {
        idx: _mappoint_id_set_from_array(database['mappoint_ids'][idx])
        for idx in expanded_indices
    }

    reranked = []
    for idx in g1_indices:
        base_score = float(sim_scores[idx])
        anchor_set = candidate_sets.get(idx, set())

        neighbor_candidates = []
        for other_idx in expanded_indices:
            if other_idx == idx:
                continue
            overlap = _jaccard_set_overlap(anchor_set, candidate_sets.get(other_idx, set()))
            neighbor_candidates.append((overlap, float(sim_scores[other_idx]), other_idx))

        neighbor_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        neighborhood = [item[2] for item in neighbor_candidates[:neighborhood_size] if item[0] > 0.0]
        if not neighborhood:
            neighborhood = [item[2] for item in neighbor_candidates[:neighborhood_size]]

        neighborhood_set = set(neighborhood)
        neighborhood_jaccard = _jaccard_set_overlap(neighborhood_set, g1_index_set)
        local_covisibility = float(sum(item[0] for item in neighbor_candidates[:len(neighborhood)]) / len(neighborhood)) if neighborhood else 0.0

        score = base_score + (0.06 * neighborhood_jaccard) + (0.02 * local_covisibility)
        reranked.append({
            'index': idx,
            'keyframe_id': database['keyframe_ids'][idx],
            'score': score,
            'raw_score': base_score,
            'covisibility_score': neighborhood_jaccard,
            'neighborhood_score': neighborhood_jaccard,
            'local_covisibility': local_covisibility,
            'neighbor_keyframes': [database['keyframe_ids'][n_idx] for n_idx in neighborhood]
        })

    reranked.sort(key=lambda item: item['score'], reverse=True)
    return reranked[:top_k]


def image_retrieval(query_desc, database, top_k=15, use_netvlad=False):

    scores = []
    
    if use_netvlad:
        # query_desc: (D,)
        # db_descs: (N, D)
        db_descs = database['global_descriptors']
        
        # Dot product of normalized vectors = Cosine Similarity
        # (Assuming descriptors are already L2 normalized by NetVLAD layer)
        sim_scores = np.dot(db_descs, query_desc)

        return _paper_style_covisibility_rerank(sim_scores, database, top_k=top_k)
        
    else:
        # Original ORB-based matching (Bag of Words / Brute Force)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        for i in range(len(database['descriptors'])):
            kf_desc = database['descriptors'][i].astype(np.uint8)
            if kf_desc is None or len(kf_desc) == 0:
                scores.append((i, 0))
                continue

            try:
                matches = bf.knnMatch(query_desc, kf_desc, k=2)
                good_matches = []
                for pair in matches:
                    if len(pair) < 2:
                        continue
                    m, n = pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)
                scores.append((i, len(good_matches)))
            except Exception:
                scores.append((i, 0))

        scores.sort(key=lambda item: item[1], reverse=True)
        return [{
            'index': idx,
            'keyframe_id': database['keyframe_ids'][idx],
            'score': float(score),
            'raw_score': float(score),
            'covisibility_score': 0.0
        } for idx, score in scores[:top_k]]

def visualize_retrieval(query_path, retrieved_candidates, database, keyframes_dir):
    """
    Visualize Query Image vs Top-K Retrieved Keyframes
    """
    k = len(retrieved_candidates)
    fig, axes = plt.subplots(1, k + 1, figsize=(4 * (k + 1), 4))
    
    # Plot Query
    query_img = cv2.imread(str(query_path))
    if query_img is not None:
        query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)
        axes[0].imshow(query_img)
        axes[0].set_title(f"Query\n{query_path.name}")
        axes[0].axis('off')
    
    # Plot Retrieved
    for i, candidate in enumerate(retrieved_candidates):
        kf_id = candidate['keyframe_id']
        kf_dir = keyframes_dir / f"{kf_id}"
        
        # Try finding image
        kf_img_path = kf_dir / "image.png"
        if not kf_img_path.exists():
            kf_img_path = kf_dir / "image.jpg"
            
        if kf_img_path.exists():
            kf_img = cv2.imread(str(kf_img_path))
            kf_img = cv2.cvtColor(kf_img, cv2.COLOR_BGR2RGB)
            
            axes[i+1].imshow(kf_img)
            axes[i+1].set_title(f"Rank {i+1}\nID: {kf_id}\nScore: {candidate['score']:.3f}")
            axes[i+1].axis('off')
        else:
            axes[i+1].text(0.5, 0.5, "Image Not Found", ha='center')
            axes[i+1].axis('off')
            
    plt.tight_layout()
    plt.show() # Visualization will appear in interactive window

# Cell 4: Step 2 - 2D-3D Matching

def match_2d_3d(query_kpts, query_desc, query_scores, kf_kpts, kf_desc, kf_scores, kf_mp_ids, mappoint_dict, superglue_matcher=None):
    """
    🔗 Step 2: 2D-3D Matching
    จับคู่ features ระหว่าง query image กับ keyframe
    แล้วดึง 3D points ที่สอดคล้องกัน
    
    Returns:
        points_2d: (N, 2) query image points
        points_3d: (N, 3) corresponding 3D world points
    """
    if query_desc is None or kf_desc is None:
        return None, None
    
    if len(query_desc) < 4 or len(kf_desc) < 4:
        return None, None
    
    # ใช้ SuperGlue หรือ BFMatcher
    if USE_SUPERGLUE and superglue_matcher is not None:
        # ใช้ SuperGlue (hloc)
        return hloc_wrapper.match_2d_3d_superglue(
            query_kpts, query_desc, query_scores,
            kf_kpts, kf_desc, kf_scores,
            kf_mp_ids, mappoint_dict,
            superglue_matcher,
            min_matches=4
        )
    else:
        # ใช้ BFMatcher (fallback for ORB)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        # แปลงเป็น uint8 สำหรับ ORB descriptors
        query_desc_uint8 = query_desc.astype(np.uint8)
        kf_desc_uint8 = kf_desc.astype(np.uint8)
        
        try:
            matches = bf.knnMatch(query_desc_uint8, kf_desc_uint8, k=2)
        except:
            return None, None
        
        # Lowe's ratio test
        good_matches = []
        ratio_thresh = 0.85 # [TUNED] Relaxed from 0.75
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)
        
        if len(good_matches) < 4:
            return None, None
        
        # สร้าง 2D-3D correspondences
        points_2d = []
        points_3d = []
        
        for m in good_matches:
            query_idx = m.queryIdx
            kf_idx = m.trainIdx
            
            # ดึง MapPoint ID จาก keyframe
            mp_id = int(kf_mp_ids[kf_idx])
            
            if mp_id > 0 and mp_id in mappoint_dict:
                # เพิ่ม 2D point จาก query
                points_2d.append(query_kpts[query_idx])
                # เพิ่ม 3D point จาก map
                points_3d.append(mappoint_dict[mp_id])
        
        if len(points_2d) < 4:
            return None, None
        
        return np.array(points_2d, dtype=np.float32), np.array(points_3d, dtype=np.float32)

print("2D-3D Matching functions defined")

# Cell 5: Step 3 - RANSAC-PnP

def transform_yaw(theta, H_matrix=None):
    if H_matrix is None:
        return theta
    h_rot = np.degrees(np.arctan2(H_matrix[1, 0], H_matrix[0, 0]))
    return theta + h_rot

def get_yaw(R):
    return np.degrees(np.arctan2(R[0, 2], R[2, 2]))

def solve_pnp_ransac(points_2d, points_3d, K, reproj_threshold=8.0, iterations=1000):
    """
    🎯 Step 3: RANSAC-PnP
    """
    if points_2d is None or points_3d is None:
        return False, None, None, None
    
    if len(points_2d) < 4:
        return False, None, None, None
    
    dist_coeffs = np.zeros(4)
    
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=points_3d,
        imagePoints=points_2d,
        cameraMatrix=K,
        distCoeffs=dist_coeffs,
        reprojectionError=reproj_threshold,
        iterationsCount=iterations,
        flags=cv2.SOLVEPNP_P3P
    )
    
    if not success or inliers is None or len(inliers) < MIN_INLIERS:
        return False, None, None, None
    
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.flatten()
    
    return True, R, t, inliers


def get_camera_position(R, t):
    """
    คำนวณตำแหน่งกล้องใน World Coordinates
    """
    if R is None or t is None:
        return None
    
    R = np.array(R)
    t = np.array(t)
    C = -R.T @ t
    
    return C

def get_6dof_pose(R, t):
    """
    🎯 Step 4: 6DoF Pose
    """
    position = get_camera_position(R, t)
    
    if position is None:
        return {
            'position': None,
            'quaternion': None,
            'euler_degrees': None,
            'R': R,
            't': t
        }
    
    rotation = Rotation.from_matrix(R.T)
    quat = rotation.as_quat()
    euler = rotation.as_euler('xyz', degrees=True)
    
    return {
        'position': position,
        'quaternion': quat,
        'euler_degrees': euler,
        'R': R,
        't': t
    }


def compute_pnp_quality(points_2d, points_3d, inliers, R, t, K):
    """
    Compute PnP quality metrics:
    - inlier_ratio
    - median reprojection error (pixels) over inlier correspondences
    """
    if points_2d is None or points_3d is None or inliers is None or R is None or t is None or K is None:
        return 0.0, float('inf')

    total_matches = int(len(points_2d))
    inlier_idx = np.asarray(inliers).reshape(-1)
    inlier_count = int(len(inlier_idx))
    if total_matches <= 0 or inlier_count <= 0:
        return 0.0, float('inf')

    inlier_ratio = float(inlier_count) / float(max(total_matches, 1))

    try:
        pts3d = np.asarray(points_3d, dtype=np.float64)[inlier_idx]
        pts2d = np.asarray(points_2d, dtype=np.float64)[inlier_idx]
        rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
        tvec = np.asarray(t, dtype=np.float64).reshape(3, 1)
        projected, _ = cv2.projectPoints(
            pts3d,
            rvec,
            tvec,
            np.asarray(K, dtype=np.float64),
            np.zeros(4, dtype=np.float64)
        )
        projected = projected.reshape(-1, 2)
        errors = np.linalg.norm(projected - pts2d, axis=1)
        median_error = float(np.median(errors)) if errors.size > 0 else float('inf')
    except Exception:
        median_error = float('inf')

    return inlier_ratio, median_error

def project_to_floor_plan(position, H_matrix=None, floor_config=None):
    """
    Project 3D position to 2D floor plan coordinates
    """
    if position is None:
        return None
    
    if not isinstance(position, np.ndarray):
        position = np.array(position)
    
    if floor_config is not None:
        # Offset-based projection
        floor_pt = np.array(floor_config['traj_center'])
        v1 = np.array(floor_config['floor_v1'])
        v2 = np.array(floor_config['floor_v2'])
        
        vec = position - floor_pt
        x = np.dot(vec, v1)
        y = np.dot(vec, v2)
    else:
        # Simple XZ projection
        x = position[0]
        y = position[2]
    
    floor_pos = np.array([x, y, 1])
    
    if H_matrix is not None:
        pixel = H_matrix @ floor_pos
        pixel = pixel[:2] / pixel[2]
        return pixel
    
    return floor_pos[:2]

def is_pose_valid(pose, floor_plan_size=None, H_matrix=None, floor_config=None):
    """
    Check if the estimated pose is within reasonable bounds.
    Reject astronomical coordinates AND points outside the floor plan.
    """
    if pose is None:
        return False
        
    pos = pose['position']
    # Check if any coordinate is essentially infinite or NaN
    if not np.all(np.isfinite(pos)):
        return False
        
    # Threshold check (e.g., +/- 10,000 units)
    limit = 10000.0 
    if np.any(np.abs(pos) > limit):
        print(f"    [Sanity] Rejecting pose: astronomical coordinates {pos}")
        return False

    # [NEW] Check if projected point is within floor plan bounds
    if floor_plan_size is not None:
        h, w = floor_plan_size
        pixel = project_to_floor_plan(pos, H_matrix, floor_config)
        if pixel is None: 
            return False
            
        x, y = pixel
        # Allow small margin (e.g. -50 to w+50) to keep points just on the edge
        margin = 50 
        is_inside = (-margin <= x < w + margin and -margin <= y < h + margin)
        
        if not is_inside:
            print(f"    [Sanity] Rejecting pose: projected ({x:.1f}, {y:.1f}) outside map ({w}x{h})")
            return False
            
    return True

print("RANSAC-PnP and 6DoF Pose functions defined")


# Cell 6: Main Localization Pipeline

def localize_image(image_path, database, mappoint_dict, K, top_k=40,
                   reproj_threshold=8.0, min_inliers=10, floor_config=None, 
                   netvlad_model=None, superpoint_extractor=None, superglue_matcher=None,
                   verbose=True, floor_plan_size=None, H_matrix=None, debug_mode=False,
                   allow_orb_fallback=True, allow_keyframe_fallback=True,
                   min_inlier_ratio=0.15, max_median_reproj_error=9.0): # [NEW] debug_mode flag
    """
    🚀 Full Localization Pipeline:
    Image Retrieval → 2D-3D Matching → RANSAC-PnP → 6DoF Pose
    """
    result = {
        'success': False,
        'image_path': str(image_path),
        'pose': None,
        'matched_keyframe': None,
        'num_inliers': 0,
        'num_matches': 0,
        'inlier_ratio': 0.0,
        'median_reproj_error': None,
        'method': None,
        'timing': {
            'feature_extract': 0.0,
            'global_descriptor': 0.0,
            'pca': 0.0,
            'retrieval_initial': 0.0,
            'retrieval_fallback': 0.0,
            'matching': 0.0,
            'pnp': 0.0,
            'total': 0.0,
            'candidate_count': 0,
            'fallback_candidate_count': 0,
            'fallback_used': False
        }
    }
    timing = result['timing']
    
    start_time = time.time()
    
    # ====== Step 1: Extract Features ======
    if verbose:
        print(f"\nProcessing: {image_path.name}")
        print("  -> Step 1: Extracting features...")
    
    reference_query_size = get_reference_image_size_from_intrinsics(K)

    feature_start = time.time()
    query_kpts, query_desc, query_scores, query_img = extract_features(
        image_path,
        superpoint_extractor,
        target_size=reference_query_size
    )
    timing['feature_extract'] = time.time() - feature_start
    
    if query_desc is None:
        if verbose:
            print("  Failed to extract features")
        return result
    
    if verbose:
        method_name = "SuperPoint" if USE_SUPERPOINT and superpoint_extractor else "ORB"
        print(f"     Extracted {len(query_kpts)} {method_name} keypoints")

    # ====== Step 2: Image Retrieval ======
    if verbose:
        print("  -> Step 2: Image Retrieval...")
    
    if netvlad_model is not None:
        global_desc_start = time.time()
        query_global_desc = extract_global_features(image_path, netvlad_model)
        timing['global_descriptor'] = time.time() - global_desc_start
        
        # Apply PCA to query descriptor
        if pca_model is not None:
            pca_start = time.time()
            # Reshape to (1, D) for PCA
            query_global_desc = query_global_desc.reshape(1, -1)
            query_global_desc = apply_pca(query_global_desc, pca_model)
            query_global_desc = query_global_desc.flatten()
            timing['pca'] = time.time() - pca_start
        
        retrieval_start = time.time()
        retrieved = image_retrieval(query_global_desc, database, top_k=top_k, use_netvlad=True)
        timing['retrieval_initial'] = time.time() - retrieval_start
    else:
        retrieval_start = time.time()
        retrieved = image_retrieval(query_desc, database, top_k=top_k, use_netvlad=False)
        timing['retrieval_initial'] = time.time() - retrieval_start
    
    if verbose:
        print(f"     Retrieved {len(retrieved)} candidates")
    
    # [NEW] Store debug info if debug mode is enabled
    if debug_mode:
        result['debug_info'] = {
            'retrieved_keyframes': [
                {
                    'index': r['index'],  # Database index
                    'keyframe_id': r['keyframe_id'],
                    'score': float(r.get('score', 0))
                }
                for r in retrieved
            ],
             # [NEW] Store query keypoints (as list of [x, y] lists for JSON)
            'query_keypoints': query_kpts.tolist() if query_kpts is not None else []
        }
    
    # ====== Step 3 & 4: Try each candidate ======
    # Function to process candidates and find best PnP match
    def process_candidates(candidates, current_best_inliers=0, current_best_pose=None, current_best_kf_id=None, current_best_matches=0, current_best_kf_idx=None, current_best_retrieval_score=0, current_best_inlier_ratio=0.0, current_best_median_reproj_error=float('inf'), counter_key='candidate_count'):
        best_pnp = {
            'inliers': current_best_inliers,
            'pose': current_best_pose,
            'kf_id': current_best_kf_id,
            'matches': current_best_matches,
            'kf_idx': current_best_kf_idx,
            'retrieval_score': current_best_retrieval_score,
            'inlier_ratio': current_best_inlier_ratio,
            'median_reproj_error': current_best_median_reproj_error,
            'quality_score': float(current_best_inliers)
        }
        
        for candidate in candidates:
            timing[counter_key] += 1
            kf_idx = candidate['index']
            kf_id = candidate['keyframe_id']
            retrieval_score = candidate.get('score', 0)
            
            # Update best retrieval score/index for fallback pose logic
            if retrieval_score > best_pnp['retrieval_score']:
                best_pnp['retrieval_score'] = retrieval_score
                best_pnp['kf_idx'] = kf_idx

            # Load keyframe data
            kf_kpts = database['keypoints'][kf_idx]
            kf_desc = database['descriptors'][kf_idx]
            kf_mp_ids = database['mappoint_ids'][kf_idx]
            
            # Get keyframe scores (if available, otherwise dummy)
            if 'keypoint_scores' in database and kf_idx < len(database['keypoint_scores']):
                kf_scores = database['keypoint_scores'][kf_idx]
            else:
                kf_scores = np.ones(len(kf_kpts), dtype=np.float32)
            
            # 2D-3D Matching
            match_start = time.time()
            points_2d, points_3d = match_2d_3d(
                query_kpts, query_desc, query_scores,
                kf_kpts, kf_desc, kf_scores,
                kf_mp_ids, mappoint_dict, superglue_matcher
            )
            timing['matching'] += time.time() - match_start
            
            if points_2d is None: continue
            
            # RANSAC-PnP
            pnp_start = time.time()
            success, R, t, inliers = solve_pnp_ransac(points_2d, points_3d, K, reproj_threshold=reproj_threshold)
            timing['pnp'] += time.time() - pnp_start
            
            if success:
                inlier_ratio, median_reproj_error = compute_pnp_quality(points_2d, points_3d, inliers, R, t, K)
                if inlier_ratio < float(min_inlier_ratio):
                    continue
                if not np.isfinite(median_reproj_error) or median_reproj_error > float(max_median_reproj_error):
                    continue

                inlier_count = int(len(inliers))
                quality_score = float(inlier_count) + (inlier_ratio * 40.0) - (median_reproj_error * 2.0)

                if quality_score <= best_pnp['quality_score']:
                    continue

                candidate_pose = get_6dof_pose(R, t)
                
                # Sanity Check
                if is_pose_valid(candidate_pose, floor_plan_size, H_matrix, floor_config):
                    best_pnp['inliers'] = inlier_count
                    best_pnp['pose'] = candidate_pose
                    best_pnp['pose']['theta'] = transform_yaw(get_yaw(R), H_matrix)
                    best_pnp['kf_id'] = kf_id
                    best_pnp['matches'] = len(points_2d)
                    best_pnp['kf_idx'] = kf_idx
                    best_pnp['inlier_ratio'] = float(inlier_ratio)
                    best_pnp['median_reproj_error'] = float(median_reproj_error)
                    best_pnp['quality_score'] = float(quality_score)

        return best_pnp

    # ====== Step 3 & 4: Try NetVLAD Candidates ======
    # Attempt 1: NetVLAD
    best_pnp_result = process_candidates(retrieved)
    
    # ====== Step 3.5: Fallback to ORB Brute-Force if NetVLAD failed ======
    if allow_orb_fallback and best_pnp_result['inliers'] < min_inliers:
        if verbose:
            print(f"     ⚠️ NetVLAD PnP results weak (Best Inliers: {best_pnp_result['inliers']}). Trying ORB Brute-Force...")
            
        # Retrieve using ORB (use_netvlad=False)
        timing['fallback_used'] = True
        fallback_retrieval_start = time.time()
        orb_retrieved = image_retrieval(query_desc, database, top_k=top_k, use_netvlad=False)
        timing['retrieval_fallback'] = time.time() - fallback_retrieval_start
        if verbose:
             print(f"     -> ORB Brute-Force retrieved {len(orb_retrieved)} candidates")
             
        # Try PnP again with ORB candidates
        # We pass existing bests so we only update if we find something BETTER
        best_pnp_result = process_candidates(
            orb_retrieved, 
            current_best_inliers=best_pnp_result['inliers'],
            current_best_pose=best_pnp_result['pose'],
            current_best_kf_id=best_pnp_result['kf_id'],
            current_best_matches=best_pnp_result['matches'],
            current_best_kf_idx=best_pnp_result['kf_idx'],
            current_best_retrieval_score=0,
            current_best_inlier_ratio=best_pnp_result['inlier_ratio'],
            current_best_median_reproj_error=best_pnp_result['median_reproj_error'],
            counter_key='fallback_candidate_count'
        )

    # Unpack best results
    best_pose = best_pnp_result['pose']
    best_inliers = best_pnp_result['inliers']
    best_kf_id = best_pnp_result['kf_id']
    best_kf_idx = best_pnp_result['kf_idx']
    best_matches = best_pnp_result['matches']
    best_retrieval_score = best_pnp_result['retrieval_score']
    best_inlier_ratio = float(best_pnp_result.get('inlier_ratio', 0.0) or 0.0)
    best_median_reproj_error = best_pnp_result.get('median_reproj_error', None)

    # ====== Result ======
    # ====== Result ======
    end_time = time.time()
    total_time = end_time - start_time
    result['total_time'] = total_time
    timing['total'] = total_time

    if best_pose is not None and best_inliers >= min_inliers:
        # ✅ PnP Success
        result['success'] = True
        result['pose'] = best_pose
        result['matched_keyframe'] = best_kf_id
        result['num_inliers'] = best_inliers
        result['num_matches'] = best_matches
        result['inlier_ratio'] = best_inlier_ratio
        result['median_reproj_error'] = best_median_reproj_error
        result['method'] = 'PnP'
        
        # [NEW] Add match stats to debug info
        if debug_mode and 'debug_info' in result:
            result['debug_info']['num_matches'] = best_matches
            result['debug_info']['num_inliers'] = best_inliers
            result['debug_info']['inlier_ratio'] = best_inlier_ratio
            result['debug_info']['median_reproj_error'] = best_median_reproj_error
            result['debug_info']['timing'] = timing.copy()
        
        if verbose:
            print(f"     ✅ Method: PnP")
            print(f"     Step 3: 2D-3D Matching: {best_matches} correspondences")
            print(f"     Step 4: RANSAC-PnP: {best_inliers} inliers")
            print(f"     Quality: inlier_ratio={best_inlier_ratio:.3f}, median_reproj={best_median_reproj_error:.2f}px")
            print(f"     6DoF Pose estimated!")
            print(f"     Position (X,Y,Z): {best_pose['position']}")
            print(f"     Orientation (Euler): {best_pose['euler_degrees']}")
            print(f"     Orientation (Theta): {best_pose.get('theta', 0):.2f}")
            print(f"     ⏱️ Total Time: {total_time:.4f} s")
            
    # [RE-ENABLED] Fallback Strategy: If PnP failed, use the best retrieval candidate
    elif allow_keyframe_fallback and len(retrieved) > 0:
        best_candidate = retrieved[0]
        fallback_idx = best_candidate['index']
        fallback_pose = database['poses'][fallback_idx]
        
        # Check if fallback pose is valid
        if fallback_pose['position'] is not None:
             # Construct 6DoF style dict for consistency
             fallback_pose_full = get_6dof_pose(fallback_pose['R'], fallback_pose['t'])
             # Apply theta transform if needed
             fallback_pose_full['theta'] = transform_yaw(get_yaw(fallback_pose['R']), H_matrix)
             
             result['success'] = True
             result['pose'] = fallback_pose_full
             result['matched_keyframe'] = best_candidate['keyframe_id']
             result['num_inliers'] = 0
             result['num_matches'] = 0
             result['method'] = 'KEYFRAME_FALLBACK'
             
             if verbose:
                print(f"     ⚠️ PnP Failed (Inliers {best_inliers} < {min_inliers}).")
                print(f"     🔄 Fallback: Using Keyframe {result['matched_keyframe']} Pose (Score: {best_candidate.get('score',0):.3f})")
                print(f"     Position: {fallback_pose_full['position']}")
    else:
        # ❌ Localization failed (Both NetVLAD and ORB PnP failed)
        if verbose:
            print(f"  ❌ Localization failed (Best PnP inliers: {best_inliers})")
            print(f"     ⏱️ Total Time: {total_time:.4f} s")
            
        result['success'] = False
        result['pose'] = None
        result['matched_keyframe'] = None
        result['num_inliers'] = best_inliers
        result['num_matches'] = best_matches
        result['inlier_ratio'] = best_inlier_ratio
        result['median_reproj_error'] = best_median_reproj_error
    
    return result

print("Main localization pipeline defined")

if __name__ == "__main__":
    # Define test images only in main block
    test_images = sorted(TEST_DIR.glob('*.jpg'))
    print(f"Found {len(test_images)} test images")

    # Load floor config and H_matrix
    floor_config = None
    H_matrix = None

    config_path = DATA_DIR / 'floor_algin_offset_config.json'
    h_matrix_path = DATA_DIR / 'H_matrix_floor5_offset.npy'

    if config_path.exists():
        with open(config_path, 'r') as f:
            floor_config = json.load(f)
        print(f"Loaded floor config")
        print(f"   Keys: {list(floor_config.keys())}")

    if h_matrix_path.exists():
        H_matrix = np.load(h_matrix_path)
        print(f"Loaded H_matrix: shape {H_matrix.shape}")

    # Load NetVLAD Model
    netvlad_model = None
    if USE_NETVLAD:
        try:
            netvlad_model = load_netvlad_model()
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            netvlad_model = netvlad_model.to(device)
            print(f"NetVLAD model loaded on {device}")
        except Exception as e:
            print(f"Failed to load NetVLAD model: {e}")

    # [NEW] Initialize hloc models
    superpoint_extractor = None
    superglue_matcher = None
    if USE_SUPERPOINT:
        print("Initializing SuperPoint...")
        superpoint_extractor = hloc_wrapper.HlocExtractor(max_keypoints=2048)

    if USE_SUPERGLUE:
        print("Initializing SuperGlue...")
        superglue_matcher = hloc_wrapper.HlocMatcher(match_threshold=0.2)

    # Load Floor Plan Size for Checking
    floor_plan = cv2.imread(str(FLOOR_PLAN_PATH))
    floor_plan_size = floor_plan.shape[:2] if floor_plan is not None else None
    print(f"Floor Plan Size: {floor_plan_size}")

    # Run localization on each test image
    results = []
    for img_path in test_images:
        start_time = time.time() # [NEW] Start Timer
        
        result = localize_image(
            img_path,
            database,
            mappoint_dict,
            K,
            top_k=TOP_K_RETRIEVAL,
            reproj_threshold=RANSAC_REPROJ_THRESHOLD,
            min_inliers=MIN_INLIERS,
            floor_config=floor_config,  # ⭐ ส่ง floor_config เข้าไป
            netvlad_model=netvlad_model,
            superpoint_extractor=superpoint_extractor, # [NEW] Pass initialized model
            superglue_matcher=superglue_matcher,       # [NEW] Pass initialized model
            verbose=True,
            floor_plan_size=floor_plan_size, # [NEW]
            H_matrix=H_matrix # [NEW]
        )
        
        end_time = time.time() # [NEW] End Timer
        elapsed_time = end_time - start_time
        print(f"  ⏱️ Time taken: {elapsed_time:.4f} seconds")
        result['elapsed_time'] = elapsed_time # Store for summary
        
        if result['success'] or True: # Visualize all for debugging
             pass 

        results.append(result)
        
   
        if not result['success'] and USE_NETVLAD and netvlad_model and pca_model:
            # Create failed_viz directory
            failed_dir = DATA_DIR / 'failed_viz'
            failed_dir.mkdir(exist_ok=True)
            
            q_desc = extract_global_features(img_path, netvlad_model)
            q_desc = q_desc.reshape(1, -1)
            q_desc = apply_pca(q_desc, pca_model).flatten()
            
            # Get candidates for visualization
            retrieved_viz = image_retrieval(q_desc, database, top_k=5, use_netvlad=True)
            
            # Save plot to file instead of showing
            fig = plt.figure(figsize=(20, 4))

            # Plot Query
            ax0 = plt.subplot(1, 6, 1)
            q_img = cv2.imread(str(img_path))
            if q_img is not None:
                ax0.imshow(cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB))
                ax0.set_title(f"Query (Failed)\n{img_path.name}")
            ax0.axis('off')
            
            for i, candidate in enumerate(retrieved_viz):
                ax = plt.subplot(1, 6, i+2)
                kf_id = candidate['keyframe_id']
                kf_dir = KEYFRAMES_DIR / f"{kf_id}"
                kf_img_path = kf_dir / "image.png"
                if not kf_img_path.exists(): kf_img_path = kf_dir / "image.jpg"
                
                if kf_img_path.exists():
                    k_img = cv2.imread(str(kf_img_path))
                    ax.imshow(cv2.cvtColor(k_img, cv2.COLOR_BGR2RGB))
                    ax.set_title(f"#{i+1} ID:{kf_id}\nS:{candidate['score']:.3f}")
                ax.axis('off')
                
            plt.tight_layout()
            save_path = failed_dir / f"fail_{img_path.stem}.jpg"
            plt.savefig(save_path)
            plt.close(fig)
            # print(f"  Saved failure debugging image to {save_path}")

    # Summary
    success_count = sum(1 for r in results if r['success'])
    pnp_count = sum(1 for r in results if r.get('method') == 'PnP')
    fallback_count = sum(1 for r in results if r.get('method') == 'KEYFRAME_FALLBACK')
    avg_time = np.mean([r['elapsed_time'] for r in results])
    print(f"\n" + "="*50)
    print(f"Summary: {success_count}/{len(results)} images localized successfully")
    print(f"  ├─ PnP:              {pnp_count}")
    print(f"  └─ Keyframe Fallback: {fallback_count}")
    print(f"Average Time per Frame: {avg_time:.4f} seconds")
    print("="*50)

    # ตรวจสอบว่ามี theta หรือยัง
    print("\nTheta Check:")
    for i, result in enumerate(results):
        theta = None
        if result['success']:
            theta = result['pose'].get('theta', None)
        print(f"  [{i}] {Path(result['image_path']).name}: theta = {theta}" if theta is not None else f"  [{i}] {Path(result['image_path']).name}: NO THETA")



    def visualize_results(results, floor_plan_path, H_matrix=None, floor_config=None):
        """
        Visualize localization results on floor plan
        ใช้สูตรเดียวกับโค้ดที่ทำงานจริง
        """
        floor_plan = cv2.cvtColor(cv2.imread(str(floor_plan_path)), cv2.COLOR_BGR2RGB)
        
        fig, ax = plt.subplots(1, 1, figsize=(14, 14))
        ax.imshow(floor_plan)
        
        # [FIX] Force limits to map size to prevent outliers from destroying the view
        h, w = floor_plan.shape[:2]
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0) # Flip Y to match image coordinates
        
        success_count = 0
        
        for i, result in enumerate(results):
            if not result['success']:
                continue
                
            pos_3d = result['pose']['position']
            if pos_3d is None:
                continue
            
            pixel = project_to_floor_plan(pos_3d, H_matrix, floor_config)
            if pixel is None:
                continue
            
            x, y = pixel[0], pixel[1]
            
            # Check bounds - Skip points outside the floor plan
            h, w = floor_plan.shape[:2]
            margin = 50  # Allow small margin
            if not (-margin <= x < w + margin and -margin <= y < h + margin):
                print(f"  [Viz] Skipping {Path(result['image_path']).name}: out of bounds ({x:.1f}, {y:.1f})")
                continue
            
            # Draw position (จุดแดง)
            print(f"  [Viz] {Path(result['image_path']).name}: Projected at ({x:.1f}, {y:.1f})")
            
            # Draw position (จุดแดง)
            ax.scatter(x, y, s=300, c='red', marker='*', 
                       edgecolors='white', linewidths=2, zorder=5)
            # ax.plot(x, y, 'go', markersize=25, markeredgecolor='white', markeredgewidth=2)
                
            # Add label
            img_name = Path(result['image_path']).stem
            ax.annotate(img_name, (x, y), fontsize=12, 
                       xytext=(5, 5), textcoords='offset points', color='white',
                       bbox=dict(boxstyle='round', facecolor='green', alpha=0.7))

            # Draw Direction Arrow
            if 'theta' in result['pose']:
                theta = result['pose']['theta']
                
                # ⭐ Improved Arrow Styling
                arrow_len = 50
                # dx = arrow_len * np.sin(np.radians(theta))
                # dy = -arrow_len * np.cos(np.radians(theta)) 
                
                dx = arrow_len * np.sin(np.radians(theta))
                dx = arrow_len * np.sin(np.radians(theta))
                dy = arrow_len * np.cos(np.radians(theta))
                
                # วาดลูกศรให้สวยงามขึ้น
                ax.arrow(x, y, dx, dy, 
                        head_width=20, head_length=20, width=4,
                        fc='#00BCD4', ec='white', linewidth=1.5, # Cyan with white edge
                        alpha=0.9, length_includes_head=True,
                        zorder=4)
                
                # Text with theta
                img_name = Path(result['image_path']).stem
                # ax.annotate(f"{img_name}\nθ={theta:.1f}°", 
                #            (x, y), 
                #            fontsize=9, fontweight='bold',
                #            xytext=(10, -30), 
                #            textcoords='offset points', 
                #            color='white',
                #            bbox=dict(boxstyle='round,pad=0.5', 
                #                    facecolor='green', 
                #                    edgecolor='white',
                #                    alpha=0.85, linewidth=1.5),
                #            zorder=6)
                
                success_count += 1
                
                # Debug info
                print(f"{img_name}: pos=({x:.1f}, {y:.1f}), theta={theta:.1f}")
        
        ax.set_title(f'Localization Results with Orientation ({success_count} points)', 
                    fontsize=16, fontweight='bold')
        ax.axis('off')
        plt.tight_layout()
        # output_viz_path = DATA_DIR / 'localization_result_netvlad.png'
        # plt.savefig(str(output_viz_path))
        # print(f"Saved visualization to {output_viz_path}")
        plt.show()
        
        print(f"\nVisualization: {success_count} points plotted")



    # Visualize
    visualize_results(results, FLOOR_PLAN_PATH, H_matrix, floor_config)

    # Cell 8.5: Debug Results Structure
    print("Full Results Debug:")
    print("=" * 80)

    for i, result in enumerate(results):
        print(f"\n[{i}] {Path(result['image_path']).name}")
        print(f"  success: {result['success']}")
        print(f"  pose: {result['pose']}")
        
        if result['pose'] is not None:
            print(f"  pose keys: {list(result['pose'].keys())}")
            for key, value in result['pose'].items():
                if isinstance(value, np.ndarray):
                    print(f"    {key}: shape={value.shape}, dtype={value.dtype}")
                    if value.size <= 10:
                        print(f"           values={value}")
                else:
                    print(f"    {key}: {value}")

    # Cell 9: Detailed Results

    print("\nDetailed Localization Results:")
    print("=" * 80)

    for i, result in enumerate(results):
        img_name = Path(result['image_path']).name
        status = "Success" if result['success'] else "Failed"
        
        print(f"\n[{i+1}] {img_name}")
        print(f"    Status: {status}")
        
        if result['success']:
            pose = result['pose']
            print(f"    Matched Keyframe: {result['matched_keyframe']}")
            print(f"    Matches/Inliers: {result['num_matches']}/{result['num_inliers']}")
            print(f"    Position (X,Y,Z): [{pose['position'][0]:.3f}, {pose['position'][1]:.3f}, {pose['position'][2]:.3f}]")
            print(f"    Orientation (Euler XYZ): [{pose['euler_degrees'][0]:.1f}, {pose['euler_degrees'][1]:.1f}, {pose['euler_degrees'][2]:.1f}]")
            
    print("\n" + "=" * 80)

    # Cell Debug: ทดสอบทิศทางลูกศร
    print("Testing Arrow Directions:")
    print("=" * 80)

    for i, result in enumerate(results):
        if result['success']:
            img_name = Path(result['image_path']).name
            R = result['pose']['R']
            theta = result['pose'].get('theta', 0)
            
            # Camera forward vector (แถวที่ 2 ของ R)
            forward = R[2, :]
            
            # print(f"\n[{i}] {img_name}")
            # print(f"  Theta: {theta:.2f}")
            # print(f"  Forward vector: [{forward[0]:.3f}, {forward[1]:.3f}, {forward[2]:.3f}]")
            # print(f"  F[0]={forward[0]:.3f}, F[2]={forward[2]:.3f}")
            
            # # ทดสอบการคำนวณมุมแบบต่างๆ
            # theta1 = np.degrees(np.arctan2(forward[0], forward[2]))
            # theta2 = np.degrees(np.arctan2(forward[0], -forward[2]))
            # theta3 = np.degrees(np.arctan2(-forward[0], forward[2]))
            
            # print(f"  Test angles:")
            # print(f"    arctan2(F[0], F[2])   = {theta1:.2f}")
            # print(f"    arctan2(F[0], -F[2])  = {theta2:.2f}")
            # print(f"    arctan2(-F[0], F[2])  = {theta3:.2f}")

    # Cell Check: ตรวจสอบค่า theta
    print("Checking theta values:")
    for i, result in enumerate(results):
        if result['success']:
            img_name = Path(result['image_path']).name
            theta = result['pose'].get('theta', 'NO THETA')
            R = result['pose']['R']
            F = R[2, :]
            
            print(f"\n{img_name}:")
            print(f"  theta in result: {theta}")
            print(f"  Forward: [{F[0]:.3f}, {F[1]:.3f}, {F[2]:.3f}]")
            
            # คำนวณ theta ใหม่ตามสูตรที่ถูก
            dx = F[0]
            dy = F[2]
            theta_new = np.degrees(np.arctan2(dx, -dy)) % 360
            print(f"  theta recalculated: {theta_new:.2f}")
