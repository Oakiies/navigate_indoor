import os
from pathlib import Path

import localization_config as _lc
from core.retrieval import supported_modes as _retrieval_supported_modes

# --- Folder Paths ---
UPLOAD_FOLDER = Path('uploads')
TEMP_FRAMES_FOLDER = Path('temp_frames')
DEMO_VIDEO_FILENAME = '__demo_ar__.mp4'
DEMO_VIDEO_PATH = Path('_ar_chevrons/floor5_fire_exit_1_ar_demo_v7.mp4')
MAP_IMAGE = Path('map/floor5.jpg')
JSON_MAP = Path('json_map/floor5.json')
LEGACY_DATA_DIR = Path('map_data/result_floor5_6')
BUILDING_CONFIG_PATH = Path('config/building.json')

UPLOAD_FOLDER.mkdir(exist_ok=True)
TEMP_FRAMES_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# --- Server Params (edit here to override env vars) ---
RETRIEVAL_MODE_PARAM = None          # None → use localization_config.RETRIEVAL_MODE or env var
SERVER_HOST_PARAM = '0.0.0.0'
SERVER_PORT_PARAM = 5000
ENABLE_HTTPS_PARAM = False
APP_DEBUG_PARAM = True
DEV_SSL_BASENAME_PARAM = '.dev_ssl/indoor-navigation'

# --- Localization Constants ---
RANSAC_REPROJ_THRESHOLD = 12.0
RANSAC_ITERATIONS = 2000
MIN_INLIERS = 8
TOP_K_RETRIEVAL = 20
USE_NETVLAD = True
USE_SUPERPOINT = True
USE_SUPERGLUE = True

SUPPORTED_RETRIEVAL_MODES: set[str] = _retrieval_supported_modes()


def normalize_retrieval_mode(mode: str) -> str:
    value = str(mode or '').strip().lower()
    if value not in SUPPORTED_RETRIEVAL_MODES:
        return 'netvlad'
    return value


# --- Resolved Runtime Config ---
# Priority: RETRIEVAL_MODE_PARAM → env var NAV_RETRIEVAL_MODE → localization_config default
APP_RETRIEVAL_MODE: str = normalize_retrieval_mode(
    RETRIEVAL_MODE_PARAM
    if RETRIEVAL_MODE_PARAM is not None
    else os.getenv('NAV_RETRIEVAL_MODE', _lc.RETRIEVAL_MODE)
)

# Primary local-matching backend: 'orb' (default, fast) or 'superpoint'
# (SuperPoint+SuperGlue — more robust, ~3x slower). Switch with NAV_MATCHING_MODE.
MATCHING_MODE: str = (str(os.getenv('NAV_MATCHING_MODE', 'orb')).strip().lower()
                      if os.getenv('NAV_MATCHING_MODE', 'orb').strip().lower() in ('orb', 'superpoint')
                      else 'orb')

# Accelerated mode (opt-in, default OFF = unchanged behaviour). When enabled via
# NAV_ACCEL=1 the primary localizer runs the validated fast stack:
# SuperPoint + LightGlue matching, ONNX MegaLoc retrieval, GPU preprocessing,
# top_k=NAV_ACCEL_TOPK. ~4.4-5.9x faster with identical accuracy on floors that
# have a SuperPoint map. Falls back gracefully if ONNX/LightGlue are unavailable.
ACCEL_MODE: bool = os.getenv('NAV_ACCEL', '0').strip().lower() in ('1', 'true', 'yes', 'on')
ACCEL_TOP_K: int = int(os.getenv('NAV_ACCEL_TOPK', '4') or 4)

SERVER_HOST: str = str(os.getenv('NAV_SERVER_HOST', SERVER_HOST_PARAM or '0.0.0.0')).strip() or '0.0.0.0'
SERVER_PORT: int = int(os.getenv('NAV_SERVER_PORT', SERVER_PORT_PARAM or 5000))
ENABLE_HTTPS: bool = str(
    os.getenv('NAV_ENABLE_HTTPS', '1' if ENABLE_HTTPS_PARAM else '0')
).strip().lower() in {'1', 'true', 'yes', 'on'}
APP_DEBUG: bool = str(
    os.getenv('NAV_APP_DEBUG', '1' if APP_DEBUG_PARAM else '0')
).strip().lower() in {'1', 'true', 'yes', 'on'}
DEV_SSL_BASENAME: Path = Path(
    os.getenv('NAV_DEV_SSL_BASENAME', DEV_SSL_BASENAME_PARAM)
)
