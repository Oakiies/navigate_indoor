import sys
from pathlib import Path
import traceback

# Add current dir to path
sys.path.append('.')

try:
    print("Importing localize_single...")
    from localize_single import Localizer
    
    print("Initializing Localizer...")
    app = Localizer()
    
    test_img = Path('temp_frames/frame_0000.jpg')
    if not test_img.exists():
        print(f"Error: {test_img} does not exist")
        sys.exit(1)
        
    print(f"Localizing {test_img}...")
    result, xy = app.localize(test_img)
    
    print("Result Success:", result['success'])
    if not result['success']:
        print("Localization failed.")
    else:
        print(f"Localized at: {xy}")

except Exception:
    print("Caught exception:")
    traceback.print_exc()
