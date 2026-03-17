
import sys
try:
    import hloc
    print(f"hloc imported successfully from: {hloc.__path__}")
except ImportError:
    print("hloc not found")
except Exception as e:
    print(f"Error importing hloc: {e}")
