
try:
    import pycolmap
    print(f"pycolmap version: {pycolmap.__version__}")
except ImportError:
    print("pycolmap not found")
except Exception as e:
    print(f"Error importing pycolmap: {e}")
