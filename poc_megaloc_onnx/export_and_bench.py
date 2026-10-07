"""POC: export MegaLoc (DINOv2 + SALAD, 8448-dim) to ONNX and benchmark.

Compares the global-descriptor step (currently ~54 ms/frame in torch fp32) across:
  torch fp32 | torch fp16 (autocast) | ONNX Runtime CUDA | ONNX Runtime TensorRT-fp16

Does NOT modify core. Writes poc_megaloc_onnx/megaloc.onnx.
Run from navigate_indoor/:  py poc_megaloc_onnx/export_and_bench.py
"""
import sys, os, time, contextlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH = os.path.join(HERE, 'megaloc.onnx')
H, W = 518, 518          # MegaLoc's real input size (model._input_size); at 518
                         # patch grid is 37x37 == pos_embed, so interpolate_pos_encoding
                         # early-returns and the ONNX round-on-Tensor issue never fires.
N_ITER, N_WARMUP = 30, 5


def median_ms(fn):
    for _ in range(N_WARMUP):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(N_ITER):
        t = time.time(); fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.time() - t)
    return 1000.0 * float(np.median(ts))


def main():
    from core.localization import load_megaloc_model
    print("loading MegaLoc (torch)...", flush=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        model = load_megaloc_model().eval().cuda()
    dummy = torch.randn(1, 3, H, W, device='cuda')

    with torch.no_grad():
        ref = model(dummy)
        if isinstance(ref, (tuple, list)):
            ref = ref[0]
        ref = ref.flatten().float().cpu().numpy()
    print(f"torch output dim = {ref.shape[0]}")

    # ---- export ----
    print("\nexporting to ONNX (opset 17, static 1x3x480x640)...", flush=True)
    try:
        torch.onnx.export(
            model, dummy, ONNX_PATH,
            input_names=['image'], output_names=['descriptor'],
            opset_version=17, do_constant_folding=True, dynamic_axes=None,
        )
        print(f"[OK] exported -> {ONNX_PATH} ({os.path.getsize(ONNX_PATH)/1e6:.0f} MB)")
    except Exception as exc:
        print(f"[FAIL] ONNX export error: {exc}")
        return

    # ---- validate numerics ----
    import onnxruntime as ort
    npin = dummy.cpu().numpy()
    sess_cuda = ort.InferenceSession(ONNX_PATH, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    onnx_out = sess_cuda.run(None, {'image': npin})[0].flatten().astype(np.float32)
    cos = float(np.dot(ref, onnx_out) / (np.linalg.norm(ref) * np.linalg.norm(onnx_out) + 1e-9))
    print(f"\nnumeric check torch vs ONNX-CUDA:  cosine={cos:.6f}  maxabsdiff={np.max(np.abs(ref-onnx_out)):.4e}")

    # ---- benchmark ----
    print("\n=== benchmark (median ms / frame, {} iters) ===".format(N_ITER))

    def torch_fp32():
        with torch.no_grad():
            model(dummy)
    print(f"  torch fp32              {median_ms(torch_fp32):7.1f} ms")

    def torch_fp16():
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            model(dummy)
    print(f"  torch fp16 (autocast)   {median_ms(torch_fp16):7.1f} ms")

    io = {'image': npin}
    print(f"  ONNXRuntime CUDA        {median_ms(lambda: sess_cuda.run(None, io)):7.1f} ms")

    # TensorRT-fp16 (engine build can take minutes; optional)
    if 'TensorrtExecutionProvider' in ort.get_available_providers():
        try:
            cache = os.path.join(HERE, 'trt_cache'); os.makedirs(cache, exist_ok=True)
            trt_opts = {'trt_fp16_enable': True, 'trt_engine_cache_enable': True,
                        'trt_engine_cache_path': cache}
            print("  building TensorRT engine (first run slow)...", flush=True)
            sess_trt = ort.InferenceSession(
                ONNX_PATH,
                providers=[('TensorrtExecutionProvider', trt_opts), 'CUDAExecutionProvider', 'CPUExecutionProvider'])
            trt_out = sess_trt.run(None, io)[0].flatten().astype(np.float32)
            cos_trt = float(np.dot(ref, trt_out) / (np.linalg.norm(ref)*np.linalg.norm(trt_out)+1e-9))
            print(f"  ONNXRuntime TensorRT16  {median_ms(lambda: sess_trt.run(None, io)):7.1f} ms   (cosine vs torch={cos_trt:.4f})")
        except Exception as exc:
            print(f"  TensorRT: skipped ({str(exc)[:120]})")


if __name__ == '__main__':
    main()
