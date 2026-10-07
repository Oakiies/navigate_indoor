"""Fair ONNX follow-up: convert megaloc.onnx to fp16 and benchmark ORT-CUDA
with full graph optimization + IO binding (avoids per-call host->device copies).

Run after export_and_bench.py.  py poc_megaloc_onnx/bench_fp16.py
"""
import os, time
import numpy as np
# Point ORT at the CUDA 12 / cuDNN 9 DLLs that the torch cu124 wheel bundles,
# so its CUDAExecutionProvider can load (system has no standalone CUDA/cuDNN).
import torch
_torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
if os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)
    os.environ['PATH'] = _torch_lib + os.pathsep + os.environ.get('PATH', '')
import onnx
import onnxruntime as ort
try:
    ort.preload_dlls()
except Exception:
    pass
from onnxconverter_common import float16

HERE = os.path.dirname(os.path.abspath(__file__))
FP32 = os.path.join(HERE, 'megaloc.onnx')
FP16 = os.path.join(HERE, 'megaloc_fp16.onnx')
H = W = 518
N_ITER, N_WARMUP = 30, 8


def med_ms(run):
    for _ in range(N_WARMUP):
        run()
    ts = []
    for _ in range(N_ITER):
        t = time.time(); run(); ts.append(time.time() - t)
    return 1000.0 * float(np.median(ts))


def make_sess(path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])


def bench_iobinding(sess, x_np):
    # Bind input/output on GPU once, reuse across calls (no H2D/D2H each run).
    x = ort.OrtValue.ortvalue_from_numpy(x_np, 'cuda', 0)
    io = sess.io_binding()
    io.bind_ortvalue_input('image', x)
    io.bind_output('descriptor', 'cuda', 0)

    def run():
        sess.run_with_iobinding(io)
    return med_ms(run)


def main():
    if not os.path.exists(FP32):
        print("run export_and_bench.py first"); return
    x = np.random.randn(1, 3, H, W).astype(np.float32)

    print("=== ORT-CUDA fp32 (graph-opt ALL) ===")
    s32 = make_sess(FP32)
    print("  providers:", s32.get_providers())
    io = {'image': x}
    print(f"  fp32 run()              {med_ms(lambda: s32.run(None, io)):7.1f} ms")
    print(f"  fp32 io-binding         {bench_iobinding(s32, x):7.1f} ms")

    print("\nconverting to fp16...", flush=True)
    if not os.path.exists(FP16):
        m = onnx.load(FP32)
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save(m16, FP16)
    print("=== ORT-CUDA fp16 (graph-opt ALL) ===")
    s16 = make_sess(FP16)
    print(f"  fp16 run()              {med_ms(lambda: s16.run(None, io)):7.1f} ms")
    print(f"  fp16 io-binding         {bench_iobinding(s16, x):7.1f} ms")


if __name__ == '__main__':
    main()
