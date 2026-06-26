import cupy as cp
d = cp.cuda.Device()
print("compute capability:", d.compute_capability)
print("runtime version:", cp.cuda.runtime.runtimeGetVersion())
print("driver version:", cp.cuda.runtime.driverGetVersion())
try:
    import cupy_backends.cuda.libs.nvrtc as nvrtc
    print("nvrtc version:", nvrtc.getVersion())
except Exception as e:
    print("nvrtc ver err:", e)
try:
    a = cp.arange(3) + 1
    cp.cuda.Device().synchronize()
    print("simple add OK:", a.get())
except Exception as e:
    print("simple add FAIL:", type(e).__name__, e)
