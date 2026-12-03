import csv
import ctypes as C
import statistics
import sys
import torch
lib = C.CDLL(sys.argv[1])
ptr = C.c_void_p
lib.prepare.argtypes = [C.POINTER(ptr), C.c_int, C.c_int, C.c_int, C.c_int, C.c_uint64]
lib.run.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr, C.c_uint64, ptr]
lib.finish.argtypes = [ptr]
lib.index_of.argtypes = [ptr, C.c_int]
torch.manual_seed(42)
writer = csv.writer(sys.stdout)
writer.writerow(['m', 'n', 'k', 'column', 'workspace_mib', 'rank', 'solution', 'ms', 'min', 'max', 'relative_l2'])
for m, n, k in [(49152, 8192, 2048), (49152, 2048, 8192), (49152, 2048, 2048), (24576, 8192, 2048), (4096, 4096, 4096)]:
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((n, k), device='cuda', dtype=a.dtype)
    y = torch.empty((m, n), device='cuda', dtype=a.dtype)
    ref = a[:32].float() @ w.float().T
    for column in (0, 1):
        weight = w.T.contiguous() if column else w
        for size in (0, 32, 128):
            buf = torch.empty(size * 1024 ** 2, device='cuda', dtype=torch.uint8)
            handle = ptr()
            count = lib.prepare(C.byref(handle), m, n, k, column, buf.numel())
            if count < 1:
                print(m, n, k, column, size, 'count', count, file=sys.stderr, flush=True)
            try:
                for i in range(count):
                    args = (handle, i, weight.data_ptr(), a.data_ptr(), y.data_ptr(), buf.data_ptr(), buf.numel(), torch.cuda.current_stream().cuda_stream)
                    if lib.run(*args):
                        continue
                    times = []
                    for _ in range(3):
                        start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                        start.record()
                        if lib.run(*args):
                            raise RuntimeError('hipBLASLt matmul failed')
                        end.record()
                        end.synchronize()
                        times.append(start.elapsed_time(end))
                    err = (y[:32].float() - ref).norm() / ref.norm()
                    writer.writerow([m, n, k, column, size, i, lib.index_of(handle, i), statistics.median(times), min(times), max(times), err.item()])
                    sys.stdout.flush()
            finally:
                lib.finish(handle)
