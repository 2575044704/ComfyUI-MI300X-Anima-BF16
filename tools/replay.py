import csv
import math
import statistics
import sys
from pathlib import Path
import torch
work = Path(sys.argv[1])
best = {}
for row in csv.DictReader((work / 'candidates.csv').open()):
    if not 0 <= float(row['relative_l2']) <= 0.005 or int(row['workspace_mib']) > 32:
        continue
    key = tuple((int(row[k]) for k in ['m', 'n', 'k', 'column']))
    if key not in best or float(row['ms']) < float(best[key]['ms']):
        best[key] = row
if len(best) != 10:
    raise RuntimeError('Some GEMM shapes have no validated solution')
t = torch.cuda.tunable
dest = work / 'validated.csv'
with dest.open('w') as f:
    for key, value in t.get_validators():
        print('Validator', key, value, sep=',', file=f)
    for (m, n, k, column), row in best.items():
        op = 'NN' if column else 'TN'
        print(f'GemmTunableOp_BFloat16_{op}', f'{op.lower()}_{n}_{m}_{k}_ld_{(n if column else k)}_{k}_{n}', f"Gemm_Hipblaslt_{row['solution']}", row['ms'], sep=',', file=f)
t.enable(True)
t.tuning_enable(False)
t.set_filename(str(dest), False)
if not t.read_file():
    raise RuntimeError('PyTorch rejected the generated profile')
torch.manual_seed(42)
for (m, n, k, col), row in best.items():
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((n, k), device='cuda', dtype=a.dtype)
    b = w.T.contiguous() if col else w.T
    y = a @ b
    ref = a[:32].float() @ b.float()
    ts = []
    for i in range(5):
        s, e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        s.record()
        y = a @ b
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    error = ((y[:32].float() - ref).norm() / ref.norm()).item()
    if not math.isfinite(error) or error > 0.005:
        raise RuntimeError(f'Replay failed for {(m, n, k, col)}: relative error {error}')
    print(m, n, k, col, row['solution'], row['ms'], statistics.median(ts), error, flush=True)
