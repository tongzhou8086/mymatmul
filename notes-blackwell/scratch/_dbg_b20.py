import torch, sys
torch.manual_seed(0)
from mymatmul.gpu.blackwell.matmul_b20_bkn import _launch, _get_mod, _kname, _smem
M=N=K=2048
A = torch.randn(M, K, device='cuda', dtype=torch.bfloat16)
B = torch.randn(K, N, device='cuda', dtype=torch.bfloat16)
bn, bk, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
mod = _get_mod()
C = _launch(mod, _kname(bn,bk,ns), A, B, bn, bk, _smem(bn,bk,ns))
torch.cuda.synchronize()
ref = A @ B
diff = (C.float() - ref.float()).abs().max().item()
print(f'BN={bn} BK={bk} NS={ns}: max abs diff = {diff}')
