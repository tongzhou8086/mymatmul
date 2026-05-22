"""Run Triton's K-major kernel with a fixed best config (no autotune),
report shared memory bytes and other resource usage."""
import torch, triton, triton.language as tl

torch.manual_seed(0)
M = N = K = 8192
A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
C = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

BM, BN, BK = 128, 256, 64
GROUP_SIZE_M = 8
NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count

def alloc_fn(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)
triton.set_allocator(alloc_fn)


@triton.jit
def kernel_KN(a_ptr, b_ptr, c_ptr, M, N, K,
              BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
              BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
              NUM_SMS: tl.constexpr, WARP_SPECIALIZE: tl.constexpr,
              EPILOGUE_SUBTILE: tl.constexpr, FLATTEN: tl.constexpr):
    dtype = c_ptr.dtype.element_ty
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1],
                                       block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1],
                                       block_shape=[BLOCK_SIZE_K, BLOCK_SIZE_N])
    c_desc = tl.make_tensor_descriptor(c_ptr, shape=[M, N], strides=[N, 1],
                                       block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N // 2 if EPILOGUE_SUBTILE else BLOCK_SIZE_N])
    tile_id_c = start_pid - NUM_SMS
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS,
                            flatten=FLATTEN, warp_specialize=WARP_SPECIALIZE):
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (tile_id % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K
            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_k, offs_bn])
            accumulator = tl.dot(a, b, accumulator)
        tile_id_c += NUM_SMS
        group_id = tile_id_c // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (tile_id_c % group_size_m)
        pid_n = (tile_id_c % num_pid_in_group) // group_size_m
        offs_cm = pid_m * BLOCK_SIZE_M
        offs_cn = pid_n * BLOCK_SIZE_N
        if EPILOGUE_SUBTILE:
            acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
            acc = tl.permute(acc, (0, 2, 1))
            acc0, acc1 = tl.split(acc)
            c_desc.store([offs_cm, offs_cn], acc0.to(dtype))
            c_desc.store([offs_cm, offs_cn + BLOCK_SIZE_N // 2], acc1.to(dtype))
        else:
            c_desc.store([offs_cm, offs_cn], accumulator.to(dtype))


grid = (min(NUM_SMS, triton.cdiv(M, BM) * triton.cdiv(N, BN)),)

# Best config for 8192³ from autotune: num_warps=8, WS=True, ES=True, FLATTEN=True
launched = kernel_KN[grid](
    A, B, C, M, N, K,
    BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK,
    GROUP_SIZE_M=GROUP_SIZE_M, NUM_SMS=NUM_SMS,
    WARP_SPECIALIZE=True, EPILOGUE_SUBTILE=True, FLATTEN=True,
    num_warps=8, num_stages=4,
)

# Inspect
print("=== Triton K-major kernel resource usage ===")
print(f"  config: BM={BM} BN={BN} BK={BK} NS=4 num_warps=8 WS=True ES=True FLATTEN=True")
print(f"  grid: {grid}, block: {launched.metadata.num_warps * 32} threads")
print(f"  shared memory:  {launched.metadata.shared} bytes  ({launched.metadata.shared/1024:.1f} KB)")
print(f"  registers/thread: {launched.metadata.num_regs}")
print(f"  num_warps: {launched.metadata.num_warps}")
print(f"  num_stages: {launched.metadata.num_stages}")
print(f"  All metadata fields:")
for k in dir(launched.metadata):
    if not k.startswith("_"):
        try:
            v = getattr(launched.metadata, k)
            if not callable(v):
                print(f"    {k}: {v}")
        except Exception:
            pass
