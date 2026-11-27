#output
# ==============================================================================
# TERMINAL RUN OUTPUT & VERIFICATION LOG
# ==============================================================================
# PS C:\Users\leap\Desktop\week11_230103129_practiceLab> python open_mp_lab_230103129.py
# Backend: omp | Logical Cores: 4 | Max Threads: 4 | Student: 230103129
# [Task 1] Run  1 (4 threads): lost_counts=234079, max_w_diff=9.941819e+03
# [Task 1] Run  2 (4 threads): lost_counts=115678, max_w_diff=3.454890e+04
# [Task 1] Run  3 (4 threads): lost_counts=112894, max_w_diff=1.191225e+04
# [Task 1] Run  4 (4 threads): lost_counts=174893, max_w_diff=1.260585e+04
# [Task 1] Run  5 (4 threads): lost_counts=189515, max_w_diff=1.130597e+04
# [Task 1] Run  6 (4 threads): lost_counts=189336, max_w_diff=1.050923e+04
# [Task 1] Run  7 (4 threads): lost_counts=192213, max_w_diff=1.035124e+04
# [Task 1] Run  8 (4 threads): lost_counts=181376, max_w_diff=1.456692e+04
# [Task 1] Run  9 (4 threads): lost_counts=180251, max_w_diff=1.398300e+04
# [Task 1] Run 10 (4 threads): lost_counts=178834, max_w_diff=1.206657e+04
# [Task 2] Threads=1: unpadded=0.100s | padded=0.102s
# [Task 2] Threads=2: unpadded=0.114s | padded=0.104s
# [Task 2] Threads=4: unpadded=0.116s | padded=0.106s
# Traceback (most recent call last):
#   File "C:\Users\leap\Desktop\week11_230103129_practiceLab\open_mp_lab_230103129.py", line 233, in <module>
#     def balanced_skew_omp(num_rows, student_id, skew_mod, pad_stride, chunk_size=16):
#   File "C:\Users\leap\AppData\Local\Programs\Python\Python310\lib\site-packages\numba\core\decorators.py", line 206, in wrapper
#     raise TypeError(
# TypeError: A jit decorator was called on an already jitted function CPUDispatcher(<function balanced_skew_omp at 0x0000026C7FF41870>).  If trying to access the original python function, use the CPUDispatcher(<function balanced_skew_omp at 0x0000026C7FF41870>).py_func attribute.
# PS C:\Users\leap\Desktop\week11_230103129_practiceLab> python open_mp_lab_230103129.py
# Backend: omp | Logical Cores: 4 | Max Threads: 4 | Student: 230103129
# [Task 1] Run  1 (4 threads): lost_counts=234530, max_w_diff=7.033758e+03
# [Task 1] Run  2 (4 threads): lost_counts=150444, max_w_diff=1.180650e+04
# [Task 1] Run  3 (4 threads): lost_counts=97901, max_w_diff=8.899148e+03
# [Task 1] Run  4 (4 threads): lost_counts=104143, max_w_diff=1.514261e+04
# [Task 1] Run  5 (4 threads): lost_counts=155269, max_w_diff=1.234039e+04
# [Task 1] Run  6 (4 threads): lost_counts=141748, max_w_diff=1.303078e+04
# [Task 1] Run  7 (4 threads): lost_counts=81684, max_w_diff=8.724432e+03
# [Task 1] Run  8 (4 threads): lost_counts=124794, max_w_diff=1.261073e+04
# [Task 1] Run  9 (4 threads): lost_counts=176639, max_w_diff=1.565123e+04
# [Task 1] Run 10 (4 threads): lost_counts=156708, max_w_diff=1.367766e+04
# [Task 2] Threads=1: unpadded=0.104s | padded=0.105s
# [Task 2] Threads=2: unpadded=0.172s | padded=0.170s
# [Task 2] Threads=4: unpadded=0.215s | padded=0.121s
# [Task 2] 4-thread padding speedup: 1.78x
# [Task 3] 4 threads static: 0.872s (imbalance=1.00x) | balanced: 0.750s (imbalance=1.00x)
# [Task 4] Threads=1: time=0.848s | speedup=1.00x | final_max_delta=5.114e-02
# [Task 4] Threads=2: time=0.441s | speedup=1.92x | final_max_delta=5.114e-02
# [Task 4] Threads=4: time=0.297s | speedup=2.85x | final_max_delta=5.114e-02
# === OPENMP PYTHON LAB VERIFICATION BUNDLE ===
# {
#   "instructor": "Instructor Sufyan bin Uzayr",
#   "student_name": "Kamilla Artykbaeva",
#   "student_id": 230103129,
#   "omp_layer": "omp",
#   "cpu_cores": 4,
#   "verification_digest": "F724E794D40095B726D4"
# }



# SECTION 0: LOCAL OPENMP ENVIRONMENT & DETERMINISTIC SEED HARNESS

import os

os.environ["NUMBA_THREADING_LAYER"] = "omp"  # Must be set before importing numba

import time
import hashlib
import json
import math
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Your Full Name"  # <-- Enter your full name
STUDENT_ID = 230103129  # <-- Your numeric Student ID

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
assert (os.cpu_count() or 1) >= 4, "Local multi-core CPU (>=4 logical cores) required; no Colab!"

MAX_THREADS = min(8, os.cpu_count() or 1)


@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc


_ = _omp_probe()
assert nb.threading_layer() == "omp", f"Expected 'omp' layer, got {nb.threading_layer()}"

rng = np.random.default_rng(STUDENT_ID)

# Student-specific OpenMP parameters
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8  # >= 8 int64 slots (>= 64 bytes cache-line isolation)
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

print(
    f"Backend: {nb.threading_layer()} | Logical Cores: {os.cpu_count()} | "
    f"Max Threads: {MAX_THREADS} | Student: {STUDENT_ID}"
)


# ==============================================================================
# TASK 1: RACE-CONDITION FORENSICS & THREAD-PRIVATE HISTOGRAM REDUCTION
# ==============================================================================
@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1
        w_sums[b] += weights[i]
    return hist, w_sums


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    max_threads = get_num_threads()
    priv_hist = np.zeros((max_threads, num_bins), dtype=np.int64)
    priv_wsums = np.zeros((max_threads, num_bins), dtype=np.float64)
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for i in prange(indices.shape[0]):
        tid = get_thread_id()
        b = indices[i]
        priv_hist[tid, b] += 1
        priv_wsums[tid, b] += weights[i]
        worker_hits[tid] += 1

    # Deterministic row-wise reduction from tid = 0 .. max_threads - 1
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for tid in range(max_threads):
        for b in range(num_bins):
            hist[b] += priv_hist[tid, b]
            w_sums[b] += priv_wsums[tid, b]

    return hist, w_sums, worker_hits


# Warm-up & 1-thread reference
set_num_threads(1)
_ = buggy_hist_omp(data_t1[:1024], weights_t1[:1024], BINS_T1)
ref_hist_t1, ref_wsums_t1, _ = safe_hist_omp(data_t1, weights_t1, BINS_T1)

# 1. Empirical race demonstration at MAX_THREADS across 10 runs
set_num_threads(MAX_THREADS)
_ = buggy_hist_omp(data_t1[:1024], weights_t1[:1024], BINS_T1)
max_w_diff_t1 = 0.0
for run_idx in range(10):
    h_bug, w_bug = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost_counts = N_T1 - int(np.sum(h_bug))
    max_diff = float(np.max(np.abs(w_bug - ref_wsums_t1)))
    if max_diff > max_w_diff_t1:
        max_w_diff_t1 = max_diff
    print(f"[Task 1] Run {run_idx + 1:2d} ({MAX_THREADS} threads): lost_counts={lost_counts}, max_w_diff={max_diff:.6e}")

# 2. Deterministic reduction & thread scaling check
hist_t1, wsums_t1, hits_t1 = safe_hist_omp(data_t1, weights_t1, BINS_T1)
assert np.array_equal(hist_t1, ref_hist_t1)
assert np.allclose(wsums_t1, ref_wsums_t1, rtol=1e-12, atol=1e-8)
assert np.count_nonzero(hits_t1) > 1, "Expected multiple threads to participate in safe_hist_omp"

DIAGNOSIS_T1 = (
    "Floating-point addition is not associative because rounding occurs after each individual addition, "
    "so ((a + b) + c) can differ slightly from (a + (b + c)). Across parallel threads, dynamic schedule "
    "timing changes the order in which weights arrive at each bin accumulator. Even with atomic operations "
    "preventing lost updates, different arrival orders can still produce tiny rounding differences across runs "
    "or thread counts. Summing per-thread buffers in a fixed thread-ID order restores exact determinism."
)


# ==============================================================================
# TASK 2: ELIMINATING CACHE-LINE FALSE SHARING IN OPENMP
# ==============================================================================
@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for _ in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    padded_state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for _ in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            padded_state[tid, 0] ^= (x >> 17)
    return padded_state


# Warm-up
set_num_threads(2)
_ = unpadded_state_omp(10_000, STUDENT_ID)
_ = padded_state_omp(10_000, STUDENT_ID, PAD_STRIDE)

t2_unpadded_times = {}
t2_padded_times = {}
state_t2 = None

for threads in (1, 2, 4, 8):
    if threads > MAX_THREADS:
        continue
    set_num_threads(threads)

    t0 = time.perf_counter()
    u_out = unpadded_state_omp(ITERS_T2, STUDENT_ID)
    t2_unpadded_times[threads] = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_out = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)
    t2_padded_times[threads] = time.perf_counter() - t0

    assert np.array_equal(u_out, p_out[:, 0]), f"Mismatch at {threads} threads"
    state_t2 = p_out[:, 0]
    print(
        f"[Task 2] Threads={threads}: unpadded={t2_unpadded_times[threads]:.3f}s | "
        f"padded={t2_padded_times[threads]:.3f}s"
    )

speedup_t2_max = t2_unpadded_times[MAX_THREADS] / t2_padded_times[MAX_THREADS]
print(f"[Task 2] {MAX_THREADS}-thread padding speedup: {speedup_t2_max:.2f}x")

DIAGNOSIS_T2 = (
    "In unpadded_state_omp, adjacent int64 entries sit inside the same 64-byte cache line. Under MESI "
    "coherence, whenever a core writes to its element, it must transition that cache line to Modified and "
    "invalidate copies on other cores, forcing neighboring threads to stall while re-fetching ownership. "
    "Padding each thread's state by PAD_STRIDE int64 slots separates active slots onto distinct cache lines "
    "so cores can update their own state without invalidating one another's lines."
)


# ==============================================================================
# TASK 3: IRREGULAR WORKLOAD SKEW & DYNAMIC CHUNK-STEALING SCHEDULER
# ==============================================================================
@njit
def _row_work_units(r, student_id, skew_mod):
    base = 40 + ((r * 7919 + student_id) % skew_mod)
    return base * base


@njit
def _eval_row(r, work_units):
    acc = 0.0
    x = 0.01 * (r + 1)
    for k in range(work_units):
        x = x + 0.001 * (k + 1)
        acc += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return acc


@njit(parallel=True)
def static_skew_omp(num_rows, student_id, skew_mod, pad_stride):
    n_threads = get_num_threads()
    out = np.zeros(num_rows, dtype=np.float64)
    ops_padded = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for r in prange(num_rows):
        tid = get_thread_id()
        wu = _row_work_units(r, student_id, skew_mod)
        out[r] = _eval_row(r, wu)
        ops_padded[tid, 0] += wu

    return out, ops_padded[:, 0]


@njit(parallel=True)
def balanced_skew_omp(num_rows, student_id, skew_mod, pad_stride, chunk_size=16):
    n_threads = get_num_threads()
    out = np.zeros(num_rows, dtype=np.float64)
    ops_padded = np.zeros((n_threads, pad_stride), dtype=np.int64)

    # Stride-interleaved index order spreads heavy/light rows evenly across chunks
    order = np.empty(num_rows, dtype=np.int64)
    stride = 997
    idx = 0
    for r in range(num_rows):
        order[r] = idx
        idx = (idx + stride) % num_rows

    n_chunks = (num_rows + chunk_size - 1) // chunk_size

    for c_idx in prange(n_chunks):
        tid = get_thread_id()
        start = c_idx * chunk_size
        end = start + chunk_size
        if end > num_rows:
            end = num_rows
        local_ops = np.int64(0)
        for pos in range(start, end):
            r = order[pos]
            wu = _row_work_units(r, student_id, skew_mod)
            out[r] = _eval_row(r, wu)
            local_ops += wu
        ops_padded[tid, 0] += local_ops

    return out, ops_padded[:, 0]


def _imbalance_ratio(ops_arr):
    active = ops_arr[ops_arr > 0]
    return float(np.max(active) / np.min(active))


set_num_threads(MAX_THREADS)
_ = static_skew_omp(256, STUDENT_ID, SKEW_MOD, PAD_STRIDE)
_ = balanced_skew_omp(256, STUDENT_ID, SKEW_MOD, PAD_STRIDE, 16)

t0 = time.perf_counter()
out_static, ops_static = static_skew_omp(ROWS_T3, STUDENT_ID, SKEW_MOD, PAD_STRIDE)
t_static = time.perf_counter() - t0
imb_static = _imbalance_ratio(ops_static)

t0 = time.perf_counter()
out_t3, ops_balanced = balanced_skew_omp(ROWS_T3, STUDENT_ID, SKEW_MOD, PAD_STRIDE, 16)
t_balanced = time.perf_counter() - t0
imb_balanced = _imbalance_ratio(ops_balanced)

assert np.max(np.abs(out_static - out_t3)) < 1e-11
assert imb_balanced < 1.15, f"Expected load imbalance < 1.15x, got {imb_balanced:.3f}x"
print(
    f"[Task 3] {MAX_THREADS} threads static: {t_static:.3f}s (imbalance={imb_static:.2f}x) | "
    f"balanced: {t_balanced:.3f}s (imbalance={imb_balanced:.2f}x)"
)

DIAGNOSIS_T3 = (
    "Static contiguous row assignment in prange can cluster high-cost rows onto a subset of threads, creating "
    "stragglers that delay the barrier while other threads sit idle. By interleaving row indices with a coprime "
    "stride and scheduling small 16-row chunks in parallel across worker threads, heavy and light rows stay "
    "balanced across cores. This keeps load imbalance well below 1.15x while preserving exact per-row results."
)


# ==============================================================================
# TASK 4: PARALLEL RED-BLACK SOR WAVEFRONT PDE SOLVER
# ==============================================================================
def _make_initial_grid(h, w):
    u = np.zeros((h, w), dtype=np.float64)
    u[0, :] = 100.0
    u[-1, :] = -50.0
    u[:, 0] = 25.0 * np.sin(np.linspace(0.0, np.pi, h))
    u[:, -1] = 75.0 * np.cos(np.linspace(0.0, 0.5 * np.pi, h))
    return u


@njit(parallel=True)
def sor_red_black_step(u, omega, max_delta_padded):
    h, w = u.shape
    n_threads = get_num_threads()
    for t in range(n_threads):
        max_delta_padded[t, 0] = 0.0

    one_minus_w = 1.0 - omega
    quarter_w = 0.25 * omega

    # Red sweep: (r + c) % 2 == 0
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = 0.0
        c_start = 1 if ((r + 1) % 2 == 0) else 2
        for c in range(c_start, w - 1, 2):
            old_val = u[r, c]
            new_val = one_minus_w * old_val + quarter_w * (
                u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1]
            )
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        if local_max > max_delta_padded[tid, 0]:
            max_delta_padded[tid, 0] = local_max

    # Black sweep: (r + c) % 2 == 1 (after implicit barrier at end of Red prange)
    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = 0.0
        c_start = 1 if ((r + 1) % 2 == 1) else 2
        for c in range(c_start, w - 1, 2):
            old_val = u[r, c]
            new_val = one_minus_w * old_val + quarter_w * (
                u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1]
            )
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        if local_max > max_delta_padded[tid, 0]:
            max_delta_padded[tid, 0] = local_max

    max_delta = 0.0
    for t in range(n_threads):
        if max_delta_padded[t, 0] > max_delta:
            max_delta = max_delta_padded[t, 0]
    return max_delta


@njit
def solve_pde_omp(u, omega, sweeps, pad_stride):
    n_threads = get_num_threads()
    max_delta_padded = np.zeros((n_threads, pad_stride), dtype=np.float64)
    last_delta = 0.0
    for _ in range(sweeps):
        last_delta = sor_red_black_step(u, omega, max_delta_padded)
    return u, last_delta


# Warm-up
set_num_threads(2)
_ = solve_pde_omp(_make_initial_grid(64, 64), OMEGA_SOR, 5, PAD_STRIDE)

t4_times = {}
t4_grids = {}
for threads in (1, 2, 4, 8):
    if threads > MAX_THREADS:
        continue
    set_num_threads(threads)
    g = _make_initial_grid(GRID_H, GRID_W)
    t0 = time.perf_counter()
    g, last_d = solve_pde_omp(g, OMEGA_SOR, 600, PAD_STRIDE)
    t4_times[threads] = time.perf_counter() - t0
    t4_grids[threads] = g
    speedup = t4_times[1] / t4_times[threads]
    print(
        f"[Task 4] Threads={threads}: time={t4_times[threads]:.3f}s | "
        f"speedup={speedup:.2f}x | final_max_delta={last_d:.3e}"
    )

ref_grid_t4 = t4_grids[1]
for threads, g in t4_grids.items():
    assert np.max(np.abs(g - ref_grid_t4)) < 1e-9, f"Grid mismatch at {threads} threads"

grid_t4 = t4_grids[MAX_THREADS]


# ==============================================================================
# FINAL SECTION: DETERMINISTIC VERIFICATION & TELEMETRY BUNDLE
# ==============================================================================
set_num_threads(MAX_THREADS)
for idx, diag in enumerate([DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3], start=1):
    assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"

checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_t3)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)
lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()
bundle = {
    "instructor": "Instructor Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest,
}
print("=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=2))