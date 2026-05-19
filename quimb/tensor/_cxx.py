"""Optional C++ helpers for tensor hot paths.

Provides heuristic BLAS dispatch: auto-selects AOCL/MKL/OpenBLAS and
thread count based on SVD matrix dimensions. Enabled when:
  QUIMB_USE_HEURISTIC_BLAS=1
The dispatcher loads all three backends lazily and picks the best
(backend, threads) per call. Thread budget respects physical cores
minus cores reserved for upper-level parallelism (Numba prange etc.)
via QUIMB_BLAS_RESERVED_CORES env var (default 0).
"""

import os


def _axis_map_py(source, target):
    locs = {ix: i for i, ix in enumerate(source)}
    return tuple(locs[ix] for ix in target)


def _adjacent_swap_split_work(ti, tj):
    left_env = 1
    for dim in ti.shape[:-2]:
        left_env *= dim
    right_env = 1
    for dim in tj.shape[2:]:
        right_env *= dim
    di = ti.shape[-2]
    bond = ti.shape[-1]
    dj = tj.shape[1]
    return left_env * dj * di * right_env * bond


def _adjacent_gate_split_work(ti, tj, gate):
    left_env = 1
    for dim in ti.shape[:-2]:
        left_env *= dim
    right_env = 1
    for dim in tj.shape[2:]:
        right_env *= dim
    di = ti.shape[-2]
    dj = tj.shape[1]
    do_l = gate.shape[0]
    do_r = gate.shape[1]
    return left_env * right_env * di * dj * do_l * do_r


try:
    from ._tensor_cxx import axis_map as _axis_map_cxx
    from ._tensor_cxx import adjacent_gate_split as _adjacent_gate_split_cxx
    from ._tensor_cxx import adjacent_swap_split as _adjacent_swap_split_cxx
    from ._tensor_cxx import long_range_gate_split as _long_range_gate_split_cxx
    from ._tensor_cxx import (
        long_range_gate_split_forward as _long_range_gate_split_forward_cxx,
    )
    from ._tensor_cxx import matrix_svd_split as _matrix_svd_split_cxx
    from ._tensor_cxx import batch_adjacent_gate_split as _batch_gate_split_cxx
    from ._tensor_cxx import run_mps_gates as _run_mps_gates_cxx
    from ._tensor_cxx import run_mps_all_gates as _run_mps_all_gates_cxx
    from ._tensor_cxx import run_single_long_range_gate as _run_single_lr_cxx
    from ._tensor_cxx import (
        run_mps_left_canonicalize as _run_mps_left_canonicalize_cxx,
        run_mps_right_canonicalize as _run_mps_right_canonicalize_cxx,
        run_mps_shift_orthogonality_center as _run_mps_shift_orthogonality_center_cxx,
    )
    from ._tensor_cxx import get_run_mps_all_gates_timing as _get_run_mps_all_gates_timing_cxx
except ImportError:  # pragma: no cover - optional extension
    _axis_map_cxx = None
    _adjacent_gate_split_cxx = None
    _adjacent_swap_split_cxx = None
    _long_range_gate_split_cxx = None
    _long_range_gate_split_forward_cxx = None
    _matrix_svd_split_cxx = None
    _batch_gate_split_cxx = None
    _run_mps_gates_cxx = None
    _run_mps_all_gates_cxx = None
    _run_single_lr_cxx = None
    _run_mps_left_canonicalize_cxx = None
    _run_mps_right_canonicalize_cxx = None
    _run_mps_shift_orthogonality_center_cxx = None
    _get_run_mps_all_gates_timing_cxx = None


def axis_map(source, target):
    if _axis_map_cxx is None or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1":
        return _axis_map_py(source, target)
    return _axis_map_cxx(tuple(source), tuple(target))


def adjacent_swap_split(*args):
    if (
        _adjacent_swap_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_ADJ_SWAP_SPLIT") != "1"
    ):
        return None
    max_work = int(os.environ.get("QUIMB_TENSOR_CXX_MAX_WORK", "0"))
    if max_work <= 0:
        return None
    if _adjacent_swap_split_work(args[0], args[1]) > max_work:
        return None
    return _adjacent_swap_split_cxx(*args)


_mkl_rt_handle = None


def _mkl_thread_hint(m, n):
    """Set MKL threads based on SVD matrix size.

    The C++ extension is linked against MKL, so this controls its
    internal BLAS threading via MKL_Set_Num_Threads().
    Uses conservative thread counts to avoid oversubscription.
    """
    global _mkl_rt_handle
    max_dim = max(m, n)
    if max_dim <= 256:
        nt = 1
    elif max_dim <= 512:
        nt = 4
    elif max_dim <= 1024:
        nt = 16
    else:
        nt = 32
    try:
        if _mkl_rt_handle is None:
            import ctypes
            _mkl_rt_handle = ctypes.CDLL("libmkl_rt.so.2")
        _mkl_rt_handle.MKL_Set_Num_Threads(nt)
    except Exception:
        pass


def adjacent_gate_split(*args):
    if (
        _adjacent_gate_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_ADJ_GATE_SPLIT") != "1"
    ):
        return None
    max_work = int(os.environ.get("QUIMB_TENSOR_CXX_MAX_WORK", "0"))
    if max_work <= 0:
        return None
    if _adjacent_gate_split_work(args[0], args[1], args[2]) > max_work:
        return None
    # Hint MKL thread count based on SVD size
    if os.environ.get("QUIMB_USE_HEURISTIC_BLAS") == "1":
        ti = args[0]  # numpy array
        tj = args[1]
        # The SVD inside C++ will be on a matrix of shape
        # (left_env * di * do_l, right_env * dj * do_r) roughly
        # Approximate with product of first tensor's leading dims
        m_approx = 1
        for d in ti.shape[:-1]:
            m_approx *= d
        n_approx = 1
        for d in tj.shape[1:]:
            n_approx *= d
        _mkl_thread_hint(m_approx, n_approx)
    return _adjacent_gate_split_cxx(*args)


def _debug_adjacent_gate_split():
    """Debug helper - returns info about the wrapper state."""
    return {
        "cxx_func": _adjacent_gate_split_cxx is not None,
        "USE": os.environ.get("QUIMB_USE_TENSOR_CXX"),
        "ADJ": os.environ.get("QUIMB_USE_TENSOR_CXX_ADJ_GATE_SPLIT"),
        "MAX_WORK": int(os.environ.get("QUIMB_TENSOR_CXX_MAX_WORK", "0")),
    }


def run_mps_all_gates(*args):
    if (
        _run_mps_all_gates_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_RUN_MPS_ALL") != "1"
    ):
        return None
    return _run_mps_all_gates_cxx(*args)


def long_range_gate_split(*args):
    if (
        _long_range_gate_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_LONG_RANGE_GATE") != "1"
    ):
        return None
    return _long_range_gate_split_cxx(*args)


def long_range_gate_split_forward(*args):
    if (
        _long_range_gate_split_forward_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_LONG_RANGE_GATE_FORWARD") != "1"
    ):
        return None
    return _long_range_gate_split_forward_cxx(*args)


def matrix_svd_split(*args):
    if os.environ.get("QUIMB_USE_HEURISTIC_BLAS") == "1":
        # Set MKL threads based on matrix size, then let C++ ext do the work
        if len(args) >= 1 and hasattr(args[0], 'shape'):
            m, n = args[0].shape
            _mkl_thread_hint(m, n)
    if (
        _matrix_svd_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_MATRIX_SPLIT") != "1"
    ):
        return None
    return _matrix_svd_split_cxx(*args)


def batch_adjacent_gate_split(
    ti_list, tj_list, gate_list,
    ti_axes_list, tj_axes_list, gate_perms_list,
    left_targets_list, right_targets_list,
    absorb_list,
    cutoff, cutoff_mode, max_bond, renorm,
    num_threads=0,
):
    """Apply N independent adjacent gate splits in parallel via OpenMP.

    All lists must have the same length N. Each element corresponds to
    one independent gate operation on non-overlapping qubit pairs.

    Returns list of (left_array, right_array) or None if unavailable.
    """
    if (
        _batch_gate_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_BATCH") != "1"
    ):
        return None
    n = len(ti_list)
    if n == 0:
        return []

    if num_threads <= 0:
        # Auto-detect: min(N, physical cores)
        try:
            num_threads = min(n, len(os.sched_getaffinity(0)) // 2)
        except AttributeError:
            num_threads = min(n, (os.cpu_count() or 1) // 2)
    num_threads = max(1, num_threads)

    try:
        return _batch_gate_split_cxx(
            ti_list, tj_list, gate_list,
            ti_axes_list, tj_axes_list, gate_perms_list,
            left_targets_list, right_targets_list,
            absorb_list,
            cutoff, cutoff_mode, max_bond, renorm,
            num_threads,
        )
    except Exception:
        return None


def run_mps_gates(tensor_chain, gate_matrices, gate_sites,
                  absorb, cutoff, cutoff_mode, max_bond, renorm,
                  gate_types=None):
    """Process all adjacent MPS gates in C++.

    Args:
        tensor_chain: list of numpy arrays (MPS tensors in standard layout)
        gate_matrices: list of gate numpy arrays (do_l, do_r, di, dj)
        gate_sites: list of (i, j) pairs (adjacent sites)
        absorb, cutoff, cutoff_mode, max_bond, renorm: SVD params
        gate_types: optional list of ints; type=3 means adjacent SWAP
            (skips gate matrix contraction, directly swaps physical indices)

    Returns:
        list of updated numpy arrays, or None if unavailable.
    """
    if (
        _run_mps_gates_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_RUN_MPS") != "1"
    ):
        return None
    try:
        return _run_mps_gates_cxx(
            tensor_chain, gate_matrices, gate_sites,
            absorb, cutoff, cutoff_mode, max_bond, renorm,
            gate_types if gate_types is not None else [],
        )
    except Exception:
        return None


def run_single_long_range_gate(
    tensor_chain, gate_matrix, i, j,
    absorb_gate,
    cutoff, cutoff_mode, max_bond, renorm,
):
    """Process one non-adjacent gate via C++ with per-swap QR canonicalization.

    Args:
        tensor_chain: list of numpy arrays (MPS tensors in standard layout)
        gate_matrix: numpy array (2,2,2,2) gate matrix
        i, j: gate sites (i < j, non-adjacent)
        absorb_gate: absorb direction for gate step
        cutoff, cutoff_mode, max_bond, renorm: SVD params

    Returns:
        updated_chain or None if unavailable.
    """
    if (
        _run_single_lr_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_LONG_RANGE") != "1"
    ):
        return None
    try:
        return _run_single_lr_cxx(
            tensor_chain, gate_matrix, i, j,
            absorb_gate,
            cutoff, cutoff_mode, max_bond, renorm,
        )
    except Exception:
        return None


def run_mps_left_canonicalize(tensor_chain, start, stop, normalize):
    """Left canonicalize MPS chain in C++."""
    if (
        _run_mps_left_canonicalize_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_CANON") != "1"
    ):
        return None
    try:
        return _run_mps_left_canonicalize_cxx(tensor_chain, start, stop, normalize)
    except Exception:
        return None


def run_mps_right_canonicalize(tensor_chain, start, stop, normalize):
    """Right canonicalize MPS chain in C++."""
    if (
        _run_mps_right_canonicalize_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_CANON") != "1"
    ):
        return None
    try:
        return _run_mps_right_canonicalize_cxx(tensor_chain, start, stop, normalize)
    except Exception:
        return None


def run_mps_shift_orthogonality_center(tensor_chain, current, new_center):
    """Shift MPS orthogonality center in C++."""
    if (
        _run_mps_shift_orthogonality_center_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_CANON") != "1"
    ):
        return None
    try:
        return _run_mps_shift_orthogonality_center_cxx(
            tensor_chain, current, new_center
        )
    except Exception:
        return None


def get_run_mps_all_gates_timing():
    """Return timing statistics for run_mps_all_gates C++ path.

    Returns a dict with accumulated and last-call timing data, or None
    if the C++ extension is unavailable.
    """
    if _get_run_mps_all_gates_timing_cxx is None:
        return None
    try:
        return _get_run_mps_all_gates_timing_cxx()
    except Exception:
        return None
