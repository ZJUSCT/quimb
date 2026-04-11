"""Optional C++ helpers for tensor hot paths."""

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
except ImportError:  # pragma: no cover - optional extension
    _axis_map_cxx = None
    _adjacent_gate_split_cxx = None
    _adjacent_swap_split_cxx = None
    _long_range_gate_split_cxx = None
    _long_range_gate_split_forward_cxx = None
    _matrix_svd_split_cxx = None


def axis_map(source, target):
    if _axis_map_cxx is None or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1":
        return _axis_map_py(source, target)
    return _axis_map_cxx(tuple(source), tuple(target))


def adjacent_swap_split(*args):
    if (
        _adjacent_swap_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
    ):
        return None
    max_work = int(os.environ.get("QUIMB_TENSOR_CXX_MAX_WORK", "0"))
    if max_work <= 0:
        return None
    if _adjacent_swap_split_work(args[0], args[1]) > max_work:
        return None
    return _adjacent_swap_split_cxx(*args)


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
    return _adjacent_gate_split_cxx(*args)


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
    if (
        _matrix_svd_split_cxx is None
        or os.environ.get("QUIMB_USE_TENSOR_CXX") != "1"
        or os.environ.get("QUIMB_USE_TENSOR_CXX_MATRIX_SPLIT") != "1"
    ):
        return None
    return _matrix_svd_split_cxx(*args)
