#!/usr/bin/env python3
from pathlib import Path
import os
import sysconfig

from setuptools import Extension, setup
import numpy
import pybind11


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "quimb/tensor/_ext/tensor_cxx.cpp"
SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])

# _tensor_cxx also owns the MPIMPS MPI helper API.  Build with the MPI C++
# wrapper so mpi.h and libmpi are resolved consistently with mpirun.
if os.environ.get("QUIMB_TENSOR_CXX_WITH_MPI", "1") != "0":
    mpicxx = os.environ.get("MPICXX", "/usr/mpi/gcc/openmpi-4.1.9a1/bin/mpicxx")
    if Path(mpicxx).exists():
        os.environ.setdefault("CXX", mpicxx)
        os.environ.setdefault("CC", mpicxx)
    else:
        print(f"WARNING: MPICXX not found at {mpicxx}; falling back to default compiler")


def _find_openblas():
    patterns = (
        "scipy.libs/libscipy_openblas-*.so",
        "numpy.libs/libscipy_openblas64_*.so",
        "numpy.libs/libscipy_openblas*.so",
    )
    for pattern in patterns:
        matches = sorted(SITE_PACKAGES.glob(pattern))
        if matches:
            return matches[0]
    raise RuntimeError("Could not locate scipy-openblas shared library.")


# ---- Backend selection: MKL or OpenBLAS ----
# Set environment variable BLAS_BACKEND=mkl to use Intel MKL.
# Requires MKL to be available on the system (detected via MKL_ROOT
# or common spack/conda paths).
def _find_mkl():
    """Try to find MKL installation."""
    # Check MKL_ROOT env var first
    mkl_root = os.environ.get("MKL_ROOT")
    if mkl_root:
        mkl_root = Path(mkl_root)
        rt = mkl_root / "lib" / "libmkl_rt.so"
        inc = mkl_root / "include" / "mkl.h"
        if rt.exists() and inc.exists():
            return rt, inc.parent

    # Check common spack paths
    import glob
    for pattern in [
        "/home/*/spack/opt/spack/linux-*/intel-oneapi-mkl-*/mkl/*/lib/libmkl_rt.so",
    ]:
        matches = sorted(glob.glob(pattern))
        for mkl_rt in matches:
            mkl_rt = Path(mkl_rt)
            mkl_inc = mkl_rt.parent.parent / "include"
            if mkl_inc.joinpath("mkl.h").exists():
                return mkl_rt, mkl_inc

    return None, None


BLAS_BACKEND = os.environ.get("BLAS_BACKEND", "openblas").lower()

if BLAS_BACKEND == "mkl":
    mkl_lib, mkl_inc = _find_mkl()
    if mkl_lib is None:
        print("WARNING: BLAS_BACKEND=mkl but MKL not found, falling back to OpenBLAS")
        BLAS_BACKEND = "openblas"
    else:
        print(f"Using MKL: lib={mkl_lib}, include={mkl_inc}")

if BLAS_BACKEND == "mkl":
    define_macros = [("USE_MKL", None)]
    include_dirs = [pybind11.get_include(), numpy.get_include(), str(mkl_inc)]
    extra_compile_args = ["-O3", "-std=c++17", "-fopenmp"]
    extra_link_args = [str(mkl_lib), "-fopenmp"]
else:
    OPENBLAS_LIB = _find_openblas()
    define_macros = []
    include_dirs = [pybind11.get_include(), numpy.get_include()]
    extra_compile_args = ["-O3", "-std=c++17", "-fopenmp"]
    extra_link_args = [str(OPENBLAS_LIB), "-fopenmp"]

print(f"BLAS backend: {BLAS_BACKEND}")
print(f"  define_macros: {define_macros}")
print(f"  extra_link_args: {extra_link_args}")

ext_modules = [
    Extension(
        "quimb.tensor._tensor_cxx",
        [str(SRC)],
        include_dirs=include_dirs,
        language="c++",
        define_macros=define_macros,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(
    name="quimb_tensor_cxx",
    packages=[],
    py_modules=[],
    ext_modules=ext_modules,
    script_args=["build_ext", "--inplace"],
)
