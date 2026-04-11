#!/usr/bin/env python3
from pathlib import Path
import sysconfig

from setuptools import Extension, setup
import numpy
import pybind11


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "quimb/tensor/_ext/tensor_cxx.cpp"
SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])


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


OPENBLAS_LIB = _find_openblas()

ext_modules = [
    Extension(
        "quimb.tensor._tensor_cxx",
        [str(SRC)],
        include_dirs=[pybind11.get_include(), numpy.get_include()],
        language="c++",
        extra_compile_args=["-O3", "-std=c++17"],
        extra_link_args=[str(OPENBLAS_LIB)],
    )
]

setup(
    name="quimb_tensor_cxx",
    packages=[],
    py_modules=[],
    ext_modules=ext_modules,
    script_args=["build_ext", "--inplace"],
)
