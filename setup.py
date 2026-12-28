"""
Build configuration for xtclib.
"""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

extensions = [
    Extension(
        "xtclib._xtc_core",
        sources=["xtclib/_xtc_core.pyx", "xtclib/xdr_xtc.c"],
        include_dirs=[np.get_include(), "xtclib"],
        language="c",
    ),
]

setup(
    name="xtclib",
    packages=["xtclib"],
    # The generated C only compiles with NumPy versions like the one it was made
    # with, so always make it again instead of reusing a copy from another build
    ext_modules=cythonize(extensions, force=True, compiler_directives={
        "boundscheck": False,
        "wraparound": False,
        "cdivision": True,
    }),
)
