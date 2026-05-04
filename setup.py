from setuptools import setup
from Cython.Build import cythonize
import numpy
import scipy

setup(
    ext_modules=cythonize("lapack_wrapper.pyx"),
    include_dirs=[numpy.get_include()]
)