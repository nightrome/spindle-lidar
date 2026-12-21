# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.
"""
The build of the compiled core of spindle-fast (spindle_lidar/fast_core.c). Everything else is in pyproject.toml.
The core is a plain C library without the Python C API, which fast.py loads with ctypes, so one build serves every
Python version (the limited API tag abi3). Without a C compiler the package installs without it, and only spindle-fast
is missing (fast.available()). A release sets SPINDLE_REQUIRE_FAST=1, so that a failed build stops it.
"""
import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

EXPORTS = ['sf_encode', 'sf_decode', 'sf_count']

if sys.platform == 'win32':
    COMPILE, LINK = ['/O2', '/fp:precise', '/openmp'], []
elif sys.platform == 'darwin':
    # Apple clang has no OpenMP: one thread.
    COMPILE, LINK = ['-O3', '-ffp-contract=off', '-fno-math-errno', '-fno-trapping-math'], []
else:
    COMPILE = ['-O3', '-ffp-contract=off', '-fno-math-errno', '-fno-trapping-math', '-fopenmp']
    LINK = ['-fopenmp']


class BuildCore(build_ext):
    """ build_ext for a library without a Python module: it exports the functions of the core, not PyInit. """

    def get_export_symbols(self, ext):
        return ext.export_symbols

    def run(self):
        try:
            super().run()
        except Exception as e:  # noqa: BLE001  (no compiler: the package without spindle-fast)
            if os.environ.get('SPINDLE_REQUIRE_FAST'):     # The wheels of a release must have the core.
                raise
            print('spindle-lidar: the core of spindle-fast was not built ({}); spindle-fast is not available'.format(e))


setup(
    ext_modules=[Extension('spindle_lidar._fast_core', ['spindle_lidar/fast_core.c'], extra_compile_args=COMPILE,
                           extra_link_args=LINK, export_symbols=EXPORTS, py_limited_api=True,
                           libraries=[] if sys.platform == 'win32' else ['m'])],
    cmdclass={'build_ext': BuildCore},
    options={'bdist_wheel': {'py_limited_api': 'cp310'}},
)
