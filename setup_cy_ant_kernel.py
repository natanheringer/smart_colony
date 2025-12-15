from setuptools import setup
from Cython.Build import cythonize


setup(
    name="cy_ant_kernel",
    ext_modules=cythonize(
        "cy_ant_kernel.pyx",
        compiler_directives={"language_level": "3"},
    ),
    zip_safe=False,
)


