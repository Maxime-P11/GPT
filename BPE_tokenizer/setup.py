from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "create_vocab_BPE",
        ["BPE_tokenizer/create_vocab_BPE.cpp"],
        cxx_std=20,
    ),
]

setup(
    name="create_vocab_BPE",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
