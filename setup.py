from setuptools import setup, find_packages

setup(
    name="MvAE",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0", "pandas>=2.0", "numpy>=1.24", "scikit-learn>=1.2"
    ],
    author="threewater-dot",
    description="Single-cell data analysis with multi-view autoencoder"
)