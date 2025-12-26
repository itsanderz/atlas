"""
Atlas Worker Setup
"""

from setuptools import setup, find_packages

setup(
    name="atlas-worker",
    version="0.1.0",
    description="Python backend for Atlas VS Code extension",
    author="Atlas Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "mlflow>=2.9.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "numpy>=1.24.0",
    ],
    entry_points={
        "console_scripts": [
            "atlas-worker=atlas_worker.main:main",
        ],
    },
)
