#!/usr/bin/env python3
"""
Setup script for GMV Prediction Model
=====================================

Easy installation and setup script.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="gmv-predictor",
    version="1.0.0",
    author="OpenClaw Assistant",
    author_email="your.email@example.com",
    description="Machine learning model to predict GMV for support campaigns",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/gmv-prediction-model",
    py_modules=["gmv_predictor"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Financial and Insurance Industry",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "api": ["flask>=2.0.0"],
        "dev": ["pytest>=7.0.0", "black>=22.0.0", "flake8>=4.0.0"],
    },
    entry_points={
        "console_scripts": [
            "gmv-predictor=gmv_predictor:main",
        ],
    },
)