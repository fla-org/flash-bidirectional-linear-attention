from setuptools import setup, find_namespace_packages

setup(
    name="flash_bla",
    version="0.2",
    author='Haopeng Li',
    packages=find_namespace_packages(include=["flash_bla", "flash_bla.*"]),
)
