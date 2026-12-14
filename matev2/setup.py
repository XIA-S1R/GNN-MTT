import pathlib

from setuptools import find_packages, setup


HERE = pathlib.Path(__file__).absolute().parent

VERSION_NAMESPACE = {}
exec((HERE / 'mate' / 'version.py').read_text(encoding='UTF-8'), VERSION_NAMESPACE)


setup(
    name='mate',
    version=VERSION_NAMESPACE['__version__'],
    description='Batched PyTorch implementation of the Multi-Agent Tracking Environment',
    long_description=(HERE / 'README.md').read_text(encoding='UTF-8'),
    long_description_content_type='text/markdown',
    license=VERSION_NAMESPACE['__license__'],
    author=VERSION_NAMESPACE['__author__'],
    author_email=VERSION_NAMESPACE['__email__'],
    packages=find_packages(include=('mate', 'mate.*')),
    package_data={'mate': ['assets/*.yaml']},
    include_package_data=True,
    install_requires=['PyYAML', 'torch'],
    python_requires='>=3.8',
)
