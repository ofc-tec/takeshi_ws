from setuptools import setup

setup(
    name='takeshi_utils',
    version='0.1.0',
    packages=['takeshi_utils'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/takeshi_utils']),
        ('share/takeshi_utils', ['package.xml', 'README.md']),
    ],
    install_requires=['setuptools'],
)
