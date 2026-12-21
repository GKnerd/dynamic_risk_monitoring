from glob import glob

from setuptools import find_packages, setup

package_name = 'risk_node'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Georgios Katranis',
    maintainer_email='georg.katranis@gmail.com',
    description='Live CVaR of the separation distance over sampled human futures, and a live plot of it.',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'risk_node = risk_node.node:main',
            'risk_plot = risk_node.plot:main',
        ],
    },
)
