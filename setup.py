from setuptools import setup

setup(
    name='HF_H2_mol',
    version='0.1',
    packages=[''],
    url='https://github.com/blackandcold/Hartree-Fock_H2',
    license='MIT',
    author='Johannes Kurz',
    author_email='j.kurz@gmx.at',
    description='Hartree-Fock for H2 molecule',
    python_requires='>=3.14',
    install_requires=[
        'numpy',
        'scipy',
        'matplotlib',
    ],
)
