"""Isolated CLI bridge for ctq, using only the selected Python's dependencies."""
import gc
import importlib.util
import os
from pathlib import Path
import sys

def load_package(directory):
    # Do not add another Python's site-packages or dll directories to the worker.
    spec=importlib.util.spec_from_file_location('convert_to_quant',Path(directory)/'__init__.py')
    package=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=package
    spec.loader.exec_module(package)
    return package

def main():
    directory=sys.argv.pop(1)
    device=sys.argv.pop(1)
    print('ctq',device.upper(),'pid',os.getpid(),flush=True)
    import torch
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable / CUDA を使用できません')
    package=load_package(directory)
    # ctq collects cycles for each layer. Only freeze objects loaded before the model.
    gc.collect()
    gc.freeze()
    return package.main()

if __name__=='__main__':
    sys.exit(main())
