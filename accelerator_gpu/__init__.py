"""FlossWare Intel GPU (Arc iGPU) accelerator backend (accelerator contracts).

Repository: https://github.com/FlossWare/accelerator-gpu
Contracts:  https://github.com/FlossWare/accelerator (docs/contracts.md)
Design:     thinkpad-p1-gen8 issue #29.
"""
from .backend import (GpuConfig, OpenVinoGpuBackend, is_multimodal,
                   load_gpu_pipeline)
from .devices import DEFAULT_DRM_ROOT, EXPECTED_DRIVER, GpuDeviceProvider

__version__ = '0.1.0'

__all__ = ['OpenVinoGpuBackend', 'GpuConfig', 'is_multimodal',
           'GpuDeviceProvider', 'DEFAULT_DRM_ROOT', 'EXPECTED_DRIVER', 'load_gpu_pipeline']
