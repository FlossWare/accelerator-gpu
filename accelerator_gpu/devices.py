"""Intel GPU (Arc iGPU) device discovery and readiness
(thinkpad-p1-gen8 issue #29).

Same three-fact discipline as the NPU provider: discovery (DRM device with
Intel vendor), readiness (i915 driver bound), and execution (only a
completed result's ``executed_on``) are never conflated.

Honest limitation, documented: driver-bound is the *cheap* readiness
signal.  The real runtime probe is the OpenVINO GPU plugin initializing
inside execute(); if that fails, the backend raises DEVICE_UNAVAILABLE
with the runtime's own reason.  Vulkan-loader presence (the Ollama/Vulkan
path) is not probed here yet -- it joins with the Ollama backend (#28).

Paths are injectable so tests run against fixture trees.
"""
from __future__ import annotations

import os

from accelerator import (DeviceInfo, DeviceKind, DeviceProvider,
                         DeviceReadiness)

DEFAULT_DRM_ROOT = '/sys/class/drm'
INTEL_VENDOR = '0x8086'
EXPECTED_DRIVER = 'i915'


class GpuDeviceProvider(DeviceProvider):
    """DRM/sysfs-based Intel iGPU presence + readiness reporting."""

    def __init__(self, drm_root: str = DEFAULT_DRM_ROOT):
        self._drm_root = drm_root

    def discover(self) -> list:
        found = self._find_intel_gpu()
        if found is None:
            return [DeviceInfo(kind=DeviceKind.GPU, present=False)]
        device_dir, card = found
        return [DeviceInfo(kind=DeviceKind.GPU, present=True,
                           pci_id=f'8086:{self._pci_device_id(device_dir)}',
                           driver=self._driver_name(device_dir),
                           details={'card': card})]

    def readiness(self) -> list:
        found = self._find_intel_gpu()
        if found is None:
            return [DeviceReadiness(
                kind=DeviceKind.GPU, ready=False,
                reason=f'no Intel DRM device found under {self._drm_root}')]
        device_dir, _card = found
        driver = self._driver_name(device_dir)
        if driver is None:
            return [DeviceReadiness(
                kind=DeviceKind.GPU, ready=False,
                reason='Intel GPU present but no driver bound '
                       f'(expected {EXPECTED_DRIVER!r})')]
        # Driver bound: cheap readiness.  The OpenVINO GPU plugin load is
        # the authoritative probe and happens at execute time.
        return [DeviceReadiness(
            kind=DeviceKind.GPU, ready=True,
            details={'driver': driver,
                     'note': 'runtime plugin load is probed at execute'})]

    # -- internals -----------------------------------------------------------

    def _find_intel_gpu(self):
        """(device_dir, card name) for the first Intel DRM card, or None."""
        try:
            cards = sorted(e for e in os.listdir(self._drm_root)
                           if e.startswith('card')
                           and not e.endswith('-'))
        except OSError:
            return None
        for card in cards:
            device_dir = os.path.join(self._drm_root, card, 'device')
            if self._read(os.path.join(device_dir, 'vendor')) == INTEL_VENDOR:
                return device_dir, card
        return None

    def _driver_name(self, device_dir: str) -> str | None:
        try:
            return os.path.basename(os.readlink(
                os.path.join(device_dir, 'driver')))
        except OSError:
            return None

    @staticmethod
    def _pci_device_id(device_dir: str) -> str:
        device = GpuDeviceProvider._read(os.path.join(device_dir, 'device'))
        return device.replace('0x', '') if device else 'unknown'

    @staticmethod
    def _read(path: str) -> str:
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return ''
