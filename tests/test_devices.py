#!/usr/bin/env python3
"""GpuDeviceProvider tests against fixture sysfs trees -- no hardware.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import DeviceKind
from accelerator_gpu import GpuDeviceProvider


def make_drm(cards: dict) -> str:
    """Build a fake /sys/class/drm tree.

    ``cards`` maps card name -> {'vendor': '0x8086', 'driver': 'i915'}
    (driver=None leaves the driver link absent; renderD* style entries
    end with a digit-suffix and are ignored as non-card entries).
    """
    root = tempfile.mkdtemp(prefix='gpu-drm-')
    for card, attrs in cards.items():
        d = pathlib.Path(root) / card
        (d / 'device').mkdir(parents=True)
        for key, value in attrs.items():
            if key == 'driver' and value is not None:
                (d / 'device' / 'driver').symlink_to(
                    f'/sys/bus/pci/drivers/{value}')
            elif key != 'driver':
                (d / 'device' / key).write_text(value + '\n')
    return root


class GpuDeviceProviderTests(unittest.TestCase):
    def test_discovered_when_intel_card_present(self):
        drm = make_drm({'card0': {'vendor': '0x8086', 'device': '0xe46b',
                                  'driver': 'i915'}})
        p = GpuDeviceProvider(drm_root=drm)
        info = p.discover()[0]
        self.assertTrue(info.present)
        self.assertEqual(info.pci_id, '8086:e46b')
        self.assertEqual(info.driver, 'i915')

    def test_absent_gpu_reports_not_present(self):
        drm = make_drm({'card0': {'vendor': '0x10de', 'device': '0x0000'}})
        p = GpuDeviceProvider(drm_root=drm)
        info = p.discover()[0]
        self.assertFalse(info.present)
        readiness = p.ready_for(DeviceKind.GPU)
        self.assertFalse(readiness.ready)
        self.assertIn('no Intel DRM device', readiness.reason)

    def test_present_without_driver_is_not_ready(self):
        drm = make_drm({'card0': {'vendor': '0x8086', 'device': '0xe46b'}})
        p = GpuDeviceProvider(drm_root=drm)
        self.assertTrue(p.discover()[0].present)         # discovery fact
        readiness = p.ready_for(DeviceKind.GPU)          # readiness fact
        self.assertFalse(readiness.ready)
        self.assertIn('no driver bound', readiness.reason)

    def test_ready_reports_driver_and_execute_probe_note(self):
        drm = make_drm({'card0': {'vendor': '0x8086', 'device': '0xe46b',
                                  'driver': 'i915'}})
        p = GpuDeviceProvider(drm_root=drm)
        readiness = p.ready_for(DeviceKind.GPU)
        self.assertTrue(readiness.ready)
        self.assertEqual(readiness.details['driver'], 'i915')

    def test_render_nodes_are_not_cards(self):
        drm = make_drm({'renderD128': {'vendor': '0x8086',
                                       'device': '0xe46b'}})
        p = GpuDeviceProvider(drm_root=drm)
        self.assertFalse(p.discover()[0].present)

    def test_missing_drm_root_is_absent_not_crash(self):
        p = GpuDeviceProvider(drm_root='/nonexistent/drm')
        self.assertFalse(p.discover()[0].present)
        self.assertFalse(p.ready_for(DeviceKind.GPU).ready)


if __name__ == '__main__':
    unittest.main(verbosity=2)
