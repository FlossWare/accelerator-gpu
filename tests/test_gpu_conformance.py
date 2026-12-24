#!/usr/bin/env python3
"""Conformance suite for the Intel GPU backend (issue #29).

Runs the shared backend-conformance mixin against
:class:`~accelerator_gpu.OpenVinoGpuBackend` with a stub pipeline -- no
OpenVINO, no GPU, no hardware required (CI-safe).

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# The accelerator contracts package: installed via pyproject dependency in
# CI; on the laptop, PYTHONPATH may point at a source checkout.
try:
    from accelerator.testing import BackendConformanceMixin
except ImportError:  # pragma: no cover - laptop/source-checkout path
    sys.path.insert(0, os.environ.get(
        'ACCELERATOR_SRC',
        str(pathlib.Path.home()
            / 'Development/github/FlossWare/accelerator')))
    from accelerator.testing import BackendConformanceMixin

from accelerator import ErrorKind, ExecutionError, FinishReason, \
    InferenceRequest
from accelerator_gpu import GpuConfig, OpenVinoGpuBackend, is_multimodal


class StubTokenizer:
    def encode(self, text: str):
        tokens = text.split()
        return types.SimpleNamespace(
            input_ids=types.SimpleNamespace(data=tokens, size=len(tokens)))


class StubPipeline:
    """Stand-in for genai.LLMPipeline / VLMPipeline on GPU."""

    def __init__(self, text: str = 'stub gpu output', vlm: bool = False):
        self.text = text
        self.vlm = vlm
        self.calls = []

    def generate(self, prompt, max_new_tokens, do_sample=False):
        self.calls.append(dict(prompt=prompt, max_new_tokens=max_new_tokens,
                               do_sample=do_sample))
        if self.vlm:
            # VLMDecodedResults shape: .texts list.
            return types.SimpleNamespace(texts=[self.text])
        return self.text

    def get_tokenizer(self):
        return StubTokenizer()


def make_backend(**backend_kwargs) -> OpenVinoGpuBackend:
    """Fresh stub-backed GPU backend."""
    defaults = dict(
        model_name='qwen3-8b-int4',
        pipeline_factory=lambda props: StubPipeline(),
        token_counter=lambda text: len(text.split()),
    )
    defaults.update(backend_kwargs)
    return OpenVinoGpuBackend(**defaults)


def req(**overrides) -> InferenceRequest:
    base = dict(request_id='r1', model='qwen3-8b-int4',
                prompt='hello world', max_new_tokens=8)
    base.update(overrides)
    return InferenceRequest(**base)


class GpuBackendConformance(BackendConformanceMixin, unittest.TestCase):
    """The shared contract suite against the stubbed GPU backend."""

    def make_backend(self) -> OpenVinoGpuBackend:
        return make_backend()

    def make_valid_request(self, backend, **overrides) -> InferenceRequest:
        return req(**overrides)

    # -- GPU-specific contract behaviour ---------------------------------------

    def test_no_kv_window_unlike_npu(self):
        caps = make_backend().capabilities()
        self.assertIsNone(caps.extra['kv_capacity'])

    def test_f32_mode_sends_both_required_hints(self):
        """INFERENCE_PRECISION_HINT alone hits a Paged-Attention block-size
        error on this build; both hints must reach the pipeline."""
        seen = {}
        backend = make_backend(
            config=GpuConfig(f32=True),
            pipeline_factory=lambda props: (seen.update(props),
                                            StubPipeline())[1])
        backend.execute(req())
        self.assertEqual(seen, {'INFERENCE_PRECISION_HINT': 'f32',
                                'KV_CACHE_PRECISION': 'f32'})

    def test_default_mode_sends_no_hints(self):
        seen = {}
        backend = make_backend(
            pipeline_factory=lambda props: (seen.update(props),
                                            StubPipeline())[1])
        backend.execute(req())
        self.assertEqual(seen, {})

    def test_result_reports_gpu_execution(self):
        result = make_backend().execute(req())
        self.assertEqual(result.backend, 'openvino-gpu')
        self.assertEqual(result.device, 'GPU')
        self.assertFalse(result.fallback_used)

    def test_max_new_tokens_bound_refused_at_admission(self):
        backend = make_backend(config=GpuConfig(max_new_tokens_max=128))
        with self.assertRaises(ExecutionError) as ctx:
            backend.supports(req(max_new_tokens=129))
        self.assertEqual(ctx.exception.kind, ErrorKind.INVALID_REQUEST)

    def test_device_demand_mismatch_returns_false(self):
        self.assertFalse(make_backend().supports(
            req(metadata={'device': 'NPU'})))

    def test_vlm_results_are_unwrapped_to_plain_text(self):
        stub = StubPipeline(vlm=True)
        backend = make_backend(pipeline_factory=lambda props: stub)
        result = backend.execute(req())
        self.assertEqual(result.text, 'stub gpu output')

    def test_finish_reason_max_tokens_is_truthful(self):
        stub = StubPipeline(text='a b c d e f g h')     # 8 tokens == max
        backend = make_backend(pipeline_factory=lambda props: stub)
        self.assertIs(backend.execute(req(max_new_tokens=8)).finish_reason,
                      FinishReason.MAX_TOKENS)


class MultimodalDetectionTests(unittest.TestCase):
    def _model_dir(self, config: dict | None, raw: str | None = None):
        d = tempfile.mkdtemp(prefix='gpu-model-')
        if raw is not None:
            (pathlib.Path(d) / 'config.json').write_text(raw)
        elif config is not None:
            (pathlib.Path(d) / 'config.json').write_text(
                __import__('json').dumps(config))
        return d

    def test_image_token_id_means_multimodal(self):
        d = self._model_dir({'image_token_id': 42})
        self.assertTrue(is_multimodal(d))

    def test_conditional_generation_architecture_means_multimodal(self):
        d = self._model_dir({'architectures': ['Qwen3VLForConditionalGeneration']})
        self.assertTrue(is_multimodal(d))

    def test_plain_llm_config_is_not_multimodal(self):
        d = self._model_dir({'architectures': ['Qwen3ForCausalLM']})
        self.assertFalse(is_multimodal(d))

    def test_unreadable_config_defaults_to_plain_llm(self):
        d = self._model_dir(None, raw='{not json')
        self.assertFalse(is_multimodal(d))

    def test_missing_config_defaults_to_plain_llm(self):
        self.assertFalse(is_multimodal(tempfile.mkdtemp()))

    def test_capabilities_report_multimodal_flag(self):
        d = self._model_dir({'image_token_id': 42})
        caps = OpenVinoGpuBackend(model_dir=d,
                                  pipeline_factory=lambda p: StubPipeline(),
                                  token_counter=lambda t: len(t.split())
                                  ).capabilities()
        self.assertTrue(caps.extra['multimodal'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
