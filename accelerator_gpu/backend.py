"""Intel GPU (Arc iGPU) inference backend for the FlossWare accelerator
contracts (thinkpad-p1-gen8 issue #29).

Executes OpenVINO GenAI on the integrated GPU.  Measured behaviour carried
over from the ThinkPad P1 Gen 8 project:

* **The plain stateful path has NO KV window** -- capacity is unbounded
  and the NPU-style mpl/capacity request checks do not apply (the NPUW
  properties are *rejected* by the GPU plugin).
* **f32 exactness mode needs BOTH hints on this build:**
  ``INFERENCE_PRECISION_HINT='f32'`` alone hits a Paged-Attention
  block-size error; ``KV_CACHE_PRECISION='f32'`` is required with it
  (see the thinkpad correctness doc / roadmap M2).  f32 is untested on
  the VLM path and stays off there.
* **Multimodal exports (Qwen3.6-35B-A3B, Qwen3-VL, ...) need
  VLMPipeline** -- ``LLMPipeline`` cannot load their graphs at all
  ("Port for tensor name input_ids was not found").  Detection is by
  config: an ``image_token_id`` or a ``ForConditionalGeneration``
  architecture.  Unreadable configs default to the plain LLM path so the
  error surfaces exactly as it did before.

Ollama/Vulkan execution is tracked for a follow-up: this backend is the
OpenVINO GPU path (issue #29); the Ollama backend joins the accelerator
family with the adapter migration (#28).

Contract obligations (accelerator docs/contracts.md): truthful results,
no silent fallback, failure isolation.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

from accelerator import (BackendCapabilities, ErrorKind, ExecutionError,
                         FinishReason, InferenceBackend, InferenceRequest,
                         InferenceResult, UnsupportedModelError)


@dataclass(frozen=True)
class GpuConfig:
    """GPU pipeline configuration."""

    f32: bool = False                 # exactness mode (both hints, see above)
    max_new_tokens_max: int = 256


def load_gpu_pipeline(model_dir: str, f32: bool = False,
                      multimodal: bool | None = None):
    """Create the real OpenVINO GenAI GPU pipeline (lazy runtime import).

    Module-level single source of truth for pipeline construction: the
    backend class and serving stacks that pre-build pipelines share this
    one path.  Multimodal exports (detected via ``config.json`` unless
    given) go through VLMPipeline; f32 exactness hints are untested on the
    VLM path and stay off there.
    """
    import openvino_genai as genai   # lazy: hardware + big import
    if multimodal is None:
        multimodal = is_multimodal(model_dir)
    if multimodal:
        return genai.VLMPipeline(model_dir, device='GPU')
    props = {}
    if f32:
        # BOTH hints are required on this build -- INFERENCE_PRECISION_HINT
        # alone hits a Paged-Attention block-size error (roadmap M2).
        props = {'INFERENCE_PRECISION_HINT': 'f32',
                 'KV_CACHE_PRECISION': 'f32'}
    return genai.LLMPipeline(model_dir, device='GPU', **props)


def is_multimodal(model_dir: str) -> bool:
    """True when the IR is a vision-language export (needs VLMPipeline)."""
    try:
        with open(os.path.join(model_dir, 'config.json')) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    if 'image_token_id' in config:
        return True
    architectures = config.get('architectures') or []
    return any(isinstance(a, str) and a.endswith('ForConditionalGeneration')
               for a in architectures)


class OpenVinoGpuBackend(InferenceBackend):
    """OpenVINO GenAI execution on the Arc iGPU behind the contracts.

    ``pipeline_factory`` and ``token_counter`` are injection points for
    the stub-based conformance tests; production callers omit them and the
    real ``openvino_genai`` pipeline is created lazily on first execute.
    ``device_ready`` / ``fail_on_prompt`` are behaviour knobs for the
    conformance suite.
    """

    name = 'openvino-gpu'

    def __init__(self, model_dir: str | None = None,
                 model_name: str | None = None,
                 config: GpuConfig | None = None,
                 *, pipeline_factory=None, token_counter=None):
        self._model_dir = model_dir or self._default_model_dir()
        self._model_name = model_name or os.path.basename(
            os.path.normpath(self._model_dir))
        self.config = config or GpuConfig()
        self._pipeline_factory = pipeline_factory
        self._token_counter = token_counter
        self._pipeline = None
        self._tokenizer = None
        self.device_ready = True
        self.fail_on_prompt: str | None = None
        self.execution_count = 0
        self.failure_count = 0

    @staticmethod
    def _default_model_dir() -> str:
        ai_root = os.environ.get('FLOSSWARE_AI_ROOT',
                                 os.path.expanduser('~/AI'))
        return os.environ.get('NPU_MODEL_DIR',
                              f'{ai_root}/models/openvino/qwen3-0.6b-int4')

    # -- InferenceBackend -----------------------------------------------------

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend=self.name,
            models=frozenset({self._model_name}),
            devices=frozenset({'GPU'}),
            max_new_tokens_min=1,
            max_new_tokens_max=self.config.max_new_tokens_max,
            supports_streaming=False,
            supports_cancellation=False,   # GenAI generate() is uninterruptible
            max_concurrency=1,
            # The plain stateful path has no KV window (unlike NPUW).
            extra={'kv_capacity': None, 'f32': self.config.f32,
                   'multimodal': is_multimodal(self._model_dir)},
        )

    def supports(self, request: InferenceRequest) -> bool:
        caps = self.capabilities()
        if request.model not in caps.models:
            return False
        requested_device = request.metadata.get('device')
        if requested_device is not None and requested_device != 'GPU':
            return False
        if request.max_new_tokens > self.config.max_new_tokens_max:
            raise ExecutionError(
                ErrorKind.INVALID_REQUEST,
                f'max_new_tokens {request.max_new_tokens} exceeds '
                f'{self.config.max_new_tokens_max}')
        return True

    def execute(self, request: InferenceRequest) -> InferenceResult:
        caps = self.capabilities()
        if request.model not in caps.models:
            raise UnsupportedModelError(request.model, self.name)
        if not self.device_ready:
            # No silent fallback: a GPU request never runs on NPU/CPU.
            raise ExecutionError(ErrorKind.DEVICE_UNAVAILABLE,
                                 'GPU is not ready')
        t0 = time.monotonic()
        pipe = self._get_pipeline()
        self.execution_count += 1
        try:
            if (self.fail_on_prompt is not None
                    and self.fail_on_prompt in request.prompt):
                self.failure_count += 1
                raise ExecutionError(ErrorKind.BACKEND_FAILURE,
                                     f'failure injected for prompt '
                                     f'{request.prompt!r}')
            out = pipe.generate(request.prompt,
                                max_new_tokens=request.max_new_tokens,
                                do_sample=False)
            # VLMPipeline returns VLMDecodedResults, not a plain string.
            text = out.texts[0] if getattr(out, 'texts', None) else out
        except ExecutionError:
            raise
        except Exception as e:  # noqa: BLE001 - isolation, next request lives
            self.failure_count += 1
            raise ExecutionError(ErrorKind.BACKEND_FAILURE,
                                 f'{type(e).__name__}: {e}') from e
        return self._build_result(request, text, t0)

    # -- internals -------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        if self._token_counter is not None:
            return self._token_counter(text)
        tokenizer = self._get_tokenizer()
        data = tokenizer.encode(text).input_ids.data
        size = getattr(data, 'size', None)
        return int(size) if size is not None else len(data)

    def _get_pipeline(self):
        if self._pipeline is None:
            if self._pipeline_factory is not None:
                self._pipeline = self._pipeline_factory(self._gpu_props())
            else:
                self._pipeline = self._load_real_pipeline()
        return self._pipeline

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = self._get_pipeline().get_tokenizer()
        return self._tokenizer

    def warm_up(self) -> None:
        """Load the pipeline and tokenizer eagerly.

        Serving stacks call this at startup so a bad model directory or
        broken runtime fails fast (and startup time is measurable) instead
        of surfacing on the first request.
        """
        self._get_pipeline()
        self._get_tokenizer()

    def _gpu_props(self) -> dict:
        # Exactness mode: BOTH hints are required on this build --
        # INFERENCE_PRECISION_HINT alone hits a Paged-Attention block-size
        # error (thinkpad correctness doc / roadmap M2).
        if self.config.f32:
            return {'INFERENCE_PRECISION_HINT': 'f32',
                    'KV_CACHE_PRECISION': 'f32'}
        return {}

    def _load_real_pipeline(self):
        return load_gpu_pipeline(self._model_dir, f32=self.config.f32)

    def _build_result(self, request: InferenceRequest, text: str,
                      t0: float) -> InferenceResult:
        prompt_tokens = self.count_tokens(request.prompt)
        generated_tokens = self.count_tokens(text)
        # GenAI's generate() returns text only; termination is inferred
        # conservatively from counts, never guessed.
        if generated_tokens >= request.max_new_tokens:
            finish = FinishReason.MAX_TOKENS
        else:
            finish = FinishReason.END_TURN
        return InferenceResult(
            request_id=request.request_id,
            text=text,
            generated_tokens=generated_tokens,
            finish_reason=finish,
            backend=self.name,
            device='GPU',
            prompt_tokens=prompt_tokens,
            execution_s=round(time.monotonic() - t0, 6),
            details={'f32': self.config.f32},
        )
