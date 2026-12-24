# accelerator-gpu

Intel GPU (Arc iGPU) execution backend for the FlossWare accelerator
contracts: OpenVINO GenAI on the integrated GPU, behind the
[vendor-neutral contract layer](https://github.com/FlossWare/accelerator).

Design issue: [thinkpad-p1-gen8 #29](https://github.com/FlossWare/thinkpad-p1-gen8/issues/29).
Machine-specific configuration and validation for the ThinkPad P1 Gen 8
stay in [thinkpad-p1-gen8](https://github.com/FlossWare/thinkpad-p1-gen8);
this repo carries no ThinkPad-only assumptions.

## What it enforces

- **No KV window on the plain stateful path** — capacity is unbounded
  (the NPUW properties are rejected by the GPU plugin), and the backend
  says so (`capabilities().extra['kv_capacity'] is None`) instead of
  pretending to the NPU's window semantics.
- **f32 exactness needs BOTH hints on this build**
  (`INFERENCE_PRECISION_HINT='f32'` + `KV_CACHE_PRECISION='f32'`) —
  the first alone hits a Paged-Attention block-size error.  The backend
  always sends them together, never silently alone.
- **Multimodal exports go through VLMPipeline**, detected by
  `image_token_id` / `ForConditionalGeneration` in the model config;
  unreadable configs default to the plain LLM path so real errors
  surface.  `is_multimodal` is exported for callers.
- **Discovery ≠ readiness ≠ execution** — `GpuDeviceProvider` reports
  DRM presence and i915 binding as separate facts; the honest limitation
  is documented: the OpenVINO GPU plugin load is the authoritative
  readiness probe and happens at execute time.
- **No silent fallback** — an unavailable GPU raises
  `DEVICE_UNAVAILABLE`; a GPU request never runs on NPU or CPU.
- **Truthful results** — tokenizer-true token counts; finish reason
  inferred conservatively from counts (`MAX_TOKENS` at the request
  limit, else `END_TURN`).

## Layout

```
accelerator_gpu/
  backend.py       OpenVinoGpuBackend (f32 hints, VLM detection,
                   pipeline_factory/token_counter injection points)
  devices.py       GpuDeviceProvider (DRM discovery vs readiness)
tests/
  test_gpu_conformance.py   shared backend conformance suite vs stub
                            pipeline + f32/VLM specifics
  test_devices.py           device provider vs fixture sysfs trees
rpm/                        flossware-ollama-vulkan RPM/DEB packaging
  SPECS/ SOURCES/           spec + unit/drop-ins (Vulkan enablement)
  OLLAMA_VERSION            single source of truth for the tracked release
  README.md                 install instructions + channel documentation
.github/workflows/
  rpms.yml                  build + smoke + publish (GitHub Pages primary,
                            packagecloud best-effort)
  upstream-check.yml        daily ollama release tracker -> auto-rebuild
```

## Packages — the live dnf/apt channel

`flossware-ollama-vulkan` (upstream ollama with the Vulkan backend —
CPU+Vulkan runners only, CUDA trees dropped) is built and published from
this repo for Fedora 44, Debian trixie, and Ubuntu noble. The primary
channel is GitHub Pages (`flossware.github.io/accelerator-gpu/repo/...`);
packagecloud.io mirrors it best-effort. A daily `upstream-check` cron
tracks new ollama releases and rebuilds automatically after a 3-day
stability wait.

Install and full pipeline documentation:
[rpm/README.md](rpm/README.md). Packages are currently **unsigned**
(`gpgcheck=0` / `[trusted=yes]`) — signing is tracked in
[thinkpad-p1-gen8 #22](https://github.com/FlossWare/thinkpad-p1-gen8/issues/22).

## Testing

CI runs everything stub-based — no OpenVINO, no GPU:

```
python3 -m pip install pytest git+https://github.com/FlossWare/accelerator.git
python3 -m pytest tests/ -v
```

On a machine with the Arc iGPU, hardware runs additionally require the
OpenVINO 2026.5 + GenAI stack — see the
[thinkpad environment doc](https://github.com/FlossWare/thinkpad-p1-gen8/blob/main/docs/environment.md).

## Status

- [x] `OpenVinoGpuBackend` implementing the accelerator contracts
- [x] f32 exactness (both hints) and multimodal (VLM) handling
- [x] `GpuDeviceProvider` discovery/readiness with reasons
- [x] Shared conformance suite passing against a stub pipeline
- [x] `flossware-ollama-vulkan` RPM/DEB packaging + daily upstream
      tracker moved from thinkpad-p1-gen8 (full history); this repo now
      owns the live dnf/apt channel
- [ ] Ollama/Vulkan backend (joins with the adapter migration, #28)
- [ ] Package + repository signing (#22)
- [ ] Hardware-gated execution tests on the P1 Gen 8 (run on the machine)

## License

[MIT](LICENSE) — FlossWare.
