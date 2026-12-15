# NEO Distilled LTX-2.3 on RunPod RTX 4090

## Goal

Build and benchmark a separate LTX-2.3 distilled branch without changing the Hunyuan branch.

## Target configuration

- GPU: NVIDIA GeForce RTX 4090, 24 GB VRAM.
- Model: `Lightricks/LTX-2.3`, `ltx-2.3-22b-distilled-1.1.safetensors`.
- Inference: official `DistilledPipeline`, FP8 cast quantization where supported, with phase-based CPU/GPU offloading.
- System RAM: 64 GB minimum target; 96–128 GB preferred to reduce memory pressure.
- Persistent storage: 200 GB RunPod Network Volume, mounted at `/workspace`.
- Network selection target: at least 1,000 Mbps advertised download where available; measure actual download and upload speed on the allocated Pod.
- First benchmark: 5-second, 480p clip. Do not start with 720p or an upscaler pass.

## Why 200 GB

The official LTX-2.3 distilled 1.1 checkpoint is approximately 46.15 GB. The Gemma text encoder, spatial upscaler, Python environment, Hugging Face cache, temporary files and outputs require additional space. Keep model files and caches on the Network Volume so they survive Pod replacement. Do not download the entire Hugging Face repository.

## Required benchmark report

The run must record:

1. Actual GPU name and VRAM.
2. CPU, system RAM and available disk.
3. Download speed and upload speed (Mbps), plus a real Hugging Face model-download throughput measurement (MiB/s).
4. Exact model filenames, sizes and SHA-256 hashes.
5. Model load time, generation time, peak VRAM and peak system RAM.
6. Output MP4 duration, resolution, frame rate and file size.
7. Estimated GPU cost and storage cost.
8. Whether audio is present and intelligible; do not claim lip-sync unless it is visually checked.

## Safety and cost controls

- Never create a paid Pod until a human explicitly authorizes the maximum spend for that run.
- Reject any GPU offer above the approved hourly ceiling.
- Set a short runtime deadline and always terminate the Pod in a cleanup/finally path.
- Do not delete or recreate an existing Network Volume automatically.
- Do not promise a hard total spend cap unless the orchestration can enforce it, including startup, retries and cleanup.
- Network Volumes incur storage charges while retained. At the published standard rate of $0.07/GB/month under 1 TB, 200 GB is approximately $14/month.
- Keep RunPod API credentials in GitHub Actions secrets; never print them in logs.

## Execution sequence

1. Verify RunPod API credentials and inspect existing Network Volumes; do not mutate existing volumes.
2. Create a dedicated 200 GB Network Volume only after approval, in a region that has RTX 4090 availability.
3. Find a 4090 Pod with adequate RAM and strong advertised network throughput.
4. Run network and disk benchmarks before downloading model files.
5. Download only the required LTX-2.3 distilled 1.1 checkpoint, Gemma text encoder and spatial upscaler to persistent storage.
6. Verify each download and record hashes.
7. Install a pinned, compatible LTX-2 environment and validate CUDA/FP8 support.
8. Generate one five-second 480p test clip.
9. Upload the MP4 and benchmark report to the GitHub Actions run as artifacts; do not commit large model weights or generated media into Git history.
10. Terminate the Pod even if setup, download or inference fails. Keep the Network Volume for a later approved run.

## Known technical risk

A 24 GB RTX 4090 does not hold the full 22B model stack in VRAM. Use the official memory-optimized/offloading path and verify actual peak VRAM and system RAM. If the exact LTX-2.3 pipeline cannot complete reliably on this configuration, stop and report the failure rather than silently switching model versions or claiming success.
