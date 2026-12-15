# NEO Distilled LTX-2.3 on Vast RTX 4090

## Current phase: read-only market scan

This branch is isolated from the Hunyuan branch. The initial workflow only queries Vast offers. It does not rent, stop, delete, or otherwise mutate any instance.

## Target hardware

- GPU: verified NVIDIA RTX 4090, 24GB VRAM.
- System RAM: at least 64GB; 96GB+ preferred.
- Temporary disk: at least 140GB for model, text encoder, cache, environment and outputs.
- Reliability: at least 0.99.
- Advertised hourly GPU price: at most $0.50 for the initial scan.
- Advertised network is only a hint; actual throughput must be measured on a rented machine before model download.

## Model and memory risk

The planned checkpoint is LTX-2.3 distilled 1.1 (22B parameters; approximately 46GB checkpoint in the current project notes), plus a separate text encoder. A 24GB 4090 cannot hold the complete stack in VRAM. The implementation must use a documented memory-optimized/offload path and prove a real 480p render. Do not silently switch model, quantization or pipeline.

## Cost policy

The user's existing Vast balance is $8.90. Do not add funds. Treat $8.90 as an absolute authorization ceiling, not a target.

Vast billing can include compute, disk/storage and data transfer. The read-only scanner records available cost fields and flags missing rates. Missing bandwidth or storage rates mean the offer is not approved for a paid model download. Advertised network speed does not prove real download throughput.

No persistent volume is to be created for this experiment. Use temporary instance storage only after the complete estimated cost is reviewed. Destroy the instance immediately after the approved test; verify deletion. A hard total cap must not be claimed unless compute, storage, bandwidth, retries and teardown are all bounded.

## Staged execution

1. Run `.github/workflows/vast-ltx-4090-scan.yml` manually. This is read-only.
2. Inspect returned offers and their actual storage/bandwidth pricing fields.
3. Select an offer only after cost fields are understood and the user approves the specific spend.
4. If approved, rent for a short bounded period, verify RTX 4090 with `nvidia-smi`, then measure download/upload and disk speed before downloading weights.
5. Confirm authenticated access and exact model file manifest before transfer.
6. Download only required model components; verify file sizes and SHA-256.
7. Run a 5-second 480p distilled LTX test with the official supported offloading approach.
8. Record startup, download, model-load, generation, VRAM/RAM, transfer and cost metrics.
9. Upload MP4 and report as GitHub Actions artifacts, not Git history.
10. Destroy the Vast instance in a `finally` cleanup path, including failures and timeouts, and verify it is gone.

## Stop conditions

- No matching verified 4090.
- Missing or unclear storage/bandwidth costs.
- System RAM or disk below limits.
- Network benchmark below the approved threshold.
- HF access denied or model manifest differs from expected.
- Model load or generation requires exceeding 24GB VRAM without a verified offload method.
- Spend estimate cannot be kept within the explicitly approved balance.
