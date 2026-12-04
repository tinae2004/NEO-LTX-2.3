#!/usr/bin/env python3
"""Budget-capped Vast.ai runner for the NEO Shona F5-TTS inference test."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

API = "https://console.vast.ai/api/v0"


def run(cmd, *, timeout=60, check=True, **kwargs):
    kwargs.setdefault("text", True)
    kwargs.setdefault("timeout", timeout)
    kwargs.setdefault("check", check)
    return subprocess.run(cmd, **kwargs)


def main():
    key = os.environ["VAST_API_KEY"].strip()
    hf_token = os.environ["HF_TOKEN"].strip()
    dataset = os.environ["HF_DATASET_REPO"].strip()
    filename = os.environ["AUDIO_FILENAME"].strip()
    ref_text = os.environ["REFERENCE_TEXT"].strip()
    target_text = os.environ["TARGET_TEXT"].strip()
    hourly_cap = float(os.environ.get("MAX_HOURLY_USD", "0.20"))
    budget = float(os.environ.get("BUDGET_USD", "0.50"))
    max_hours = float(os.environ.get("MAX_HOURS", "0.50"))
    min_vram_mb = 8192

    if not key or not hf_token or not dataset or not filename:
        raise SystemExit("Missing Vast/HF credentials or private dataset/audio filename.")
    if not ref_text or not target_text:
        raise SystemExit("Reference transcript and target Shona text are required.")
    if not (0 < hourly_cap <= 0.20 and 0 < budget <= 0.50 and 0.25 <= max_hours <= 0.50):
        raise SystemExit("Safety cap: hourly <= $0.20, budget <= $0.50, runtime 0.25-0.50 hours.")
    if hourly_cap * max_hours * 1.25 > budget:
        raise SystemExit("Budget must cover hourly cap x max runtime plus 25% reserve.")

    deadline = time.monotonic() + max_hours * 3600
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    def api(method, path, payload=None, timeout=40):
        response = session.request(method, API + path, json=payload, timeout=timeout)
        if not response.ok:
            raise RuntimeError(f"Vast API {method} {path}: HTTP {response.status_code} {response.text[:400]}")
        return response.json() if response.text.strip() else {}

    instance_id = None
    agent_env = os.environ.copy()
    agent_started = False
    temp = Path(tempfile.mkdtemp(prefix="neo-shona-vast-"))
    try:
        print("Downloading reference audio from the private Hugging Face dataset.", flush=True)
        audio_path = Path(hf_hub_download(
            repo_id=dataset, repo_type="dataset", filename=filename, token=hf_token
        ))
        if not audio_path.is_file() or audio_path.stat().st_size == 0:
            raise RuntimeError("Private reference audio download is missing or empty.")

        agent = run(["ssh-agent", "-s"], capture_output=True)
        for name, value in re.findall(r"(SSH_AUTH_SOCK|SSH_AGENT_PID)=([^;]+);", agent.stdout):
            agent_env[name] = value
        if "SSH_AUTH_SOCK" not in agent_env:
            raise RuntimeError("Could not start ssh-agent.")
        agent_started = True

        key_path = temp / "vast_key"
        run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key_path)])
        run(["vastai", "set", "api-key", key], env=agent_env)
        run(["vastai", "create", "ssh-key", (Path(str(key_path) + ".pub")).read_text().strip()], env=agent_env)

        print("Searching verified, rentable Vast GPUs with at least 8GB VRAM.", flush=True)
        offers = api("POST", "/bundles/", {
            "num_gpus": {"eq": 1},
            "verified": {"eq": True},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "type": "ondemand",
            "limit": 1000,
            "order": [["dph_total", "asc"]],
        }).get("offers", [])

        eligible = []
        for offer in offers:
            try:
                vram = float(offer.get("gpu_ram") or 0)
                system_ram = float(offer.get("cpu_ram") or 0)
                disk = float(offer.get("disk_space") or 0)
                reliability = float(offer.get("reliability2") or offer.get("reliability") or 0)
                rate = float(offer.get("dph_total") or offer.get("dph") or 999)
                if (vram >= min_vram_mb and system_ram >= 8 * 1024 and disk >= 30
                        and reliability >= 0.95 and 0 < rate <= hourly_cap
                        and rate * max_hours * 1.25 <= budget
                        and offer.get("verified", True) and offer.get("rentable", True)
                        and not offer.get("rented", False)):
                    eligible.append((rate, -reliability, offer))
            except (TypeError, ValueError):
                continue
        if not eligible:
            raise SystemExit("No verified 8GB+ GPU met price, RAM, disk and reliability limits. No rental made.")

        eligible.sort(key=lambda row: (row[0], row[1]))
        selected = eligible[0][2]
        offer_id = str(selected["id"])
        rate = float(selected.get("dph_total") or selected.get("dph"))
        print("SELECTED_OFFER " + json.dumps({
            "offer_id": offer_id,
            "gpu": selected.get("gpu_name"),
            "vram_mb": selected.get("gpu_ram"),
            "system_ram_mb": selected.get("cpu_ram"),
            "hourly_usd": rate,
            "reliability": selected.get("reliability2") or selected.get("reliability"),
        }), flush=True)

        label = f"NEO-SHONA-{os.environ.get('GITHUB_RUN_ID', 'manual')}"
        rented = api("PUT", f"/asks/{int(offer_id)}/", {
            "image": "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime",
            "label": label,
            "disk": 30,
            "runtype": "ssh_direct",
            "cancel_unavail": True,
        })
        instance_id = rented.get("new_contract")
        if not instance_id:
            raise RuntimeError(f"Vast did not return an instance ID: {rented}")
        print(f"RENTED_INSTANCE={instance_id} HOURLY_USD={rate:.4f}", flush=True)

        ssh_target = None
        while time.monotonic() < deadline:
            status = api("GET", f"/instances/{instance_id}/", timeout=20)
            info = status.get("instances", status)
            if isinstance(info, list):
                info = next((item for item in info if str(item.get("id")) == str(instance_id)), {})
            host = str(info.get("ssh_host") or "").strip()
            port = info.get("ssh_port")
            if host and port:
                ssh_target = (host, str(port))
            else:
                url = run(["vastai", "ssh-url", str(instance_id)], env=agent_env,
                          capture_output=True, check=False, timeout=20).stdout.strip()
                if url.startswith("ssh://"):
                    from urllib.parse import urlparse
                    parsed = urlparse(url)
                    if parsed.hostname and parsed.port:
                        ssh_target = (parsed.hostname, str(parsed.port))
            if ssh_target:
                ssh_base = [
                    "ssh", "-i", str(key_path), "-o", "IdentitiesOnly=yes",
                    "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ConnectTimeout=8", "-p", ssh_target[1], f"root@{ssh_target[0]}",
                ]
                probe = run(ssh_base + ["nvidia-smi"], env=agent_env, capture_output=True,
                            check=False, timeout=15)
                if probe.returncode == 0 and "NVIDIA-SMI" in (probe.stdout or ""):
                    print("GPU_READY_NVIDIA_SMI_VERIFIED", flush=True)
                    break
            print("Waiting for Vast GPU boot/SSH...", flush=True)
            time.sleep(10)
        else:
            raise TimeoutError("Vast GPU did not become SSH/NVIDIA-ready before the runtime cap.")

        scp_base = [
            "scp", "-i", str(key_path), "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-P", ssh_target[1],
        ]
        remote_audio = "/workspace/neo-shona-reference" + audio_path.suffix.lower()
        run(scp_base + [str(audio_path), f"root@{ssh_target[0]}:{remote_audio}"],
            env=agent_env, timeout=180)

        repo_url = "https://github.com/tinae2004/NEO-LTX-2.3.git"
        remote_python = r'''
set -euo pipefail
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg
if [[ "$REMOTE_AUDIO" == *.m4a || "$REMOTE_AUDIO" == *.mp3 || "$REMOTE_AUDIO" == *.mp4 ]]; then
  ffmpeg -y -i "$REMOTE_AUDIO" -ac 1 -ar 24000 /workspace/neo-shona-reference.wav
  export NEO_REFERENCE_AUDIO=/workspace/neo-shona-reference.wav
else
  export NEO_REFERENCE_AUDIO="$REMOTE_AUDIO"
fi
mkdir -p /workspace/neo-shona
if [ ! -d /workspace/neo-shona/.git ]; then
  git clone --depth 1 --branch neo-shona-engine REPO_URL /workspace/neo-shona
fi
cd /workspace/neo-shona
python -m pip install --upgrade pip
python -m pip install -e ".[shona-tts]"
nvidia-smi
python - <<'PY'
import os, torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available on the rented GPU.")
free, total = torch.cuda.mem_get_info()
print(f"CUDA_GPU={torch.cuda.get_device_name(0)} VRAM_GB={total/1024**3:.2f} FREE_GB={free/1024**3:.2f}")
from neo_video_gen.shona.tts import generate_shona_audio
output = generate_shona_audio(
    reference_audio=os.environ["NEO_REFERENCE_AUDIO"],
    reference_text=os.environ["NEO_REFERENCE_TEXT"],
    target_text=os.environ["NEO_TARGET_TEXT"],
)
import shutil
shutil.copy2(output, "/workspace/narration.wav")
print("SHONA_GENERATION_SUCCESS=/workspace/narration.wav")
PY
'''
        remote_python = remote_python.replace("REPO_URL", repo_url)
        remote_script = temp / "run_remote.sh"
        remote_script.write_text(remote_python)
        run(scp_base + [str(remote_script), f"root@{ssh_target[0]}:/workspace/run_neo_shona.sh"],
            env=agent_env, timeout=60)

        remote_env = " ".join([
            "REMOTE_AUDIO=" + shlex.quote(remote_audio),
            "NEO_REFERENCE_TEXT=" + shlex.quote(ref_text),
            "NEO_TARGET_TEXT=" + shlex.quote(target_text),
        ])
        ssh_command = remote_env + " bash /workspace/run_neo_shona.sh"
        print("INSTALLING_F5_TTS_AND_GENERATING_SHONA_ON_RENTED_GPU", flush=True)
        run(ssh_base + [ssh_command], env=agent_env, timeout=max(120, int(deadline-time.monotonic())))

        output_path = Path("shona-output/narration.wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run(scp_base + [f"root@{ssh_target[0]}:/workspace/narration.wav", str(output_path)],
            env=agent_env, timeout=120)
        if not output_path.is_file() or output_path.stat().st_size < 1000:
            raise RuntimeError("GPU run completed without a valid narration WAV.")
        print(f"SHONA_WAV_READY bytes={output_path.stat().st_size}", flush=True)

    finally:
        if instance_id is not None:
            destroyed = False
            for attempt in range(1, 4):
                try:
                    print(f"DESTROYING_VAST_INSTANCE={instance_id} attempt={attempt}/3", flush=True)
                    api("DELETE", f"/instances/{instance_id}/")
                    destroyed = True
                    print("VAST_DESTROY_REQUEST_ACCEPTED", flush=True)
                    break
                except Exception as exc:
                    print(f"DESTROY_ATTEMPT_FAILED instance={instance_id} attempt={attempt}: {exc}", file=sys.stderr, flush=True)
                    time.sleep(3)
            if not destroyed:
                print(f"CRITICAL_DESTROY_FAILURE instance={instance_id}: manual Vast dashboard termination required", file=sys.stderr, flush=True)
        if agent_started:
            run(["ssh-agent", "-k"], env=agent_env, check=False,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    main()
