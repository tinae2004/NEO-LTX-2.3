#!/usr/bin/env python3
"""Read-only Vast.ai market scanner: fetch broad GPU availability, then filter locally."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import requests

API = "https://console.vast.ai/api/v0"
LTX_CHECKPOINT_GB = 46.0

def number(offer, *keys):
    for key in keys:
        value = offer.get(key)
        if value is not None and value != "":
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return None

def evaluate_offer(o, max_hourly=0.50, min_ram_gb=32, min_disk_gb=80):
    gpu = str(o.get("gpu_name") or "Unknown GPU")
    gpu_upper = gpu.upper()
    vram_mb = number(o, "gpu_ram")
    total_vram_mb = number(o, "gpu_total_ram")
    num_gpus = number(o, "num_gpus") or 1
    ram_mb = number(o, "cpu_ram")
    disk = number(o, "disk_space")
    rate = number(o, "dph_total", "dph")
    reliability = number(o, "reliability", "reliability2")
    verified = o.get("verified", o.get("verification") == "verified")
    rentable = o.get("rentable", True)
    rented = bool(o.get("rented", False))
    vram_gb = vram_mb / 1024 if vram_mb is not None else None
    ram_gb = ram_mb / 1024 if ram_mb is not None else None

    available = bool(rentable) and not rented
    # These are screening flags, not a claim that LTX will fit or run.
    flags = {
        "available_now": available,
        "within_hourly_budget": rate is not None and 0 < rate <= max_hourly,
        "minimum_system_ram": ram_gb is not None and ram_gb >= min_ram_gb,
        "minimum_disk": disk is not None and disk >= min_disk_gb,
        "reliable_host": reliability is not None and reliability >= 0.98,
        "verified_host": bool(verified),
        "single_gpu": num_gpus == 1,
        "vram_16gb_plus": vram_gb is not None and vram_gb >= 16,
    }
    # 24GB is a preferred starting point for testing with offloading;
    # 48GB+ is a stronger candidate. Even 24GB cannot hold the full LTX stack.
    if vram_gb is None:
        tier = "unknown"
    elif vram_gb >= 48:
        tier = "strong_vram_candidate"
    elif vram_gb >= 24:
        tier = "24gb_candidate_offloading_required"
    elif vram_gb >= 16:
        tier = "16gb_experimental_offloading_required"
    else:
        tier = "below_initial_vram_target"

    storage_rate = number(o, "storage_cost")
    download_rate = number(o, "inet_down_cost")
    upload_rate = number(o, "inet_up_cost")
    unknown_costs = [name for name, val in (
        ("storage_rate_usd_per_gb_month", storage_rate),
        ("download_rate_usd_per_gb", download_rate),
        ("upload_rate_usd_per_gb", upload_rate),
    ) if val is None]
    estimated_download = LTX_CHECKPOINT_GB * download_rate if download_rate is not None else None
    estimated_storage_month = disk * storage_rate if storage_rate is not None and disk is not None else None

    return {
        "offer_id": o.get("id"), "gpu": gpu, "num_gpus": int(num_gpus),
        "gpu_vram_gb": round(vram_gb, 2) if vram_gb is not None else None,
        "gpu_total_vram_gb": round(total_vram_mb / 1024, 2) if total_vram_mb is not None else None,
        "system_ram_gb": round(ram_gb, 2) if ram_gb is not None else None,
        "disk_gb": round(disk, 1) if disk is not None else None,
        "hourly_usd": rate, "reliability": reliability, "verified": bool(verified),
        "inet_down_mbps_advertised": number(o, "inet_down"),
        "inet_up_mbps_advertised": number(o, "inet_up"),
        "storage_usd_per_gb_month": storage_rate, "download_usd_per_gb": download_rate,
        "upload_usd_per_gb": upload_rate,
        "estimated_46gb_checkpoint_download_usd": round(estimated_download, 4) if estimated_download is not None else None,
        "estimated_full_disk_monthly_storage_usd": round(estimated_storage_month, 4) if estimated_storage_month is not None else None,
        "unknown_cost_fields": unknown_costs, "vram_tier": tier, "filters": flags,
        "candidate": all((flags["available_now"], flags["within_hourly_budget"],
                          flags["minimum_system_ram"], flags["minimum_disk"],
                          flags["reliable_host"], flags["verified_host"],
                          flags["single_gpu"], flags["vram_16gb_plus"])),
        "safe_to_rent": False,
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-hourly-usd", type=float, default=0.50)
    p.add_argument("--min-ram-gb", type=int, default=32)
    p.add_argument("--min-disk-gb", type=int, default=80)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--output", default="vast-ltx-gpu-market.json")
    a = p.parse_args()
    if not (0 < a.max_hourly_usd <= 0.75 and a.min_ram_gb >= 16 and a.min_disk_gb >= 40):
        raise SystemExit("Safety limits: hourly <= $0.75, RAM >=16GB, disk >=40GB.")
    token = os.environ.get("VAST_API_KEY", "").strip()
    if not token:
        raise SystemExit("VAST_API_KEY secret is missing; no API request made.")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    # IMPORTANT: no GPU-name, VRAM, RAM or disk filters here. Fetch the broad
    # rentable on-demand market first; all hardware filtering happens locally.
    response = session.post(API + "/bundles/", json={
        "rentable": {"eq": True}, "rented": {"eq": False},
        "type": "ondemand", "limit": min(a.limit, 1000),
        "order": [["dph_total", "asc"]],
    }, timeout=60)
    if not response.ok:
        raise RuntimeError(f"Vast market query failed: HTTP {response.status_code}: {response.text[:400]}")
    payload = response.json()
    offers = payload.get("offers", [])
    evaluated = [evaluate_offer(o, a.max_hourly_usd, a.min_ram_gb, a.min_disk_gb) for o in offers]
    evaluated.sort(key=lambda x: (
        not x["candidate"], -(x["gpu_vram_gb"] or 0),
        x["hourly_usd"] if x["hourly_usd"] is not None else 999,
        -(x["reliability"] or 0)))
    report = {
        "mode": "READ_ONLY_NO_RENTAL",
        "query_scope": "broad rentable on-demand GPU market; no GPU/RAM/VRAM/disk server-side filters",
        "offers_returned": len(offers),
        "candidate_count": sum(x["candidate"] for x in evaluated),
        "gpu_models_seen": sorted(set(x["gpu"] for x in evaluated)),
        "limits": {"max_hourly_usd": a.max_hourly_usd, "min_ram_gb": a.min_ram_gb, "min_disk_gb": a.min_disk_gb},
        "offers": evaluated[:100],
        "warning": "No GPU was rented. Advertised bandwidth is not a speed test. Cost estimates exclude runtime, storage duration, retries and other fees. LTX full model stack does not fit in 24GB VRAM; offloading/quantization must be validated. No offer is approved for rental.",
    }
    Path(a.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("mode", "query_scope", "offers_returned", "candidate_count", "gpu_models_seen", "limits", "warning")}, indent=2))
    for item in evaluated[:25]:
        print("OFFER " + json.dumps(item, sort_keys=True))
    print(f"REPORT={a.output}")

if __name__ == "__main__":
    main()
