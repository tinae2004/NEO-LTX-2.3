#!/usr/bin/env python3
"""Read-only Vast.ai RTX 4090 offer scanner. Never rents or mutates instances."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import requests

API = "https://console.vast.ai/api/v0"

def number(offer, *keys):
    for key in keys:
        value = offer.get(key)
        if value is not None and value != "":
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return None

def evaluate_offer(o, max_hourly=0.50, min_ram_gb=64, min_disk_gb=140):
    gpu = str(o.get("gpu_name") or "").upper()
    vram = number(o, "gpu_ram")
    ram = number(o, "cpu_ram")
    disk = number(o, "disk_space")
    rate = number(o, "dph_total", "dph")
    reliability = number(o, "reliability", "reliability2")
    verified = o.get("verified", o.get("verification") == "verified")
    rentable = o.get("rentable", True)
    rented = bool(o.get("rented", False))
    checks = {
        "exact_gpu_family": "RTX 4090" in gpu and "LAPTOP" not in gpu,
        "vram_24gb": vram is not None and vram >= 23 * 1024,
        "system_ram": ram is not None and ram >= min_ram_gb * 1024,
        "disk": disk is not None and disk >= min_disk_gb,
        "reliability": reliability is not None and reliability >= 0.99,
        "verified": bool(verified),
        "rentable": bool(rentable) and not rented,
        "hourly_price": rate is not None and 0 < rate <= max_hourly,
    }
    # Vast field names have varied between API responses. Unknown transfer/storage
    # rates are reported as unknown, never silently treated as zero.
    storage_rate = number(o, "storage_cost", "disk_cost", "storage_cost_per_gb")
    download_rate = number(o, "inet_down_cost", "download_cost", "bandwidth_down_cost")
    upload_rate = number(o, "inet_up_cost", "upload_cost", "bandwidth_up_cost")
    unknown_costs = [name for name, val in (
        ("storage_rate", storage_rate),
        ("download_bandwidth_rate", download_rate),
        ("upload_bandwidth_rate", upload_rate),
    ) if val is None]
    return {
        "offer_id": o.get("id"),
        "gpu": o.get("gpu_name"),
        "vram_gb": round(vram / 1024, 2) if vram is not None else None,
        "system_ram_gb": round(ram / 1024, 2) if ram is not None else None,
        "disk_gb": round(disk, 1) if disk is not None else None,
        "hourly_usd": rate,
        "reliability": reliability,
        "verified": bool(verified),
        "inet_down_mbps_advertised": number(o, "inet_down"),
        "inet_up_mbps_advertised": number(o, "inet_up"),
        "storage_rate_raw": storage_rate,
        "download_bandwidth_rate_raw": download_rate,
        "upload_bandwidth_rate_raw": upload_rate,
        "unknown_cost_fields": unknown_costs,
        "checks": checks,
        "hardware_eligible": all(checks.values()),
        "paid_download_ready": all(checks.values()) and not unknown_costs,
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-hourly-usd", type=float, default=0.50)
    p.add_argument("--min-ram-gb", type=int, default=64)
    p.add_argument("--min-disk-gb", type=int, default=140)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--output", default="vast-ltx-4090-scan.json")
    a = p.parse_args()
    if not (0 < a.max_hourly_usd <= 0.75 and a.min_ram_gb >= 64 and a.min_disk_gb >= 100):
        raise SystemExit("Safety limits: hourly <= $0.75, RAM >=64GB, disk >=100GB.")
    token = os.environ.get("VAST_API_KEY", "").strip()
    if not token:
        raise SystemExit("VAST_API_KEY secret is missing; no API request made.")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    response = session.post(API + "/bundles/", json={
        "num_gpus": {"eq": 1}, "verified": {"eq": True},
        "rentable": {"eq": True}, "rented": {"eq": False},
        "type": "ondemand", "limit": min(a.limit, 1000),
        "order": [["dph_total", "asc"]],
    }, timeout=45)
    if not response.ok:
        raise RuntimeError(f"Vast market query failed: HTTP {response.status_code}: {response.text[:400]}")
    offers = response.json().get("offers", [])
    evaluated = [evaluate_offer(o, a.max_hourly_usd, a.min_ram_gb, a.min_disk_gb) for o in offers]
    evaluated.sort(key=lambda x: (not x["hardware_eligible"], x["hourly_usd"] or 999, -(x["reliability"] or 0)))
    report = {
        "mode": "READ_ONLY_NO_RENTAL",
        "offers_returned": len(offers),
        "hardware_eligible_count": sum(x["hardware_eligible"] for x in evaluated),
        "paid_download_ready_count": sum(x["paid_download_ready"] for x in evaluated),
        "limits": {"max_hourly_usd": a.max_hourly_usd, "min_ram_gb": a.min_ram_gb, "min_disk_gb": a.min_disk_gb},
        "offers": evaluated[:50],
        "warning": "Advertised network is not a speed test. No GPU was rented. Missing storage/bandwidth rates block paid download approval.",
    }
    Path(a.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("mode", "offers_returned", "hardware_eligible_count", "paid_download_ready_count", "limits", "warning")}, indent=2))
    for item in evaluated[:15]:
        print("OFFER " + json.dumps(item, sort_keys=True))
    print(f"REPORT={a.output}")

if __name__ == "__main__":
    main()
