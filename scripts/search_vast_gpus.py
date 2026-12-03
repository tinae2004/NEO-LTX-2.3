#!/usr/bin/env python3
"""Read-only Vast.ai GPU marketplace scan. This script NEVER rents or destroys instances."""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://console.vast.ai/api/v0/bundles/"
KEY = os.environ.get("VAST_API_KEY", "").strip()
OUT = Path("vast-gpu-results")
OUT.mkdir(exist_ok=True)

if not KEY:
    raise SystemExit("VAST_API_KEY is missing from the GitHub Actions environment.")

HEADERS = {
    "Authorization": f"Bearer {KEY}",
    "Content-Type": "application/json",
}

def scan(market: str) -> list[dict]:
    # Deliberately no gpu_name, VRAM, reliability, or verification filter:
    # return the full rentable marketplace inventory for this pricing market.
    payload = {
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "type": market,
        "limit": 1000,
        "order": [["dph_total", "asc"]],
    }
    response = requests.post(API, headers=HEADERS, json=payload, timeout=90)
    if not response.ok:
        raise RuntimeError(
            f"Vast {market} search failed ({response.status_code}): {response.text[:1000]}"
        )
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("offers"), list):
        raise RuntimeError(f"Unexpected Vast {market} response shape: {str(data)[:1000]}")
    return data["offers"]

def number(value):
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0

def clean(o: dict, market: str) -> dict:
    return {
        "market": market,
        "offer_id": o.get("id", ""),
        "gpu_name": o.get("gpu_name", "Unknown"),
        "num_gpus": o.get("num_gpus", ""),
        "gpu_ram_mb_each": o.get("gpu_ram", ""),
        "gpu_ram_gb_each": round(number(o.get("gpu_ram")) / 1024, 2),
        "price_usd_hour_total": number(o.get("dph_total", o.get("dph"))),
        "price_usd_hour_gpu": number(o.get("dph_base", o.get("dph"))),
        "reliability": number(o.get("reliability")),
        "verified": o.get("verified", o.get("verification", "")),
        "geolocation": o.get("geolocation", ""),
        "disk_gb": number(o.get("disk_space")),
        "cpu_ram_mb": o.get("cpu_ram", ""),
        "inet_down_mbps": number(o.get("inet_down")),
        "inet_up_mbps": number(o.get("inet_up")),
        "disk_bw": number(o.get("disk_bw")),
        "external": o.get("external", ""),
        "machine_id": o.get("machine_id", ""),
    }

all_rows = []
markets = ("ondemand", "bid") if os.environ.get("INCLUDE_SPOT", "true").lower() == "true" else ("ondemand",)\nfor market in markets:
    rows = [clean(o, market) for o in scan(market)]
    all_rows.extend(rows)
    print(f"{market}: {len(rows)} rentable offers returned", flush=True)

# Deduplicate repeated offer IDs within each market.
unique = {}
for row in all_rows:
    unique[(row["market"], str(row["offer_id"]))] = row
rows = sorted(unique.values(), key=lambda x: (x["market"], x["price_usd_hour_total"]))

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
json_path = OUT / f"vast_gpu_offers_{stamp}.json"
csv_path = OUT / f"vast_gpu_offers_{stamp}.csv"
json_path.write_text(json.dumps({
    "scanned_at_utc": stamp,
    "read_only": True,
    "note": "Marketplace search results only. No GPU was rented.",
    "offer_count": len(rows),
    "markets": list(markets),
    "offers": rows,
}, indent=2), encoding="utf-8")

columns = list(rows[0].keys()) if rows else [
    "market", "offer_id", "gpu_name", "num_gpus", "gpu_ram_mb_each",
    "gpu_ram_gb_each", "price_usd_hour_total", "reliability", "verified",
    "geolocation", "disk_gb", "inet_down_mbps", "inet_up_mbps"
]
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

# GitHub Actions summary: GPU models, counts and cheapest offer per model/market.
summary = os.environ.get("GITHUB_STEP_SUMMARY")
if summary:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["market"], row["gpu_name"])].append(row)
    with open(summary, "a", encoding="utf-8") as f:
        f.write("# Vast.ai GPU marketplace scan\n\n")
        f.write(f"- Scanned (UTC): {stamp}\n")
        f.write(f"- Rentable offers returned: **{len(rows)}**\n")
        f.write("- Pricing markets: on-demand and interruptible/spot (bid)\n")
        f.write("- Scope: all GPU models returned by Vast; no GPU model, VRAM, reliability or verification filter.\n")
        f.write("- **Read-only scan: no GPU was rented and no account resources were changed.**\n\n")
        f.write("| Market | GPU model | Offers | Cheapest total $/hour | VRAM per GPU | Reliability | Location |\n")
        f.write("|---|---|---:|---:|---:|---:|---|\n")
        for (market, gpu), items in sorted(
            grouped.items(), key=lambda kv: (kv[0][0], min(x["price_usd_hour_total"] for x in kv[1]))
        ):
            best = min(items, key=lambda x: x["price_usd_hour_total"])
            f.write(
                f"| {market} | {gpu} | {len(items)} | "
                f"${best['price_usd_hour_total']:.4f} | "
                f"{best['gpu_ram_gb_each']:.1f} GB | "
                f"{best['reliability']:.3f} | {best['geolocation']} |\n"
            )
        f.write("\nFull offer-level results are attached as CSV and JSON workflow artifacts.\n")

print(f"Saved {len(rows)} offers to {csv_path} and {json_path}", flush=True)
print("READ-ONLY: no rental/create/destroy API was called.", flush=True)
