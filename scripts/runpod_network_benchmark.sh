#!/usr/bin/env bash
set -Eeuo pipefail

# Run on the allocated RunPod Pod before downloading model weights.
# Measures public internet throughput and local persistent-volume write speed.
# It does not create resources or incur GPU provisioning charges itself.

WORK_DIR="${WORK_DIR:-/workspace/.neo-bench}"
DOWNLOAD_BYTES="${DOWNLOAD_BYTES:-100000000}"
UPLOAD_BYTES="${UPLOAD_BYTES:-20000000}"
mkdir -p "$WORK_DIR"
trap 'rm -f "$WORK_DIR/upload.bin" "$WORK_DIR/download.bin"' EXIT

command -v curl >/dev/null || { echo "ERROR: curl is required" >&2; exit 2; }
command -v dd >/dev/null || { echo "ERROR: dd is required" >&2; exit 2; }

echo "=== NEO RunPod network benchmark ==="
echo "Host: $(hostname)"
echo "Date: $(date -u +%FT%TZ)"
echo "Mount: $WORK_DIR"
df -h "$WORK_DIR" || true

echo
echo "=== Download throughput (Cloudflare test endpoint) ==="
curl --fail --location --silent --show-error \
  --output "$WORK_DIR/download.bin" \
  --write-out 'HTTP=%{http_code} bytes=%{size_download} seconds=%{time_total} speed_bytes_per_sec=%{speed_download}\n' \
  "https://speed.cloudflare.com/__down?bytes=$DOWNLOAD_BYTES"

echo
echo "=== Upload throughput (Cloudflare test endpoint) ==="
dd if=/dev/zero of="$WORK_DIR/upload.bin" bs=1M count=$((UPLOAD_BYTES / 1048576 + 1)) status=none
head -c "$UPLOAD_BYTES" "$WORK_DIR/upload.bin" | \
  curl --fail --location --silent --show-error \
    --request POST --data-binary @- --output /dev/null \
    --write-out 'HTTP=%{http_code} uploaded_bytes=%{size_upload} seconds=%{time_total} speed_bytes_per_sec=%{speed_upload}\n' \
    "https://speed.cloudflare.com/__up?bytes=$UPLOAD_BYTES"

echo
echo "=== Persistent-volume sequential write test ==="
dd if=/dev/zero of="$WORK_DIR/disk-test.bin" bs=1M count=1024 conv=fdatasync status=progress
rm -f "$WORK_DIR/disk-test.bin"

echo
echo "Benchmark complete. For model-download throughput, record the Hugging Face download rate separately."
