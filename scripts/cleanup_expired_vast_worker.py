#!/usr/bin/env python3
"""Stop a persisted NEO Vast worker only after its original approved expiry."""
import base64
import json
import os
import sys
import time

import requests

repo = os.environ["GITHUB_REPOSITORY"]
branch = os.environ.get("NEO_WORKER_STATE_BRANCH", "hunyuan-t2v-16gb")
gh = requests.Session()
gh.headers.update({
    "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
})
state_url = f"https://api.github.com/repos/{repo}/contents/neo-vast-worker-state.json"
state_response = gh.get(state_url, params={"ref": branch}, timeout=25)
if state_response.status_code == 404:
    print("NO_PERSISTED_WORKER_STATE")
    sys.exit(0)
state_response.raise_for_status()
state_file = state_response.json()
state = json.loads(base64.b64decode(state_file["content"]).decode("utf-8"))
instance_id = int(state["instance_id"])
expires = float(state["expires_at_epoch"])
now = time.time()
if now < expires:
    print(f"WORKER_STILL_WITHIN_APPROVED_WINDOW instance={instance_id} seconds_remaining={int(expires-now)}")
    sys.exit(0)

vast = requests.Session()
vast.headers.update({"Authorization": "Bearer " + os.environ["VAST_API_KEY"]})
base = "https://console.vast.ai/api/v0"
print(f"WORKER_EXPIRY_REACHED instance={instance_id}; requesting termination")
delete = vast.delete(f"{base}/instances/{instance_id}/", timeout=30)
if delete.status_code not in (200, 202, 204, 404):
    delete.raise_for_status()

terminal = False
for attempt in range(8):
    check = vast.get(f"{base}/instances/{instance_id}/", timeout=20)
    if check.status_code == 404:
        terminal = True
        break
    check.raise_for_status()
    payload = check.json()
    item = payload.get("instances", payload)
    if isinstance(item, list):
        item = next((x for x in item if int(x.get("id", -1)) == instance_id), {})
    status = str(item.get("actual_status") or item.get("status") or item.get("cur_state") or "").lower()
    print(f"WORKER_TERMINATION_VERIFY attempt={attempt+1} status={status or 'unknown'}")
    if status in {"dead", "deleted", "stopped", "exited", "error"}:
        terminal = True
        break
    time.sleep(8)

if not terminal:
    raise RuntimeError(f"Vast did not confirm termination for expired worker {instance_id}; state retained for next cleanup attempt.")

deleted_state = gh.delete(
    state_url,
    json={"message": "Clear expired NEO Vast worker state", "sha": state_file["sha"], "branch": branch},
    timeout=25,
)
deleted_state.raise_for_status()
print(f"EXPIRED_WORKER_TERMINATED_AND_STATE_CLEARED instance={instance_id}")
