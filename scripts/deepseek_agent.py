"""NEO DeepSeek Director: mission-aware diagnosis, research, and bounded GPU operations.

DeepSeek receives the project mission and a complete run dossier, can research public
sources, and can operate the currently rented worker through a small audited action
surface. It never receives secrets or an unrestricted shell.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
MAX_TURNS = 16
MAX_TOOL_OUTPUT = 12000
MAX_RESPONSE_TOKENS = 4096


def redact(value: str) -> str:
    value = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._-]+", r"\1[REDACTED]", value)
    value = re.sub(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", value)
    value = re.sub(r"(?i)(token\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", value)
    value = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)
    return value[-MAX_TOOL_OUTPUT:]


class SearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_d = dict(attrs)
        classes = (attrs_d.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self._current = {"url": attrs_d.get("href") or "", "title": ""}
            self.items.append(self._current)
            self._capture = "title"
        elif tag in ("a", "div", "td") and any(c in classes for c in ("result__snippet", "result__body")):
            self._capture = "snippet"

    def handle_data(self, data: str) -> None:
        if self._current and self._capture == "title":
            self._current["title"] += data
        elif self._current and self._capture == "snippet":
            self._current["snippet"] = self._current.get("snippet", "") + data

    def handle_endtag(self, tag: str) -> None:
        if tag in ("a", "div", "td"):
            self._capture = ""


def research_web(query: str) -> dict[str, Any]:
    """Search the public web and return ranked snippets plus direct source URLs."""
    if not query.strip() or len(query) > 500:
        raise ValueError("Research query must contain 1-500 characters.")
    response = requests.get(
        "https://html.duckduckgo.com/html/",
        params={"q": query},
        headers={"User-Agent": "Mozilla/5.0 NEO-Research/1.0"},
        timeout=25,
    )
    response.raise_for_status()
    parser = SearchParser()
    parser.feed(response.text)
    results = []
    for item in parser.items[:8]:
        url = html.unescape(item.get("url", ""))
        if not url.startswith("http"):
            continue
        results.append({
            "title": html.unescape(item.get("title", "")).strip(),
            "url": url,
            "snippet": html.unescape(item.get("snippet", "")).strip()[:1000],
        })
    return {"query": query, "results": results, "note": "Search snippets are leads, not proof. Fetch relevant source URLs for full-page evidence."}


def research_github(query: str) -> dict[str, Any]:
    """Search public GitHub issues and pull requests for matching technical evidence."""
    if not query.strip() or len(query) > 400:
        raise ValueError("GitHub query must contain 1-400 characters.")
    response = requests.get(
        "https://api.github.com/search/issues",
        params={"q": query, "per_page": 10, "sort": "updated"},
        headers={"Accept": "application/vnd.github+json", "User-Agent": "NEO-Director"},
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    return {
        "query": query,
        "total_count": payload.get("total_count", 0),
        "items": [{
            "title": x.get("title"),
            "url": x.get("html_url"),
            "state": x.get("state"),
            "updated_at": x.get("updated_at"),
            "excerpt": (x.get("body") or "")[:1800],
        } for x in payload.get("items", [])],
    }



def research_run_history() -> dict[str, Any]:
    """Retrieve recent NEO Hunyuan workflow runs and their step histories using the Actions read token."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not token or not repo:
        raise RuntimeError("GITHUB_TOKEN or GITHUB_REPOSITORY is unavailable; cannot read previous workflow history.")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "NEO-Director"}
    base = f"https://api.github.com/repos/{repo}"
    runs_response = requests.get(
        base + "/actions/workflows/hunyuan-t2v-16gb.yml/runs",
        params={"per_page": 5}, headers=headers, timeout=25,
    )
    runs_response.raise_for_status()
    result = []
    for run in runs_response.json().get("workflow_runs", [])[:5]:
        run_id = run.get("id")
        jobs_response = requests.get(
            base + f"/actions/runs/{run_id}/jobs",
            params={"per_page": 30}, headers=headers, timeout=25,
        )
        jobs_response.raise_for_status()
        jobs = []
        for job in jobs_response.json().get("jobs", []):
            jobs.append({
                "name": job.get("name"), "status": job.get("status"),
                "conclusion": job.get("conclusion"),
                "steps": [{"name": step.get("name"), "status": step.get("status"),
                           "conclusion": step.get("conclusion")} for step in job.get("steps", [])],
            })
        result.append({
            "run_id": run_id, "run_number": run.get("run_number"),
            "attempt": run.get("run_attempt"), "event": run.get("event"),
            "status": run.get("status"), "conclusion": run.get("conclusion"),
            "created_at": run.get("created_at"), "head_sha": run.get("head_sha"),
            "html_url": run.get("html_url"), "jobs": jobs,
        })
    return {"repository": repo, "recent_runs": result}


VAST_API = "https://console.vast.ai/api/v0"
VAST_CANDIDATES: dict[str, dict[str, Any]] = {}
VAST_LAST_SEARCH: dict[str, Any] = {}
VAST_RENTED = False
AUDIO_READY = False

def vast_search_offers(args: dict[str, Any]) -> dict[str, Any]:
    global VAST_CANDIDATES
    key = os.environ.get("VAST_API_KEY", "").strip()
    if not key:
        raise RuntimeError("VAST_API_KEY unavailable.")
    hourly = float(os.environ.get("NEO_MAX_HOURLY_USD", "0.15"))
    budget = float(os.environ.get("NEO_BUDGET_USD", "1.00"))
    hours = float(os.environ.get("NEO_MAX_HOURS", "1.0"))
    disk = int(os.environ.get("NEO_DISK_GB", "300"))
    if not (0 < hourly <= 0.15 and 0 < budget <= 1.0 and 0 < hours <= 1.0 and disk >= 300):
        raise ValueError("Acquisition limits exceed approved NEO RTX Ti 16GB policy.")
    response = requests.post(VAST_API + "/bundles/", json={
        "num_gpus":{"eq":1}, "verified":{"eq":True}, "rentable":{"eq":True},
        "rented":{"eq":False}, "type":"ondemand", "limit":1000,
        "order":[["dph_total","asc"]]
    }, headers={"Authorization":f"Bearer {key}", "Content-Type":"application/json"}, timeout=45)
    response.raise_for_status()
    offers = response.json().get("offers", [])
    VAST_CANDIDATES = {}
    blacklist_path = Path("gpu-host-blacklist.json")
    blacklist_data = json.loads(blacklist_path.read_text(encoding="utf-8")) if blacklist_path.exists() else {"hosts":[]}
    blocked_hosts = blacklist_data.get("hosts",[])
    def is_blacklisted_offer(offer: dict[str, Any]) -> bool:
        geo = offer.get("geolocation") or offer.get("location") or {}
        if not isinstance(geo,dict): geo={"raw":str(geo)}
        machine = str(offer.get("machine_id") or "")
        host = str(offer.get("host_id") or "")
        fingerprint = "|".join([machine,host,str(geo.get("country","")),str(geo.get("region","")),
            str(geo.get("city","")),str(offer.get("gpu_name","")),str(offer.get("cpu_name","")),
            str(offer.get("cpu_arch",""))])
        return any((machine and x.get("machine_id")==machine) or
            (host and x.get("host_id")==host) or (fingerprint and x.get("fingerprint")==fingerprint)
            for x in blocked_hosts)
    rejected = {k:0 for k in ("gpu","vram","ram","disk","reliability","price","budget","availability","blacklisted")}
    eligible = []
    rtx_ti_rates = []
    invalid_rate_examples = []
    for offer in offers:
        name = str(offer.get("gpu_name","")).upper()
        raw_rate = offer.get("dph_total")
        rate_field = "dph_total" if raw_rate not in (None, "") else "dph"
        try:
            rate = float(raw_rate if rate_field == "dph_total" else (offer.get("dph") or 0))
        except (TypeError, ValueError):
            rate = float("nan")
        if "RTX" in name and "TI" in name:
            rtx_ti_rates.append({"id":str(offer.get("id","")), "gpu":offer.get("gpu_name"),
                "rate_field":rate_field, "rate":rate if rate == rate else str(raw_rate),
                "budget_cost_with_reserve":rate*hours*1.25 if rate == rate else None})
        checks = {
            "gpu": "RTX" in name and "TI" in name,
            "vram": 15*1024 <= float(offer.get("gpu_ram",0) or 0) <= 17*1024,
            "ram": float(offer.get("cpu_ram",0) or 0) >= 32*1024,
            "disk": float(offer.get("disk_space",0) or 0) >= disk,
            "reliability": float(offer.get("reliability",offer.get("reliability2",0)) or 0) >= 0.99,
            "price": rate == rate and 0 < rate <= hourly,
            "budget": rate == rate and rate*hours*1.25 <= budget,
            "availability": bool(offer.get("verified",offer.get("verification")=="verified")) and bool(offer.get("rentable",True)) and not bool(offer.get("rented",False))
        }
        for key_name, passed in checks.items():
            if not passed:
                rejected[key_name] += 1
        if not all(checks.values()):
            continue
        if is_blacklisted_offer(offer):
            rejected["blacklisted"] += 1
            continue
        offer_id = str(offer.get("id",""))
        if offer_id:
            VAST_CANDIDATES[offer_id] = offer
            eligible.append(offer)
    eligible.sort(key=lambda x: (-float(x.get("dlperf",0) or 0), -float(x.get("inet_down",0) or 0), float(x.get("dph_total",x.get("dph",0)) or 0)))
    visible = [{
        "id":str(x["id"]), "gpu_name":x.get("gpu_name"), "gpu_ram_mb":x.get("gpu_ram"),
        "system_ram_mb":x.get("cpu_ram"), "disk_gb":x.get("disk_space"),
        "reliability":x.get("reliability",x.get("reliability2")),
        "hourly_usd":x.get("dph_total",x.get("dph")), "download_score":x.get("dlperf"),
        "network_down":x.get("inet_down"), "location":x.get("geolocation",x.get("location"))
    } for x in eligible[:30]]
    rtx_ti_finite_rates = [x["rate"] for x in rtx_ti_rates if isinstance(x["rate"], (int,float)) and x["rate"] == x["rate"]]
    near_misses = []
    for offer in offers:
        name = str(offer.get("gpu_name","")).upper()
        try:
            rate = float(offer.get("dph_total") if offer.get("dph_total") not in (None,"") else (offer.get("dph") or 0))
        except (TypeError,ValueError):
            rate = float("nan")
        gpu_ok = "RTX" in name and "TI" in name
        vram_mb = float(offer.get("gpu_ram",0) or 0)
        ram_mb = float(offer.get("cpu_ram",0) or 0)
        disk_gb = float(offer.get("disk_space",0) or 0)
        reliability = float(offer.get("reliability",offer.get("reliability2",0)) or 0)
        checks = {
            "gpu": gpu_ok, "vram": 15*1024 <= vram_mb <= 17*1024,
            "ram": ram_mb >= 32*1024, "disk": disk_gb >= disk,
            "reliability": reliability >= 0.99,
            "price": rate == rate and 0 < rate <= hourly,
            "budget": rate == rate and rate*hours*1.25 <= budget,
            "availability": bool(offer.get("verified",offer.get("verification")=="verified")) and bool(offer.get("rentable",True)) and not bool(offer.get("rented",False))
        }
        if gpu_ok and checks["vram"] and checks["price"] and not all(checks.values()):
            near_misses.append({
                "id":str(offer.get("id","")), "gpu_name":offer.get("gpu_name"),
                "vram_gib":round(vram_mb/1024,2), "system_ram_gib":round(ram_mb/1024,2),
                "disk_gb":round(disk_gb,1), "reliability":reliability,
                "hourly_usd":rate if rate == rate else None,
                "download_score":offer.get("dlperf"), "network_down":offer.get("inet_down"),
                "passed": [k for k,v in checks.items() if v],
                "failed": [k for k,v in checks.items() if not v]
            })
    near_misses.sort(key=lambda x:(-len(x["passed"]),-float(x.get("download_score") or 0),-float(x.get("network_down") or 0),float(x.get("hourly_usd") or 999)))
    global VAST_LAST_SEARCH
    VAST_LAST_SEARCH = {"offers_returned":len(offers), "eligible_count":len(eligible),
        "rejected_counts":rejected, "compatible_offers":visible,
        "near_miss_offers":near_misses[:20],
        "rtx_ti_price_diagnostics":{"candidate_count":len(rtx_ti_rates),
            "finite_rate_count":len(rtx_ti_finite_rates),
            "min_rate":min(rtx_ti_finite_rates) if rtx_ti_finite_rates else None,
            "max_rate":max(rtx_ti_finite_rates) if rtx_ti_finite_rates else None,
            "first_12_examples":rtx_ti_rates[:12],
            "budget_formula":"hourly_rate * approved_hours * 1.25 <= total_budget"},
        "hard_limits":{"hourly_usd":hourly,"total_budget_usd":budget,"hours":hours,
            "minimum_network_MBps":65,"minimum_disk_gb":disk,
            "GPU":"verified RTX Ti, 15-17 GiB VRAM, >=32 GiB RAM"}}
    return VAST_LAST_SEARCH

def vast_rent_selected_offer(args: dict[str, Any]) -> dict[str, Any]:
    global VAST_RENTED
    if not AUDIO_READY:
        raise RuntimeError("Generate and verify the English voice track before GPU rental.")
    if VAST_RENTED:
        raise RuntimeError("Duplicate GPU rental blocked in this Director session.")
    offer_id = str(args.get("offer_id","")).strip()
    offer = VAST_CANDIDATES.get(offer_id)
    if not offer:
        raise ValueError("Offer ID was not returned by this session's compatible-market search.")
    rate = float(offer.get("dph_total",offer.get("dph",0)) or 0)
    budget = float(os.environ.get("NEO_BUDGET_USD","1.00"))
    hourly_cap = float(os.environ.get("NEO_MAX_HOURLY_USD","0.15"))
    hours = float(os.environ.get("NEO_MAX_HOURS","1.0"))
    if rate <= 0 or rate > hourly_cap or rate*hours*1.25 > budget:
        raise ValueError("Selected offer exceeds approved spending limits.")
    key = os.environ.get("VAST_API_KEY","").strip()
    response = requests.put(VAST_API + f"/asks/{int(offer_id)}/", json={
        "image":"pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime",
        "label":"NEO-Hunyuan-T2V-16GB-DeepSeek-Director",
        "disk":int(os.environ.get("NEO_DISK_GB","300")),
        "runtype":"ssh_direct","cancel_unavail":True
    }, headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"}, timeout=45)
    response.raise_for_status()
    instance = response.json().get("new_contract")
    if instance is None:
        raise RuntimeError("Vast response did not confirm a new contract.")
    decision = {"instance_id":int(instance),"offer":offer,"hourly_usd":rate,
        "approved_budget_usd":budget,"approved_hours":hours,"selected_by":"DeepSeek Director","rental_confirmed":True}
    target = os.environ.get("NEO_DIRECTOR_GPU_DECISION_PATH", "").strip()
    if not target:
        try:
            requests.delete(VAST_API+f"/instances/{int(instance)}/",
                headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},timeout=30)
        finally:
            raise RuntimeError("NEO_DIRECTOR_GPU_DECISION_PATH is missing; rental termination was requested.")
    try:
        decision_file = Path(target)
        decision_file.parent.mkdir(parents=True, exist_ok=True)
        decision_file.write_text(json.dumps(decision,indent=2,default=str)+"\n",encoding="utf-8")
    except Exception as save_error:
        try:
            requests.delete(VAST_API+f"/instances/{int(instance)}/",
                headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},timeout=30)
        finally:
            raise RuntimeError("GPU rental handoff save failed; termination was requested. "+str(save_error))
    VAST_RENTED = True
    return {"rental_confirmed":True,"instance_id":int(instance),"gpu_name":offer.get("gpu_name"),
        "hourly_usd":rate,"budget_usd":budget,"max_hours":hours,"decision_saved":str(decision_file)}



def generate_english_voice(args: dict[str, Any]) -> dict[str, Any]:
    """Let DeepSeek choose the spoken English dialogue and free Piper voice before rental."""
    global AUDIO_READY
    dialogue = str(args.get("dialogue") or os.environ.get("NEO_DEFAULT_DIALOGUE","")).strip()
    voice = str(args.get("voice") or os.environ.get("NEO_DEFAULT_VOICE","en_US-lessac-medium")).strip()
    if not dialogue or len(dialogue) > 3000:
        raise ValueError("English dialogue must contain 1-3000 characters.")
    if not voice.startswith(("en_US-","en_GB-")):
        raise ValueError("Only free English Piper voices are allowed.")
    output = os.environ.get("NEO_AUDIO_OUTPUT_PATH","").strip()
    if not output:
        raise RuntimeError("English audio output path is not configured.")
    existing = Path(output)
    if existing.is_file() and existing.stat().st_size >= 44:
        AUDIO_READY = True
        return {"audio_ready":True,"existing_verified_wav":True,"path":str(existing),
            "bytes":existing.stat().st_size,"method":"existing free English Piper WAV"}
    result = subprocess.run([sys.executable,"scripts/english_voice.py","--text",dialogue,
        "--voice",voice,"--output",output],capture_output=True,text=True,timeout=360,check=False)
    if result.returncode != 0:
        raise RuntimeError("Piper voice generation failed: "+redact((result.stderr or result.stdout or "")[-3000:]))
    path = Path(output)
    if not path.is_file() or path.stat().st_size < 44:
        raise RuntimeError("Piper did not produce a valid English WAV.")
    AUDIO_READY = True
    return {"audio_ready":True,"dialogue":dialogue,"voice":voice,"path":str(path),
        "bytes":path.stat().st_size,"method":"offline free Piper English TTS"}


def fetch_source(url: str) -> dict[str, str]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Only HTTPS source URLs can be fetched.")
    if parsed.hostname and (parsed.hostname.endswith(".local") or parsed.hostname in {"localhost", "127.0.0.1"}):
        raise ValueError("Local/private source URLs are not permitted.")
    response = requests.get(
        url, headers={"User-Agent": "Mozilla/5.0 NEO-Director/1.0"},
        timeout=25, allow_redirects=True,
    )
    response.raise_for_status()
    # Keep evidence compact and remove script/style markup without extra dependencies.
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", response.text)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
    text = re.sub(r"\s+", " ", text).strip()
    return {"url": response.url, "status": str(response.status_code), "content": text[:10000]}


def _remote(ssh: list[str], command: str, timeout: int = 90) -> str:
    result = subprocess.run(
        ssh + ["bash -lc " + __import__("shlex").quote(command)],
        text=True, capture_output=True, timeout=timeout, check=False,
    )
    output = (result.stdout or "") + (("\n" + result.stderr) if result.stderr else "")
    if result.returncode:
        raise RuntimeError(f"GPU action failed exit={result.returncode}: {output[-5000:]}")
    return output[-MAX_TOOL_OUTPUT:]


def execute_gpu_action(name: str, args: dict[str, Any], ssh: list[str]) -> str:
    """Execute named operational actions through the authenticated worker controller."""
    instance_id = str(os.environ.get("NEO_GPU_INSTANCE_ID","")).strip()
    status_file = f"/tmp/neo-hunyuan-generation-{instance_id}.exit"
    pid_file = f"/tmp/neo-hunyuan-generation-{instance_id}.pid"
    lock_file = f"/tmp/neo-hunyuan-generation-{instance_id}.lock"
    commands = {
        "gpu_health": (
            "echo '[GPU]'; nvidia-smi; echo '[DISK]'; df -h /workspace/neo-data; "
            "echo '[MEMORY]'; free -h; echo '[PROCESSES]'; ps -eo pid,etime,%cpu,%mem,cmd --sort=-%cpu | head -n 18",
            45,
        ),
        "gpu_logs": (
            "for f in /tmp/neo-hunyuan-generation.log /tmp/neo-hunyuan-generation-*.exit; do "
            "[ -f \"$f\" ] && { echo ===$f===; tail -n 160 \"$f\"; }; done",
            45,
        ),
        "gpu_generation_status": (
            "if [ -f " + __import__("shlex").quote(status_file) + " ]; then echo HUNYUAN_EXIT_CODE=$(cat " + __import__("shlex").quote(status_file) + "); "
            "elif [ -s " + __import__("shlex").quote(pid_file) + " ] && kill -0 $(cat " + __import__("shlex").quote(pid_file) + ") 2>/dev/null; then echo HUNYUAN_PROCESS_STATE=alive; "
            "else echo HUNYUAN_PROCESS_STATE=dead; fi; "
            "tail -n 100 /tmp/neo-hunyuan-generation.log 2>/dev/null || true; "
            "find /workspace/neo-data/outputs/hunyuan -maxdepth 1 -type f -name '*.mp4' -printf '%s %p\\n' 2>/dev/null | head -n 10",
            60,
        ),
        "gpu_disk_assets": (
            "echo '[MODEL ASSETS]'; find /workspace/neo-data/models/hunyuanvideo15/ckpts -maxdepth 4 -type f "
            "-printf '%s %p\\n' 2>/dev/null | head -n 120; "
            "echo '[PARTIALS]'; find /workspace/neo-data/models -type f -name '*.incomplete' "
            "-printf '%s %p\\n' 2>/dev/null | head -n 60",
            60,
        ),
        "gpu_run_regression_tests": (
            "cd /workspace/neo && python -m unittest discover -s tests -p 'test_hunyuan_regressions.py' -v",
            240,
        ),
        "gpu_cuda_smoke": (
            "python3 - <<'PY'\nimport torch\nprint('torch',torch.__version__,'cuda',torch.version.cuda,'available',torch.cuda.is_available())\n"
            "assert torch.cuda.is_available()\nx=torch.randn((256,256),device='cuda',dtype=torch.float16); (x@x).sum().item(); "
            "torch.cuda.synchronize(); print('CUDA_SMOKE_OK',torch.cuda.get_device_name(0))\nPY",
            120,
        ),
    }
    if name in commands:
        command, timeout = commands[name]
        return _remote(ssh, command, timeout)
    if name == "gpu_start_generation":
        prompt = args.get("prompt")
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>3000:
            raise ValueError("A non-empty prompt up to 3000 characters is required.")
        if not instance_id:
            raise RuntimeError("NEO_GPU_INSTANCE_ID is missing; refusing to start an unbound worker job.")
        safe_prompt = __import__("shlex").quote(prompt)
        qlock = __import__("shlex").quote(lock_file)
        qpid = __import__("shlex").quote(pid_file)
        qstatus = __import__("shlex").quote(status_file)
        wrapper = (
            "exec 9>" + qlock + "; flock -n 9 || { echo HUNYUAN_LOCK_ACQUIRE_FAILED; exit 73; }; "
            "printf \"%s\\n\" \"$BASHPID\" > " + qpid + "; "
            "cd /workspace/neo && ./scripts/run_hunyuan_t2v_16gb.sh " + safe_prompt +
            "; rc=$?; printf \"%s\\n\" \"$rc\" > " + qstatus + "; exit \"$rc\""
        )
        token_file = "/tmp/neo-hf-token-" + instance_id
        token_export = ("if [ -f " + __import__("shlex").quote(token_file) + " ]; then export HF_TOKEN=$(cat " +
            __import__("shlex").quote(token_file) + "); rm -f " + __import__("shlex").quote(token_file) + "; fi; ")
        command = (
            "cd /workspace/neo && chmod +x scripts/run_hunyuan_t2v_16gb.sh && mkdir -p /workspace/neo-data/outputs/hunyuan; "
            + token_export +
            "if [ -f " + qstatus + " ]; then echo HUNYUAN_EXISTING_EXIT=$(cat " + qstatus + "); exit 8; fi; "
            "if ! flock -n " + qlock + " -c true; then echo HUNYUAN_ALREADY_RUNNING; exit 9; fi; "
            "rm -f " + qpid + "; nohup bash -lc " + __import__("shlex").quote(wrapper) +
            " > /tmp/neo-hunyuan-generation.log 2>&1 < /dev/null & "
            "echo $! > " + qpid + "; sleep 1; "
            "if kill -0 $(cat " + qpid + ") 2>/dev/null; then echo HUNYUAN_DIRECTOR_GENERATION_STARTED pid=$(cat " + qpid + "); "
            "else echo HUNYUAN_DIRECTOR_GENERATION_LAUNCH_FAILED; exit 10; fi"
        )
        return _remote(ssh, command, 45)
    if name == "gpu_resume_generation":
        prompt = args.get("prompt")
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>3000:
            raise ValueError("A non-empty prompt up to 3000 characters is required.")
        if not instance_id:
            raise RuntimeError("NEO_GPU_INSTANCE_ID is missing; refusing to resume an unbound worker.")
        qstatus=__import__("shlex").quote(status_file)
        qpid=__import__("shlex").quote(pid_file)
        qlock=__import__("shlex").quote(lock_file)
        prepare=(
            "if [ -s "+qpid+" ] && kill -0 $(cat "+qpid+") 2>/dev/null; then echo HUNYUAN_RECOVERY_BLOCKED_PROCESS_STILL_ALIVE; exit 9; fi; "
            "if ! flock -n "+qlock+" -c true; then echo HUNYUAN_RECOVERY_BLOCKED_LOCK_HELD; exit 9; fi; "
            "if [ -f "+qstatus+" ]; then rc=$(cat "+qstatus+"); "
            "if [ \"$rc\" = \"0\" ]; then echo HUNYUAN_PREVIOUS_GENERATION_ALREADY_SUCCEEDED; exit 8; fi; "
            "rm -f "+qstatus+"; echo HUNYUAN_FAILED_STATUS_CLEARED_FOR_SAME_WORKER_RECOVERY; fi"
        )
        _remote(ssh,prepare,45)
        return execute_gpu_action("gpu_start_generation",args,ssh)
    raise ValueError(f"Unknown GPU action: {name}")


TOOLS = [
    {"type": "function", "function": {"name": "research_web", "description": "Search the public web for technical documentation, model cards, release notes and troubleshooting evidence. Return result URLs and snippets.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "research_github", "description": "Search GitHub issues and pull requests for matching bugs, fixes and upstream evidence.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "research_run_history", "description": "Retrieve the last five NEO Hunyuan GitHub Actions runs, job statuses and ordered step histories using the workflow token.", "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "fetch_source", "description": "Fetch the full readable text of a public HTTPS technical source URL.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "generate_english_voice", "description": "Generate and verify a free offline English Piper WAV. You choose the dialogue and English voice; this must succeed before GPU rental.", "parameters": {"type": "object", "properties": {"dialogue": {"type": "string"}, "voice": {"type": "string"}}, "required": ["dialogue", "voice"], "additionalProperties": False}}},
    {"type":"function","function":{"name":"vast_search_offers","description":"Search the live Vast market and return compatible RTX Ti 16GB offers within the approved hard limits.","parameters":{"type":"object","properties":{},"required":[],"additionalProperties":False}}},
    {"type":"function","function":{"name":"vast_rent_selected_offer","description":"Rent exactly one offer returned by vast_search_offers; controller rechecks spending limits and blocks duplicate rentals.","parameters":{"type":"object","properties":{"offer_id":{"type":"string"}},"required":["offer_id"],"additionalProperties":False}}},
    *[
        {"type": "function", "function": {"name": name, "description": description, "parameters": {"type": "object", "properties": ({"prompt": {"type": "string"}} if name in {"gpu_resume_generation", "gpu_start_generation"} else {}), "required": (["prompt"] if name in {"gpu_resume_generation", "gpu_start_generation"} else []), "additionalProperties": False}}}
        for name, description in [
            ("gpu_health", "Inspect GPU, CUDA driver status, disk, memory and processes on the current rented worker."),
            ("gpu_logs", "Read the current remote generation logs and exit markers."),
            ("gpu_generation_status", "Check whether a Director-launched generation is still running, read its exit code and inspect available MP4 outputs."),
            ("gpu_disk_assets", "Inventory model assets and resumable partial downloads without deleting anything."),
            ("gpu_run_regression_tests", "Run the repository Hunyuan regression tests on the current worker."),
            ("gpu_cuda_smoke", "Run a bounded CUDA tensor smoke test on the current worker."),
            ("gpu_resume_generation", "Relaunch the Hunyuan generation script on the same worker; existing complete weights are reused."),
            ("gpu_start_generation", "Start the initial Hunyuan generation on the authenticated worker; holds the same process lock and writes the same PID/exit files monitored by the runner."),
        ]
    ],
]


def run_director(error: str, context: str, mission_path: str, ssh: list[str] | None, phase: str = "recovery") -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return "DeepSeek Director unavailable: DEEPSEEK_API_KEY is not configured."
    mission = Path(mission_path).read_text(encoding="utf-8") if Path(mission_path).exists() else "NEO mission brief missing."
    director_doc = Path("docs/DEEPSEEK_GPU_DIRECTOR.md")
    director = director_doc.read_text(encoding="utf-8") if director_doc.exists() else ""
    system = (
        "You are the ONLY AI decision-maker operating NEO production. The GitHub runner is a non-AI execution, security-policy, "
        "and telemetry relay; it is not another agent and must not make GPU, model, recovery, or production decisions for you. "
        "Your named tools execute your decisions directly against the exact current Vast worker through its authenticated SSH session. "
        "You are not a passive error explainer: investigate, research, direct the current worker, verify recovery, and hand off "        "the next stage. Use the research tools for broad evidence gathering, retrieve prior NEO Actions run histories, and fetch full sources. Never pretend a tool action "
        "succeeded unless its result confirms it. Separate facts, hypotheses, and unknowns. Review the full run timeline and "
        "previous attempts before choosing a fix. Avoid repeating failed actions without new evidence. Prefer the same GPU worker; "
        "preserve model weights, partial downloads, checkpoints and logs. The worker actions are operationally powerful but "
        "intentionally named and audited; never invent shell access or bypass their interface. Do not access or request secrets. "
        "Never raise the approved budget, hourly cap, or original deadline. If the current worker is healthy and the error is "
        "recoverable, use the smallest reversible fix, test it, and if appropriate relaunch generation on that same worker. "
        "Do not claim a video was generated until the output is verified. If two materially different recovery attempts fail, "
        "or a required action would destroy data, change security, replace/destroy a GPU, or exceed approved spend, stop "
        "and return a detailed handoff for the human operator. Once the requested stage succeeds, identify and assign the next "
        "logical NEO stage in a structured handoff. Be comprehensive; include evidence URLs and exact action outcomes."
    )
    if phase == "acquire":
        system += (
            "\n\nACQUISITION DIRECTOR PHASE: You own GPU selection. Search the live Vast market, compare compatible RTX Ti 16GB offers using price, reliability, network and performance scores, then choose the best offer. You must first call generate_english_voice with your chosen English dialogue and voice, then search and compare the live offers. You may rent exactly one through vast_rent_selected_offer only after audio generation succeeds. The controller enforces hourly and total budget, VRAM, RAM and disk limits and blocks duplicate rentals. Do not ask the human to select. If no compatible offer exists, stop without renting. The 65 MB/s live network test happens after boot and before large downloads; market scores do not replace it. Never increase spending or runtime limits."
        )
    elif phase == "preflight":
        system += (
            "\\n\\nPREFLIGHT PHASE: This is a live production mission, not a test-only assignment. "
            "You selected and rented the approved RTX Ti 16GB worker through the acquisition controller. "
            "Inspect its GPU/CUDA health, existing model assets, process state and logs; research official "
            "HunyuanVideo 1.5 480p T2V requirements and the free English audio stage. "
            "If the English WAV is not already present, call generate_english_voice using the requested dialogue and voice before large model weights are downloaded. "
            "After checking GPU health and assets, inspect the instance-specific process lock and exit status. If no prior generation exists, start it yourself with gpu_start_generation. If a previous generation failed and no process is alive, recover it with gpu_resume_generation. Never duplicate a live process. The orchestrator only monitors your process. "
            "Do not rent, replace, stop, destroy, or change the worker. Report blockers clearly with evidence URLs "
            "and provide the next stage handoff. Keep all verified assets and partial downloads."
        )
    elif phase == "live":
        system += (
            "\\n\\nLIVE DIRECTOR PHASE: The Hunyuan process is already running on the approved worker. "
            "You are the active monitoring director: inspect health, generation status, logs and disk assets; "
            "research any suspicious stall or error; compare current evidence with prior attempts; and issue a "
            "clear continue/watch/escalate decision. Do not launch a second generation, kill a process, rent or "
            "destroy a GPU, delete assets, or change spending limits while the original process is alive. "
            "If the process has failed, report the evidence so the orchestrator can invoke bounded recovery."
        )
    elif phase == "final_review":
        system += (
            "\\n\\nFINAL REVIEW PHASE: The GPU work and media assembly have finished. Review the supplied run manifest, "
            "stage history, ffprobe validation and captured logs. Do not call any GPU action and do not claim lip-sync: "
            "the current delivery contains a free English Piper TTS soundtrack muxed to the video. State whether both media streams "
            "are verified, list any failed or missing stages, preserve evidence, and provide the next NEO handoff."
        )
    phase_briefs = {
        "acquire": "You own the acquisition stage. Generate the English voice first, research and compare compatible GPU offers, then select and rent exactly one. No worker exists yet; do not call worker tools. Stop without rental if no suitable offer exists.",
        "preflight": "You own worker preparation and the initial generation launch. Inspect the actual GPU, model assets and process state. Generate the English WAV if missing. Start or recover the generation on this same worker with the named action; the runner only monitors.",
        "live": "You own live supervision. Inspect current telemetry, logs, progress and assets, research any stall, and decide continue/watch/escalate without duplicating or destroying the running job.",
        "recovery": "You own same-worker diagnosis and recovery. Inspect the complete evidence, research the root cause, apply a reversible fix and resume only through the shared process contract. Never rent a replacement.",
        "final_review": "Review only the supplied final artifacts, validation and logs. State exactly what is verified and what remains unproven."
    }
    phase_brief = phase_briefs.get(phase, "Take ownership of the assigned NEO stage, use tools as needed, and provide a verified handoff.")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system + "\n\n=== NEO PERMANENT MISSION ===\n" + mission[:18000] +
         "\n\n=== DIRECTOR OPERATING CONTRACT ===\n" + director[:10000]},
        {"role": "user", "content": "=== CURRENT RUN DOSSIER ===\n" + redact(context) +
         "\n\n=== ORIGINAL ERROR / TRIGGER ===\n" + redact(error) +
         "\n\n=== YOUR PHASE ASSIGNMENT ===\n" + phase_brief +
         "\n\nOwn the assigned stage. Use the available tools, verify every action result, and return a structured report and next-agent handoff."},
    ]
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    audit_path = Path(os.environ.get("NEO_DIRECTOR_AUDIT", "neo-director-audit.jsonl"))
    actions = 0
    recovery_attempts = 0
    rental_tool_required = False
    for turn in range(MAX_TURNS):
        request_tools = TOOLS
        tool_choice: Any = "auto"
        if phase == "acquire" and rental_tool_required and not VAST_RENTED:
            # DeepSeek must finish its own rental decision after a successful
            # market search; a truncated comparison table is not a handoff.
            request_tools = [tool for tool in TOOLS
                if tool.get("function", {}).get("name") == "vast_rent_selected_offer"]
            tool_choice = {"type": "function", "function": {"name": "vast_rent_selected_offer"}}
        response = session.post(API_URL, json={
            "model": MODEL, "messages": messages, "tools": request_tools, "tool_choice": tool_choice,
            "temperature": 0.1, "max_tokens": MAX_RESPONSE_TOKENS,
        }, timeout=90)
        response.raise_for_status()
        choice = response.json()["choices"][0]["message"]
        messages.append(choice)
        calls = choice.get("tool_calls") or []
        if not calls:
            final_text = str(choice.get("content") or "").strip()
            if phase == "acquire" and rental_tool_required and not VAST_RENTED:
                raise RuntimeError("DeepSeek returned prose instead of completing its required vast_rent_selected_offer tool call; no GPU was rented.")
            if final_text:
                with audit_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "tool": "assistant_final", "arguments": "{}",
                        "ok": True, "result_summary": redact(final_text)[:3000],
                    }, ensure_ascii=False) + "\n")
                return final_text
            if phase == "acquire" and VAST_LAST_SEARCH and int(VAST_LAST_SEARCH.get("eligible_count",0)) == 0:
                return "NEO_ACQUISITION_HANDOFF: NO_COMPATIBLE_GPU_UNDER_HARD_LIMITS\\n" + json.dumps(VAST_LAST_SEARCH,ensure_ascii=False,indent=2) + "\\nNo GPU was rented. Keep the 16GB RTX Ti architecture and spending limits unchanged; request human approval before changing RAM, disk, reliability, network or price requirements."
            return "Director returned an empty final response after tool execution. Review the audit log; no unconfirmed rental is permitted."
        for call in calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            args: dict[str, Any] = {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                if name in {"research_web", "research_github", "research_run_history", "fetch_source", "generate_english_voice", "vast_search_offers", "vast_rent_selected_offer"}:
                    if name == "research_web":
                        result: Any = research_web(args["query"])
                    elif name == "research_github":
                        result = research_github(args["query"])
                    elif name == "research_run_history":
                        result = research_run_history()
                    elif name == "fetch_source":
                        result = fetch_source(args["url"])
                    elif name == "generate_english_voice":
                        if phase not in {"acquire", "preflight"}:
                            raise RuntimeError("English voice generation is available only during acquisition or preflight.")
                        result = generate_english_voice(args)
                    elif name == "vast_search_offers":
                        if phase != "acquire":
                            raise RuntimeError("Vast market search is available only during acquisition.")
                        result = vast_search_offers(args)
                    else:
                        if phase != "acquire":
                            raise RuntimeError("GPU rental is available only during acquisition.")
                        result = vast_rent_selected_offer(args)
                elif name.startswith("gpu_"):
                    if phase == "preflight" and name not in {
                        "gpu_health", "gpu_logs", "gpu_generation_status",
                        "gpu_disk_assets", "gpu_run_regression_tests", "gpu_cuda_smoke", "gpu_start_generation", "gpu_resume_generation"
                    }:
                        raise RuntimeError("Preflight permits inspection, English voice generation and one initial generation launch through the named controller action.")
                    if phase == "live" and name not in {
                        "gpu_health", "gpu_logs", "gpu_generation_status", "gpu_disk_assets"
                    }:
                        raise RuntimeError("Live monitoring cannot start/restart generation or run competing GPU workloads.")
                    if phase == "final_review":
                        raise RuntimeError("Final review has no GPU access; review the supplied completed run evidence only.")
                    if ssh is None:
                        raise RuntimeError("No authenticated SSH session to the current worker is available.")
                    if name == "gpu_resume_generation" and recovery_attempts >= 2:
                        raise RuntimeError("Director recovery limit reached: two same-worker generation attempts have already been made.")
                    result = execute_gpu_action(name, args, ssh)
                    actions += 1
                    if name == "gpu_resume_generation":
                        recovery_attempts += 1
                else:
                    raise ValueError("Tool is not available.")
                payload = {"ok": True, "result": result}
            except Exception as exc:
                payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            audit = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tool": name, "arguments": redact(json.dumps(args, ensure_ascii=False)),
                "ok": payload["ok"], "result_summary": redact(json.dumps(payload, ensure_ascii=False))[:3000],
            }
            with audit_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": json.dumps(payload, ensure_ascii=False)[:MAX_TOOL_OUTPUT]})
            if name == "vast_search_offers" and payload.get("ok"):
                result_data = payload.get("result", {})
                eligible_count = int(result_data.get("eligible_count", 0) or 0)
                if eligible_count > 0 and AUDIO_READY and not VAST_RENTED:
                    rental_tool_required = True
                    messages.append({"role": "user", "content":
                        f"Your live search returned {eligible_count} offers that passed every hard hardware, price, budget, reliability and availability filter. "
                        "You remain the sole decision-maker: compare GPU, VRAM, host RAM, disk, reliability, hourly cost, performance and network scores; "
                        "choose the strongest acceptable offer yourself; and NOW call vast_rent_selected_offer with that exact offer_id. "
                        "Do not stop after printing a comparison table. The rental tool independently rechecks all hard spending limits and permits only one rental. "
                        "If the tool rejects an offer, inspect the returned reason and choose another eligible offer if appropriate."
                    })
            if name == "vast_rent_selected_offer" and payload.get("ok"):
                rental_tool_required = False
    return f"Director reached the {MAX_TURNS}-turn tool-call limit after {actions} GPU operations. Review the audit log and resume with the full dossier."


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--error", required=True)
    parser.add_argument("--context", default="")
    parser.add_argument("--mission", default="docs/NEO_MISSION.md")
    parser.add_argument("--ssh-command-json", default="")
    parser.add_argument("--phase", choices=("acquire", "preflight", "live", "recovery", "final_review"), default="recovery")
    args = parser.parse_args()
    try:
        ssh = json.loads(args.ssh_command_json) if args.ssh_command_json else None
        if ssh is not None and (not isinstance(ssh, list) or not all(isinstance(x, str) for x in ssh)):
            raise ValueError("SSH command must be a JSON string array.")
        print("=== NEO DEEPSEEK DIRECTOR: MISSION + RESEARCH + WORKER OPERATIONS ===", flush=True)
        print(run_director(args.error, args.context, args.mission, ssh, args.phase), flush=True)
        return 0
    except Exception as exc:
        print(f"NEO_DIRECTOR_UNAVAILABLE: {type(exc).__name__}: {redact(str(exc))}", file=sys.stderr, flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
