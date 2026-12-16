#!/usr/bin/env python3
"""Budget-capped Vast runner for HunyuanVideo 1.5 T2V."""
from __future__ import annotations
import argparse, json, os, re, shlex, shutil, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import requests

API="https://console.vast.ai/api/v0"
def run(cmd, timeout=60, check=True, **kw):
    # Allow call sites to override subprocess defaults without duplicate kwargs.
    kw.setdefault("text", True)
    kw.setdefault("timeout", timeout)
    kw.setdefault("check", check)
    return subprocess.run(cmd, **kw)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prompt",required=True)
    p.add_argument("--budget-usd",type=float,default=0.50)
    p.add_argument("--max-hourly-usd",type=float,default=0.15)
    p.add_argument("--max-hours",type=float,default=1.0)
    p.add_argument("--disk-gb",type=int,default=160)
    p.add_argument("--output-dir",default="hunyuan-output")
    a=p.parse_args()
    if not (0<a.max_hourly_usd<=0.15 and 0<a.budget_usd<=1.00 and 0.25<=a.max_hours<=1.0):
        raise SystemExit("Safety cap: hourly <= $0.15, total GPU budget <= $1.00, runtime 0.25-1.0 hour.")
    if a.max_hourly_usd*a.max_hours*1.25>a.budget_usd:
        raise SystemExit("Budget does not cover hourly cap x runtime plus 25% reserve.")
    deadline=float(os.environ.get("NEO_GPU_DEADLINE_MONOTONIC", "0") or 0)
    if deadline <= 0:
        deadline=time.monotonic()+a.max_hours*3600
        os.environ["NEO_GPU_DEADLINE_MONOTONIC"]=str(deadline)
    def remaining_seconds(stage, cap=None):
        left=deadline-time.monotonic()
        if left<=0:
            raise TimeoutError(f"Total GPU rental time cap reached before {stage}.")
        return min(left,cap) if cap is not None else left
    hf_token=os.environ.get("HF_TOKEN","").strip()
    if not hf_token:
        raise SystemExit("HF_TOKEN secret is missing. Add the Hugging Face read token as repository secret HF_TOKEN before renting a GPU.")
    key=os.environ.get("VAST_API_KEY","").strip()
    if not key: raise SystemExit("VAST_API_KEY secret is missing.")
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise SystemExit("DEEPSEEK_API_KEY secret is missing; refusing to rent without the NEO Director.")

    s=requests.Session(); s.headers.update({"Authorization":f"Bearer {key}","Content-Type":"application/json"})
    def api(method,path,payload=None,timeout=45):
        r=s.request(method,API+path,json=payload,timeout=timeout)
        if not r.ok: raise RuntimeError(f"Vast API {method} {path}: HTTP {r.status_code} {r.text[:500]}")
        return r.json() if r.text.strip() else {}

    # Durable worker metadata lives in the repository; SSH private material
    # is supplied only through the NEO_GPU_SSH_PRIVATE_KEY Actions secret.
    persistent_key = os.environ.get("NEO_GPU_SSH_PRIVATE_KEY", "").strip()
    persistent_mode = bool(persistent_key)
    # A persistent key is optional for a brand-new worker: generate an
    # ephemeral Ed25519 key for this run. If a saved worker already exists,
    # the guard below still requires the original persistent key before reuse.
    state_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    state_branch = os.environ.get("GITHUB_REF_NAME", "hunyuan-t2v-16gb")
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not state_repo or not gh_token:
        raise SystemExit("GITHUB_REPOSITORY and GITHUB_TOKEN are required to persist the worker identity safely.")
    state_url = f"https://api.github.com/repos/{state_repo}/contents/neo-vast-worker-state.json"
    gh = requests.Session()
    if gh_token:
        gh.headers.update({"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json",
                           "X-GitHub-Api-Version": "2022-11-28"})
    def read_worker_state():
        if not (state_repo and gh_token):
            return None
        response = gh.get(state_url, params={"ref": state_branch}, timeout=25)
        if response.status_code == 404:
            return None
        if not response.ok:
            raise RuntimeError(f"Persistent worker state read failed: HTTP {response.status_code}")
        import base64
        payload = response.json()
        raw = base64.b64decode(payload.get("content", "")).decode("utf-8")
        return json.loads(raw), payload.get("sha")
    def write_worker_state(data):
        if not (persistent_mode and state_repo and gh_token):
            raise RuntimeError("Persistent mode requires GITHUB_TOKEN and GITHUB_REPOSITORY.")
        import base64
        current = gh.get(state_url, params={"ref": state_branch}, timeout=25)
        sha = current.json().get("sha") if current.status_code == 200 else None
        if current.status_code not in (200, 404):
            raise RuntimeError(f"Persistent worker state lookup failed: HTTP {current.status_code}")
        body = {"message": "Persist NEO Vast worker identity", "branch": state_branch,
                "content": base64.b64encode((json.dumps(data, indent=2) + "\n").encode()).decode()}
        if sha:
            body["sha"] = sha
        saved = gh.put(state_url, json=body, timeout=25)
        if not saved.ok:
            raise RuntimeError(f"Persistent worker state write failed: HTTP {saved.status_code} {saved.text[:300]}")
    def clear_worker_state():
        current = gh.get(state_url, params={"ref": state_branch}, timeout=25)
        if current.status_code == 404:
            return
        if not current.ok:
            raise RuntimeError(f"Persistent worker state clear lookup failed: HTTP {current.status_code}")
        deleted = gh.delete(state_url, json={"message": "Clear completed NEO Vast worker state",
                            "sha": current.json()["sha"], "branch": state_branch}, timeout=25)
        if not deleted.ok:
            raise RuntimeError(f"Persistent worker state clear failed: HTTP {deleted.status_code} {deleted.text[:300]}")

    # Read-only account telemetry. Never print API keys or the full account payload.
    _last_balance_log = 0.0
    def log_vast_balance(stage, force=False):
        nonlocal _last_balance_log
        now = time.monotonic()
        if not force and now - _last_balance_log < 60:
            return
        try:
            account = api("GET", "/users/current/", timeout=20)
            balance = account.get("balance")
            credit = account.get("credit")
            def money(value):
                try: return f"{float(value):.4f}"
                except (TypeError, ValueError): return "unavailable"
            print(
                f"VAST_ACCOUNT_BALANCE stage={stage} balance_usd={money(balance)} "
                f"credit_usd={money(credit)}",
                flush=True
            )
            _last_balance_log = now
        except Exception as balance_error:
            print(f"VAST_ACCOUNT_BALANCE_UNAVAILABLE stage={stage} error={type(balance_error).__name__}: {balance_error}", flush=True)

    log_vast_balance("before_market_search", force=True)

    blacklist_path=Path("gpu-host-blacklist.json")
    try:
        blacklist_data=json.loads(blacklist_path.read_text()) if blacklist_path.exists() else {"hosts":[]}
    except Exception as exc:
        raise RuntimeError(f"Cannot read GPU host blacklist safely: {exc}")
    blocked=blacklist_data.get("hosts",[])
    transient_failed_offers=set(filter(None,os.environ.get("NEO_ATTEMPTED_OFFER_IDS","").split(",")))
    def host_identity(o):
        geo=o.get("geolocation") or o.get("location") or {}
        if not isinstance(geo,dict): geo={"raw":str(geo)}
        machine=str(o.get("machine_id") or "")
        host=str(o.get("host_id") or "")
        parts=[machine,host,str(geo.get("country","")),str(geo.get("region","")),str(geo.get("city","")),
               str(o.get("gpu_name","")),str(o.get("cpu_name","")),str(o.get("cpu_arch",""))]
        return {"machine_id":machine,"host_id":host,"geolocation":geo,
                "gpu_name":str(o.get("gpu_name","")),"cpu_name":str(o.get("cpu_name","")),
                "cpu_arch":str(o.get("cpu_arch","")),"fingerprint":"|".join(parts)}
    def is_blacklisted(o):
        ident=host_identity(o)
        for entry in blocked:
            if ident["machine_id"] and entry.get("machine_id")==ident["machine_id"]: return True
            if ident["host_id"] and entry.get("host_id")==ident["host_id"]: return True
            if ident["fingerprint"] and entry.get("fingerprint")==ident["fingerprint"]: return True
        return False
    def persist_blacklist(offer, measured_mbps):
        ident=host_identity(offer)
        if not ident["machine_id"] and not ident["host_id"]:
            raise RuntimeError("Cannot persistently blacklist slow host: Vast offer omitted machine_id and host_id.")
        entry={**ident,"reason":"download speed below 65 MB/s","measured_MBps":round(measured_mbps,2),
               "threshold_MBps":65,"blacklisted_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        if not any((entry["machine_id"] and x.get("machine_id")==entry["machine_id"]) or
                   (entry["host_id"] and x.get("host_id")==entry["host_id"]) for x in blocked):
            blocked.append(entry)
        blacklist_data["hosts"]=blocked
        token=os.environ.get("GITHUB_TOKEN","").strip()
        repo=os.environ.get("GITHUB_REPOSITORY","")
        branch=os.environ.get("GITHUB_REF_NAME","hunyuan-t2v-16gb")
        if not token or not repo:
            raise RuntimeError("GITHUB_TOKEN/GITHUB_REPOSITORY missing; cannot persist slow-host blacklist.")
        gh=requests.Session()
        gh.headers.update({"Authorization":f"Bearer {token}","Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
        url=f"https://api.github.com/repos/{repo}/contents/gpu-host-blacklist.json"
        current=gh.get(url,params={"ref":branch},timeout=30)
        sha=None
        if current.status_code==200: sha=current.json().get("sha")
        elif current.status_code!=404: raise RuntimeError(f"Blacklist read failed: HTTP {current.status_code} {current.text[:300]}")
        import base64
        payload={"message":f"Blacklist slow Vast GPU host {ident['machine_id'] or ident['host_id']}",
                 "content":base64.b64encode((json.dumps(blacklist_data,indent=2)+"\n").encode()).decode(),
                 "branch":branch}
        if sha: payload["sha"]=sha
        saved=gh.put(url,json=payload,timeout=30)
        if not saved.ok: raise RuntimeError(f"Blacklist persistence failed: HTTP {saved.status_code} {saved.text[:500]}")
        # Keep the checked-out runner's local copy in sync so execv retries
        # cannot immediately rent the same host again before a new checkout.
        blacklist_path.write_text(json.dumps(blacklist_data, indent=2) + "\n")
        print(f"GPU_HOST_BLACKLISTED machine_id={ident['machine_id']} host_id={ident['host_id']} location={json.dumps(ident['geolocation'],sort_keys=True)} gpu={ident['gpu_name']} cpu={ident['cpu_name']} speed_MBps={measured_mbps:.2f}",flush=True)
    def find_candidates():
        # Search the broad rentable/verified Vast market first. Compatibility
        # is decided locally so GPU model names are never pre-filtered.
        offers=api("POST","/bundles/",{
            "num_gpus":{"eq":1},
            "verified":{"eq":True},"rentable":{"eq":True},"rented":{"eq":False},
            "type":"ondemand","limit":1000,
            "order":[["dph_total","asc"]]
        }).get("offers",[])
        found=[]; skipped=0; transient_skipped=0
        rejected={k:0 for k in ("gpu_family","vram","system_ram","disk","reliability","price","budget","verification","rentable","rented")}
        for o in offers:
            offer_id=str(o.get("id",""))
            if offer_id in transient_failed_offers:
                transient_skipped+=1
                continue
            rate=float(o.get("dph_total",o.get("dph",0)) or 0)
            # Preserve the existing Hunyuan 16GB execution architecture.
            # Accept only strong RTX 16GB-class cards; VRAM is checked separately.
            gpu_ram=float(o.get("gpu_ram",0) or 0)
            cpu_ram=float(o.get("cpu_ram",0) or 0)
            disk_gb=float(o.get("disk_space",0) or 0)
            reliability=float(o.get("reliability",o.get("reliability2",0)) or 0)
            gpu_name=str(o.get("gpu_name","")).upper()
            # Search every verified rentable GPU model. Compatibility is based
            # on the required 16GB VRAM class and system/host constraints, not
            # a hard-coded vendor or model-name shortlist.
            checks={
                "gpu_family":("RTX" in gpu_name and "TI" in gpu_name),
                "vram":15*1024 <= gpu_ram <= 17*1024,
                "system_ram":cpu_ram >= 64*1024,
                "disk":disk_gb >= max(a.disk_gb,300),
                "reliability":reliability >= 0.99,
                "price":0 < rate <= a.max_hourly_usd,
                "budget":rate*a.max_hours*1.25 <= a.budget_usd,
                "verification":bool(o.get("verified", o.get("verification")=="verified")),
                "rentable":bool(o.get("rentable", True)),
                "rented":not bool(o.get("rented", False)),
            }
            failed=[key for key,ok in checks.items() if not ok]
            if failed:
                for key in failed:
                    rejected[key]+=1
                continue
            if is_blacklisted(o):
                skipped+=1
                continue
            found.append((rate,-reliability,o))
        # Rank all compatible 16GB GPUs by Vast's live performance score,
        # then bandwidth, reliability, and price. The measured 65 MB/s probe
        # remains mandatory before any source/weight transfer.
        found.sort(key=lambda x:(
            -float(x[2].get("dlperf",0) or 0),
            -float(x[2].get("inet_down",0) or 0),
            x[1],x[0]
        ))
        print(
            f"VAST_MARKET_SEARCH_COMPLETE returned_offers={len(offers)} "
            f"compatible_offers={len(found)} rejected_by_filter={json.dumps(rejected,sort_keys=True)} "
            f"blacklisted_filtered={skipped} attempted_filtered={transient_skipped} "
            f"search_limit=1000 gpu_class=verified_RTX_Ti_16GB_only",
            flush=True
        )
        return found
    worker_state_record = read_worker_state() if (state_repo and gh_token) else None
    existing_state = worker_state_record[0] if worker_state_record else None
    existing_instance = str(existing_state.get("instance_id")) if existing_state else ""
    if existing_state and not persistent_mode:
        raise SystemExit("PERSISTENT_WORKER_KEY_MISSING: add repository secret NEO_GPU_SSH_PRIVATE_KEY before reconnecting; existing worker state is retained and no replacement GPU will be rented.")
    existing_expiry = float(existing_state.get("expires_at_epoch", 0) or 0) if existing_state else 0
    if existing_state and existing_expiry <= time.time():
        print(f"PERSISTED_WORKER_EXPIRED instance={existing_instance}; refusing reuse past its original approved expiry.", flush=True)
        api("DELETE", f"/instances/{int(existing_instance)}/")
        clear_worker_state()
        existing_state = None
        existing_instance = ""
    if existing_state:
        # A saved contract is reused only if its original approval still covers
        # the rate and expiry. Never silently extend its lifetime on a new run.
        saved_rate = float(existing_state.get("hourly_usd", 0) or 0)
        if saved_rate <= 0 or saved_rate > a.max_hourly_usd:
            raise SystemExit("PERSISTED_WORKER_RATE_EXCEEDS_CURRENT_APPROVAL; worker state retained. Increase approval explicitly or expire/stop it.")
        deadline = min(deadline, time.monotonic() + max(0, existing_expiry - time.time()))
        print(f"PERSISTED_WORKER_RECONNECT instance={existing_instance} remaining_seconds={max(0,existing_expiry-time.time()):.0f}", flush=True)
        candidates = []
    else:
        # DeepSeek performs the live market search, selects the offer, and rents it
        # through the controller-validated Vast tools during the acquire phase.
        candidates=[]
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix="neo-hunyuan-")); instance=None; agent=False
    preserve_instance = False
    recovered_success = False
    # Keep failure reporting safe when DeepSeek correctly declines every offer.
    selected = None
    try:
        env=os.environ.copy()
        ag=run(["ssh-agent","-s"],capture_output=True)
        for k,v in re.findall(r"(SSH_AUTH_SOCK|SSH_AGENT_PID)=([^;]+);",ag.stdout): env[k]=v
        if "SSH_AUTH_SOCK" not in env: raise RuntimeError("ssh-agent failed")
        agent=True
        run(["vastai","set","api-key",key],env=env)
        kp=temp/"key"
        if persistent_mode:
            kp.write_text(persistent_key + "\n", encoding="utf-8")
            kp.chmod(0o600)
            pub = run(["ssh-keygen","-y","-f",str(kp)],capture_output=True).stdout.strip()
            if not pub:
                raise RuntimeError("NEO_GPU_SSH_PRIVATE_KEY is invalid or passphrase protected.")
        else:
            run(["ssh-keygen","-q","-t","ed25519","-N","","-f",str(kp)])
            pub = Path(str(kp)+".pub").read_text().strip()
        if not existing_state:
            run(["vastai","create","ssh-key",pub],env=env)
        director_rental=None
        if not existing_state:
            decision_path=temp/"deepseek-gpu-decision.json"
            acquire_env=env.copy()
            acquire_env.update({
                "NEO_MAX_HOURLY_USD":str(a.max_hourly_usd),
                "NEO_BUDGET_USD":str(a.budget_usd),
                "NEO_MAX_HOURS":str(a.max_hours),
                "NEO_DISK_GB":str(max(a.disk_gb,300)),
                "NEO_DIRECTOR_GPU_DECISION_PATH":str(decision_path),
                "NEO_AUDIO_OUTPUT_PATH":str(out/"dialogue.wav"),
                "NEO_DEFAULT_DIALOGUE":os.environ.get("ENGLISH_DIALOGUE","Hey, my friend! Welcome to Zimbabwe. Today is a beautiful day in the bush."),
                "NEO_DEFAULT_VOICE":os.environ.get("PIPER_VOICE","en_US-lessac-medium")
            })
            acquire_context={
                "mission":"Select and rent the best verified RTX Ti 16GB GPU for the HunyuanVideo 1.5 production job.",
                "video_prompt":a.prompt,
                "default_english_dialogue":acquire_env["NEO_DEFAULT_DIALOGUE"],
                "default_english_voice":acquire_env["NEO_DEFAULT_VOICE"],
                "audio_output_path":str(out/"dialogue.wav"),
                "hard_limits":{"max_hourly_usd":a.max_hourly_usd,"total_budget_usd":a.budget_usd,
                    "max_hours":a.max_hours,"minimum_vram_gib":15,"maximum_vram_gib":17,
                    "minimum_system_ram_gib":64,"minimum_disk_gb":max(a.disk_gb,300),
                    "minimum_measured_network_MBps":65},
                "instruction":"Research and compare compatible offers. You own the selection. Rent exactly one using your Vast tools only after selecting it. Do not change architecture or spending limits."
            }
            acquire_cmd=[sys.executable,"scripts/deepseek_agent.py","--phase","acquire",
                "--error","Start the production mission by selecting and renting the best compatible RTX Ti 16GB GPU.",
                "--context",json.dumps(acquire_context,ensure_ascii=False),
                "--mission","docs/NEO_MISSION.md"]
            acquire_env["NEO_DIRECTOR_AUDIT"]=str(Path(a.output_dir)/"neo-director-acquisition-audit.jsonl")
            print("NEO_DEEPSEEK_GPU_ACQUISITION_STARTING; DeepSeek owns market selection and rental decision.",flush=True)
            try:
                acquire=run(acquire_cmd,env=acquire_env,capture_output=True,check=False,
                    timeout=min(240,remaining_seconds("DeepSeek GPU acquisition")))
                if acquire.stdout:
                    print(acquire.stdout[-16000:],flush=True)
                if acquire.stderr:
                    print("DEEPSEEK_ACQUISITION_STDERR="+acquire.stderr[-6000:],flush=True)
            except subprocess.TimeoutExpired as acquire_timeout:
                print("DEEPSEEK_ACQUISITION_TIMEOUT; checking durable rental handoff before deciding.",flush=True)
                if not decision_path.is_file():
                    raise RuntimeError("DeepSeek acquisition timed out without a confirmed rental handoff; no runner fallback rental will occur.") from acquire_timeout
            if not decision_path.is_file():
                raise RuntimeError("DeepSeek did not complete a confirmed GPU rental. No orchestrator fallback rental will occur.")
            director_rental=json.loads(decision_path.read_text(encoding="utf-8"))
            if not director_rental.get("rental_confirmed") or not director_rental.get("instance_id"):
                raise RuntimeError("DeepSeek GPU acquisition decision is incomplete; rental cannot be assumed.")
            print("NEO_DEEPSEEK_SELECTED_AND_RENTED_GPU instance="+str(director_rental["instance_id"]),flush=True)
        selected=None; last=None; attempted=set()
        if existing_state:
            instance = int(existing_instance)
            selected = existing_state.get("offer", {})
            preserve_instance = True
            current = api("GET", f"/instances/{instance}/", timeout=25)
            current = current.get("instances", current)
            if isinstance(current, list):
                current = next((x for x in current if int(x.get("id",-1)) == instance), {})
            state_status = str(current.get("actual_status") or current.get("status") or current.get("cur_state") or "").lower()
            if not current or state_status in {"dead","error","exited","deleted","stopped"}:
                clear_worker_state()
                raise RuntimeError(f"PERSISTED_WORKER_NOT_REUSABLE status={state_status or 'missing'}; state cleared; operator must dispatch a new rental.")
        elif director_rental:
            instance=int(director_rental["instance_id"])
            selected=director_rental["offer"]
            print("GPU_RENTAL_DECISION_OWNER=DeepSeek Director",flush=True)
        else:
            raise RuntimeError("No existing worker and no confirmed DeepSeek rental decision; refusing orchestrator fallback.")
        if persistent_mode and not existing_state:
            expires_at = time.time() + a.max_hours * 3600
            write_worker_state({
                "schema_version": 1, "instance_id": str(instance),
                "created_at_epoch": time.time(), "expires_at_epoch": expires_at,
                "hourly_usd": float(selected.get("dph_total", selected.get("dph", 0)) or 0),
                "offer": selected, "branch": state_branch,
                "policy": "Fixed original expiry; no automatic extension across workflow runs."
            })
            preserve_instance = True
            print(f"PERSISTENT_WORKER_STATE_SAVED instance={instance} expires_at_epoch={expires_at:.0f}", flush=True)
        rate=float(selected.get("dph_total",selected.get("dph")))
        print(f"GPU_WORKER_ACTIVE instance={instance} gpu={selected.get('gpu_name')} hourly_usd={rate:.4f} reused={bool(existing_state)}",flush=True)
        log_vast_balance("after_rental", force=True)
        print(f"GPU_RUNTIME_DEADLINE_SECONDS={max(0,deadline-time.monotonic()):.0f} remaining (shared across retries, boot, SSH, setup, downloads, generation and transfer)",flush=True)
        def get_instance():
            d=api("GET",f"/instances/{instance}/",timeout=min(15,remaining_seconds("instance status check"))); x=d.get("instances",d)
            if isinstance(x,list): return next((z for z in x if int(z.get("id",-1))==int(instance)),{})
            return x if isinstance(x,dict) else {}
        def stage(message):
            print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}] {message}",flush=True)
        def discover_ssh(st):
            opts=["-i",str(kp),"-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=no",
                  "-o","UserKnownHostsFile=/dev/null","-o","ConnectTimeout=6",
                  "-o","ServerAliveInterval=5","-o","ServerAliveCountMax=1"]
            # Prefer the live SSH host/port returned by the instance record.
            # Vast's ssh-url CLI can briefly return a stale public-IP mapping
            # while the API already advertises the current ssh*.vast.ai endpoint.
            host=str(st.get("ssh_host") or "").strip()
            port=st.get("ssh_port")
            candidates=[]
            if host and port:
                candidates.append(["ssh",*opts,"-p",str(port),f"root@{host}"])
            value=run(["vastai","ssh-url",str(instance)],env=env,capture_output=True,
                      check=False,timeout=min(18,remaining_seconds("SSH endpoint discovery"))).stdout.strip()
            if value:
                if value.startswith("ssh://"):
                    from urllib.parse import urlparse
                    u=urlparse(value)
                    cli=["ssh",*opts,"-p",str(u.port),f"{u.username or 'root'}@{u.hostname}"]
                else:
                    toks=shlex.split(value)
                    toks=toks[1:] if toks and toks[0]=="ssh" else toks
                    cli=["ssh",*opts,*toks] if toks else None
                if cli and cli not in candidates:
                    candidates.append(cli)
            for index,candidate in enumerate(candidates):
                target=" ".join(shlex.quote(x) for x in candidate[-3:])
                source="instance_api" if index==0 and host and port else "vastai_ssh_url"
                stage(f"SSH_ENDPOINT_CANDIDATE source={source} target={target}")
                try:
                    probe=run(candidate+["nvidia-smi"],env=env,capture_output=True,
                              check=False,timeout=min(10,remaining_seconds("SSH/NVIDIA endpoint probe")))
                except subprocess.TimeoutExpired:
                    stage(f"SSH_ENDPOINT_TIMEOUT source={source}; trying_next_endpoint")
                    continue
                except Exception as endpoint_error:
                    stage(f"SSH_ENDPOINT_ERROR source={source} error={type(endpoint_error).__name__}: {endpoint_error}; trying_next_endpoint")
                    continue
                if probe.returncode==0 and "NVIDIA-SMI" in (probe.stdout or ""):
                    return candidate,probe.stdout
                detail=(probe.stderr or probe.stdout or "SSH not ready").strip().replace("\n"," ")[:300]
                stage(f"SSH_ENDPOINT_REJECTED source={source} exit_code={probe.returncode} detail={detail}")
            return None,None
        # SSH startup is a transient condition, not a fatal step. Keep retrying
        # the SAME rented worker with a progressively longer backoff until the
        # already-approved rental deadline. Each retry refreshes Vast status and
        # the SSH endpoint; no replacement rental or model download is triggered.
        ready_deadline=deadline
        ssh_base=None
        last_status=""
        ssh_retry_delays=(60,120,300,600)
        ssh_retry_index=0
        while time.monotonic()<ready_deadline:
            st=get_instance()
            actual=str(st.get("actual_status") or "").lower()
            generic=str(st.get("status") or "").lower()
            cur=str(st.get("cur_state") or "").lower()
            status=actual or generic or cur or "unknown"
            if status!=last_status:
                stage(f"GPU_STATUS_CHANGED actual_status={actual or 'n/a'} status={generic or 'n/a'} cur_state={cur or 'n/a'}")
                last_status=status
            stage("GPU_INSTANCE_DETAILS "+json.dumps({
                "id":st.get("id",instance),"gpu_name":st.get("gpu_name") or selected.get("gpu_name"),
                "gpu_ram":st.get("gpu_ram"),"public_ipaddr":st.get("public_ipaddr"),
                "ssh_host":st.get("ssh_host"),"ssh_port":st.get("ssh_port"),
                "intended_status":st.get("intended_status"),"status":generic,
                "actual_status":actual,"cur_state":cur
            },sort_keys=True,default=str))
            if status in ("dead","error","exited","deleted","stopped"):
                raise RuntimeError(f"Instance failed: actual_status={actual} status={generic} cur_state={cur}")
            stage("SSH_ENDPOINT_DISCOVERY_REFRESH")
            try:
                candidate,probe_output=discover_ssh(st)
                if candidate:
                    ssh_base=candidate
                    stage("GPU_READY_SSH_AND_NVIDIA_VERIFIED status_label="+status)
                    print(probe_output,flush=True)
                    break
                stage("SSH_ENDPOINTS_NOT_READY_YET; same worker retained")
            except subprocess.TimeoutExpired:
                stage("SSH_PROBE_TIMEOUT; same worker retained")
            except Exception as probe_error:
                stage(f"SSH_PROBE_ERROR {type(probe_error).__name__}: {probe_error}; same worker retained")
            delay=ssh_retry_delays[min(ssh_retry_index,len(ssh_retry_delays)-1)]
            ssh_retry_index=min(ssh_retry_index+1,len(ssh_retry_delays)-1)
            left=remaining_seconds("GPU boot and SSH readiness wait")
            stage(f"SSH_RETRY_SCHEDULED attempt={ssh_retry_index} next_check_seconds={min(delay,left):.0f} backoff_seconds={delay}; refreshing provider state and endpoint on next attempt")
            time.sleep(min(delay,left))
        if not ssh_base:
            raise TimeoutError("Approved GPU rental deadline reached before SSH plus nvidia-smi became ready; no replacement GPU was rented and no model weights were downloaded.")
        # Benchmark before source transfer/model download: four concurrent 16 MiB streams.
        # Each of three endpoint attempts is bounded to about six seconds.
        print("STARTING_PRE_DOWNLOAD_SPEED_TEST threshold_MBps=65 max_total_bytes=67108864 endpoints=3",flush=True)
        speed_script = r"""python3 - <<'PY'
import concurrent.futures, time, urllib.request, urllib.error
ENDPOINTS = [
    ("cloudflare", "https://speed.cloudflare.com/__down?bytes=16777216"),
    ("ovh", "https://proof.ovh.net/files/100Mb.dat"),
    ("hetzner", "https://speed.hetzner.de/100MB.bin"),
]
LIMIT = 16 * 1024 * 1024
def fetch(url):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
            "Cache-Control": "no-cache",
            "Range": f"bytes=0-{LIMIT-1}",
            "Referer": "https://speed.cloudflare.com/",
        },
    )
    started = time.monotonic()
    total = 0
    try:
        with urllib.request.urlopen(req, timeout=6) as response:
            while total < LIMIT:
                chunk = response.read(min(1024 * 1024, LIMIT - total))
                if not chunk:
                    break
                total += len(chunk)
            return total, time.monotonic() - started, getattr(response, "status", 200), ""
    except urllib.error.HTTPError as exc:
        return 0, time.monotonic() - started, exc.code, f"HTTP {exc.code}"
    except Exception as exc:
        return 0, time.monotonic() - started, 0, f"{type(exc).__name__}: {exc}"
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for label, url in ENDPOINTS:
        started = time.monotonic()
        results = list(pool.map(lambda _: fetch(url), range(4)))
        elapsed = time.monotonic() - started
        total = sum(item[0] for item in results)
        statuses = sorted(set(item[2] for item in results))
        errors = sorted(set(item[3] for item in results if item[3]))
        mbps = (total / 1_000_000) / elapsed if elapsed > 0 else 0.0
        print(
            f"NETWORK_PROBE_ENDPOINT name={label} bytes={total} elapsed_seconds={elapsed:.3f} "
            f"download_MBps={mbps:.2f} statuses={statuses} errors={errors}",
            flush=True,
        )
        if total >= 60 * 1024 * 1024:
            print(
                f"PRE_DOWNLOAD_SPEED_TEST endpoint={label} bytes={total} "
                f"elapsed_seconds={elapsed:.3f} download_MBps={mbps:.2f}",
                flush=True,
            )
            if mbps < 65:
                raise SystemExit(f"SLOW_GPU_HOST: {mbps:.2f} MB/s is below the strict 65 MB/s minimum")
            break
    else:
        raise SystemExit(
            "NETWORK_PROBE_UNAVAILABLE: all speed-test endpoints were blocked, incomplete, or unreachable; "
            "no throughput conclusion can safely be made."
        )
PY"""
        print("STARTING_PRE_DOWNLOAD_SPEED_TEST threshold_MBps=65 test_bytes=67108864 max_seconds=40",flush=True)
        try:
            speed_result=run(ssh_base+["bash -lc "+shlex.quote(speed_script)],env=env,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                             check=False,timeout=min(40,remaining_seconds("pre-download network speed test")))
            speed_output=speed_result.stdout or ""
            speed_failed=(speed_result.returncode != 0)
        except subprocess.TimeoutExpired as speed_timeout:
            raw=speed_timeout.stdout or ""
            speed_output=raw.decode("utf-8",errors="replace") if isinstance(raw,bytes) else str(raw)
            speed_failed=True
            failed_offer_id=str(selected.get("id",""))
            if failed_offer_id:
                transient_failed_offers.add(failed_offer_id)
                os.environ["NEO_ATTEMPTED_OFFER_IDS"]=",".join(sorted(transient_failed_offers))
            print(f"PRE_DOWNLOAD_SPEED_TEST_TIMEOUT: inconclusive probe; retrying another offer without permanently blacklisting this host. offer_id={failed_offer_id}",flush=True)
            speed_output += "\nNETWORK_PROBE_TIMEOUT_RETRY_REQUIRED"
        print(speed_output,flush=True)
        if speed_failed:
            if "NETWORK_PROBE_UNAVAILABLE" in speed_output:
                failed_offer_id=str(selected.get("id",""))
                if failed_offer_id:
                    transient_failed_offers.add(failed_offer_id)
                    os.environ["NEO_ATTEMPTED_OFFER_IDS"]=",".join(sorted(transient_failed_offers))
                print(f"NETWORK_PROBE_UNAVAILABLE_RETRY_REQUIRED offer_id={failed_offer_id}; host not blacklisted because throughput was not measured.",flush=True)
                raise RuntimeError("NETWORK_PROBE_UNAVAILABLE_RETRY_REQUIRED: all probe endpoints were blocked or unavailable; moving to another offer without blacklisting this host.")
            match=re.search(r"download_MBps=([0-9.]+)",speed_output)
            measured=float(match.group(1)) if match else 0.0
            # Timeouts, incomplete transfers and slow throughput all follow
            # the same safe path: persist host blacklist, destroy, then retry.
            persist_blacklist(selected,measured)
            print(f"SLOW_HOST_RETRY_REQUIRED measured_MBps={measured:.2f} threshold_MBps=65 reason=timeout_or_failed_probe",flush=True)
            raise RuntimeError(f"SLOW_HOST_RETRY_REQUIRED: host measured {measured:.2f} MB/s below 65 MB/s; host blacklisted; trying another GPU host.")
        source=subprocess.Popen(["git","archive","--format=tar.gz","HEAD"],stdout=subprocess.PIPE)
        recv=subprocess.Popen(ssh_base+["bash -lc "+shlex.quote("mkdir -p /workspace/neo && tar -xzf - -C /workspace/neo")],stdin=source.stdout)
        source.stdout.close()
        if recv.wait(timeout=min(300,remaining_seconds("source transfer")))!=0 or source.wait(timeout=min(60,remaining_seconds("source archive completion")))!=0: raise RuntimeError("Source transfer failed.")
        # Transfer HF credentials over SSH stdin into a mode-600 temporary
        # file; never place the token in a command argument or Actions log.
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        hf_token_file = f"/tmp/neo-hf-token-{instance}"
        if hf_token:
            token_write = run(ssh_base+["umask 077 && cat > "+shlex.quote(hf_token_file)],
                              env=env, input=hf_token, capture_output=True,
                              timeout=min(30,remaining_seconds("secure Hugging Face token transfer")))
            if token_write.returncode:
                raise RuntimeError("Could not securely transfer Hugging Face token to GPU.")
        # DeepSeek receives the full production mission and inspects the actual
        # rented RTX Ti worker before the first large model download.
        director_context = {
            "objective": "Deliver one complete playable MP4 with HunyuanVideo 1.5 visuals and a separately generated free English Piper soundtrack.",
            "video_prompt": a.prompt,
            "selected_gpu": selected.get("gpu_name"),
            "gpu_vram_mb": selected.get("gpu_ram"),
            "hourly_usd": selected.get("dph_total", selected.get("dph")),
            "instance_id": instance,
            "network_preflight": speed_output[-5000:],
            "model": "tencent/HunyuanVideo-1.5 480p T2V",
            "audio": "DeepSeek chooses the English dialogue and free Piper voice, generates and verifies the WAV before model downloads, then the workflow muxes it into the final MP4.",
            "default_english_dialogue": os.environ.get("ENGLISH_DIALOGUE","Hey, my friend! Welcome to Zimbabwe. Today is a beautiful day in the bush."),
            "default_english_voice": os.environ.get("PIPER_VOICE","en_US-lessac-medium"),
            "english_audio_path": str(out/"dialogue.wav"),
            "policy": "Same RTX Ti 16GB worker only; do not rent/replace/destroy; do not delete or redownload verified assets; respect approved budget and deadline."
        }
        director_cmd = [
            sys.executable, "scripts/deepseek_agent.py",
            "--phase", "preflight",
            "--error", "PRODUCTION_MISSION_START: inspect the live worker and direct the complete Hunyuan plus free English soundtrack job.",
            "--context", json.dumps(director_context, ensure_ascii=False),
            "--mission", "docs/NEO_MISSION.md",
            "--ssh-command-json", json.dumps(ssh_base)
        ]
        director_env = env.copy()
        director_env["NEO_DIRECTOR_AUDIT"] = str(out/"neo-director-preflight-audit.jsonl")
        director_env["NEO_GPU_INSTANCE_ID"] = str(instance)
        director_env["NEO_AUDIO_OUTPUT_PATH"] = str(out/"dialogue.wav")
        director_env["NEO_DEFAULT_DIALOGUE"] = os.environ.get("ENGLISH_DIALOGUE","Hey, my friend! Welcome to Zimbabwe. Today is a beautiful day in the bush.")
        director_env["NEO_DEFAULT_VOICE"] = os.environ.get("PIPER_VOICE","en_US-lessac-medium")
        print("NEO_DEEPSEEK_PRODUCTION_DIRECTOR_STARTING before_model_download=true live_supervision_enabled=true", flush=True)
        try:
            advisor = run(director_cmd, env=director_env, capture_output=True,
                          check=False, timeout=min(120, remaining_seconds("DeepSeek production preflight")))
            director_text = advisor.stdout or ""
            (out/"neo-director-preflight-report.md").write_text(
                director_text or "DeepSeek returned no report. See runner log for API error.",
                encoding="utf-8"
            )
            if advisor.stderr:
                (out/"neo-director-preflight-stderr.log").write_text(advisor.stderr[-12000:], encoding="utf-8")
            print("NEO_DEEPSEEK_PREFLIGHT_EXIT="+str(advisor.returncode), flush=True)
            if director_text:
                print(director_text[-12000:], flush=True)
        except Exception as director_error:
            (out/"neo-director-preflight-report.md").write_text(
                f"DeepSeek preflight could not complete: {type(director_error).__name__}: {director_error}\\n",
                encoding="utf-8"
            )
            print(f"NEO_DEEPSEEK_PREFLIGHT_FAILED; orchestrator will continue with bounded Hunyuan run: {type(director_error).__name__}", flush=True)

        if not (out/"dialogue.wav").is_file() or (out/"dialogue.wav").stat().st_size < 44:
            raise RuntimeError("DeepSeek did not generate and verify the required free English voice track; stopping before model downloads.")

        status_file = f"/tmp/neo-hunyuan-generation-{instance}.exit"
        pid_file = f"/tmp/neo-hunyuan-generation-{instance}.pid"
        lock_file = f"/tmp/neo-hunyuan-generation-{instance}.lock"
        director_state_cmd = (
            'if [ -f '+shlex.quote(status_file)+' ]; then echo HUNYUAN_DIRECTOR_STAGE_EXIT=$(cat '+shlex.quote(status_file)+'); '
            'elif [ -s '+shlex.quote(pid_file)+' ] && kill -0 "$(cat '+shlex.quote(pid_file)+')" 2>/dev/null; then echo HUNYUAN_DIRECTOR_STAGE_ALIVE; '
            'else echo HUNYUAN_DIRECTOR_STAGE_NOT_STARTED; exit 11; fi'
        )
        director_state = run(ssh_base+["bash -lc "+shlex.quote(director_state_cmd)],env=env,
            capture_output=True,check=False,timeout=min(20,remaining_seconds("verify DeepSeek generation launch")))
        print("DEEPSEEK_GENERATION_HANDOFF="+(director_state.stdout or director_state.stderr or "").strip(),flush=True)
        if director_state.returncode:
            raise RuntimeError("DeepSeek did not start or complete the Hunyuan generation stage; refusing orchestrator fallback.")

        # DeepSeek already owns the detached generation process. The runner
        # only monitors its shared PID, lock, log and exit-status contract.
        status_file = f"/tmp/neo-hunyuan-generation-{instance}.exit"
        pid_file = f"/tmp/neo-hunyuan-generation-{instance}.pid"
        lock_file = f"/tmp/neo-hunyuan-generation-{instance}.lock"
        log_file = "/tmp/neo-hunyuan-generation.log"
        print("NEO_RUNNER_MONITOR_ONLY=true; generation launched by DeepSeek Director.",flush=True)
        remaining=remaining_seconds("remote dependency installation, model downloads and video generation")
        print(f"STARTING_HUNYUAN_GENERATION_WITH_RECONNECTABLE_LOG_POLLING remaining_seconds={remaining:.1f}",flush=True)
        # A status-file check alone is not proof that the child process exists.
        # Track the detached wrapper PID, remote log metadata and actual GPU activity.
        last_remote_log_meta = None
        last_activity_monotonic = time.monotonic()
        last_director_check = 0.0
        no_progress_limit_seconds = 300
        reconnect_delays=(60,120,300,600)
        reconnect_retry_index=0
        while True:
            remaining=remaining_seconds("remote dependency installation, model downloads and video generation")
            log_vast_balance("generation_monitor")
            if not ssh_base:
                delay=reconnect_delays[min(reconnect_retry_index,len(reconnect_delays)-1)]
                reconnect_retry_index=min(reconnect_retry_index+1,len(reconnect_delays)-1)
                print(f"SSH_ENDPOINT_UNAVAILABLE attempt={reconnect_retry_index} next_check_seconds={delay}; refreshing same-worker provider state and endpoint; remote generation remains detached.",flush=True)
                time.sleep(min(delay,remaining_seconds("SSH reconnect wait")))
                current=get_instance()
                actual=str(current.get("actual_status") or "").lower()
                generic=str(current.get("status") or "").lower()
                cur=str(current.get("cur_state") or "").lower()
                if (actual or generic or cur) in ("dead","error","exited","deleted","stopped"):
                    raise RuntimeError(f"Same worker entered terminal provider state during SSH reconnect: actual_status={actual} status={generic} cur_state={cur}")
                ssh_base,probe_output=discover_ssh(current)
                if ssh_base:
                    reconnect_retry_index=0
                continue
            poll_cmd=(
                'echo "[GPU_TELEMETRY]"; nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader 2>&1; '
                'echo "[MODEL_DOWNLOAD_TELEMETRY]"; du -sb /workspace/neo-data/models/hunyuanvideo15/ckpts 2>/dev/null || true; df -h /workspace/neo-data 2>/dev/null | tail -n 1; '
                'echo "[REMOTE_LOG_TAIL]"; tail -n 35 '+shlex.quote(log_file)+' 2>/dev/null || true; '
                'if [ -f '+shlex.quote(status_file)+' ]; then echo HUNYUAN_EXIT_CODE=$(cat '+shlex.quote(status_file)+'); '
                'elif [ -s '+shlex.quote(pid_file)+' ] && kill -0 "$(cat '+shlex.quote(pid_file)+')" 2>/dev/null && ps -p "$(cat '+shlex.quote(pid_file)+')" -o stat= 2>/dev/null | grep -qv "^Z"; then '
                'echo HUNYUAN_PROCESS_STATE=alive; ps -p "$(cat '+shlex.quote(pid_file)+')" -o pid=,stat=,etime=,args= 2>/dev/null || true; '
                'else echo HUNYUAN_PROCESS_STATE=dead; fi; '
                'if [ -f '+shlex.quote(log_file)+' ]; then echo HUNYUAN_LOG_META=$(stat -c "%Y:%s" '+shlex.quote(log_file)+' 2>/dev/null || echo unavailable); '
                'else echo HUNYUAN_LOG_META=missing; fi'
            )
            poll=run(list(ssh_base)+["bash -lc "+shlex.quote(poll_cmd)],env=env,capture_output=True,
                     timeout=min(45,remaining),check=False)
            if poll.returncode:
                delay=reconnect_delays[min(reconnect_retry_index,len(reconnect_delays)-1)]
                reconnect_retry_index=min(reconnect_retry_index+1,len(reconnect_delays)-1)
                print(f"SSH_POLL_DISCONNECTED exit_code={poll.returncode}; remote GPU job remains detached; retry={reconnect_retry_index} next_check_seconds={delay}.",flush=True)
                time.sleep(min(delay,remaining_seconds("SSH reconnect wait")))
                current=get_instance()
                actual=str(current.get("actual_status") or "").lower()
                generic=str(current.get("status") or "").lower()
                cur=str(current.get("cur_state") or "").lower()
                if (actual or generic or cur) in ("dead","error","exited","deleted","stopped"):
                    raise RuntimeError(f"Same worker entered terminal provider state during SSH reconnect: actual_status={actual} status={generic} cur_state={cur}")
                ssh_base,probe_output=discover_ssh(current)
                if ssh_base:
                    reconnect_retry_index=0
                else:
                    print("SSH_RECONNECT_PENDING; same worker retained; no new download or generation launch.",flush=True)
                continue
            output=poll.stdout or ""
            print(output,flush=True)
            # DeepSeek supervises the live job periodically using fresh telemetry.
            if time.monotonic() - last_director_check >= 120:
                last_director_check = time.monotonic()
                live_context = {
                    "objective": "Generate one HunyuanVideo 1.5 480p video on the approved RTX Ti 16GB worker, then mux the free English Piper soundtrack.",
                    "video_prompt": a.prompt,
                    "gpu": selected.get("gpu_name") if selected else None,
                    "instance_id": instance,
                    "approved_budget_usd": a.budget_usd,
                    "hourly_cap_usd": a.max_hourly_usd,
                    "original_deadline_remaining_seconds": max(0, int(deadline-time.monotonic())),
                    "latest_remote_telemetry": output[-9000:],
                    "policy": "Same worker and architecture only; preserve model assets and partials; no replacement, destruction, duplicate generation, or increased spend."
                }
                director_cmd = [
                    sys.executable, "scripts/deepseek_agent.py",
                    "--phase", "live",
                    "--error", "LIVE_PRODUCTION_MONITOR: inspect the current Hunyuan process and decide whether it is progressing safely.",
                    "--context", json.dumps(live_context, ensure_ascii=False),
                    "--mission", "docs/NEO_MISSION.md",
                    "--ssh-command-json", json.dumps(ssh_base)
                ]
                director_env = env.copy()
                director_env["NEO_DIRECTOR_AUDIT"] = str(out/"neo-director-live-audit.jsonl")
                director_env["NEO_GPU_INSTANCE_ID"] = str(instance)
                try:
                    director = run(director_cmd, env=director_env, capture_output=True,
                                   check=False, timeout=min(100, remaining_seconds("DeepSeek live supervision")))
                    if director.stdout:
                        print("=== DEEPSEEK LIVE DIRECTOR DECISION ===", flush=True)
                        print(director.stdout[-10000:], flush=True)
                    if director.stderr:
                        print("DEEPSEEK_LIVE_DIRECTOR_STDERR=" + director.stderr[-3000:], flush=True)
                    print("DEEPSEEK_LIVE_DIRECTOR_EXIT=" + str(director.returncode), flush=True)
                except Exception as director_error:
                    print("DEEPSEEK_LIVE_DIRECTOR_CALL_FAILED=" + type(director_error).__name__ + ": " + str(director_error), flush=True)
            match=re.search(r"HUNYUAN_EXIT_CODE=(-?\d+)",output)
            if match:
                rc=int(match.group(1))
                if rc: raise RuntimeError(f"Hunyuan generation exited with code {rc}")
                break

            process_state=re.search(r"HUNYUAN_PROCESS_STATE=(alive|dead)",output)
            if process_state and process_state.group(1)=="dead":
                raise RuntimeError("HUNYUAN_PROCESS_EXITED_WITHOUT_STATUS: detached process is absent and no exit-status file was written; refusing to report STILL_RUNNING.")
            log_meta=re.search(r"HUNYUAN_LOG_META=([^\s]+)",output)
            if log_meta:
                current_meta=log_meta.group(1)
                if current_meta!=last_remote_log_meta:
                    last_remote_log_meta=current_meta
                    last_activity_monotonic=time.monotonic()
            gpu_line=re.search(r"\[GPU_TELEMETRY\]\s*\n([^\n]+)",output)
            gpu_active=False
            if gpu_line:
                fields=[part.strip() for part in gpu_line.group(1).split(",")]
                try:
                    gpu_util=float(fields[1].replace("%","").strip())
                    memory_used=float(fields[3].split()[0])
                    gpu_active=(gpu_util>1.0 or memory_used>256.0)
                except (IndexError,ValueError):
                    pass
            if gpu_active:
                last_activity_monotonic=time.monotonic()
            idle_seconds=time.monotonic()-last_activity_monotonic
            if idle_seconds>no_progress_limit_seconds:
                raise TimeoutError(
                    f"HUNYUAN_NO_PROGRESS: detached PID is alive but log metadata and GPU activity "
                    f"have not changed for {idle_seconds:.0f}s (limit={no_progress_limit_seconds}s). "
                    "Stopping monitor and handing the exact remote log tail to failure diagnosis."
                )
            print(f"HUNYUAN_HEALTH_CHECK process={process_state.group(1) if process_state else 'unknown'} "
                  f"log_meta={last_remote_log_meta or 'unknown'} gpu_active={gpu_active} "
                  f"seconds_without_progress={idle_seconds:.0f}/{no_progress_limit_seconds}",flush=True)
            time.sleep(min(20,remaining_seconds("remote job polling")))
        found=run(ssh_base+["bash -lc "+shlex.quote("find /workspace/neo-data/outputs/hunyuan -maxdepth 1 -type f -name '*.mp4' -print -quit")],env=env,capture_output=True,timeout=remaining_seconds("generated video lookup")).stdout.strip()
        if not found: raise RuntimeError("Generation completed but no MP4 was found.")
        local=out/"hunyuan_t2v.mp4"
        with local.open("wb") as f:
            cp=run(ssh_base+["cat "+shlex.quote(found)],env=env,stdout=f,stderr=subprocess.PIPE,timeout=remaining_seconds("generated video transfer"),check=False)
        if cp.returncode or local.stat().st_size==0: raise RuntimeError("Failed to download generated MP4.")
        print(f"VIDEO_OUTPUT={local} BYTES={local.stat().st_size}",flush=True)
        # Preserve remote logs and model inventory in the downloadable run artifact.
        try:
            with (out/"remote-generation.log").open("wb") as stream:
                run(ssh_base+["bash -lc "+shlex.quote("cat /tmp/neo-hunyuan-generation.log 2>/dev/null || true")],
                    env=env, stdout=stream, stderr=subprocess.PIPE, timeout=min(120,remaining_seconds("remote log archival")),check=False)
            inventory_cmd = "find /workspace/neo-data/models/hunyuanvideo15/ckpts -type f -printf '%s %p\\n' 2>/dev/null | sort"
            inventory = run(ssh_base+["bash -lc "+shlex.quote(inventory_cmd)],env=env,capture_output=True,
                            timeout=min(60,remaining_seconds("model inventory archival")),check=False)
            (out/"model-assets-manifest.txt").write_text(inventory.stdout or "",encoding="utf-8")
        except Exception as archive_error:
            (out/"archive-warning.txt").write_text(f"Could not archive all remote logs/assets: {type(archive_error).__name__}: {archive_error}\\n",encoding="utf-8")
        (out/"run-manifest.json").write_text(json.dumps({
            "status":"video_generated",
            "model":"tencent/HunyuanVideo-1.5 480p T2V",
            "gpu":selected.get("gpu_name"),
            "instance_id":instance,
            "hourly_usd":selected.get("dph_total",selected.get("dph")),
            "prompt":a.prompt,
            "budget_usd":a.budget_usd,
            "max_hourly_usd":a.max_hourly_usd,
            "max_hours":a.max_hours
        },indent=2,ensure_ascii=False)+"\\n",encoding="utf-8")
        if persistent_mode:
            clear_worker_state()
        preserve_instance = False
        print("PERSISTENT_WORKER_COMPLETED_AND_STATE_CLEARED", flush=True)
    except Exception as exc:
        failure = traceback.format_exc()
        # No worker exists when acquisition failed before a confirmed rental.
        # Do not send a worker-recovery mission with instance=None; preserve the market evidence instead.
        if instance is None and "DeepSeek did not complete a confirmed GPU rental" in str(exc):
            (out/"neo-director-report.md").write_text(
                "NO_GPU_RENTED: DeepSeek did not produce a confirmed rental handoff.\\n"
                "The acquisition audit contains the compatible-offer count and near-miss rejection reasons.\\n"
                "No worker recovery or replacement rental was attempted.\\n\\n" + failure,
                encoding="utf-8",
            )
            print("NEO_ACQUISITION_STOPPED_WITHOUT_GPU; no worker exists, so worker recovery is skipped.",flush=True)
            raise
        # Preserve the actual remote child-process log for DeepSeek before teardown.
        if instance is not None and locals().get("ssh_base"):
            try:
                remote_log = run(
                    list(ssh_base) + ["bash -lc " + shlex.quote("if [ -f /tmp/neo-hunyuan-generation.log ]; then tail -n 180 /tmp/neo-hunyuan-generation.log; else echo REMOTE_GENERATION_LOG_NOT_FOUND; fi")],
                    env=env, capture_output=True, text=True, check=False, timeout=25
                )
                remote_tail = (remote_log.stdout or "")[-16000:]
                if remote_tail:
                    failure += "\nREMOTE_GPU_LOG_TAIL:\n" + remote_tail
                    (out/"remote-generation-failure.log").write_text(remote_tail, encoding="utf-8")
                    print("REMOTE_GPU_LOG_TAIL_CAPTURED_AND_ARCHIVED", flush=True)
                try:
                    inventory_cmd = "find /workspace/neo-data/models/hunyuanvideo15/ckpts -type f -printf '%s %p\\n' 2>/dev/null | sort"
                    inventory = run(list(ssh_base)+["bash -lc "+shlex.quote(inventory_cmd)],env=env,
                                    capture_output=True,check=False,timeout=25)
                    (out/"model-assets-failure-manifest.txt").write_text(inventory.stdout or "",encoding="utf-8")
                except Exception as inventory_error:
                    (out/"model-assets-archive-warning.txt").write_text(
                        f"Could not inventory retained model assets: {type(inventory_error).__name__}: {inventory_error}\\n",
                        encoding="utf-8"
                    )
            except Exception as log_error:
                failure += f"\nREMOTE_GPU_LOG_CAPTURE_FAILED: {type(log_error).__name__}: {log_error}"
        if isinstance(exc, subprocess.TimeoutExpired):
            for label, value in (("TIMEOUT_STDOUT", exc.stdout), ("TIMEOUT_STDERR", exc.stderr)):
                if value:
                    if isinstance(value, bytes): value=value.decode("utf-8", errors="replace")
                    print(f"{label}:\n{value[-12000:]}", file=sys.stderr, flush=True)
        print("NEO_HUNYUAN_FAILURE\n"+failure, file=sys.stderr, flush=True)
        # Keep this exact rented worker alive while the Director inspects and
        # attempts bounded recovery. Never destroy it before diagnosis.
        hf_download_failure = ("SLOW_HF_DOWNLOAD_HOST" in failure or "HF_DOWNLOAD_STALLED" in failure)
        hf_speed_match = re.search(r"SLOW_HF_DOWNLOAD_HOST: ([0-9.]+) MB/s", failure)
        if hf_download_failure and selected is not None:
            measured_hf_speed = float(hf_speed_match.group(1)) if hf_speed_match else 0.0
            try:
                persist_blacklist(selected, measured_hf_speed)
                print(f"HF_SLOW_HOST_BLACKLISTED measured_MBps={measured_hf_speed:.2f} threshold_MBps=65",flush=True)
            except Exception as blacklist_error:
                print(f"WARNING: Could not persist HF slow-host blacklist: {blacklist_error}",file=sys.stderr,flush=True)

        instance_details = {
            "instance_id": instance,
            "offer_id": (selected or {}).get("id"),
            "gpu_name": (selected or {}).get("gpu_name"),
            "hourly_usd": (selected or {}).get("dph_total", (selected or {}).get("dph")),
            "prompt": a.prompt,
            "budget_usd": a.budget_usd,
            "max_hourly_usd": a.max_hourly_usd,
            "max_hours": a.max_hours,
            "remaining_runtime_seconds": max(0, int(deadline-time.monotonic())),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "github_repository": os.environ.get("GITHUB_REPOSITORY"),
            "branch": os.environ.get("GITHUB_REF_NAME"),
            "model_asset_path": "/workspace/neo-data/models/hunyuanvideo15/ckpts",
            "output_path": "/workspace/neo-data/outputs/hunyuan",
            "original_stage": "gpu_generation_or_pre_download_network_admission",
            "policy": "Same worker only; preserve weights and partials; never raise budget or deadline. No automatic rental replacement.",
        }
        context = (
            "NEO RUN DOSSIER (JSON):\n" + json.dumps(instance_details, sort_keys=True, default=str) +
            "\n\nOrdered failure evidence and traceback:\n" + failure +
            "\n\nPrevious known failures: see hunyuan-failure-ledger.json. "
            "The Director must inspect worker health, logs and assets before deciding whether recovery is possible."
        )
        recovered_success = False
        director_audit = temp / "neo-director-audit.jsonl"
        if os.environ.get("DEEPSEEK_API_KEY","").strip():
            director_cmd = [
                sys.executable, "scripts/deepseek_agent.py",
                "--error", failure, "--context", context,
                "--mission", "docs/NEO_MISSION.md",
            ]
            if instance is not None and locals().get("ssh_base"):
                director_cmd += ["--ssh-command-json", json.dumps(ssh_base)]
            director_env = env.copy()
            director_env["NEO_DIRECTOR_AUDIT"] = str(director_audit)
            director_env["NEO_GPU_INSTANCE_ID"] = str(instance)
            left = max(1, int(deadline-time.monotonic()))
            print(f"NEO_DIRECTOR_TAKING_CONTROL instance={instance} remaining_seconds={left}",flush=True)
            try:
                advisor = run(director_cmd, env=director_env, capture_output=True,
                              check=False, timeout=left)
                director_text = advisor.stdout or ""
                if director_text:
                    print(director_text[-18000:],flush=True)
                    (out/"neo-director-report.md").write_text(director_text, encoding="utf-8")
                if advisor.stderr:
                    print(advisor.stderr[-5000:],file=sys.stderr,flush=True)
            except Exception as director_error:
                print(f"NEO_DIRECTOR_CALL_FAILED: {type(director_error).__name__}: {director_error}",file=sys.stderr,flush=True)
                (out/"neo-director-report.md").write_text(
                    "Director call failed; original error follows.\\n" + failure,
                    encoding="utf-8",
                )
            if director_audit.exists():
                shutil.copy2(director_audit, out/"neo-director-audit.jsonl")
        else:
            print("NEO_DIRECTOR_UNAVAILABLE: DEEPSEEK_API_KEY secret is not configured; worker retained until bounded cleanup.",flush=True)

        # If the Director explicitly relaunched the generation stage, keep
        # monitoring that same detached process and collect its output.
        restart_requested = False
        if director_audit.exists():
            try:
                for line in director_audit.read_text(encoding="utf-8").splitlines():
                    event = json.loads(line)
                    if event.get("tool") == "gpu_resume_generation" and event.get("ok"):
                        restart_requested = True
            except Exception as audit_error:
                print(f"NEO_DIRECTOR_AUDIT_READ_FAILED: {audit_error}",flush=True)
        if restart_requested and instance is not None and locals().get("ssh_base"):
            print("NEO_DIRECTOR_RESTART_CONFIRMED; monitoring same GPU worker.",flush=True)
            while time.monotonic() < deadline:
                left = max(1, int(deadline-time.monotonic()))
                recovery_status_file=f"/tmp/neo-hunyuan-generation-{instance}.exit"
                poll_cmd = (
                    "if [ -f "+shlex.quote(recovery_status_file)+" ]; then "
                    "echo DIRECTOR_EXIT_CODE=$(cat "+shlex.quote(recovery_status_file)+"); "
                    "else echo DIRECTOR_GENERATION_RUNNING; fi; "
                    "tail -n 45 /tmp/neo-hunyuan-generation.log 2>/dev/null || true"
                )
                poll = run(list(ssh_base)+["bash -lc "+shlex.quote(poll_cmd)],env=env,
                           capture_output=True,check=False,timeout=min(35,left))
                output = poll.stdout or ""
                print(output[-7000:],flush=True)
                match = re.search(r"DIRECTOR_EXIT_CODE=(-?\d+)",output)
                if match:
                    if int(match.group(1)) == 0:
                        found = run(list(ssh_base)+["bash -lc "+shlex.quote(
                            "find /workspace/neo-data/outputs/hunyuan -maxdepth 1 -type f -name '*.mp4' -print -quit"
                        )],env=env,capture_output=True,check=False,timeout=min(30,max(1,left))).stdout.strip()
                        if found:
                            local = out/"hunyuan_t2v.mp4"
                            with local.open("wb") as stream:
                                cp = run(list(ssh_base)+["cat "+shlex.quote(found)],env=env,
                                         stdout=stream,stderr=subprocess.PIPE,check=False,
                                         timeout=min(120,max(1,left)))
                            if cp.returncode == 0 and local.exists() and local.stat().st_size > 0:
                                print(f"VIDEO_OUTPUT={local} BYTES={local.stat().st_size} RECOVERED_BY_DEEPSEEK=true",flush=True)
                                recovered_success = True
                    break
                time.sleep(min(15,max(1,left)))
        if recovered_success:
            print("NEO_DIRECTOR_RECOVERY_SUCCESS; returning successful workflow result.",flush=True)
            if persistent_mode:
                clear_worker_state()
            preserve_instance = False
            return 0
        preserve_instance = False
        print("NEO_DIRECTOR_RECOVERY_NOT_COMPLETED; archiving run evidence and destroying the failed worker to prevent idle GPU billing. No replacement GPU is rented automatically.",flush=True)
        raise
    finally:
        if instance is not None and not preserve_instance:
            try:
                log_vast_balance("before_final_cleanup", force=True)
                print(f"DESTROYING_INSTANCE={instance}",flush=True)
                api("DELETE",f"/instances/{instance}/")
                print("DESTROY_REQUEST_ACCEPTED",flush=True)
                if persistent_mode:
                    clear_worker_state()
                log_vast_balance("after_final_cleanup", force=True)
            except Exception as e:
                detail=str(e).lower()
                if "no_such_instance" in detail or "http 404" in detail:
                    print(f"INSTANCE_ALREADY_GONE instance={instance}; no active Vast contract remains.",flush=True)
                else:
                    print(f"CRITICAL_DESTROY_FAILURE instance={instance}: {e}",file=sys.stderr,flush=True)
        elif instance is not None and preserve_instance:
            print(f"PERSISTENT_WORKER_RETAINED instance={instance}; verified assets and partial downloads remain on the same worker until the original expiry.",flush=True)
        if agent: run(["ssh-agent","-k"],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
        shutil.rmtree(temp,ignore_errors=True)

if __name__=="__main__": main()
