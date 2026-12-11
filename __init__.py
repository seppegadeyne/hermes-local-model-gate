"""local-model-gate: start a local model server before a delegate_task child runs on it.

A ``tool_execution`` middleware around ``delegate_task``. For every task it works out which provider
the child will use (the model_map option it picked, or ``delegation.provider``). When that provider
is listed under this plugin's ``servers`` setting, the gate:

1. leaves the call alone when the server already answers with its model id;
2. otherwise checks the GPU is free: no other local model server answers and no process holds more
   VRAM than ``max_foreign_vram_mib`` (desktop, browser, Telegram stay under it);
3. runs the server's start script and checks the server answers afterwards;
4. optionally starts an idle watcher that runs the stop script after ``idle_stop_minutes`` without
   activity, only for servers the gate started itself.

When any step fails the whole delegate_task call is refused with an instruction for the lead; no
child starts. Calls that use no listed provider pass through untouched.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

PLUGIN_ID = "local-model-gate"
DEFAULT_MAX_FOREIGN_VRAM_MIB = 1536
DEFAULT_START_TIMEOUT = 900
_HERE = Path(__file__).resolve().parent

_ctx = None  # set in register(); tests call the functions directly with explicit settings


# --------------------------------------------------------------------------------------- config

def _settings() -> dict[str, Any]:
    if _ctx is None:
        return {}
    keys = ("servers", "llm_ports", "max_foreign_vram_mib", "start_timeout_seconds", "idle_stop_minutes",
            "lock_dir", "other_model_quiet_seconds", "other_model_wait_seconds")
    return {key: _ctx.get_config(key) for key in keys}


def _delegation_config() -> Mapping[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
    except Exception:
        return {}
    section = cfg.get("delegation")
    return section if isinstance(section, Mapping) else {}


def _option_providers(delegation: Mapping[str, Any]) -> dict[str, str]:
    """``{option name: provider}`` of the model_map options (provider, else the base_url as key)."""
    backends = delegation.get("backends")
    model_map = backends.get("model_map") if isinstance(backends, Mapping) else None
    options = model_map.get("options") if isinstance(model_map, Mapping) else None
    out: dict[str, str] = {}
    for entry in options if isinstance(options, list) else []:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
            continue
        provider = entry.get("provider") or entry.get("base_url")
        if isinstance(provider, str) and provider.strip():
            out[entry["name"].strip()] = provider.strip()
    return out


def task_providers(args: Mapping[str, Any], delegation: Mapping[str, Any]) -> list[str]:
    """The provider each task of a delegate_task call will run on ('' = not known / parent's route)."""
    if (args.get("action") or "spawn") != "spawn":
        return []  # steer/list/stop never start a child; resolving them to the default route started servers
    tasks = args.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        tasks = [args] if args.get("goal") else []  # legacy single-task shape
    backend = delegation.get("backend") or "default"
    options = _option_providers(delegation) if backend == "model_map" else {}
    model_map = (delegation.get("backends") or {}).get("model_map") if isinstance(delegation.get("backends"), Mapping) else None
    default_option = model_map.get("default") if isinstance(model_map, Mapping) else None
    plain = delegation.get("provider") or delegation.get("base_url") or ""
    out = []
    for task in tasks:
        if not isinstance(task, Mapping):
            out.append("")
            continue
        if backend == "model_map":
            option = task.get("option") or default_option
            out.append(options.get(option, "") if isinstance(option, str) else "")
        elif backend == "default":
            out.append(plain if isinstance(plain, str) else "")
        else:
            out.append("")
    return out


# --------------------------------------------------------------------------------------- probes

def served_models(port: int, timeout: float = 3.0) -> Optional[list[str]]:
    """Model ids a local OpenAI-compatible server lists, or None when nothing answers."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace") or "{}")
    except Exception:
        return None
    ids = [m.get("id") for m in data.get("data", []) if isinstance(m, Mapping)]
    return [i for i in ids if isinstance(i, str)]


def server_status(port: int, timeout: float = 3.0) -> Optional[dict]:
    """The JSON object of GET /v1/status of a local server, or None when it is missing or not an object."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace") or "null")
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def gpu_processes() -> Optional[list[tuple[str, int]]]:
    """``[(process name, used MiB)]`` from nvidia-smi, or None when it cannot be read."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-compute-apps=name,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except Exception:
        return None
    procs = []
    for line in out.splitlines():
        name, _, mib = line.rpartition(",")
        try:
            procs.append((os.path.basename(name.strip().split(" ")[0]) or name.strip(), int(mib.strip())))
        except ValueError:
            continue
    return procs


# --------------------------------------------------------------------------------------- gate

class GateRefused(Exception):
    def __init__(self, message: str, other_model: str = ""):
        super().__init__(message)
        self.other_model = other_model


def _n(value: Any) -> float:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0


def other_model_busy(port: int, model: str, settings: Mapping[str, Any], status: Optional[Callable] = None,
                     now: Optional[Callable] = None) -> tuple[str, str]:
    """``(reason, loaded model)`` when the shared server works for another model, else ``("", "")``."""
    quiet = settings.get("other_model_quiet_seconds")
    quiet = 30 if quiet is None else int(quiet)
    if quiet <= 0:
        return "", ""
    st = (status or server_status)(port)
    if not isinstance(st, Mapping):
        return "", ""  # no /v1/status = single-model server, no information
    loaded = st.get("model")
    if not isinstance(loaded, str) or not loaded or loaded == model:
        return "", ""
    activity, concurrency = st.get("activity"), st.get("concurrency")
    activity = activity if isinstance(activity, Mapping) else {}
    concurrency = concurrency if isinstance(concurrency, Mapping) else {}
    running = int(max(_n(activity.get("in_flight")), _n(concurrency.get("running")) + _n(concurrency.get("queued"))))
    if running > 0:
        return f"de server op :{port} werkt nu voor {loaded} ({running} lopende request(s))", loaded
    now = now or time.time
    last = activity.get("last_request_at")
    if isinstance(last, (int, float)) and not isinstance(last, bool) and 0 <= now() - last < quiet:
        return (f"de server op :{port} werkte {int(now() - last)} s geleden nog voor {loaded} "
                f"(vrij na {quiet} s zonder requests)"), loaded
    return "", ""


def _wait_other_model(port: int, model: str, settings: Mapping[str, Any], status: Callable, now: Callable,
                      sleep: Callable) -> None:
    """Wait for another model on the shared server to go quiet; raise GateRefused when it does not."""
    wait = settings.get("other_model_wait_seconds")
    wait = 60 if wait is None else int(wait)
    t0 = now()
    reason, loaded = other_model_busy(port, model, settings, status, now)
    while reason and now() - t0 < wait:
        sleep(5)
        reason, loaded = other_model_busy(port, model, settings, status, now)
    if reason:
        raise GateRefused(reason, other_model=loaded)


def _server(settings: Mapping[str, Any], provider: str) -> Optional[Mapping[str, Any]]:
    servers = settings.get("servers")
    entry = servers.get(provider) if isinstance(servers, Mapping) else None
    return entry if isinstance(entry, Mapping) else None


def gpu_busy_reason(settings: Mapping[str, Any], own_port: int, probe: Optional[Callable] = None,
                    gpu: Optional[Callable] = None) -> str:
    """'' when the GPU is free for a new local model, else a short reason."""
    probe, gpu = probe or served_models, gpu or gpu_processes
    ports = settings.get("llm_ports") or []
    for port in ports:
        if int(port) == own_port:
            continue
        models = probe(int(port))
        if models is not None:
            return f"op :{port} draait al een lokaal model ({', '.join(models) or 'onbekend'})"
    procs = gpu()
    if procs is None:
        return "nvidia-smi is niet leesbaar, dus de GPU-check kan niet"
    limit = int(settings.get("max_foreign_vram_mib") or DEFAULT_MAX_FOREIGN_VRAM_MIB)
    heavy = [f"{name} {mib} MiB" for name, mib in procs if mib > limit]
    if heavy:
        return f"de GPU is in gebruik door {', '.join(heavy)}"
    return ""


def _lock_path(settings: Mapping[str, Any]) -> Path:
    base = settings.get("lock_dir") or os.path.join(os.environ.get("XDG_RUNTIME_DIR") or "/tmp", "hermes-local-model-gate")
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(base) / "start.lock"


def _start_idle_watcher(provider: str, entry: Mapping[str, Any], settings: Mapping[str, Any]) -> str:
    minutes = entry.get("idle_stop_minutes", settings.get("idle_stop_minutes"))
    stop, activity = entry.get("stop"), entry.get("activity_file")
    if not minutes or not stop or not activity or not shutil.which("systemd-run"):
        return ""
    unit = f"local-model-idle-{''.join(c if c.isalnum() else '-' for c in provider)}"
    if subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0:
        return unit
    cmd = ["systemd-run", "--user", "--collect", f"--unit={unit}", str(_HERE / "idle_watch.sh"),
           str(int(entry["port"])), str(activity), str(int(minutes)), str(stop)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        logger.warning("local-model-gate: idle watcher %s did not start: %s", unit, res.stderr.strip())
        return ""
    return unit


def ensure_server(provider: str, settings: Mapping[str, Any], probe: Optional[Callable] = None,
                  gpu: Optional[Callable] = None, run: Optional[Callable] = None, status: Optional[Callable] = None,
                  now: Optional[Callable] = None, sleep: Optional[Callable] = None) -> str:
    """Make sure the server of ``provider`` answers; returns a status line. Raises GateRefused."""
    probe, gpu, run = probe or served_models, gpu or gpu_processes, run or subprocess.run
    status, now, sleep = status or server_status, now or time.time, sleep or time.sleep
    entry = _server(settings, provider)
    if entry is None:
        return ""
    port, model, start = int(entry["port"]), str(entry["model"]), entry.get("start")
    models = probe(port)
    if models is not None and model in models:
        _wait_other_model(port, model, settings, status, now, sleep)
        return f"{provider}: draaide al"
    if models is not None:
        raise GateRefused(f"op :{port} antwoordt een ander model ({', '.join(models)}) dan {model}")
    with open(_lock_path(settings), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one start at a time, across sessions and gateways
        models = probe(port)
        if models is not None and model in models:
            _wait_other_model(port, model, settings, status, now, sleep)
            return f"{provider}: draaide al"
        busy = gpu_busy_reason(settings, port, probe, gpu)
        if busy:
            raise GateRefused(f"de GPU is niet vrij: {busy}")
        if not start or not os.access(str(start), os.X_OK):
            raise GateRefused(f"startscript {start!r} ontbreekt of is niet uitvoerbaar")
        timeout = int(entry.get("start_timeout_seconds") or settings.get("start_timeout_seconds")
                      or DEFAULT_START_TIMEOUT)
        t0 = time.monotonic()
        try:
            extra_env = entry.get("env") if isinstance(entry.get("env"), Mapping) else {}
            env = {**os.environ, **{str(k): str(v) for k, v in extra_env.items()}}
            res = run([str(start)], capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            raise GateRefused(f"startscript {start} liep langer dan {timeout} s")
        tail = " | ".join((getattr(res, "stdout", "") or "").strip().splitlines()[-3:])
        models = probe(port)
        if getattr(res, "returncode", 1) != 0 or models is None or model not in models:
            raise GateRefused(f"startscript {start} gaf exit {getattr(res, 'returncode', '?')} en {model} "
                              f"antwoordt niet op :{port} ({tail or 'geen uitvoer'})")
        watcher = _start_idle_watcher(provider, entry, settings)
        note = f", stopt na {entry.get('idle_stop_minutes', settings.get('idle_stop_minutes'))} min stilte" if watcher else ""
        return f"{provider}: gestart in {time.monotonic() - t0:.0f} s{note}"


def check_call(args: Mapping[str, Any], settings: Mapping[str, Any], delegation: Mapping[str, Any],
               **probes: Any) -> tuple[Optional[str], list[str]]:
    """``(refusal message or None, status lines)`` for one delegate_task call."""
    providers = [p for p in task_providers(args, delegation) if _server(settings, p) is not None]
    wanted = sorted(set(providers))
    if not wanted:
        return None, []
    if len(wanted) > 1:
        return (f"Niets gestart: deze delegate_task-call vraagt {len(wanted)} lokale modellen tegelijk "
                f"({', '.join(wanted)}), maar de GPU draait er maar één. Verdeel ze over aparte calls of "
                f"kies voor een deel een gehoste route."), []
    try:
        status = ensure_server(wanted[0], settings, **probes)
    except GateRefused as exc:
        if exc.other_model:
            port = str(_server(settings, wanted[0]).get("port"))  # as text: settings may hold 8088 or "8088"
            others = {p for p, e in settings["servers"].items()
                      if isinstance(e, Mapping) and str(e.get("port")) == port and e.get("model") == exc.other_model}
            options = sorted(o for o, p in _option_providers(delegation).items() if p in others)
            route_text = f"de route van dat model ({', '.join(options)})" if options else "de route van dat model"
            return (f"Niets gestart: de lokale route ({wanted[0]}) kan nu niet draaien, want {exc}. Twee lokale "
                    f"modellen tegelijk op één server wisselen bij elke beurt en maken alle kinderen veel trager. "
                    f"Kies {route_text}, wacht tot die kinderen klaar zijn, of kies een gehoste route "
                    f"(bv. build-cloud)."), []
        return (f"Niets gestart: de lokale route ({wanted[0]}) kan nu niet draaien, want {exc}. "
                f"Kies een gehoste route (bv. build-cloud of fast) of vraag Seppe het lokale model te stoppen."), []
    return None, [status] if status else []


# --------------------------------------------------------------------------------------- hermes glue

def _middleware(tool_name: str = "", args: Any = None, next_call: Callable[..., Any] = None, **_: Any) -> Any:
    if tool_name != "delegate_task" or not isinstance(args, Mapping):
        return next_call()
    settings = _settings()
    if not isinstance(settings.get("servers"), Mapping) or not settings["servers"]:
        return next_call()
    try:
        refusal, status = check_call(args, settings, _delegation_config())
    except Exception as exc:  # a crashing middleware is skipped by Hermes (fail-open): refuse instead
        logger.warning("local-model-gate failed", exc_info=True)
        refusal, status = (f"Niets gestart: de lokale-modelcheck faalde ({exc}). Kies een gehoste route."), []
    if refusal:
        logger.info("local-model-gate refused delegate_task: %s", refusal)
        return json.dumps({"error": refusal}, ensure_ascii=False)
    for line in status:
        logger.info("local-model-gate: %s", line)
    return next_call()


def register(ctx) -> None:
    global _ctx
    _ctx = ctx
    ctx.register_middleware("tool_execution", _middleware)
