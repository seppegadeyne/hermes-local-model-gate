"""Offline tests: no GPU, no servers, no Hermes import needed."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("local_model_gate", HERE / "__init__.py")
gate = importlib.util.module_from_spec(spec)
sys.modules["local_model_gate"] = gate
spec.loader.exec_module(gate)

DELEGATION = {
    "backend": "model_map",
    "backends": {"model_map": {"default": "build", "options": [
        {"name": "build", "provider": "claude", "model": "sonnet"},
        {"name": "build-local", "provider": "basalt-inkling", "model": "inkling-2-mini"},
        {"name": "build-local-xl", "provider": "basalt-qwen", "model": "qwen3.8-flash-next"},
        {"name": "security-audit", "provider": "basalt-qwen", "model": "qwen3.8-flash-next"},
    ]}},
}


def settings(tmp, start="/bin/true", **extra):
    base = {
        "servers": {
            "basalt-inkling": {"port": 8088, "model": "inkling-2-mini", "start": start},
            "basalt-qwen": {"port": 8091, "model": "qwen3.8-flash-next", "start": start},
        },
        "llm_ports": [8081, 8088, 8091],
        "lock_dir": tmp,
    }
    base.update(extra)
    return base


class FakeWorld:
    """Ports that answer, GPU processes, and a start script that brings a port up."""

    def __init__(self, up=None, procs=None, start_brings=None, start_rc=0):
        self.up = dict(up or {})
        self.procs = list(procs or [])
        self.start_brings = start_brings
        self.start_rc = start_rc
        self.starts = 0
        self.st = {}  # port -> /v1/status object
        self.t = 1000.0
        self.sleeps = 0

    def probe(self, port):
        return self.up.get(port)

    def gpu(self):
        return self.procs

    def run(self, cmd, **kw):
        self.starts += 1
        self.env = kw.get("env") or {}
        if self.start_brings and self.start_rc == 0:
            port, model = self.start_brings
            self.up[port] = [model]
        return types.SimpleNamespace(returncode=self.start_rc, stdout="OK — up na 22s.\n")

    def status(self, port):
        return self.st.get(port)

    def now(self):
        return self.t

    def sleep(self, secs):
        self.sleeps += 1
        self.t += secs
        if self.sleeps == self.quiet_after:
            self.st = {}

    quiet_after = None  # after this many sleeps the status disappears (= server went quiet)

    def kw(self):
        return {"probe": self.probe, "gpu": self.gpu, "run": self.run, "status": self.status, "now": self.now,
                "sleep": self.sleep}


class TaskProviders(unittest.TestCase):
    def test_options_and_default(self):
        args = {"tasks": [{"goal": "a", "option": "build-local"}, {"goal": "b"}, {"goal": "c", "option": "fast"}]}
        self.assertEqual(gate.task_providers(args, DELEGATION), ["basalt-inkling", "claude", ""])

    def test_default_backend_uses_delegation_provider(self):
        args = {"tasks": [{"goal": "a"}]}
        self.assertEqual(gate.task_providers(args, {"backend": "default", "provider": "basalt-qwen"}), ["basalt-qwen"])

    def test_legacy_single_task(self):
        self.assertEqual(gate.task_providers({"goal": "a", "option": "security-audit"}, DELEGATION), ["basalt-qwen"])

    def test_explicit_spawn_counts(self):
        args = {"action": "spawn", "tasks": [{"goal": "a", "option": "build-local"}]}
        self.assertEqual(gate.task_providers(args, DELEGATION), ["basalt-inkling"])

    def test_control_actions_start_nothing(self):
        # steer/list/stop never spawn a child, so they must not resolve to the default (local) route
        local_default = {**DELEGATION, "backends": {"model_map": {**DELEGATION["backends"]["model_map"],
                                                                   "default": "build-local"}}}
        for args in ({"action": "steer", "subagent_id": "sa-0-1", "message": "m"},
                     {"action": "list"},
                     {"action": "stop", "subagent_id": "sa-0-1"},
                     {"action": "steer", "subagent_id": "sa-0-1", "message": "m", "tasks": [{"goal": "x"}]}):
            self.assertEqual(gate.task_providers(args, local_default), [], args)

    def test_call_without_goal_or_tasks_starts_nothing(self):
        self.assertEqual(gate.task_providers({"subagent_id": "sa-0-1"}, DELEGATION), [])


class CheckCall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_hosted_route_passes_untouched(self):
        world = FakeWorld()
        refusal, status = gate.check_call({"tasks": [{"goal": "x", "option": "build"}]}, settings(self.tmp), DELEGATION,
                                          **world.kw())
        self.assertIsNone(refusal)
        self.assertEqual(status, [])
        self.assertEqual(world.starts, 0)

    def test_running_server_is_used_without_start(self):
        world = FakeWorld(up={8088: ["inkling-2-mini"]})
        refusal, status = gate.check_call({"tasks": [{"goal": "x", "option": "build-local"}]}, settings(self.tmp),
                                          DELEGATION, **world.kw())
        self.assertIsNone(refusal)
        self.assertEqual(world.starts, 0)
        self.assertIn("draaide al", status[0])

    def test_free_gpu_starts_server(self):
        world = FakeWorld(procs=[("brave", 572), ("Telegram", 205)], start_brings=(8091, "qwen3.8-flash-next"))
        refusal, status = gate.check_call({"tasks": [{"goal": "x", "option": "build-local-xl"}]}, settings(self.tmp),
                                          DELEGATION, **world.kw())
        self.assertIsNone(refusal)
        self.assertEqual(world.starts, 1)
        self.assertIn("gestart", status[0])

    def test_server_env_reaches_start_script(self):
        world = FakeWorld(start_brings=(8091, "qwen3.8-flash-next"))
        cfg = settings(self.tmp)
        cfg["servers"]["basalt-qwen"]["env"] = {"EXTRA_ARGS": "--reserve 1"}
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local-xl"}]}, cfg, DELEGATION,
                                     **world.kw())
        self.assertIsNone(refusal)
        self.assertEqual(world.env.get("EXTRA_ARGS"), "--reserve 1")
        self.assertIn("PATH", world.env)

    def test_other_model_running_refuses(self):
        world = FakeWorld(up={8088: ["inkling-2-mini"]}, start_brings=(8091, "qwen3.8-flash-next"))
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local-xl"}]}, settings(self.tmp),
                                     DELEGATION, **world.kw())
        self.assertIn("Niets gestart", refusal)
        self.assertIn(":8088", refusal)
        self.assertEqual(world.starts, 0)

    def test_heavy_gpu_process_refuses(self):
        world = FakeWorld(procs=[("python", 18000)], start_brings=(8088, "inkling-2-mini"))
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local"}]}, settings(self.tmp),
                                     DELEGATION, **world.kw())
        self.assertIn("python 18000 MiB", refusal)
        self.assertEqual(world.starts, 0)

    def test_unreadable_gpu_refuses(self):
        world = FakeWorld()
        world.procs = None
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local"}]}, settings(self.tmp),
                                     DELEGATION, **world.kw())
        self.assertIn("nvidia-smi", refusal)

    def test_start_failure_refuses(self):
        world = FakeWorld(start_rc=1)
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local"}]}, settings(self.tmp),
                                     DELEGATION, **world.kw())
        self.assertIn("exit 1", refusal)

    def test_missing_start_script_refuses(self):
        world = FakeWorld()
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local"}]},
                                     settings(self.tmp, start="/nonexistent/start.sh"), DELEGATION, **world.kw())
        self.assertIn("ontbreekt", refusal)

    def test_two_local_models_in_one_call_refuses(self):
        world = FakeWorld()
        args = {"tasks": [{"goal": "a", "option": "build-local"}, {"goal": "b", "option": "build-local-xl"}]}
        refusal, _ = gate.check_call(args, settings(self.tmp), DELEGATION, **world.kw())
        self.assertIn("2 lokale modellen", refusal)
        self.assertEqual(world.starts, 0)

    def test_same_model_twice_starts_once(self):
        world = FakeWorld(start_brings=(8091, "qwen3.8-flash-next"))
        args = {"tasks": [{"goal": "a", "option": "build-local-xl"}, {"goal": "b", "option": "security-audit"}]}
        refusal, _ = gate.check_call(args, settings(self.tmp), DELEGATION, **world.kw())
        self.assertIsNone(refusal)
        self.assertEqual(world.starts, 1)

    def test_wrong_model_on_own_port_refuses(self):
        world = FakeWorld(up={8091: ["something-else"]})
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local-xl"}]}, settings(self.tmp),
                                     DELEGATION, **world.kw())
        self.assertIn("ander model", refusal)


def busy_status(model="inkling-2-mini", **kw):
    return {"model": model, "activity": {"in_flight": 0, **kw.pop("activity", {})}, "concurrency": {}, **kw}


class OtherModelBusy(unittest.TestCase):
    def check(self, st, **cfg):
        return gate.other_model_busy(8091, "qwen3.8-flash-next", cfg, status=lambda port: st, now=lambda: 1000.0)

    def test_same_model_not_busy(self):
        self.assertEqual(self.check(busy_status("qwen3.8-flash-next", activity={"in_flight": 3})), ("", ""))

    def test_in_flight_busy(self):
        reason, loaded = self.check(busy_status(activity={"in_flight": 2}))
        self.assertIn("2 lopende request(s)", reason)
        self.assertEqual(loaded, "inkling-2-mini")

    def test_queued_counts(self):
        reason, _ = self.check(busy_status(concurrency={"running": 1, "queued": 2}))
        self.assertIn("3 lopende request(s)", reason)

    def test_recent_request_busy_old_request_not(self):
        reason, _ = self.check(busy_status(activity={"last_request_at": 990}), other_model_quiet_seconds=30)
        self.assertIn("10 s geleden", reason)
        self.assertEqual(self.check(busy_status(activity={"last_request_at": 969}), other_model_quiet_seconds=30),
                         ("", ""))

    def test_quiet_zero_never_asks(self):
        out = gate.other_model_busy(8091, "m", {"other_model_quiet_seconds": 0},
                                    status=lambda port: self.fail("status called"))
        self.assertEqual(out, ("", ""))

    def test_no_status_not_busy(self):
        self.assertEqual(self.check(None), ("", ""))

    def test_garbage_never_raises(self):
        for st in ("x", [1], {"model": 5}, {"model": ""}, {"model": "o", "activity": "a", "concurrency": 3},
                   {"model": "o", "activity": {"in_flight": "2", "last_request_at": True},
                    "concurrency": {"running": None, "queued": -4}},
                   {"model": "o", "activity": {"in_flight": True, "last_request_at": "now"}},
                   {"model": "o", "activity": {"last_request_at": 2000}}):
            self.assertEqual(self.check(st), ("", ""), st)


class SharedServer(unittest.TestCase):
    """Two providers on one port: the wanted model is listed, but the server works for the other one."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cfg = settings(self.tmp)
        self.cfg["servers"]["basalt-qwen"]["port"] = 8088
        self.world = FakeWorld(up={8088: ["inkling-2-mini", "qwen3.8-flash-next"]})
        self.world.st = {8088: busy_status(activity={"in_flight": 1})}

    def test_busy_beyond_wait_refuses_without_start(self):
        with self.assertRaises(gate.GateRefused) as cm:
            gate.ensure_server("basalt-qwen", self.cfg, **self.world.kw())
        self.assertEqual(cm.exception.other_model, "inkling-2-mini")
        self.assertEqual(self.world.starts, 0)

    def test_goes_quiet_after_one_sleep(self):
        self.world.quiet_after = 1
        out = gate.ensure_server("basalt-qwen", self.cfg, **self.world.kw())
        self.assertIn("draaide al", out)
        self.assertEqual(self.world.sleeps, 1)

    def test_wait_zero_refuses_without_sleeping(self):
        self.cfg["other_model_wait_seconds"] = 0
        with self.assertRaises(gate.GateRefused):
            gate.ensure_server("basalt-qwen", self.cfg, **self.world.kw())
        self.assertEqual(self.world.sleeps, 0)

    def test_check_call_names_other_option(self):
        refusal, _ = gate.check_call({"tasks": [{"goal": "x", "option": "build-local-xl"}]}, self.cfg, DELEGATION,
                                     **self.world.kw())
        self.assertTrue(refusal.startswith("Niets gestart"))
        self.assertIn("de route van dat model (build-local)", refusal)

    def test_loaded_model_passes(self):
        refusal, status = gate.check_call({"tasks": [{"goal": "x", "option": "build-local"}]}, self.cfg, DELEGATION,
                                          **self.world.kw())
        self.assertIsNone(refusal)
        self.assertIn("draaide al", status[0])


class Middleware(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.calls = 0

    def next_call(self, *_):
        self.calls += 1
        return '{"results": []}'

    def test_other_tools_pass(self):
        self.assertEqual(gate._middleware(tool_name="terminal", args={}, next_call=self.next_call), '{"results": []}')

    def test_no_settings_passes(self):
        gate._ctx = None
        out = gate._middleware(tool_name="delegate_task", args={"tasks": [{"goal": "x", "option": "build-local"}]},
                               next_call=self.next_call)
        self.assertEqual(self.calls, 1)
        self.assertEqual(out, '{"results": []}')

    def test_steer_passes_without_probing(self):
        cfg = settings(self.tmp, start="/nonexistent")
        gate._ctx = types.SimpleNamespace(get_config=lambda key, default=None: cfg.get(key, default))
        local_default = {**DELEGATION, "backends": {"model_map": {**DELEGATION["backends"]["model_map"],
                                                                   "default": "build-local"}}}
        orig = gate._delegation_config, gate.served_models, gate.gpu_processes
        gate._delegation_config = lambda: local_default
        gate.served_models = lambda port, timeout=3.0: self.fail("probed a server for a steer")
        gate.gpu_processes = lambda: self.fail("read the GPU for a steer")
        try:
            out = gate._middleware(tool_name="delegate_task",
                                   args={"action": "steer", "subagent_id": "sa-0-1", "message": "m"},
                                   next_call=self.next_call)
        finally:
            gate._delegation_config, gate.served_models, gate.gpu_processes = orig
            gate._ctx = None
        self.assertEqual(self.calls, 1)
        self.assertEqual(out, '{"results": []}')

    def test_refusal_returns_error_and_skips_children(self):
        cfg = settings(self.tmp, start="/nonexistent")
        gate._ctx = types.SimpleNamespace(get_config=lambda key, default=None: cfg.get(key, default))
        orig = gate._delegation_config, gate.served_models, gate.gpu_processes
        gate._delegation_config = lambda: DELEGATION
        gate.served_models = lambda port, timeout=3.0: None
        gate.gpu_processes = lambda: []
        try:
            out = gate._middleware(tool_name="delegate_task", args={"tasks": [{"goal": "x", "option": "build-local"}]},
                                   next_call=self.next_call)
        finally:
            gate._delegation_config, gate.served_models, gate.gpu_processes = orig
            gate._ctx = None
        self.assertEqual(self.calls, 0)
        self.assertIn("Niets gestart", json.loads(out)["error"])


class IdleWatch(unittest.TestCase):
    def test_script_syntax(self):
        subprocess.run(["bash", "-n", str(HERE / "idle_watch.sh")], check=True)


if __name__ == "__main__":
    unittest.main()
