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

    def kw(self):
        return {"probe": self.probe, "gpu": self.gpu, "run": self.run}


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
