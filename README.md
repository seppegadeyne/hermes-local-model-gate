# hermes-local-model-gate

Hermes plugin that makes local model routes safe to hand to `delegate_task`. When a subagent is
routed to a local model server (a `model_map` option of the advanced-delegation plugin, or
`delegation.provider` in the default backend), the gate runs before any child starts:

1. Server already answers with the expected model id: nothing to do.
2. Otherwise the GPU must be free: no other listed local model server answers, and no GPU process
   holds more than `max_foreign_vram_mib` (desktop, browser and chat apps stay below it).
3. The server's start script runs (serialized with a file lock across sessions and gateways), and
   the server must answer with the model id afterwards.
4. Optional: an idle watcher (`systemd-run --user` unit) runs the stop script after
   `idle_stop_minutes` without writes to the server's log, only for servers the gate started.

If any step fails, the whole `delegate_task` call is refused with an instruction the lead can act
on (pick a hosted route, or ask the operator to stop the other model). Calls that use no listed
provider pass through untouched. One local model per call: a call that asks for two different
local servers is refused, because one GPU runs one of them.

Implementation: a `tool_execution` middleware (no 30 s hook timeout, and `delegate_task` is exempt
from the sequential tool deadline, so a start script of a few minutes is fine).

## Settings

`plugins.entries.local-model-gate.settings` in the profile's `config.yaml`:

```yaml
plugins:
  entries:
    local-model-gate:
      settings:
        servers:                          # keyed by Hermes provider name
          my-local-provider:
            port: 8091
            model: my-model-id            # must appear in GET /v1/models
            start: /path/to/start.sh      # must exit 0 once the server answers
            stop: /path/to/stop.sh        # for the idle watcher
            activity_file: /path/to/server.log
            env: {EXTRA_ARGS: "--some-flag"}   # optional extra environment for the start script
        llm_ports: [8080, 8091]           # every local model port; one answering = GPU taken
        max_foreign_vram_mib: 1536
        start_timeout_seconds: 900
        idle_stop_minutes: 30             # 0 = never stop
```

Enable with `hermes plugins enable local-model-gate`. Changes apply to new sessions.

## Tests

```bash
python3 -m unittest -v test_local_model_gate
hermes plugins doctor . --ci
```

## License

MIT
