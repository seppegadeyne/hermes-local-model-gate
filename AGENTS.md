# AGENTS.md

## Purpose

Start a local model server before a delegate_task child runs on it, and refuse the call when the GPU is
not free. Nothing else: routing itself stays in the delegation backend (advanced-delegation `model_map`).

## Rules

- Fail closed for listed providers: any error in the check refuses the call with a message that says
  nothing started and what the lead can do instead. Never let a child start on a server that does not answer.
- Pass everything else through untouched (other tools, hosted routes, no settings).
- No private paths, hostnames or names in code, tests or README; install-specific values live in settings.
- Tests are offline stdlib (`python3 -m unittest -v test_local_model_gate`); no GPU, no servers.
- Bump `version` in plugin.yaml on every behavior change.

## Done

Unit tests green, `hermes plugins doctor . --ci` exit 0, one live probe per route (start from a stopped GPU,
refusal while another model runs) checked in `state.db`.
