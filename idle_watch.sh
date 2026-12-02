#!/usr/bin/env bash
# idle_watch.sh <port> <activity-file> <minutes> <stop-script>
# Runs the stop script once the server on <port> has been idle (activity file not written) for <minutes>.
# Exits as soon as the server no longer answers (stopped by hand or by another tool).
set -uo pipefail
port=$1 activity=$2 minutes=$3 stop=$4
limit=$((minutes * 60))
while sleep 60; do
	curl -s -m 5 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 || exit 0
	[ -e "$activity" ] || continue
	idle=$(( $(date +%s) - $(stat -c %Y "$activity") ))
	if [ "$idle" -ge "$limit" ]; then
		echo "idle ${idle}s on :$port, stopping via $stop"
		exec "$stop"
	fi
done
