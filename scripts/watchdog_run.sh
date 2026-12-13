#!/bin/bash
# Run a command; kill it if its resident memory passes LIMIT_MB, so WSL itself never runs out.
LIMIT_MB=${LIMIT_MB:-6000}
"$@" &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  rss=$(( $(ps -o rss= -p $pid 2>/dev/null || echo 0) / 1024 ))
  (( rss > peak )) && peak=$rss
  if (( rss > LIMIT_MB )); then echo "WATCHDOG: killed at ${rss} MB" ; kill -9 $pid; fi
  sleep 0.2
done
wait $pid; code=$?
echo "WATCHDOG: exit $code, peak ${peak} MB"
