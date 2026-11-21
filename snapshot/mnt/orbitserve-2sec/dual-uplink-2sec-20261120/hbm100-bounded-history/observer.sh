#!/bin/bash
cd "$(dirname "$0")"
pid=$(cat recovery.pid)
while [ "$(ps -p "$pid" -o stat= | cut -c1)" = S ]; do
  stage=$(awk '/ control$| bounded$| START 2x min_load$/{line=$0} END{print line}' recovery.log)
  ts=$(TZ=Asia/Shanghai date -Is)
  while read -r child; do
    role=runner
    case "$(tr '\0' ' ' < "/proc/$child/cmdline" 2>/dev/null)" in *frame24_day_rpc.py*) role=network;; esac
    awk -v t="$ts" -v stage="$stage" -v id="$child" -v role="$role" '
      /^VmRSS:/ {rss=$2} /^VmHWM:/ {peak=$2}
      END {if (rss && peak) print t "\t" stage "\t" role "\t" id "\t" rss "\t" peak}
    ' "/proc/$child/status" 2>/dev/null
  done < <(ps -g "$pid" -o pid=,comm= | awk '$2=="python"{print $1}')
  sleep 30
done
