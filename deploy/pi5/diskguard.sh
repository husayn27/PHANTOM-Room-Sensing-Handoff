#!/bin/sh
# Usage: diskguard.sh check|enforce   (reads PHANTOM_DATA_DIR and PHANTOM_MIN_FREE_GB)
# check: exit 1 when free space is below the minimum. enforce: also stop the collector, which
# seals both manifests on SIGTERM, before a full disk can truncate a journal line.
set -eu
dir=${PHANTOM_DATA_DIR:?PHANTOM_DATA_DIR is not set}
min_gb=${PHANTOM_MIN_FREE_GB:-5}
avail_kb=$(df -Pk "$dir" | awk 'NR == 2 {print $4}')
if [ "$avail_kb" -ge $((min_gb * 1024 * 1024)) ]; then
  exit 0
fi
echo "PHANTOM data disk low: $((avail_kb / 1024)) MiB free at $dir, minimum $min_gb GiB" >&2
if [ "${1:-check}" = enforce ] && systemctl is-active --quiet phantom-collector.service; then
  systemctl stop phantom-collector.service
  echo "Stopped phantom-collector.service; free space, then: sudo systemctl start phantom-collector" >&2
fi
exit 1
