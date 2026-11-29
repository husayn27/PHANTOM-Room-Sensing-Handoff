#!/bin/sh
# Bookworm runs the full stage plus the emulated-board integration; Trixie runs setup, tests and benchmarks.
chmod 644 /tmp/p9/pi5/*.py /tmp/p9/pi5/*.sh
chmod 755 /tmp/p9/pi5-out
run() {
  docker run --rm --platform linux/arm64 -e STAGE="$1" -e INTEGRATION="$2" \
    -v /tmp/p9/pi5:/bundle:ro -v /tmp/p9/pi5-out:/out "debian:$3" sh /bundle/stage.sh > "/tmp/p9/pi5-$3.log" 2>&1
  echo "$3 exit $?" >> "/tmp/p9/pi5-$3.log"
}
run bookworm-py311 1 bookworm &
run trixie-py313 0 trixie &
wait
tail -3 /tmp/p9/pi5-bookworm.log /tmp/p9/pi5-trixie.log
