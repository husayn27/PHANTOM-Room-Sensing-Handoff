#!/bin/zsh
set -eu
cd "${0:A:h}"
src=experiments/ble-phone-check
bin=.device-tools/phantom-phone-check
if [[ ! -x "$bin" || "$src/main.m" -nt "$bin" || "$src/Info.plist" -nt "$bin" ]]; then
    /usr/bin/clang -fobjc-arc "$src/main.m" -framework Foundation -framework CoreBluetooth -Wl,-sectcreate,__TEXT,__info_plist,"$src/Info.plist" -o "$bin"
fi
exec "$bin" "$@"
