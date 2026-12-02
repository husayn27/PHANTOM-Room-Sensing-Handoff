#!/bin/zsh
set -eu
cd "${0:A:h}"
tools_dir="$PWD/.device-tools"
mkdir -p "$tools_dir"
ports=(/dev/cu.usbserial*(N) /dev/cu.SLAB_USBtoUART*(N) /dev/cu.usbmodem*(N))
if (( ${#ports} != 1 )); then
  print -u2 'Connect only the new ESP32 by USB. Keep the original pair on wall power.'
  exit 1
fi
port=$ports[1]
probe=$(esptool --port "$port" read-mac) || { print -u2 "$probe"; exit 1; }
print -r -- "$probe"
mac=$(print -r -- "$probe" | awk '/^MAC:/{print tolower($2); exit}')
if [[ "$mac" != 30:76:f5:93:70:c4 ]]; then
  print -u2 'Could not identify a new board. The original PHANTOM boards are excluded.'
  exit 1
fi
if ! print -r -- "$probe" | grep -Eq 'Chip (type:|is) +ESP32([[:space:](]|-D|-U|-P|-S0)'; then
  print -u2 'This launcher targets the original ESP32 family. Share the chip-type line for this board.'
  exit 1
fi
cli="$tools_dir/arduino-cli"
if [[ ! -x "$cli" ]]; then
  archive="$tools_dir/arduino-cli.tar.gz"
  curl -fL --connect-timeout 10 --max-time 180 --retry 1 -o "$archive" https://downloads.arduino.cc/arduino-cli/arduino-cli_1.3.1_macOS_ARM64.tar.gz || { print -u2 'Internet is needed once to download the compiler tools. Switch the Mac to its regular Wi-Fi and rerun.'; exit 1; }
  tar -xzf "$archive" -C "$tools_dir" arduino-cli
fi
index='https://espressif.github.io/arduino-esp32/package_esp32_index.json'
if ! "$cli" core list | grep -q '^esp32:esp32 '; then
  "$cli" core update-index --additional-urls "$index"
  "$cli" core install esp32:esp32@3.3.2 --additional-urls "$index"
fi
sketch="$PWD/firmware-experiments/DeviceSignal"
build_dir="$tools_dir/build"
"$cli" compile --fqbn esp32:esp32:esp32 --build-path "$build_dir" "$sketch"
print "Ready to replace the firmware on $mac at $port. Type FLASH to continue:"
read -r answer
[[ "$answer" = FLASH ]] || exit 0
again=$(esptool --port "$port" read-mac | awk '/^MAC:/{print tolower($2); exit}')
[[ "$again" = "$mac" ]] || { print -u2 'Board identity changed.'; exit 1; }
"$cli" upload --fqbn esp32:esp32:esp32 --port "$port" --input-dir "$build_dir" "$sketch"
exec "$PWD/.venv/bin/python" "$PWD/setup_third_station.py" "$port"
