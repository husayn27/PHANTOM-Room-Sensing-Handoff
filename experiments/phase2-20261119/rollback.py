"""Dry-run by default. Restore snapshotted host files only after verifying no later edits.

Never deletes new files, modifies recordings, or flashes/resets a board. WARNING:
the old collector deliberately pulses reset on startup. Do not run that collector
against hardware without explicit reset permission.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--apply', action='store_true')
args = p.parse_args()
manifest = json.loads((HERE/'outputs/final_manifest.json').read_text())
backup = json.loads((HERE/'host-backup/checksums.json').read_text())
names = manifest['modified_host_files_since_snapshot']
for name in names:
    current, saved = ROOT/name, HERE/'host-backup'/name
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(saved) != backup[name]:
        raise SystemExit('Backup checksum mismatch: ' + name)
    if digest(current) != manifest['final_code_sha256'][name]:
        raise SystemExit('Later host edit detected; refusing overwrite: ' + name)
print(('Restoring' if args.apply else 'Would restore') + ': ' + ', '.join(names))
if args.apply:
    for name in names:
        shutil.copy2(HERE/'host-backup'/name, ROOT/name)
print('New modules, tests, reports and data are retained. No firmware action performed.')
