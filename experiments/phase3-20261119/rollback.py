"""Preview by default; restore changed pre-Phase-3 host files only, never hardware/data.

New Phase-3 modules/evidence remain archived. Do not use Phase-3 entry points after
rollback: their dependencies have been restored to the earlier API.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    manifest = json.loads((HERE/'outputs/final_manifest.json').read_text())
    backup = json.loads((HERE/'host-backup/checksums.json').read_text())
    names = manifest['modified_host_files_since_snapshot']
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    # Check every file before changing any, never overwrite subsequent user edits.
    for name in names:
        if digest(HERE/'host-backup'/name) != backup[name]:
            raise SystemExit('Backup checksum mismatch: '+name)
        if digest(ROOT/name) != manifest['final_code_sha256'][name]:
            raise SystemExit('Later host edit detected; refusing overwrite: '+name)
    print(('Restoring' if args.apply else 'Would restore')+': '+', '.join(names))
    if args.apply:
        for name in names:
            shutil.copy2(HERE/'host-backup'/name, ROOT/name)
    print('New modules, tests and evidence retained. No firmware/reset, dataset or checkpoint action.')


if __name__ == '__main__':
    main()
