"""Finalize a read-only preservation check and exclusive-create Phase 3 manifest."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE/'outputs'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    protected = json.loads((OUT/'protected-before.json').read_text())
    changed = [name for name, checksum in protected.items()
               if not (ROOT/name).exists() or digest(ROOT/name) != checksum]
    if changed:
        raise SystemExit('Protected artifacts changed: '+str(changed))
    roots = ('datasets', 'recordings', 'backups', 'firmware-experiments', 'models',
             'experiments/overnight-20261119', 'experiments/phase2-20261119')
    inventory = {str(p.relative_to(ROOT)) for name in roots for p in (ROOT/name).rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts}
    added = sorted(inventory-set(protected))
    if added:
        raise SystemExit('New files in protected locations require review: '+str(added))
    backup = json.loads((HERE/'host-backup/checksums.json').read_text())
    for name, checksum in backup.items():
        assert digest(HERE/'host-backup'/name) == checksum, name
    top = sorted(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py', '.html', '.cjs', '.md', '.json'))
    code = {p.name: digest(p) for p in top}
    code.update({name: digest(ROOT/name) for name in backup if name not in code})
    modified = [name for name, checksum in backup.items() if code.get(name) != checksum]
    sources = sorted(ROOT.glob('*.py')) + sorted(HERE.glob('*.py'))
    for p in sources:
        ast.parse(p.read_text(), filename=str(p))
    differences = []
    for name in modified:
        differences.extend(difflib.unified_diff((HERE/'host-backup'/name).read_text().splitlines(True),
                                               (ROOT/name).read_text().splitlines(True),
                                               fromfile='phase2/'+name, tofile='phase3/'+name))
    with (OUT/'host-changes.diff').open('x') as f:
        f.writelines(differences)
    manifest = {'protected_files_verified_unchanged': len(protected), 'protected_changes': changed,
                'new_protected_files': added,
                'backup_files_verified': len(backup), 'modified_host_files_since_snapshot': modified,
                'new_top_level_files': sorted(set(code)-set(backup)), 'final_code_sha256': code,
                'experiment_source_sha256': {p.name: digest(p) for p in HERE.iterdir() if p.is_file()},
                'output_sha256': {str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*') if p.is_file()},
                'syntax_checked_python_files': len(sources), 'hardware_actions': [],
                'models_deployed': [], 'split_or_label_changes': []}
    with (OUT/'final_manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    print(json.dumps({k: manifest[k] for k in ('protected_files_verified_unchanged',
                     'backup_files_verified', 'modified_host_files_since_snapshot',
                     'new_top_level_files', 'syntax_checked_python_files')}, indent=2))


if __name__ == '__main__':
    main()
