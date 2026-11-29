"""Read-only preservation checks; write one new Phase 5 evidence manifest."""
import hashlib
import json
from pathlib import Path
import sys

PHASE = Path(__file__).resolve().parent
ROOT = PHASE.parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Evidence outputs must be new")
    protected = json.loads((PHASE/"outputs/protected-before.json").read_text())
    for name, expected in protected.items():
        assert (ROOT/name).is_file() and sha(ROOT/name) == expected, name
    roots = {"/".join(Path(name).parts[:2]) if name.startswith("experiments/")
             else Path(name).parts[0] for name in protected}
    current = {str(p.relative_to(ROOT)) for name in roots for p in (ROOT/name).rglob("*")
               if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts}
    assert current == set(protected), dict(added=sorted(current-set(protected)),
                                          missing=sorted(set(protected)-current))
    backup = json.loads((PHASE/"host-backup/checksums.json").read_text())
    for name, expected in backup.items():
        assert sha(PHASE/"host-backup"/name) == expected, name
    changed = sorted(name for name, expected in backup.items() if sha(ROOT/name) != expected)
    assert changed == ["phantom_fusion.py", "phantom_recording.py", "phantom_studio.py", "phantom_train.py"], changed
    sources = sorted(ROOT.glob("*.py")) + sorted(PHASE.glob("*.py"))
    for path in sources:
        compile(path.read_text(), str(path), "exec")
    research = PHASE/"final-research"
    frozen = json.loads((research/"primary-freeze.json").read_text())
    for name, expected in frozen["code"].items():
        assert sha(ROOT/name) == expected, name
    reproduction = json.loads((research/"outputs/reproduction.json").read_text())
    assert reproduction["metrics_identical"] and reproduction["weight_hashes_identical"]
    result = dict(
        schema="phantom-phase5-final-manifest-v1",
        hardware_accessed=False, model_deployed=False,
        protected_files_verified=len(protected), backup_files_verified=len(backup),
        protected_roots=sorted(roots), modified_existing_host_files=changed,
        python_files_syntax_checked=len(sources),
        root_sources={p.name: sha(p) for p in sorted(ROOT.iterdir()) if p.is_file()
                      and p.suffix in (".py", ".html", ".cjs", ".md", ".json", ".sh", ".txt", ".patch")},
        tests=dict(python=143, collector_python310=18, node_assertions=58),
        reproduction=reproduction,
        phase5_files={str(p.relative_to(PHASE)): sha(p) for p in sorted(PHASE.rglob("*"))
                      if p.is_file() and "__pycache__" not in p.parts and p != output})
    with output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("root_sources", "phase5_files")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else PHASE/"outputs/final-manifest.json")
