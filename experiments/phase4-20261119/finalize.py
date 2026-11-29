"""Read-only preservation checks, then exclusive final inventory creation."""
import difflib
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from phantom_recording import sha, write_new


def main():
    phase = Path(__file__).parent
    before = json.loads((phase/"outputs/protected-before.json").read_text())
    roots = ("datasets", "recordings", "backups", "firmware-experiments", "models", "esp-csi",
             "experiments/overnight-20261119", "experiments/phase2-20261119", "experiments/phase3-20261119")
    current = {str(p.relative_to(ROOT)): sha(p) for name in roots for p in (ROOT/name).rglob("*")
               if p.is_file() and not {"__pycache__", ".git"} & set(p.parts)}
    if before != current:
        raise ValueError("Protected content changed")
    backups = json.loads((phase/"host-backup/checksums.json").read_text())
    if any(sha(phase/"host-backup"/n) != digest for n, digest in backups.items()):
        raise ValueError("Backup mismatch")
    modified = sorted(n for n, digest in backups.items() if sha(ROOT/n) != digest)
    if modified != ["presence_compare.py", "presence_ml.py"]:
        raise ValueError("Unexpected host-source modification")
    diffs = {name: "".join(difflib.unified_diff((phase/"host-backup"/name).read_text().splitlines(True),
                 (ROOT/name).read_text().splitlines(True), fromfile="before/"+name, tofile="after/"+name))
             for name in modified}
    write_new(phase/"outputs/legacy-source-diff.json", diffs)
    sources = list(ROOT.glob("*.py")) + list(phase.glob("*.py"))
    for p in sources:
        compile(p.read_text(), str(p), "exec")
    tests = (phase/"outputs/all-tests-release.log").read_text()
    if "Ran 124 tests" not in tests or "FAILED" in tests or "OK" not in tests:
        raise ValueError("Release tests do not pass")
    measured = json.loads((phase/"outputs/measured-results.json").read_text())
    if not all(measured[k] for k in ("repeated_metrics_identical", "weight_hashes_identical", "source_hashes_match")):
        raise ValueError("Reproducibility failed")
    report = ROOT/"PHASE4_OFFLINE_DEVELOPMENT_RESULTS.md"
    if "_PENDING" in report.read_text():
        raise ValueError("Unfinished report")
    ports = {}
    for port in (8766, 8771):
        with socket.socket() as sock:
            sock.settimeout(.3)
            ports[str(port)] = "closed" if sock.connect_ex(("127.0.0.1", port)) else "open"
    if "open" in ports.values():
        raise ValueError("Owned/reserved listener unexpectedly open")
    inventory = {str(p.relative_to(phase)): sha(p) for p in phase.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts}
    manifest = dict(protected_files=len(before), protected_changed=0, protected_added=0,
        backup_files=len(backups), backups_verified=True, modified_existing_host_files=modified,
        root_sources={p.name: sha(p) for p in ROOT.iterdir()
                      if p.is_file() and p.suffix in (".py", ".html", ".cjs", ".md")},
        python_syntax_files=len(sources), python_tests=124, idf_tests=18, node_assertions=42,
        report_sha256=sha(report), ports=ports, phase4_inventory=inventory,
        excludes=["__pycache__", "Git internals", "final manifest self-hash"])
    write_new(phase/"outputs/final-manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("protected_files", "protected_changed",
        "backup_files", "modified_existing_host_files", "python_syntax_files", "report_sha256", "ports")}, indent=2))


if __name__ == "__main__":
    main()
