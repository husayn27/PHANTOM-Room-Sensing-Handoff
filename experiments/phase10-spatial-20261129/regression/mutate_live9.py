"""Mutation check of test_phantom_live9.cjs on a copy of the dashboard (the repository files are not touched)."""
import os, shutil, subprocess, tempfile

REPO = str(__import__("pathlib").Path(__file__).resolve().parents[3])
src = open(f"{REPO}/phantom_live9.html").read()
MUTANTS = {
    "stabilized label shows no zone": ('`STABILIZED: ${st.label} ·', '`STABILIZED: ${labelText(null)} ·'),
    "filtered range line not drawn": ('line(fl,"#4cc38a",2.2);', ''),
    "disconnect leaves the stabilized estimate": ('$("estimate").textContent=$("estimateStable").textContent="Dashboard disconnected',
                                                 '$("estimate").textContent="Dashboard disconnected'),
    "credible outline uses non-credible cells": ('if(!c||!f.shown(x,y))continue;const i=', 'if(!f.shown(x,y))continue;const i='),
    "raw and stable zone counters swapped": ('["Raw, all",rate(zc.raw.changes', '["Raw, all",rate(zc.stable.changes'),
    "ambiguity not explained": ('; drawn as both, not a jump', ''),
    "range rings missing on the raw map": ('if(est&&track&&track.radars)rings(', 'if(false)rings('),
}
env = dict(os.environ, PYTHONPATH=REPO)
for name, (old, new) in MUTANTS.items():
    assert src.count(old) == 1, name
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/phantom_live9.html", "w").write(src.replace(old, new))
        shutil.copy(f"{REPO}/test_phantom_live9.cjs", d)
        r = subprocess.run(["node", f"{d}/test_phantom_live9.cjs"], capture_output=True, text=True, env=env)
    print(f"{'CAUGHT' if r.returncode else 'SURVIVED'}: {name}")
with tempfile.TemporaryDirectory() as d:
    open(f"{d}/phantom_live9.html", "w").write(src)
    shutil.copy(f"{REPO}/test_phantom_live9.cjs", d)
    r = subprocess.run(["node", f"{d}/test_phantom_live9.cjs"], capture_output=True, text=True, env=env)
    print("unmutated copy:", r.stdout.strip() or r.stderr.strip()[-300:])
