"""Rebuild web/vendor/niivue.min.js (needs Node.js; only for developers).

nnDeck ships the NiiVue viewer as one local file, because the program has to work offline.
One change is made to it: NiiVue draws a voxel as outline when any of its six neighbours
differs. Thoracic CT often has 5 mm slices, where nearly every voxel of a lesion differs from
the slice above or below, so the "outline" filled the whole lesion. The patched version only
compares neighbours within the slice.
"""
import subprocess
import tempfile
from pathlib import Path

VERSION = "0.69.0"
OLD = "(idx != R) || (idx != L) || (idx != A) || (idx != P) || (idx != S) || (idx != I)"
NEW = "(idx != R) || (idx != L) || (idx != A) || (idx != P)"
OUT = Path(__file__).resolve().parent.parent / "web/vendor/niivue.min.js"

with tempfile.TemporaryDirectory() as tmp:
    run = lambda *c: subprocess.run(c, cwd=tmp, check=True)
    run("npm", "init", "-y")
    run("npm", "install", f"@niivue/niivue@{VERSION}", "esbuild")
    lib = Path(tmp) / "node_modules/@niivue/niivue/build/niivue/index.js"
    text = lib.read_text(encoding="utf-8")
    assert OLD in text, "NiiVue changed its shader; look at the outline code again"
    lib.write_text(text.replace(OLD, NEW), encoding="utf-8")
    (Path(tmp) / "entry.js").write_text('export { Niivue } from "@niivue/niivue";', encoding="utf-8")
    run("npx", "esbuild", "entry.js", "--bundle", "--format=esm", "--minify", "--platform=browser",
        "--legal-comments=eof", f"--outfile={OUT}")
