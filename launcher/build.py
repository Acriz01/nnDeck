"""Build nnDeck.exe on any system.

    pip install ziglang cairosvg pillow
    python launcher/build.py
"""
import io
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    version = re.search(r'__version__ = "([\d.]+)"', (ROOT / "nndeck/__init__.py").read_text(encoding="utf-8"))[1]
    import cairosvg
    from PIL import Image
    big = Image.open(io.BytesIO(cairosvg.svg2png(url=str(ROOT / "web/icon.svg"), output_width=256, output_height=256)))
    big.save(HERE / "nnDeck.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    numbers = version.replace(".", ",") + ",0"
    (HERE / "nnDeck.rc").write_text(f'''1 ICON "nnDeck.ico"
1 24 "nnDeck.exe.manifest"
1 VERSIONINFO
FILEVERSION {numbers}
PRODUCTVERSION {numbers}
BEGIN
  BLOCK "StringFileInfo" BEGIN BLOCK "040904b0" BEGIN
    VALUE "FileDescription", "nnDeck"
    VALUE "ProductName", "nnDeck"
    VALUE "FileVersion", "{version}"
    VALUE "ProductVersion", "{version}"
    VALUE "LegalCopyright", "Copyright (c) 2026 Acriz Lu, MIT License"
  END END
  BLOCK "VarFileInfo" BEGIN VALUE "Translation", 0x409, 1200 END
END
''', encoding="ascii")
    subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-Os", "-s", "-municode",
                    "-Wl,--subsystem,windows", f'-DND_VERSION=L"{version}"', "nnDeck.c", "nnDeck.rc", "-o",
                    str(ROOT / "nnDeck.exe"), "-lcomctl32", "-lgdi32", "-luser32", "-lshell32"], cwd=HERE, check=True)
    for junk in (ROOT / "nnDeck.pdb", ROOT / "nnDeck.lib"):
        junk.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
