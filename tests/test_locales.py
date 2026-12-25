"""Every text the program can show exists in every language, with the same placeholders."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANG = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "web/locales").glob("*.json")}


def used_keys():
    js = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "web/js").rglob("*.js"))
    keys = set(re.findall(r'(?<![\w.])t\(\s*"([\w.]+)"', js))
    keys = {k for k in keys if not k.endswith((".", "_"))}
    py = "\n".join(p.read_text(encoding="utf-8") for d in ("nndeck", "engine_runner") for p in (ROOT / d).rglob("*.py"))
    keys |= {k for k in re.findall(r'"((?:err|hw\.note|job|engine\.step)\.[a-z0-9_.]+)"', py)} - {"job.json"}
    return keys


def test_all_keys_exist():
    assert set(LANG) == {"en", "zh-Hant", "zh-Hans"}
    for name, words in LANG.items():
        assert not used_keys() - set(words), name


def test_same_keys_and_placeholders():
    base = LANG["en"]
    for name, words in LANG.items():
        assert set(words) == set(base), (name, set(words) ^ set(base))
        for k in base:
            assert set(re.findall(r"\{(\w+)\}", words[k])) == set(re.findall(r"\{(\w+)\}", base[k])), (name, k)
