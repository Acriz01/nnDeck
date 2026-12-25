"""Example plugin. Copy this folder, change the id in plugin.json, and start from here."""


NAMES = {"zh-Hant": "圓度", "zh-Hans": "圆度"}


def measure(ctx, lesion):
    # Volume compared with a ball of the lesion's longest diameter.
    ball = 3.14159 / 6 * lesion["longest_mm"] ** 3
    return {NAMES.get(ctx.language, "roundness"): round(min(1.0, lesion["volume_mm3"] / ball), 2)} if ball else {}


def export(ctx, folder):
    lines = [f"Case {ctx.case}", "Research use only. Not confirmed by a physician.", ""]
    for x in ctx.lesions:
        sure = "" if x["confidence"] is None else f", confidence {x['confidence']:.0%}"
        lines.append(f"{x['number']}. {x['name']}: {x['longest_mm']} mm, {x['volume_mm3']} mm3{sure}")
    if not ctx.lesions:
        lines.append("No regions found.")
    (folder / "report.txt").write_text("\n".join(lines), encoding="utf-8")
