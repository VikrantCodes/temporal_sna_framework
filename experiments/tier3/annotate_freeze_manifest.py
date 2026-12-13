#!/usr/bin/env python
"""
Documentation-only annotation of the Tier 3 freeze manifest.

Adds:
  - commands: "python -m tests.test_tier3_full"
  - validation: "tier3_full_script_validator":
        "PASS (12/12 checks) via python -m tests.test_tier3_full"

Preserves:
  - frozen_at_utc (byte-for-byte)
  - all sha256 entries
  - all existing validation entries
  - all experiment result files

Idempotent: running twice does not duplicate entries.
"""

from pathlib import Path
import hashlib
import json


MANIFEST = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3\TIER3_FREEZE_MANIFEST.json"
)

CMD = "python -m tests.test_tier3_full"
VAL_KEY = "tier3_full_script_validator"
VAL_TXT = "PASS (12/12 checks) via python -m tests.test_tier3_full"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    before_hash = sha256(MANIFEST)
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))

    frozen_before = m.get("frozen_at_utc")
    sha_before = dict(m.get("sha256", {}))

    # ---- 1. commands ----
    cmds = m.setdefault("commands", [])
    if cmds.count(CMD) == 0:
        # place after the pytest entry, before audit
        try:
            idx = cmds.index(
                "python -m pytest tests/test_tier3_no_action_saturation.py -v"
            ) + 1
        except ValueError:
            idx = len(cmds)
        cmds.insert(idx, CMD)
        cmd_status = "inserted"
    elif cmds.count(CMD) == 1:
        cmd_status = "already present (no change)"
    else:
        raise RuntimeError(f"duplicate command entries: {cmds.count(CMD)}")

    # ---- 2. validation ----
    val = m.setdefault("validation", {})
    if VAL_KEY in val and val[VAL_KEY] == VAL_TXT:
        val_status = "already present (no change)"
    elif VAL_KEY in val:
        raise RuntimeError(
            f"validation[{VAL_KEY}] already present with different value: "
            f"{val[VAL_KEY]!r}"
        )
    else:
        val[VAL_KEY] = VAL_TXT
        val_status = "inserted"

    MANIFEST.write_text(
        json.dumps(m, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    after_hash = sha256(MANIFEST)

    # ---- Verify ----
    m2 = json.loads(MANIFEST.read_text(encoding="utf-8"))

    assert m2.get("frozen_at_utc") == frozen_before, "frozen_at_utc changed"
    assert dict(m2.get("sha256", {})) == sha_before, "sha256 block changed"
    assert m2["commands"].count(CMD) == 1, "command count != 1"
    assert m2["validation"].get(VAL_KEY) == VAL_TXT, "validation entry missing"

    print("Manifest path        :", MANIFEST)
    print("Command              :", cmd_status)
    print("Validation entry     :", val_status)
    print()
    print("frozen_at_utc        :", frozen_before, "(unchanged)")
    print("sha256 block         : unchanged")
    print()
    print("Manifest SHA-256 before:", before_hash)
    print("Manifest SHA-256 after :", after_hash)
    print()
    print("Final commands[]:")
    for c in m2["commands"]:
        print("  -", c)
    print()
    print("Final validation keys:")
    for k in sorted(m2["validation"].keys()):
        print("  -", k)


if __name__ == "__main__":
    main()