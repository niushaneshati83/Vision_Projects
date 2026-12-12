# -*- coding: utf-8 -*-
"""Inject ml_recognition_notebook_cell.py into notebook cell MSGXDr89yIie."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
with open(
    os.path.join(ROOT, "ml_recognition_notebook_cell.py"), encoding="utf-8"
) as f:
    SRC = f.read()

if __name__ == "__main__":
    path = os.path.join(ROOT, "CA2_810101583.ipynb")
    nb = json.load(open(path, encoding="utf-8"))
    target_id = "MSGXDr89yIie"
    for c in nb["cells"]:
        if c.get("metadata", {}).get("id") != target_id:
            continue
        lines = SRC.splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        c["source"] = lines
        c["outputs"] = []
        c["execution_count"] = None
        break
    else:
        raise SystemExit("cell not found")

    json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Injected ML cell OK")
