"""Anonim, hesaplanabilir inceleme tabloları."""

import csv
import json
import numpy as np


def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: (
                        "unknown"
                        if v is None
                        else json.dumps(v, ensure_ascii=False)
                        if isinstance(v, (list, dict))
                        else v
                    )
                    for k, v in row.items()
                }
            )


def stats(values):
    a = [float(x) for x in values if x is not None]
    q = [round(float(z), 6) for z in np.percentile(a, [25, 50, 75])] if a else [None] * 3
    return dict(n=len(a), missing=len(values) - len(a), q1=q[0], median=q[1], q3=q[2])
