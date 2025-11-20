# in app.py (imports)
import json
from collections import Counter

def summarize_results(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    total_objects = len(data)
    by_direction = Counter()
    per_object = {}
    for tid, entries in data.items():
        dirs = [e.get("direction", "unknown") for e in entries]
        if not dirs:
            main = "unknown"
        else:
            main = Counter(dirs).most_common(1)[0][0]
        per_object[tid] = {"main_direction": main, "frames": len(entries)}
        by_direction[main] += 1
    return {"total_objects": total_objects, "by_direction": dict(by_direction), "per_object": per_object}
