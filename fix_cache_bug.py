"""Fixes the 'ndarray is not JSON serializable' crash in task_1_fast.py. Run once:  python fix_cache_bug.py"""
from pathlib import Path

p = Path(__file__).resolve().parent / "task_1_fast.py"
s = p.read_text(encoding="utf-8")

old1 = '''    cached = state.get(key)
    if cached is not None:
        cached["confusion_matrix"] = np.load(cached["cm_path"])
        return cached
'''
new1 = '''    cached = state.get(key)
    if cached is not None:
        return {**cached, "confusion_matrix": np.load(cached["cm_path"])}  # copy: never put arrays into the saved state
'''
old2 = 'json.dumps(self.data, indent=1)'
new2 = 'json.dumps(self.data, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))'

if new1 in s:
    print("Already fixed.")
else:
    assert s.count(old1) == 1, "Pattern 1 not found - is this the latest task_1_fast.py?"
    s = s.replace(old1, new1)
    if old2 in s:
        s = s.replace(old2, new2)
    p.write_text(s, encoding="utf-8")
    print("Fixed task_1_fast.py")
