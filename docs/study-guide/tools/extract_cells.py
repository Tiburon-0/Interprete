import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
nb = json.load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs/italiano-inglese-translation-transformer.ipynb"))
ids = [("config","class Config:"),("setup","# data handling"),("load","raw = pd.read_csv("),("head","data.head()"),
 ("explore",'print("Sentence pairs:"'),("lengths","def clean(sentence):"),("vocab","from collections import Counter"),
 ("leak","from sklearn.model_selection import train_test_split"),("split","# SPLIT CELL"),("vectorize","# VECTORIZATION CELL"),
 ("dataset","# MAKE DATASET CELL"),("dscheck","train_ds = make_dataset("),("batchprint","for batch in train_ds.take(1):"),
 ("encoder","class TransformerEncoder"),("posemb","class PositionalEmbedding"),("decoder","class TransformerDecoder"),
 ("model","def edit_distance"),("train","class EpochTimer"),("curves","hist = pd.read_csv(log_path)"),
 ("evaluate","transformer.evaluate(valid_ds)"),("decode","english_vocab = english_vectorization.get_vocabulary()"),
 ("samples","rng = np.random.default_rng(config.seed)"),("subset","# a fixed set of test sentences"),
 ("batchdecode","# translate many sentences simultaneously"),("score","import sacrebleu")]
ansi = re.compile(r"\x1b\[[0-9;]*m")
noise = re.compile(r"^(I0000|W0000|WARNING: All log|To enable the following|.*cpu_feature_guard|.*UserWarning|\s+warnings\.warn|.*saveable\.load_own|\s*\d+/\d+ .*━)")
out = []
for cid, first in ids:
    cell = next(c for c in nb["cells"] if c["cell_type"]=="code" and "".join(c["source"]).lstrip().startswith(first))
    src = "".join(cell["source"]).rstrip()
    texts = []
    for o in cell.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain", "")
        t = ansi.sub("", "".join(t) if isinstance(t, list) else t)
        if "<Figure" in t or "IPython.core.display" in t: texts.append("[figure]"); continue
        keep = [l for l in t.splitlines() if not noise.match(l)]
        if keep: texts.append("\n".join(keep).strip())
    o = "\n".join(x for x in texts if x).strip()
    if cid == "model":
        o = "\n".join(l for l in o.splitlines() if "params" in l or l == "[figure]")
    if cid == "batchprint": o = o[:900] + "\n…"
    out.append({"id": cid, "first": first, "code": src, "output": o[:2500]})
    if False:
        print(f"\n### {cid}")
        for n, line in enumerate(src.splitlines(), 1): print(f"{n:3d} {line}")
open(Path(__file__).resolve().parents[1] / "js/cells.js", "w").write("window.NB_CELLS = " + json.dumps(out, ensure_ascii=False, indent=1) + ";\n")
print("\nwrote", len(out), "cells;", sum(len(c["code"]) for c in out), "chars of code")
for c in out: print(c["id"], "| output:", c["output"][:70].replace("\n"," / "))
