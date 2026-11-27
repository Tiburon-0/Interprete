"""Regenerates js/modeldata.js. Run from anywhere: python docs/study-guide/tools/extract_model.py
Rebuild the notebook's model from its own cells, load trained weights, verify against saved outputs,
and export real matrices for the study guide. CPU only; reads project files, writes only js/modeldata.js and report.json
in docs/study-guide/. Needs results/m1b.weights.h5, results/m1c1.weights.h5, results/*_test_outputs.csv and data/raw/ita-eng/ita.txt."""
import os, sys, json, csv, re, string, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import TextVectorization
from sklearn.model_selection import GroupShuffleSplit

from pathlib import Path
PROJ = str(Path(__file__).resolve().parents[3])  # repo root (docs/study-guide/tools/ -> up 3)
OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1])  # docs/study-guide
nb = json.load(open(f"{PROJ}/runs/italiano-inglese-translation-transformer.ipynb"))
src = lambda first: next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).lstrip().startswith(first))

g = dict(pd=pd, np=np, tf=tf, keras=keras, layers=layers, TextVectorization=TextVectorization, GroupShuffleSplit=GroupShuffleSplit,
         string=string, re=re, csv=csv)
exec(src("class Config:"), g)
config = g["config"]
raw = pd.read_csv(f"{PROJ}/data/raw/ita-eng/ita.txt", sep="\t", header=None, names=["english", "italian", "attribution"], quoting=csv.QUOTE_NONE, encoding="utf-8")
data = raw[["italian", "english"]].copy()
data["english"] = data["english"].apply(lambda item: "[start] " + item + " [end]")
g["data"] = data
exec(src("# SPLIT CELL"), g)
exec(src("# VECTORIZATION CELL"), g)
ita_vec, eng_vec = g["italian_vectorization"], g["english_vectorization"]
ita_vocab, eng_vocab = g["ita_vocab"], g["eng_vocab"]
print("vocab sizes", len(ita_vocab), len(eng_vocab))

def build(m1c1: bool):
    enc_src = src("class TransformerEncoder")
    if not m1c1:
        enc_src = "\n".join(l for l in enc_src.splitlines() if "supports_masking" not in l)
    gg = dict(g)
    exec(enc_src, gg); exec(src("class PositionalEmbedding"), gg); exec(src("class TransformerDecoder"), gg)
    exec(src("def edit_distance").split("transformer = get_transformer(config)")[0], gg)
    m = gg["get_transformer"](config)
    m.load_weights(f"{PROJ}/results/{'m1c1' if m1c1 else 'm1b'}.weights.h5")
    return m

start_id, end_id = eng_vocab.index("[start]"), eng_vocab.index("[end]")
def translate(model, sents):
    src_ids = ita_vec(sents).numpy()
    tgt = np.zeros((len(sents), config.sequence_length), dtype="int64"); tgt[:, 0] = start_id
    for i in range(config.sequence_length - 1):
        p = model([src_ids, tgt], training=False)
        tgt[:, i + 1] = tf.argmax(p[:, i, :], axis=-1).numpy()
    outs = []
    for row in tgt:
        w = []
        for t in row[1:]:
            if t == end_id or t == 0: break
            w.append(eng_vocab[t])
        outs.append(" ".join(w))
    return outs, src_ids, tgt

# ---- capture attention scores by wrapping each MHA's _compute_attention ----
CAP = {}
def instrument(model):
    found = []
    def walk(layer, prefix=""):
        for sub in getattr(layer, "_layers", []) or []:
            walk(sub, prefix)
        for name in ("att", "attention_1", "attention_2"):
            if hasattr(layer, name):
                mha = getattr(layer, name)
                tag = {"att": "enc_self", "attention_1": "dec_self", "attention_2": "cross"}[name]
                orig = mha._compute_attention
                NAMES = ["query", "key", "value", "attention_mask", "training", "return_attention_scores", "use_causal_mask"]
                def wrapped(*a, _orig=orig, _tag=tag, **k):
                    k.update(dict(zip(NAMES, a)))       # Keras 3.15 signature order, verified with inspect
                    want = k.get("return_attention_scores", False)
                    k["return_attention_scores"] = True
                    out, scores = _orig(**k)
                    CAP[_tag] = scores
                    return (out, scores) if want else (out, None)
                object.__setattr__(mha, "_compute_attention", wrapped)
                found.append(tag)
    for l in model.layers:
        walk(l)
        if isinstance(l, keras.Model):
            for l2 in l.layers: walk(l2)
    return sorted(set(found))

report = {}
models = {}
test_subset = pd.read_csv(f"{PROJ}/results/test_subset.csv")
for key, m1c1 in (("m1c1", True), ("m1b", False)):
    m = build(m1c1)
    saved = pd.read_csv(f"{PROJ}/results/{key}_test_outputs.csv")
    col = "translation" if key == "m1c1" else "m1b"
    n = 300
    ours, _, _ = translate(m, list(test_subset["italian"][:n]))
    match = sum(a == b for a, b in zip(ours, saved[col][:n].fillna("")))
    report[f"{key}_verify"] = f"{match}/{n} translations identical to {key}_test_outputs.csv"
    print(key, report[f"{key}_verify"])
    print("instrumented:", instrument(m))
    models[key] = m

# ---- padding share of cross-attention, M1b vs M1c-1, on 1,000 test sentences with their reference decoder inputs ----
sub = test_subset.iloc[:1000]
src_ids = ita_vec(list(sub["italian"])).numpy()
dec_in = eng_vec(list(sub["english"])).numpy()[:, :-1]
for key, m in models.items():
    m([src_ids, dec_in], training=False)
    cross = CAP["cross"].numpy()            # (B, heads, Tq, Tk)
    q_real = dec_in != 0                     # real English query rows
    k_pad = src_ids == 0                     # Italian padding keys
    on_pad = (cross * k_pad[:, None, None, :]).sum(-1)       # (B, H, Tq)
    share = on_pad.mean(1)[q_real].mean()
    report[f"{key}_cross_on_padding"] = round(float(share), 4)
    enc = CAP["enc_self"].numpy()
    pad_rows = enc[:, :, :, :][np.broadcast_to((src_ids == 0)[:, None, :, None], enc.shape)].reshape(-1, 20)
    report[f"{key}_enc_padrow_max_weight_mean"] = round(float(pad_rows.max(-1).mean()), 4)
    report[f"{key}_enc_padrow_weight_on_real_mean"] = round(float((enc * (src_ids != 0)[:, None, None, :]).sum(-1)[np.broadcast_to((src_ids == 0)[:, None, :], enc.shape[:3])].mean()), 4)
    real_rows_on_pad = (enc * (src_ids == 0)[:, None, None, :]).sum(-1)[np.broadcast_to((src_ids != 0)[:, None, :], enc.shape[:3])].mean()
    report[f"{key}_enc_realrow_weight_on_pad"] = round(float(real_rows_on_pad), 6)
print(json.dumps(report, indent=1))

# ---- example sentences: real attention maps + output distributions (M1c-1, plus M1b cross maps) ----
EX = ["Hai finito di lavare i piatti?", "Per lui finirla in un giorno sarebbe impossibile.", "Loro hanno pranzato assieme.",
      "Suo fratello è sposato, ma non ha figli.", "È vero che Tom non ha figli?", "So a malapena nuotare."]
r3 = lambda a: np.round(np.asarray(a, dtype=float), 3).tolist()
examples = []
outs, sids, tgts = translate(models["m1c1"], EX)
for i, s in enumerate(EX):
    ex = {"italian": s, "translation": outs[i]}
    ex["src_tokens"] = [ita_vocab[t] if t else "" for t in sids[i]]
    ex["tgt_tokens"] = [eng_vocab[t] if t else "" for t in tgts[i]]
    n_out = len(outs[i].split()) + 1   # words + [end]
    p = models["m1c1"]([sids[i:i + 1], tgts[i:i + 1]], training=False).numpy()[0]
    ex["steps"] = []
    for t in range(min(n_out, 19)):
        top = np.argsort(-p[t])[:8]
        ex["steps"].append({"pos": t, "top": [[eng_vocab[j] if j < len(eng_vocab) else f"<unused {j}>", round(float(p[t, j]), 4)] for j in top]})
    ex["attn"] = {k: r3(CAP[k].numpy()[0]) for k in ("enc_self", "dec_self", "cross")}
    models["m1b"]([sids[i:i + 1], tgts[i:i + 1]], training=False)
    ex["attn_m1b_cross"] = r3(CAP["cross"].numpy()[0])
    examples.append(ex)

# ---- the forward pass as matrices for example 0 (encoder self-attention), M1c-1 ----
m = models["m1c1"]
enc_layer = next(l for l in m.layers if l.__class__.__name__ == "TransformerEncoder")
enc_pe = next(l for l in m.layers if l.__class__.__name__ == "PositionalEmbedding")
ids0 = sids[0:1]
tok = enc_pe.token_embeddings(ids0).numpy()[0]; pos = enc_pe.position_embeddings(np.arange(20)).numpy(); x = tok + pos
mha = enc_layer.att
q = mha._query_dense(x[None]).numpy()[0]; k = mha._key_dense(x[None]).numpy()[0]   # (20, heads, 256)
scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(q.shape[-1])
mask = (ids0[0] != 0)
sc = np.where(mask[None, None, :], scores, -1e9)
w = np.exp(sc - sc.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
m([sids[0:1], tgts[0:1]], training=False)
capt = CAP["enc_self"].numpy()[0]
real = mask
report["manual_vs_keras_enc_attention_maxdiff_real_rows"] = float(np.abs(w[:, real, :] - capt[:, real, :]).max())
print("manual vs keras attention (real rows) max diff:", report["manual_vs_keras_enc_attention_maxdiff_real_rows"])
L = int(mask.sum())
matrices = {"tokens": ex0 if (ex0 := examples[0]["src_tokens"]) else [], "len": L,
            "tok": r3(tok[:L + 2]), "pos": r3(pos[:L + 2]), "x": r3(x[:L + 2]),
            "q_head0": r3(q[:L + 2, 0, :]), "k_head0": r3(k[:L + 2, 0, :]),
            "scores_head0": r3(scores[0, :L + 2, :L + 2]), "weights_head0": r3(capt[0, :L + 2, :L + 2]),
            "kernel_shape": list(mha._query_dense.kernel.shape)}

# ---- positional embeddings: cosine similarity between positions (encoder + decoder tables) ----
def cos_mat(A):
    A = A / np.linalg.norm(A, axis=1, keepdims=True); return A @ A.T
dec_pe = [l for l in m.layers if isinstance(l, keras.Model)][0]
dec_pe = next(l for l in dec_pe.layers if l.__class__.__name__ == "PositionalEmbedding")
pos_enc = enc_pe.position_embeddings.embeddings.numpy(); pos_dec = dec_pe.position_embeddings.embeddings.numpy()
positional = {"enc_cos": r3(cos_mat(pos_enc)), "dec_cos": r3(cos_mat(pos_dec)), "enc_table": r3(pos_enc), "norms_enc": r3(np.linalg.norm(pos_enc, axis=1))}

# ---- embedding space: PCA to 3D of the most frequent words + nearest neighbours in the full 256-d space ----
def space(E, vocab, n=1500, k=8):
    E = E[: len(vocab)]
    idx = np.arange(2, min(n + 2, len(vocab)))          # skip '' and [UNK]
    X = E[idx]; mu = X.mean(0); Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:3].T
    var = (S ** 2) / (S ** 2).sum()
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    sims = En[idx] @ En.T
    sims[np.arange(len(idx)), idx] = -1; sims[:, :2] = -1
    nn = np.argsort(-sims, axis=1)[:, :k]
    return {"words": [str(vocab[i]) for i in idx], "xyz": np.round(coords, 3).tolist(),
            "var": [round(float(v), 4) for v in var[:3]], "var10": round(float(var[:10].sum()), 4),
            "nn": [[str(vocab[j]) for j in row] for row in nn], "nnsim": np.round(np.take_along_axis(sims, nn, 1), 3).tolist(),
            "norm": np.round(np.linalg.norm(X, axis=1), 2).tolist()}
emb = {"italian": space(enc_pe.token_embeddings.embeddings.numpy(), ita_vocab),
       "english": space(dec_pe.token_embeddings.embeddings.numpy(), eng_vocab)}
for lang in emb: print(lang, "PCA var top3", emb[lang]["var"], "top10", emb[lang]["var10"])

# ---- output layer facts ----
dense = [l for l in [ll for ll in m.layers if isinstance(ll, keras.Model)][0].layers if isinstance(l, layers.Dense)][-1]
W = dense.kernel.numpy()
report["output_kernel_shape"] = list(W.shape)
report["output_unused_columns"] = int(W.shape[1] - len(eng_vocab))

json.dump(report, open(OUT + "/report.json", "w"), indent=1)
payload = {"report": report, "examples": examples, "matrices": matrices, "positional": positional, "emb": emb}
s = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
open(OUT + "/js/modeldata.js", "w").write("window.MODEL_DATA = " + s.replace("<", "\\u003c") + ";\n")
print("wrote modeldata.js", round(len(s) / 1024), "KB")
for e in examples: print(e["italian"], "->", e["translation"])
