"""Builds CLIP_ZeroShot_Lab7.ipynb (unexecuted). Run once; then execute the notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Lab 7: Image–text alignment and prompting with CLIP
**Student:** Ariful Haque · **Course:** CCIS 727 Intro to Computer Vision

This is an inference-only experiment. A frozen, pretrained OpenAI CLIP **ViT-B/32** classifies a fixed, seeded set of 100 CIFAR-10 test images (10 per class) by image–text cosine similarity. Two prompt formats are compared under identical conditions:

* **Condition A**: the class name only, e.g. `dog`
* **Condition B**: `a photo of a {class}.`, e.g. `a photo of a dog.`

Nothing is trained or fine-tuned, and no paid API or GPU is used. The evaluation images are selected *before* the model is loaded, and the prompts are fixed in code before any prediction is made.

**Adapted code:** model loading, `clip.tokenize`, `encode_image` / `encode_text`, and the normalise-then-dot-product zero-shot recipe follow the README of the official repository, https://github.com/openai/CLIP ("Zero-Shot Prediction" example). Changes: batched image encoding with cached embeddings, two fixed prompt sets, an explicit cosine-similarity matrix in place of softmax for prediction, and the paired evaluation code.
""")

md("## 0. Configuration and environment record")
code(r"""
import os, sys, json, time, platform, random, math
import numpy as np
import torch, torchvision
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

SEED        = 727          # recorded random seed for image selection
N_PER_CLASS = 10           # 10 images x 10 classes = 100
BATCH_SIZE  = 20           # CPU image-encoding batch size
CHECKPOINT  = "ViT-B/32"   # OpenAI CLIP checkpoint
DEVICE      = "cpu"        # CPU inference (allowed by the lab); keeps results reproducible
DATA_DIR    = "data"       # CIFAR-10 download location (not submitted)
OUT_DIR     = "outputs"
FIG_DIR     = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
T0 = time.time()
""")
code(r"""
import clip  # official OpenAI CLIP package
from importlib.metadata import version as _v, PackageNotFoundError
clip_version = "unknown"
for _name in ("clip", "openai-clip"):
    try:
        clip_version = f"{_name} {_v(_name)}"; break
    except PackageNotFoundError:
        pass

def cpu_name():
    try:
        if platform.system() == "Darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"

env = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "clip_package": clip_version,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "cpu": cpu_name(),
    "torch_threads": torch.get_num_threads(),
    "device": DEVICE,
    "gpu_used": False,
    "checkpoint": CHECKPOINT,
    "batch_size": BATCH_SIZE,
    "seed": SEED,
}
for k, v in env.items():
    print(f"{k:14s}: {v}")
""")

md(r"""
## 1. Fixed evaluation set (selected before any prediction)
We use the official CIFAR-10 **test** split (10,000 images). With `numpy.random.default_rng(SEED)` we draw, without replacement, 10 images from each class, giving 100 images. The selection uses only the labels, and no model is loaded at this point, so the set cannot be biased toward easy or successful examples. The indices are saved to `outputs/selected_indices.csv`. This set is never used for prompt tuning or model selection: both prompt formats are fixed by the lab and written in code below before scoring.
""")
code(r"""
test_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True)
CLASS_NAMES = list(test_set.classes)          # official order, used unchanged for both conditions
targets = np.array(test_set.targets)
print("Test split size:", len(test_set))
print("Official class order:", CLASS_NAMES)

rng = np.random.default_rng(SEED)
selected = []
for c in range(len(CLASS_NAMES)):
    pool = np.flatnonzero(targets == c)                         # all test images of class c
    pick = np.sort(rng.choice(pool, size=N_PER_CLASS, replace=False))
    selected.extend(pick.tolist())
selected = np.array(selected)
labels = targets[selected]

assert len(selected) == 100 and len(set(selected.tolist())) == 100
assert all((labels == c).sum() == N_PER_CLASS for c in range(10))

sel_df = pd.DataFrame({"dataset_index": selected, "label_id": labels,
                       "label_name": [CLASS_NAMES[l] for l in labels]})
sel_df.to_csv(os.path.join(OUT_DIR, "selected_indices.csv"), index=False)
np.save(os.path.join(OUT_DIR, "selected_indices.npy"), selected)
print(sel_df.groupby("label_name", sort=False)["dataset_index"].apply(list).to_string())
""")
code(r"""
# One labelled example per class (the first selected index of each class)
fig, axes = plt.subplots(1, 10, figsize=(16, 2.3))
for c, ax in enumerate(axes):
    idx = int(sel_df[sel_df.label_id == c].dataset_index.iloc[0])
    img, y = test_set[idx]
    ax.imshow(img, interpolation="nearest"); ax.set_axis_off()
    ax.set_title(f"{CLASS_NAMES[y]}\nidx {idx}", fontsize=9)
fig.suptitle("One selected CIFAR-10 test image per class (true labels, native 32×32)", y=1.04)
fig.savefig(os.path.join(FIG_DIR, "examples_per_class.png"), dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 2. Image–text scoring pipeline
We load the pretrained ViT-B/32 with its own `preprocess` transform and tokenizer. Both encoders are frozen (`requires_grad=False`), the model is in `eval()` mode, and all encoding runs under `torch.no_grad()`.
""")
code(r"""
model, preprocess = clip.load(CHECKPOINT, device=DEVICE, jit=False)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
assert not any(p.requires_grad for p in model.parameters())
assert not model.training

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params/1e6:.1f} M (all frozen); dtype: {next(model.parameters()).dtype}")
print("Input resolution:", model.visual.input_resolution, "| context length:", model.context_length)
print("Learned logit scale (exp(t)):", float(model.logit_scale.exp()))
print("\nPreprocessing supplied with the checkpoint:\n", preprocess)
env["preprocessing"] = str(preprocess).replace("\n", " ")
env["n_params"] = n_params
""")
code(r"""
# Encode the 100 images ONCE; both conditions reuse these embeddings.
t = time.time()
feats = []
with torch.no_grad():
    for s in range(0, len(selected), BATCH_SIZE):
        batch = torch.stack([preprocess(test_set[int(i)][0]) for i in selected[s:s+BATCH_SIZE]]).to(DEVICE)
        feats.append(model.encode_image(batch).float())
img_raw = torch.cat(feats)                                   # (100, 512) before normalisation
img_emb = img_raw / img_raw.norm(dim=-1, keepdim=True)       # L2-normalised
print("Preprocessed batch tensor:", tuple(batch.shape), "(last batch)")
print("Image embeddings:", tuple(img_emb.shape), f"| encode time {time.time()-t:.1f}s")
print("Row norms after L2 normalisation: min %.6f max %.6f" % (img_emb.norm(dim=-1).min(), img_emb.norm(dim=-1).max()))
torch.save({"indices": torch.tensor(selected), "image_embeddings": img_emb}, os.path.join(OUT_DIR, "image_embeddings.pt"))
""")

md(r"""
### Fixed prompt sets
These are written here once, before any score is computed, and never edited afterwards. Both use the exact official class names in the same order (including `automobile` and `airplane`).
""")
code(r"""
PROMPTS = {
    "A": [c for c in CLASS_NAMES],                      # class name only
    "B": [f"a photo of a {c}." for c in CLASS_NAMES],   # template
}
json.dump(PROMPTS, open(os.path.join(OUT_DIR, "prompts.json"), "w"), indent=2)
pd.DataFrame(PROMPTS, index=CLASS_NAMES)
""")
code(r"""
def encode_text(prompts):
    with torch.no_grad():
        tokens = clip.tokenize(prompts).to(DEVICE)           # (10, 77) token ids
        raw = model.encode_text(tokens).float()              # (10, 512)
    return tokens, raw, raw / raw.norm(dim=-1, keepdim=True)

txt_emb, scores, preds = {}, {}, {}
for cond, prompts in PROMPTS.items():
    tokens, raw, emb = encode_text(prompts)
    txt_emb[cond] = emb
    S = img_emb @ emb.T                                      # (100, 512) @ (512, 10) -> (100, 10) cosine similarities
    # sanity check: identical to explicit cosine similarity on the un-normalised embeddings
    S_check = torch.nn.functional.cosine_similarity(img_raw[:, None, :], raw[None, :, :], dim=-1)
    assert torch.allclose(S, S_check, atol=1e-5)
    scores[cond] = S.cpu().numpy()
    preds[cond] = S.argmax(dim=1).cpu().numpy()              # largest similarity in each row
    print(f"Condition {cond}: tokens {tuple(tokens.shape)} -> text embeddings {tuple(emb.shape)} "
          f"-> score matrix {tuple(S.shape)}")
print("\nImage embeddings:", tuple(img_emb.shape), "| shared embedding dim D =", img_emb.shape[1])
""")
md(r"""
**Role of the shared embedding dimension.** The vision encoder (ViT-B/32 → 768-d CLS token) and the text encoder (12-layer transformer → 512-d end-of-text token) each end with a learned linear projection into one **512-dimensional joint space**. Because both modalities share this dimension *and* were trained contrastively to make matching pairs point in the same direction, an image (100×512) and a class prompt (10×512) can be compared with an inner product: `(100×512)·(512×10) = 100×10`. Row *i* holds image *i*'s similarity to every class prompt. The 10 normalised text embeddings act as the weight matrix of a linear classifier that we never train.
""")

md("### Small numerical example: normalisation + dot product = cosine similarity")
code(r"""
u = np.array([3.0, 4.0, 0.0]);  v = np.array([4.0, 3.0, 5.0])
u_hat, v_hat = u/np.linalg.norm(u), v/np.linalg.norm(v)
print("u =", u, " ||u|| =", np.linalg.norm(u), " u_hat =", u_hat.round(4))
print("v =", v, " ||v|| =", round(np.linalg.norm(v), 4), " v_hat =", v_hat.round(4))
print("raw dot u·v =", u @ v, "  (depends on vector lengths)")
print("cosine = u_hat·v_hat =", round(u_hat @ v_hat, 4), " = (u·v)/(||u|| ||v||) =", round((u@v)/(np.linalg.norm(u)*np.linalg.norm(v)), 4))

i0 = 0
print(f"\nReal example: image idx {selected[i0]} (true '{CLASS_NAMES[labels[i0]]}'), condition B")
print("  raw image-embedding norm:", round(float(img_raw[i0].norm()), 3), "-> 1.0 after normalisation")
print("  cosine similarities to the 10 prompts:", {c: round(float(x), 4) for c, x in zip(CLASS_NAMES, scores['B'][i0])})
logit_scale = float(model.logit_scale.exp())
sm = torch.softmax(torch.tensor(scores['B'][i0]) * logit_scale, dim=0).numpy()
print(f"  softmax(scale={logit_scale:.0f} × cosine):", {c: round(float(x), 3) for c, x in zip(CLASS_NAMES, sm)})
print("  NOTE: softmax values are relative scores over these 10 prompts only. They are NOT calibrated probabilities,")
print("        and prediction uses the argmax of the cosine row, which is the same argmax as the softmax.")
""")

md(r"""
## 3. Controlled comparison of prompt formats
The images, embeddings, checkpoint, class order and argmax rule are all the same for both conditions. Only the text prompt differs.
""")
code(r"""
def confusion(y, p, k=10):
    M = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p): M[a, b] += 1
    return M

res = {}
for cond in "AB":
    correct = preds[cond] == labels
    cm = confusion(labels, preds[cond])
    res[cond] = {"correct": correct, "acc": correct.mean(), "cm": cm,
                 "per_class": cm.diagonal() / cm.sum(1)}

acc_diff_pp = 100 * (res["B"]["acc"] - res["A"]["acc"])
cmp = pd.DataFrame({
    "A: class name": [f"{100*a:.0f}%" for a in res["A"]["per_class"]] + [f"{100*res['A']['acc']:.1f}%"],
    "B: a photo of a {class}.": [f"{100*a:.0f}%" for a in res["B"]["per_class"]] + [f"{100*res['B']['acc']:.1f}%"],
    "B − A (pp)": [f"{100*(b-a):+.0f}" for a, b in zip(res["A"]["per_class"], res["B"]["per_class"])] + [f"{acc_diff_pp:+.1f}"],
}, index=CLASS_NAMES + ["OVERALL top-1 (n=100)"])
cmp.to_csv(os.path.join(OUT_DIR, "comparison_table.csv"))
print(f"Overall top-1: A = {100*res['A']['acc']:.1f}%   B = {100*res['B']['acc']:.1f}%   difference B − A = {acc_diff_pp:+.1f} percentage points")
cmp
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
for ax, cond, title in zip(axes, "AB", ["A: class name only", "B: 'a photo of a {class}.'"]):
    cm = res[cond]["cm"]
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=10)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"Condition {title}\ntop-1 = {100*res[cond]['acc']:.0f}% (n=100)")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > 5 else "black")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
plt.show()
for cond in "AB":
    pd.DataFrame(res[cond]["cm"], index=[f"true_{c}" for c in CLASS_NAMES],
                 columns=[f"pred_{c}" for c in CLASS_NAMES]).to_csv(os.path.join(OUT_DIR, f"confusion_{cond}.csv"))
""")
code(r"""
cA, cB = res["A"]["correct"], res["B"]["correct"]
paired = {"correct under both": int((cA & cB).sum()),
          "correct only under A": int((cA & ~cB).sum()),
          "correct only under B": int((~cA & cB).sum()),
          "wrong under both": int((~cA & ~cB).sum())}
assert sum(paired.values()) == 100
changed_pred = int((preds["A"] != preds["B"]).sum())

# Exact two-sided McNemar (sign) test on the discordant pairs: a small-sample check, not a main claim
b, c = paired["correct only under A"], paired["correct only under B"]
n = b + c
p_mcnemar = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2**n)

print(pd.Series(paired).to_string())
print("Images whose predicted class changed between A and B:", changed_pred)
print(f"Exact McNemar test on discordant pairs ({b} vs {c}): two-sided p = {p_mcnemar:.3f}")

per_image = pd.DataFrame({
    "dataset_index": selected,
    "true_class": [CLASS_NAMES[l] for l in labels],
    "pred_A": [CLASS_NAMES[p] for p in preds["A"]],
    "pred_B": [CLASS_NAMES[p] for p in preds["B"]],
    "correct_A": cA, "correct_B": cB,
})
per_image.to_csv(os.path.join(OUT_DIR, "per_image_predictions.csv"), index=False)
per_image.head(12)
""")

md(r"""
## 4. Inspecting predictions and failures
**Selection rule (fixed in code):** first, images whose prediction changed between A and B. Next, images wrong under both conditions. Then images wrong under only one condition. Ties are broken by dataset index. The first five are shown. If fewer than five qualify, the remaining slots are filled with seeded random images that are correct under both, and this is printed. Each image is shown twice: at its native 32×32 (pixel-replicated) and as the 224×224 tensor CLIP actually receives after `preprocess` (bicubic upsampling).
""")
code(r"""
changed = np.flatnonzero(preds["A"] != preds["B"])
wrong_both = np.flatnonzero(~cA & ~cB)
wrong_one = np.flatnonzero(cA ^ cB)
order = []
for group in (changed, wrong_both, wrong_one):
    for i in sorted(group, key=lambda i: selected[i]):
        if i not in order: order.append(int(i))
n_interesting = len(order)
fill_note = ""
if n_interesting < 5:
    pool = np.flatnonzero(cA & cB)
    fill = np.random.default_rng(SEED).choice(pool, size=5 - n_interesting, replace=False).tolist()
    order += fill
    fill_note = (f"Only {n_interesting} images were mistakes or changed predictions; "
                 f"{5-n_interesting} slot(s) filled with correct-under-both examples.")
show = order[:5]
print("Mistakes/changed predictions available:", n_interesting, "| shown:", min(5, n_interesting))
if fill_note: print(fill_note)

MEAN = np.array([0.48145466, 0.4578275, 0.40821073]); STD = np.array([0.26862954, 0.26130258, 0.27577711])
rows = []
fig, axes = plt.subplots(5, 4, figsize=(15, 17), gridspec_kw={"width_ratios": [1, 1, 1.35, 1.35]})
for r, i in enumerate(show):
    idx = int(selected[i]); img, y = test_set[idx]
    axes[r, 0].imshow(img, interpolation="nearest"); axes[r, 0].set_title(f"idx {idx} · true: {CLASS_NAMES[y]}\nnative 32×32", fontsize=10)
    x = preprocess(img).permute(1, 2, 0).numpy() * STD + MEAN
    axes[r, 1].imshow(np.clip(x, 0, 1)); axes[r, 1].set_title("CLIP input 224×224\n(bicubic upsample)", fontsize=10)
    for col, cond in zip((2, 3), "AB"):
        top = np.argsort(-scores[cond][i])[:3]
        names = [CLASS_NAMES[k] for k in top][::-1]; vals = scores[cond][i][top][::-1]
        colors = ["#2a9d55" if CLASS_NAMES[k] == CLASS_NAMES[y] else "#c0504d" for k in top][::-1]
        axes[r, col].barh(names, vals, color=colors)
        axes[r, col].set_xlim(vals.min() - 0.02, vals.max() + 0.01)
        for yy, vv in enumerate(vals): axes[r, col].text(vv, yy, f" {vv:.4f}", va="center", fontsize=9)
        mark = "✓" if preds[cond][i] == y else "✗"
        axes[r, col].set_title(f"Condition {cond} top-3 cosine  {mark} pred: {CLASS_NAMES[preds[cond][i]]}", fontsize=10)
        rows.append({"dataset_index": idx, "true_class": CLASS_NAMES[y], "condition": cond,
                     **{f"top{k+1}": f"{CLASS_NAMES[t]} ({scores[cond][i][t]:.4f})" for k, t in enumerate(top)},
                     "correct": bool(preds[cond][i] == y)})
    for col in (0, 1): axes[r, col].set_axis_off()
fig.suptitle("Five inspected images: green bar = true class, red = other class", y=1.0, fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "inspection_top3.png"), dpi=130, bbox_inches="tight")
plt.show()
inspect_df = pd.DataFrame(rows); inspect_df.to_csv(os.path.join(OUT_DIR, "inspection_top3.csv"), index=False)
inspect_df
""")
code(r"""
# Supporting numbers for the error analysis (observations, not explanations)
margin = {c: np.sort(scores[c], 1)[:, -1] - np.sort(scores[c], 1)[:, -2] for c in "AB"}
print("Mean top-1 cosine  A: %.4f  B: %.4f" % (scores["A"].max(1).mean(), scores["B"].max(1).mean()))
print("Mean top1-top2 margin  A: %.4f  B: %.4f" % (margin["A"].mean(), margin["B"].mean()))
print("Cosine range of all scores  A: [%.3f, %.3f]  B: [%.3f, %.3f]" % (scores["A"].min(), scores["A"].max(), scores["B"].min(), scores["B"].max()))
for c in "AB":
    pc = np.bincount(preds[c], minlength=10)
    print(f"Prediction counts {c}:", dict(zip(CLASS_NAMES, pc.tolist())))
for c in "AB":
    cm = res[c]["cm"].copy(); np.fill_diagonal(cm, 0)
    top = sorted([(int(cm[i, j]), CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(10) for j in range(10) if cm[i, j]], reverse=True)[:6]
    print(f"Most frequent confusions {c} (count, true -> pred):", top)
""")

md("## 5. Save results")
code(r"""
env["runtime_seconds"] = round(time.time() - T0, 1)
results = {
    "environment": env, "class_names": CLASS_NAMES, "prompts": PROMPTS,
    "shapes": {"image_embeddings": list(img_emb.shape), "text_embeddings": list(txt_emb["A"].shape),
               "score_matrix": list(scores["A"].shape)},
    "accuracy": {c: float(res[c]["acc"]) for c in "AB"},
    "accuracy_diff_pp_B_minus_A": float(acc_diff_pp),
    "per_class_accuracy": {c: dict(zip(CLASS_NAMES, map(float, res[c]["per_class"]))) for c in "AB"},
    "confusion": {c: res[c]["cm"].tolist() for c in "AB"},
    "paired_counts": paired, "changed_predictions": changed_pred, "mcnemar_exact_p": p_mcnemar,
    "mean_top1_cosine": {c: float(scores[c].max(1).mean()) for c in "AB"},
    "mean_margin": {c: float(margin[c].mean()) for c in "AB"},
    "inspected_indices": [int(selected[i]) for i in show], "inspection_fill_note": fill_note,
    "n_mistakes_or_changed": n_interesting,
}
json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=2)
np.save(os.path.join(OUT_DIR, "scores_A.npy"), scores["A"]); np.save(os.path.join(OUT_DIR, "scores_B.npy"), scores["B"])
print(json.dumps({k: results[k] for k in ["accuracy", "accuracy_diff_pp_B_minus_A", "paired_counts", "changed_predictions"]}, indent=2))
print("Total runtime: %.1f s" % env["runtime_seconds"])
""")
md(r"""
## Analysis
The written analysis connects these results to *Vision Language Models.pdf* (Bandaru, 2025), covering CLIP alignment, the comparison with LLaVA-style generative VLMs, dynamic resolution and token compression, and limitations. It is in `report/Lab7_CLIP_Report.pdf` (source: `analysis.md`).
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "CLIP_ZeroShot_Lab7.ipynb")
print("wrote notebook with", len(C), "cells")
