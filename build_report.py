"""Builds report/Lab7_CLIP_Report.pdf from outputs/ (written by the notebook) and analysis.md.
Usage:  python build_report.py
All numbers in the tables come from outputs/results.json; nothing is typed by hand."""
import json, os, re
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

OUT, FIG = "outputs", os.path.join("outputs", "figures")
R = json.load(open(os.path.join(OUT, "results.json")))
env, C = R["environment"], R["class_names"]

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=10.5, leading=14, spaceAfter=6)
h1, h2 = ss["Heading1"], ss["Heading2"]
small = ParagraphStyle("small", parent=body, fontSize=9, leading=11.5, textColor=colors.HexColor("#444444"))

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", s)
    return s

def table(data, widths=None, header=True):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6"))]
    t.setStyle(TableStyle(st)); return t

def fig(name, width):
    from PIL import Image as PI
    p = os.path.join(FIG, name); w, h = PI.open(p).size
    return Image(p, width=width, height=width * h / w)

def md_to_flow(path):
    flow, para = [], []
    def flush():
        if para: flow.append(Paragraph(inline(" ".join(para)), body)); para.clear()
    for line in open(path, encoding="utf-8").read().splitlines():
        s = line.strip()
        if not s: flush(); continue
        if s.startswith("## "): flush(); flow.append(Paragraph(inline(s[3:]), h2)); continue
        if s.startswith("# "): flush(); flow.append(Paragraph(inline(s[2:]), h1)); continue
        if s.startswith(("- ", "* ")): flush(); flow.append(Paragraph("• " + inline(s[2:]), body)); continue
        para.append(s)
    flush(); return flow

S = []
S.append(Paragraph("Lab 7: Image–Text Alignment and Prompting with CLIP", ss["Title"]))
S.append(Paragraph("Ariful Haque · CCIS 727 Intro to Computer Vision · Zero-shot CIFAR-10 with frozen OpenAI CLIP ViT-B/32", small))
S.append(Spacer(1, 8))

S.append(Paragraph("1. Setup and reproducible configuration", h2))
cfg = [["Item", "Value"],
       ["Data", "CIFAR-10 official test split; 10 images/class = 100, seeded, without replacement"],
       ["Selection seed", str(env["seed"])], ["Checkpoint", f"OpenAI CLIP {env['checkpoint']} (frozen, eval, no_grad)"],
       ["Preprocessing", "Checkpoint's own: Resize 224 (bicubic), CenterCrop 224, RGB, ToTensor, Normalize (CLIP mean/std)"],
       ["Batch size / device", f"{env['batch_size']} / {env['device'].upper()} (no GPU)"],
       ["Hardware", f"{env['cpu']} · {env['torch_threads']} threads"], ["Platform", env["platform"]],
       ["Python / torch / torchvision", f"{env['python']} / {env['torch']} / {env['torchvision']}"],
       ["CLIP package / numpy / pandas", f"{env['clip_package']} / {env['numpy']} / {env['pandas']}"],
       ["Shapes", f"images {tuple(R['shapes']['image_embeddings'])}, text {tuple(R['shapes']['text_embeddings'])}, "
                  f"scores {tuple(R['shapes']['score_matrix'])}"],
       ["Runtime", f"{env['runtime_seconds']} s for the whole notebook"]]
S.append(table([[Paragraph(inline(a), small), Paragraph(inline(b), small)] for a, b in cfg], [1.9 * inch, 4.9 * inch]))
S.append(Spacer(1, 6))
S.append(Paragraph("Selected indices are in <font face='Courier'>outputs/selected_indices.csv</font>. Prompts were fixed in code before scoring: "
                   "A = class name only; B = <font face='Courier'>a photo of a {class}.</font>", body))
S.append(fig("examples_per_class.png", 6.9 * inch))

S.append(Paragraph("2. Results", h2))
acc, d = R["accuracy"], R["accuracy_diff_pp_B_minus_A"]
pc = R["per_class_accuracy"]
rows = [["Class", "A: class name", "B: a photo of a {class}.", "B − A (pp)"]]
for c in C:
    rows.append([c, f"{100*pc['A'][c]:.0f}%", f"{100*pc['B'][c]:.0f}%", f"{100*(pc['B'][c]-pc['A'][c]):+.0f}"])
rows.append(["Overall top-1 (n=100)", f"{100*acc['A']:.1f}%", f"{100*acc['B']:.1f}%", f"{d:+.1f}"])
t = table(rows, [1.8 * inch, 1.3 * inch, 1.9 * inch, 1.0 * inch])
t.setStyle(TableStyle([("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 9)]))
S.append(t); S.append(Spacer(1, 6))
p = R["paired_counts"]
S.append(table([["Paired outcome", "Images"]] + [[k, str(v)] for k, v in p.items()] +
               [["predicted class changed (A vs B)", str(R["changed_predictions"])],
                ["exact McNemar two-sided p (discordant pairs)", f"{R['mcnemar_exact_p']:.3f}"]], [3.3 * inch, 1.0 * inch]))
S.append(Spacer(1, 6))
S.append(fig("confusion_matrices.png", 6.9 * inch))
S.append(PageBreak())

S.append(Paragraph("3. Inspected predictions", h2))
if R.get("inspection_fill_note"):
    S.append(Paragraph(inline(R["inspection_fill_note"]), body))
S.append(fig("inspection_top3.png", 6.3 * inch))
S.append(PageBreak())

S.append(Paragraph("4. Analysis", h2))
S += md_to_flow("analysis.md")
S.append(Spacer(1, 6))
S.append(Paragraph("<b>References.</b> Bandaru, R. (2025). <i>Vision Language Models</i> (course reading, Vision Language Models.pdf). "
                   "Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. "
                   "OpenAI CLIP repository, https://github.com/openai/CLIP (loading, preprocessing and the zero-shot recipe adapted from its README). "
                   "Krizhevsky, A. (2009). CIFAR-10 dataset.", small))

os.makedirs("report", exist_ok=True)
doc = SimpleDocTemplate("report/Lab7_CLIP_Report.pdf", pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.7 * inch, title="Lab 7 CLIP Report", author="Ariful Haque")
doc.build(S)
print("wrote report/Lab7_CLIP_Report.pdf")
