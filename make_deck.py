"""Build the midway progress presentation (.pptx) from the REAL results files.

    python make_deck.py              -> results/ECE627_midway_progress.pptx

Every number on the results slides is read from results/results.csv / summary_table.csv, and every
"takeaway" sentence is generated from those files (it says who is higher or lower, whatever the data show).
Static text only describes what was built, what is not done yet, and the plan.  If evaluate.py was run on
fewer than the full 10,000 test images, the results slides are stamped PRELIMINARY.

Run order:  evaluate.py -> make_figures.py -> make_deck.py
"""
import argparse
import copy
import os

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from semcom.utils import load_config, path_in

# ------------------------------------------------------------------ look
# Palette and fonts are taken from the course template deck ("Rethinking Calibration for Early-Exit Neural
# Networks.pptx": UMass maroon theme, Arial, soft blue / peach cards, slate table headers, cream formula boxes).
TEMPLATE = "Rethinking Calibration for Early-Exit Neural Networks.pptx"      # looked up in results/
MAROON, INK, NAVY, MUTED, GRID = "881C1C", "101010", "14213D", "5B6576", "C9CED8"
SLATE, CREAM = "5B6576", "F6F2EA"
PALE_BLUE, PALE_PEACH, PALE_GREY, WHITE, RED = "E3ECF7", "F8E3CF", "F1F4F9", "FFFFFF", "C0392B"
BLUE_TXT, ORANGE_TXT = "2F6DB5", "A9520B"                      # card heading colours used by the template
BLUE, ORANGE, AQUA = "2A78D6", "EB6834", "1BAF7A"               # proposed / autoencoder / JPEG (same as figures)
AQUA_D, ORANGE_D, GREEN_D = "148A63", "D9531E", "1E7B52"        # darker fills so white text stays readable
FONT = "Arial"
FOOTER = "ECE 627/527 – AI Wireless Network Design · Project 5 · Midway progress"
FAM_COLOR = {"proposed": BLUE, "autoencoder": ORANGE, "jpeg": AQUA}
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def drop_slide(prs, idx):
    """Remove slide number `idx` (its part is not written because nothing references it any more)."""
    lst = prs.slides._sldIdLst
    sld = lst[idx]
    prs.part.drop_rel(sld.rId)
    lst.remove(sld)


class Deck:
    def __init__(self, template_path):
        self.prs = Presentation(template_path)
        for i in range(len(self.prs.slides) - 1, 0, -1):       # keep only the template's title slide
            drop_slide(self.prs, i)
        self.title_slide = self.prs.slides[0]
        self.layout = None
        for m in self.prs.slide_masters:
            for lay in m.slide_layouts:
                if lay.name == "Title and Content":
                    self.layout = lay
        assert self.layout is not None, "template has no 'Title and Content' layout"
        self.n = 1

    # ---- primitives
    def slide(self, title, notes=""):
        """New content slide on the template's 'Title and Content' layout (logo, footer, slide number inherited)."""
        s = self.prs.slides.add_slide(self.layout)
        self.n += 1
        for ph in list(s.placeholders):
            if ph.placeholder_format.idx == 1:                    # unused body placeholder
                ph._element.getparent().remove(ph._element)
        for ph in self.layout.placeholders:                       # python-pptx does not copy footer / slide number
            if ph.placeholder_format.idx in (11, 12):
                el = copy.deepcopy(ph._element)
                # In this template the "M" logo is the PICTURE FILL of the slide-number placeholder, referenced by a
                # relationship id that belongs to the LAYOUT.  The copy must get its own relationship on this slide,
                # otherwise the id points at the wrong part (PowerPoint shows a red X).
                for blip in el.iter(qn("a:blip")):
                    img_part = self.layout.part.related_part(blip.get(qn("r:embed")))
                    blip.set(qn("r:embed"), s.part.relate_to(img_part, RT.IMAGE))
                s.shapes._spTree.append(el)
        for ph in s.placeholders:
            if ph.placeholder_format.idx == 11:
                ph.text_frame.text = FOOTER
        s.shapes.title.text_frame.text = title
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, x, y, w, h, content, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, bullets=False, space=6, name=None):
        """content: str or list of str / (str, dict(bold=, color=, size=)) paragraphs."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        items = [content] if isinstance(content, str) else content
        for i, it in enumerate(items):
            txt, o = (it, {}) if isinstance(it, str) else it
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space)
            r = p.add_run()
            r.text = ("•  " + txt) if bullets and not o.get("nobullet") else txt
            r.font.name, r.font.size = FONT, Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
        return tb

    def box(self, s, x, y, w, h, fill, content="", size=13, color=WHITE, bold=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            align=PP_ALIGN.CENTER, line=None, name=None):
        b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            b.name = name
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(fill)
        if line:
            b.line.color.rgb = rgb(line)
            b.line.width = Pt(1)
        else:
            b.line.fill.background()
        b.shadow.inherit = False
        tf = b.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.08)
        items = [content] if isinstance(content, str) else content
        for i, it in enumerate(items):
            txt, o = (it, {}) if isinstance(it, str) else it
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = txt
            r.font.name, r.font.size = FONT, Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
        return b

    def arrow(self, s, x, y, w=0.22, h=0.28, color=MUTED):
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb(color)
        a.line.fill.background()
        a.shadow.inherit = False
        a.name = "arrow"

    def picture(self, s, path, x, y, w, alt):
        pic = s.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        return pic

    def table(self, s, df, x, y, w, col_w=None, size=12, row_h=0.36, header_fill=SLATE, first_col_bold=True):
        rows, cols = len(df) + 1, len(df.columns)
        gt = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
        t = gt.table
        if col_w:
            for j, cw in enumerate(col_w):
                t.columns[j].width = Inches(cw)
        for j, c in enumerate(df.columns):
            self._cell(t.cell(0, j), str(c), size, WHITE, True, header_fill, PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
        for i, row in enumerate(df.values):
            for j, v in enumerate(row):
                fam_col = None
                self._cell(t.cell(i + 1, j), str(v), size, INK, first_col_bold and j == 0,
                           WHITE if i % 2 == 0 else PALE_GREY, PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
        for r in t.rows:
            r.height = Inches(row_h)
        return t

    @staticmethod
    def _cell(cell, text, size, color, bold, fill, align):
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(fill)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.08)
        tf = cell.text_frame
        tf.text = text
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.runs[0]
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
        r.font.color.rgb = rgb(color)

    def stamp(self, s, n_test, full):
        if n_test < full:
            self.box(s, 8.9, 0.45, 2.9, 0.5, RED, f"PRELIMINARY: n_test={n_test}", 14, WHITE, True, name="prelim-stamp")


# ------------------------------------------------------------------ data-driven sentences
def pct(x):
    return f"{100 * x:.1f}%"


def acc_at(df, method, snr):
    r = df[(df.method == method) & np.isclose(df.snr_db, snr)]
    return float(r.accuracy.iloc[0])


def cliff_snr(g, frac=0.9):
    """Lowest SNR from which accuracy stays >= frac * (accuracy at the highest SNR)."""
    g = g.sort_values("snr_db")
    plateau = g.accuracy.iloc[-1]
    ok = g.accuracy.values >= frac * plateau
    last_bad = np.where(~ok)[0]
    return float(g.snr_db.iloc[last_bad.max() + 1]) if len(last_bad) and last_bad.max() + 1 < len(g) else float(g.snr_db.iloc[0])


def best_row(sub):
    return sub.sort_values("accuracy").iloc[-1]


def build_takeaways(df, cfg):
    snrs = cfg["channel"]["snr_eval_db"]
    lo, hi = min(snrs), max(snrs)
    prop = df[df.family == "proposed"]
    ae = df[df.family == "autoencoder"]
    jp = df[df.family == "jpeg"]
    ref = float(df[df.family == "reference"].accuracy.iloc[0])
    out = {"ref": ref}

    # 1) JPEG cliff
    out["cliff"] = [(int(q), cliff_snr(g)) for q, g in jp.groupby("setting")]
    # 2) degradation from best SNR to worst SNR
    deg = []
    for fam, d in (("proposed", prop), ("autoencoder", ae)):
        for k, g in d.groupby("setting"):
            deg.append((fam, int(k), acc_at(g, g.method.iloc[0], lo), acc_at(g, g.method.iloc[0], hi)))
    for q, g in jp.groupby("setting"):
        deg.append(("jpeg", int(q), acc_at(g, g.method.iloc[0], lo), acc_at(g, g.method.iloc[0], hi)))
    out["deg"] = deg
    out["lo"], out["hi"] = lo, hi
    # 3) proposed vs AE at equal k over the whole grid
    wins, total, mean_gap = 0, 0, []
    for k in sorted(prop.setting.unique()):
        p = prop[prop.setting == k].sort_values("snr_db")
        a = ae[ae.setting == k].sort_values("snr_db")
        if len(a) == len(p):
            wins += int((p.accuracy.values > a.accuracy.values).sum())
            total += len(p)
            mean_gap.append((int(k), float(np.mean(p.accuracy.values - a.accuracy.values))))
    out["wins"], out["total"], out["gap"] = wins, total, mean_gap
    # 4) bandwidth matching at the fig2 SNRs
    match = []
    for s in cfg["eval"]["fig2_snr_db"]:
        sp, sa, sj = (d[np.isclose(d.snr_db, s)] for d in (prop, ae, jp))
        bp, ba, bj = best_row(sp), best_row(sa), best_row(sj)
        ok = sj[sj.accuracy >= bp.accuracy].sort_values("bandwidth_ratio")
        match.append(dict(snr=s, p=bp, a=ba, j=bj, cheapest=ok.iloc[0] if len(ok) else None))
    out["match"] = match
    return out


# ------------------------------------------------------------------ the deck
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rd = lambda *p: path_in(cfg, "results_dir", *p)
    df = pd.read_csv(rd("results.csv"))
    tab = pd.read_csv(rd("summary_table.csv"))
    n_test = int(df.n_test.iloc[0])
    FULL = 10000
    T = build_takeaways(df, cfg)
    snr_tab = cfg["eval"]["table_snr_db"]
    ks = cfg["proposed"]["k_list"]
    qs = cfg["jpeg"]["qualities"]
    d = Deck(os.path.join(os.path.dirname(rd('x')), TEMPLATE))

    # 1 ---------------------------------------------------------------- title (template's own title slide)
    ts = d.title_slide
    def set_runs(shape_idx, lines):
        ph = [x for x in ts.placeholders if x.placeholder_format.idx == shape_idx][0]
        paras = ph.text_frame.paragraphs
        for i, line in enumerate(lines):
            para = paras[i] if i < len(paras) else None
            if para is None:
                break
            for r in para.runs[1:]:
                r._r.getparent().remove(r._r)
            para.runs[0].text = line
        for para in paras[len(lines):]:
            para._p.getparent().remove(para._p)
    set_runs(0, ["Mission-Aware Generative Semantic Communications for UAV/NTN"])
    [x for x in ts.placeholders if x.placeholder_format.idx == 0][0].text_frame.paragraphs[0].runs[0].font.size = Pt(34)   # keep to 2 lines
    set_runs(1, ["Panashe Mandebvu · [add group members and group no.]", "ECE 627/527 · Project 5 · Progress presentation",
                 "Tuesday, November 17, 2026"])
    ts.notes_slide.notes_text_frame.text = ("Progress presentation. Three parts: what is implemented, what the first real "
                                            "measurements show, what comes next.")

    # 2 ---------------------------------------------------------------- problem recap
    s = d.slide("1. Problem: send only what the mission needs", notes="Recap of the pitch. The mission is classification; the receiver does not need the pixels.")
    cards = [("Link", "UAV / satellite to ground. Bandwidth-limited, fading channel. Pixel-accurate delivery wastes capacity."),
             ("Mission", "CIFAR-10 image classification: the receiver needs the label, not a faithful image."),
             ("Decision", "How much to send (k symbols), as a function of channel SNR γ and mission priority p."),
             ("Objective", "Maximize task accuracy, minimize symbols sent, subject to a bandwidth cap and a minimum accuracy floor.")]
    for i, (h, b) in enumerate(cards):
        fill, hc = (PALE_BLUE, BLUE_TXT) if i < 2 else (PALE_PEACH, ORANGE_TXT)
        x, y = 0.6 + (i % 2) * 6.15, 1.5 + (i // 2) * 2.55
        d.box(s, x, y, 5.95, 2.3, fill, "", name=f"card-{h}")
        d.text(s, x + 0.2, y + 0.15, 5.5, 0.5, h, 22, hc, True)
        d.text(s, x + 0.2, y + 0.75, 5.5, 1.5, b, 17, INK)
    d.text(s, 0.6, 6.55, 12, 0.4, "Three methods compared at equal per-symbol SNR: conventional · task-agnostic learned · proposed task-aware generative",
           14, MUTED)

    # 3 ---------------------------------------------------------------- architecture
    s = d.slide("2. Three pipelines on one AWGN channel",
                notes="Same channel layer and same SNR definition for all three. The AE and proposed systems share the encoder architecture, so differences come from the objective and the receiver.")
    rows = [("Conventional", AQUA_D, ["JPEG at quality q", "Hamming(7,4) code", "BPSK", "AWGN channel", "Hard demod + Hamming decode", "JPEG decode + task classifier"]),
            ("Learned, task-agnostic", ORANGE_D, ["CNN encoder (k symbols)", "Power normalization", "AWGN channel", "Conv decoder (pixels, MSE)", "Frozen task classifier"]),
            ("Proposed", BLUE, ["CNN semantic encoder z (k dims)", "Power normalization", "AWGN channel", "Conditional-VAE receiver (needs SNR γ)", "Classifier head"])]
    for r, (lab, col, steps) in enumerate(rows):
        y = 1.6 + r * 1.75
        d.text(s, 0.45, y, 2.0, 1.2, lab, 17, col, True, anchor=MSO_ANCHOR.MIDDLE)
        for i, st in enumerate(steps):
            x = 2.5 + i * 1.78
            d.box(s, x, y, 1.55, 1.2, col, st, 12, WHITE, True, name=f"{lab}-step{i + 1}")
            if i < len(steps) - 1:
                d.arrow(s, x + 1.56, y + 0.46, 0.2)
    d.text(s, 0.6, 6.85 - 0.5, 12, 0.5,
           "Proposed receiver also has an optional image decoder (used in the training loss; skipped at inference). Rayleigh fading is not wired in yet.",
           13, MUTED)

    # 4 ---------------------------------------------------------------- progress checklist
    s = d.slide("2. Implementation status and checks",
                notes="Everything marked done has a script that reproduces it. The checks are unit tests or measured quantities, not assumptions.")
    items = [("AWGN layer + power normalization", "DONE", "Test: measured SNR within 0.1 dB of requested, −5 to 20 dB; differentiable"),
             ("JPEG + Hamming(7,4) + BPSK baseline", "DONE", "Tests: BPSK BER matches Q(√SNR); Hamming fixes any single error; JPEG header stripping lossless"),
             ("Task classifier (CIFAR-10)", "DONE", f"Clean-image test accuracy {pct(T['ref'])} (no channel); frozen"),
             ("Task-agnostic autoencoder baseline", "DONE", f"One model per k in {ks}; trained over SNR −5 to 20 dB"),
             ("Proposed system, fixed k", "DONE", "Encoder + cond. VAE receiver + head; L = L_task + λ L_rec + μ k/k_max"),
             ("Shared evaluation (accuracy, bandwidth, latency, MACs)", "DONE", "One script, one CSV, same interface for every method"),
             ("Adaptive rate controller k(γ, p)", "TODO", "Rule-based first, then learned"),
             ("Rayleigh fading", "TODO", "Needs retraining and a soft-decision baseline")]
    for i, (name, st, chk) in enumerate(items):
        y = 1.4 + i * 0.67
        d.box(s, 0.6, y, 0.95, 0.46, GREEN_D if st == "DONE" else SLATE, st, 12, WHITE, True, name=f"status-{i}")
        d.text(s, 1.7, y - 0.03, 4.6, 0.55, name, 15, INK, True, anchor=MSO_ANCHOR.MIDDLE)
        d.text(s, 6.4, y - 0.03, 6.4, 0.55, chk, 13, MUTED, anchor=MSO_ANCHOR.MIDDLE)

    # 5 ---------------------------------------------------------------- loss / training
    s = d.slide("2. Proposed system: loss and training",
                notes="With fixed k the rate term is a constant and does not change training. It matters once the controller chooses k.")
    d.box(s, 0.6, 1.5, 12.1, 1.0, CREAM, "L  =  L_task  +  λ · L_rec  +  μ · k / k_max", 30, INK, True, name="loss-formula", line=INK)
    terms = [("L_task", "Cross-entropy of the classifier head. This is the mission utility."),
             ("L_rec", "MSE of the regenerated image + β·KL of the VAE posterior. The generative part: the receiver must also be able to regenerate."),
             ("μ·k/k_max", "Bandwidth penalty. Constant for fixed k (no gradient). Becomes active when k is chosen by the rate controller.")]
    for i, (h, b) in enumerate(terms):
        x = 0.6 + i * 4.1
        fill, hc = (PALE_PEACH, ORANGE_TXT) if i == 1 else (PALE_BLUE, BLUE_TXT)
        d.box(s, x, 2.8, 3.9, 2.0, fill, "", name=f"term-{i}")
        d.text(s, x + 0.15, 2.9, 3.6, 0.5, h, 20, hc, True)
        d.text(s, x + 0.15, 3.45, 3.6, 1.3, b, 14, INK)
    p, a = cfg["proposed"], cfg["autoencoder"]
    d.text(s, 0.6, 5.05, 12.1, 1.8, [
        f"Weights fixed a priori, not tuned:  λ = {p['lambda_rec']:g},  β = {p['beta_kl']:g},  μ = {p['mu_rate']:g},  k_max = {p['k_max']}",
        f"Encoder, channel and receiver trained end to end; SNR drawn per sample from U[{cfg['channel']['snr_train_db'][0]:g}, {cfg['channel']['snr_train_db'][1]:g}] dB",
        f"Adam, cosine schedule, {p['epochs']} epochs, batch {p['batch_size']}; autoencoder baseline uses the same schedule with MSE only",
        "Receiver is conditioned on the SNR (the autoencoder decoder also receives it, to keep the comparison fair)"],
           15, INK, bullets=True)

    # 6 ---------------------------------------------------------------- setup
    s = d.slide("3. Experimental setup", notes="All values come from config.yaml; one seed per model in this version.")
    left = [f"Data: CIFAR-10, official 10,000-image test set (n = {n_test} used here)",
            "Channel: real AWGN, unit symbol power, SNR = 1/σ²",
            f"Eval SNRs: {cfg['channel']['snr_eval_db'][0]:g} to {cfg['channel']['snr_eval_db'][-1]:g} dB, step 2.5",
            f"Latent sizes k: {', '.join(map(str, ks))} real symbols per image",
            f"JPEG qualities: {', '.join(map(str, qs))}, then Hamming(7,4) + BPSK",
            "Seeds fixed; channel noise seeded per (method, SNR)"]
    d.text(s, 0.6, 1.5, 6.4, 5.0, left, 16, INK, bullets=True, space=10)
    d.text(s, 7.3, 1.5, 5.4, 0.5, "Metrics measured for every method", 20, BLUE_TXT, True)
    mets = [("Task accuracy", "top-1, after the full chain"), ("Bandwidth ratio", "channel uses / 3072 source samples"),
            ("Latency", "median ms, one image, whole chain"), ("MACs", "per image, energy proxy")]
    for i, (h, b) in enumerate(mets):
        y = 2.2 + i * 1.0
        d.box(s, 7.3, y, 5.4, 0.85, PALE_BLUE, "", name=f"metric-{i}")
        d.text(s, 7.45, y + 0.04, 5.1, 0.4, h, 16, NAVY, True)
        d.text(s, 7.45, y + 0.42, 5.1, 0.4, b, 13, MUTED)
    d.text(s, 7.3, 6.3, 5.4, 0.5, "Not yet measured: semantic fidelity and confidence/hallucination rate (TODO)", 13, MUTED)

    # 7 ---------------------------------------------------------------- figure 1
    s = d.slide("4. Results: accuracy vs SNR", notes="Figure produced by make_figures.py from results.csv. JPEG is repeated in each panel; it does not depend on k.")
    d.stamp(s, n_test, FULL)
    d.picture(s, rd("accuracy_vs_snr.png"), 0.85, 1.25, 11.6, "Accuracy versus SNR for JPEG+Hamming, autoencoder and proposed, one panel per latent size k")
    cl = "; ".join(f"q={q}: {c:g} dB" for q, c in T["cliff"])
    d.text(s, 0.6, 6.3, 12.1, 0.7,
           f"Clean-image reference accuracy {pct(T['ref'])}. JPEG+Hamming stays within 90% of its own high-SNR accuracy only from this SNR up: {cl}.",
           14, INK)

    # 8 ---------------------------------------------------------------- figure 2
    s = d.slide("4. Results: accuracy vs symbols sent", notes="Same data, bandwidth on the x axis (log scale).")
    d.stamp(s, n_test, FULL)
    d.picture(s, rd("accuracy_vs_symbols.png"), 1.0, 1.25, 11.3, "Accuracy versus channel uses per image at two SNRs for the three methods")
    lines = []
    for m in T["match"]:
        c = m["cheapest"]
        tail = (f"cheapest JPEG that matches it: q={int(c.setting)} at ratio {c.bandwidth_ratio:.2f} "
                f"({c.bandwidth_ratio / m['p'].bandwidth_ratio:.0f}x the symbols)" if c is not None
                else "no JPEG variant in our set reaches that accuracy")
        lines.append(f"At {m['snr']:g} dB the best proposed model ({m['p'].method}, ratio {m['p'].bandwidth_ratio:.3f}) reaches "
                     f"{pct(m['p'].accuracy)}; {tail}.")
    d.text(s, 0.6, 6.0, 12.1, 1.0, lines, 14, INK, space=3)

    # 9 ---------------------------------------------------------------- summary table
    s = d.slide("4. Results: summary table", notes="Slide-ready table from summary_table.csv. Latency was measured on the machine recorded in run_info.json.")
    d.stamp(s, n_test, FULL)
    t2 = tab.copy()
    t2.columns = ["Method"] + [f"Acc @ {v:g} dB ({k})" for k, v in snr_tab.items()] + ["BW ratio", "Latency (ms)", "MACs (M)"]
    for c in t2.columns[1:4]:
        t2[c] = (100 * t2[c]).map("{:.1f}%".format)
    t2["BW ratio"] = t2["BW ratio"].map("{:.4f}".format)
    t2["Latency (ms)"] = t2["Latency (ms)"].map("{:.2f}".format)
    t2["MACs (M)"] = t2["MACs (M)"].map("{:.2f}".format)
    d.table(s, t2, 0.6, 1.35, 12.1, col_w=[2.3, 1.75, 1.75, 1.75, 1.45, 1.6, 1.5], size=13, row_h=0.4)
    dev = df.device.iloc[0]
    d.text(s, 0.6, 1.4 + 0.4 * (len(t2) + 1) + 0.15, 12.1, 0.8,
           f"AWGN, CIFAR-10 test set (n = {n_test}). Latency: median per single image on {dev}. JPEG MACs = classifier only (codec not counted). "
           f"BW ratio = real channel uses / 3072.", 12, MUTED)

    # 10 --------------------------------------------------------------- cost charts
    s = d.slide("4. Results: compute cost per image", notes="Two separate charts because the quantities have different scales.")
    d.stamp(s, n_test, FULL)
    for j, (col, title, fmt) in enumerate([("latency_ms", "Latency, ms per image (median, batch 1)", '0.0'),
                                           ("MACs_total_M", "Multiply-accumulates per image, millions", '0.0')]):
        cd = CategoryChartData()
        cd.categories = list(tab.method)
        cd.add_series(title, [float(v) for v in tab[col]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6 + j * 6.15), Inches(1.4), Inches(5.95), Inches(5.3), cd)
        gf.name = f"chart-{col}"
        ch = gf.chart
        ch.has_legend = False
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name = Pt(14), True, FONT
        r.font.color.rgb = rgb(INK)
        pl = ch.plots[0]
        pl.gap_width = 60
        pl.has_data_labels = True
        pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
        pl.data_labels.font.size, pl.data_labels.font.name = Pt(11), FONT
        pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        for i, m in enumerate(tab.method):
            fam = "jpeg" if m.startswith("jpeg") else "autoencoder" if m.startswith("ae") else "proposed"
            pt = pl.series[0].points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(FAM_COLOR[fam])
        ch.category_axis.reverse_order = True
        ch.category_axis.tick_labels.font.size = Pt(11)
        ch.value_axis.tick_labels.font.size = Pt(10)
        ch.value_axis.major_gridlines.format.line.color.rgb = rgb(GRID)
    d.text(s, 0.6, 6.68, 12.1, 0.35, "Colors: aqua = JPEG, orange = autoencoder, blue = proposed. JPEG latency includes the Python JPEG codec and Hamming code.", 12, MUTED)

    # 11 --------------------------------------------------------------- what the numbers say
    s = d.slide("5. What the numbers say", notes="Sentences on this slide are generated from results.csv by make_deck.py, so they stay true if results change. Read them with the limitations on the right.")
    d.stamp(s, n_test, FULL)
    w, tt = T["wins"], T["total"]
    gaps = ", ".join(f"k={k}: {100 * g:+.1f} pp" for k, g in T["gap"])
    worst = lambda fam: [x for x in T["deg"] if x[0] == fam]
    dp = "; ".join(f"k={k}: {pct(hi_)} → {pct(lo_)}" for _, k, lo_, hi_ in worst("proposed"))
    da = "; ".join(f"k={k}: {pct(hi_)} → {pct(lo_)}" for _, k, lo_, hi_ in worst("autoencoder"))
    dj = "; ".join(f"q={k}: {pct(hi_)} → {pct(lo_)}" for _, k, lo_, hi_ in worst("jpeg"))
    cards = [("Proposed vs task-agnostic autoencoder (same k)",
              f"Proposed has higher accuracy in {w} of {tt} (k, SNR) cells. Mean gap over SNRs: {gaps}. Caveat: the autoencoder baseline sends blurry reconstructions to a classifier never trained on them, which limits it."),
             (f"Degradation, {T['hi']:g} dB → {T['lo']:g} dB",
              [f"Proposed: {dp}", f"Autoencoder: {da}", f"JPEG+Hamming: {dj}"])]
    y = 1.4
    for h, b in cards:
        paras = [b] if isinstance(b, str) else b
        n = sum(int(np.ceil(len(t) / 85)) for t in paras)          # rough count of wrapped lines at 13 pt
        hh = 0.75 + 0.3 * n
        d.box(s, 0.6, y, 7.6, hh, PALE_BLUE, "", name="finding-card")
        d.text(s, 0.75, y + 0.08, 7.3, 0.4, h, 16, BLUE_TXT, True)
        d.text(s, 0.75, y + 0.5, 7.3, hh - 0.5, b, 13, INK, space=3)
        y += hh + 0.25
    d.text(s, 8.5, 1.4, 4.3, 0.45, "Limitations of these numbers", 18, NAVY, True)
    d.text(s, 8.5, 1.95, 4.3, 4.9, [
        f"One training seed per model; test-set standard error is at most {100 * float(df.acc_stderr.max()):.1f} pp",
        f"Small models, {p['epochs']} epochs on CPU; k in {ks}",
        "Hamming(7,4) is a weak code; a stronger code would move the JPEG cliff left",
        "Baseline classifier not fine-tuned on reconstructions or JPEG artefacts",
        "AWGN only; no fading, no mission-priority profile yet",
        "Hallucination rate and confidence not measured yet"], 14, INK, bullets=True, space=6)

    # 12 --------------------------------------------------------------- next steps
    s = d.slide("6. Next steps, mapped to the grading tasks",
                notes="Schedule is a proposal. Final report due Dec 13, interview Dec 15.")
    steps = [("Task 3  ·  Adaptive mechanism", "Rule-based k(γ, p), then learned; train one model over variable k so the rate term is active", "Nov 18 – 24"),
             ("Task 4  ·  Rayleigh + changed condition", "Rayleigh block fading (retrain, soft-decision baseline); a shifted class distribution or priority profile", "Nov 25 – Dec 1"),
             ("Task 5  ·  Ablation", "Receiver without the generative branch (λ = 0, no VAE); controller on/off", "Nov 25 – Dec 1"),
             ("Task 5  ·  Hallucination", "Confidence-based failure cases; confidence threshold with fallback to sending more symbols", "Dec 2 – 8"),
             ("Task 5  ·  Bits vs prior", "Find the SNR/k region where sending more bits beats relying on the generative prior", "Dec 2 – 8"),
             ("Tasks 1–2  ·  Report", "Formulation, semantic-fidelity and confidence metrics, multiple seeds, error bars, final report", "Dec 9 – 13")]
    for i, (h, b, when) in enumerate(steps):
        y = 1.4 + i * 0.85
        d.box(s, 0.6, y, 2.0, 0.72, MAROON, when, 14, WHITE, True, name=f"when-{i}")
        d.box(s, 2.7, y, 10.0, 0.72, PALE_BLUE, "", name=f"step-{i}")
        d.text(s, 2.85, y + 0.02, 9.7, 0.35, h, 15, BLUE_TXT, True)
        d.text(s, 2.85, y + 0.37, 9.7, 0.38, b, 13, INK)
    d.text(s, 0.6, 6.55, 12, 0.3, "Final report + code: Sun Dec 13 · Interview/presentation: Tue Dec 15", 12, MUTED)

    out = rd("ECE627_midway_progress.pptx")
    try:
        d.prs.save(out)
    except PermissionError:                      # target is open in PowerPoint: write next to it instead
        root, ext = os.path.splitext(out)
        k = 2
        while os.path.exists(f"{root}_v{k}{ext}"):
            k += 1
        out = f"{root}_v{k}{ext}"
        d.prs.save(out)
        print("target was locked (open in PowerPoint); saved as", os.path.basename(out))
    print("wrote", out, "| slides:", d.n, "| n_test:", n_test)


if __name__ == "__main__":
    main()
