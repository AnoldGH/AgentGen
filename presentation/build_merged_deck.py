"""Merge AgentGen results into the team's Illinois template deck.

python build_deck.py <template.pptx> <figs dir> <out.pptx>
"""
import copy
import sys

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

TEMPLATE, FIGS, OUT = sys.argv[1:4]

NAVY, ORANGE, SLATE, INK = "13294B", "E84A27", "526479", "202B3C"
CARD, PALE_ORANGE, WHITE = "EDF2F6", "FCE8E1", "FFFFFF"

prs = Presentation(TEMPLATE)
T = list(prs.slides)                       # template slides, 0-based
t = {i + 1: s for i, s in enumerate(T)}    # 1-based like the deck


# ------------------------------------------------------------------ helpers
def rgb(h):
    return RGBColor.from_string(h)


def shape(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(name)


def delete(slide, *names):
    for n in names:
        el = shape(slide, n)._element
        el.getparent().remove(el)


def set_text(sh, paras):
    """Replace the text of a template shape, keeping the formatting of its first
    run. `paras` is a string or a list of strings (one paragraph each; '' = blank)."""
    if isinstance(paras, str):
        paras = [paras]
    txBody = sh.text_frame._txBody
    ps = txBody.findall(qn("a:p"))
    proto = next((p for p in ps if p.find(qn("a:r")) is not None), ps[0])
    proto = copy.deepcopy(proto)
    for p in ps:
        txBody.remove(p)
    for text in paras:
        p = copy.deepcopy(proto)
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        runs[0].find(qn("a:t")).text = text
        txBody.append(p)


def duplicate(src):
    """Copy a slide (shapes + picture relationships) to the end of the deck."""
    new = prs.slides.add_slide(src.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    rid = {}
    for old_id, rel in src.part.rels.items():
        if rel.reltype.endswith(("/notesSlide", "/slideLayout")):
            continue
        if rel.is_external:
            rid[old_id] = new.part.rels.get_or_add_ext_rel(rel.reltype, rel.target_ref)
        else:
            rid[old_id] = new.part.rels.get_or_add(rel.reltype, rel.target_part)
    tree = new.shapes._spTree
    for el in src.shapes._spTree:
        if el.tag in (qn("p:nvGrpSpPr"), qn("p:grpSpPr")):
            continue
        tree.append(copy.deepcopy(el))
    for el in tree.iter():
        for att in (qn("r:embed"), qn("r:id"), qn("r:link")):
            if el.get(att) in rid:
                el.set(att, rid[el.get(att)])
    return new


def text(slide, x, y, w, h, paras, size=15, color=INK, bold=False, align=None,
         anchor=MSO_ANCHOR.MIDDLE, name=None, space_after=0):
    """A text box in the template's style: Arial, zero insets, wrapped.
    `paras`: str, or list of str / (str, dict) where dict overrides size/color/bold."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(paras, str):
        paras = [paras]
    for i, item in enumerate(paras):
        s, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        if space_after:
            p.space_after = Pt(space_after)
        if isinstance(item, tuple) and item[1].get("before"):
            p.space_before = Pt(item[1]["before"])
        r = p.add_run()
        r.text = s
        f = r.font
        f.name = "Arial"
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.color.rgb = rgb(o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=CARD, line=None, name=None, kind=MSO_SHAPE.RECTANGLE):
    sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(0.8)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def picture(slide, path, x, y, w=None, h=None, name=None, alt=None):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    if alt:
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def fit_picture(slide, path, x, y, w, h, **kw):
    """Largest picture with the image's aspect ratio inside (x, y, w, h), centred."""
    from PIL import Image
    iw, ih = Image.open(path).size
    if iw / ih > w / h:
        pw, ph = w, w * ih / iw
    else:
        pw, ph = h * iw / ih, h
    return picture(slide, path, x + (w - pw) / 2, y + (h - ph) / 2, pw, ph, **kw)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def header(slide, title, subtitle, source):
    set_text(shape(slide, "TextBox 2"), title)
    set_text(shape(slide, "Text 3"), subtitle)
    src = [sh for sh in slide.shapes if sh.name.startswith("TextBox 16") or
           sh.name.startswith("TextBox 17") or sh.name.startswith("TextBox 15")]
    set_text(src[0], source)


def table(slide, x, y, w, col_w, rows, size=13, row_h=0.42, head_fill=NAVY):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    for a in ("bandRow", "firstRow"):
        tblPr.set(a, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        tblPr.remove(style)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(head_fill if i == 0 else (CARD if i % 2 else WHITE))
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = val
            r.font.name = "Arial"
            r.font.size = Pt(size)
            r.font.bold = (i == 0) or (j == 0)
            r.font.color.rgb = rgb(WHITE if i == 0 else (NAVY if j == 0 else INK))
    return gt



FIG = FIGS + "/slides"          # figures drawn for the deck by presentation/slide_figs.py
SRC_DEC = "AgentGen cache-decision experiment, Dec 2026 · 3 traces × 10 splits"
SRC_ENR = "AgentGen small-pool experiment, Dec 2026 · Copilot-Azure, 40,000 held-out sessions"
SRC_GEN = "AgentGen · 70/30 splits by developer (TraceLab), root session (Weka), session (Copilot-Azure)"

# ------------------------------------------------- structure: duplicates first
n1 = duplicate(t[5])     # growing the pool
n2 = duplicate(t[3])     # AgentGen pipeline + resemblance table
n3 = duplicate(t[10])    # figure: cache decisions
n4 = duplicate(t[10])    # figure: capacity on Copilot-Azure
n5 = duplicate(t[10])    # figure: small pools
n6 = duplicate(t[10])    # figure: coverage
a1 = duplicate(t[3])     # appendix: design
a2 = duplicate(t[3])     # appendix: three positions
a3 = duplicate(t[10])    # appendix figure: steering check
a4 = duplicate(t[10])    # appendix figure: downstream

order = [t[1], t[2], t[4], t[5], t[6], t[7], t[10],
         n1, n2, n3, n4, n5, n6, t[11], t[12],
         t[13], t[14], t[3], t[8], t[9], a1, a2, a3, a4]
sldIdLst = prs.slides._sldIdLst
by_rid = {el.get(qn("r:id")): el for el in sldIdLst}
rid_of = {prs.part.related_part(r): r for r in by_rid}
els = [by_rid[rid_of[s.part]] for s in order]
assert len(els) == len(sldIdLst) == 24
for el in list(sldIdLst):
    sldIdLst.remove(el)
for el in els:
    sldIdLst.append(el)

GENERIC_CONTENT = ("Image 0", "Shape 7", "Text 8", "Text 9", "Shape 10", "Text 11",
                   "Text 12", "Text 13")


def figure_slide(s, title, subtitle, source, fig, alt, caption, result, result_head="Result"):
    """One layout for every figure: figure left, caption panel right (the frame of slide 7)."""
    header(s, title, subtitle, source)
    delete(s, "Image 0", "Text 8", "Text 9", "Text 10", "Text 11", "Text 12")
    fit_picture(s, fig, 0.69, 1.80, 8.75, 4.65, name="Figure", alt=alt)
    paras = [("Figure", {"size": 12, "bold": True, "color": SLATE})]
    paras += [(c, {"size": 13, "color": INK}) for c in caption]
    paras += [(result_head, {"size": 12, "bold": True, "color": SLATE, "before": 12})]
    paras += [(r, {"size": 14, "bold": True, "color": NAVY}) for r in result]
    text(s, 9.86, 1.98, 2.55, 4.32, paras, anchor=MSO_ANCHOR.TOP, name="Caption", space_after=6)


# ------------------------------------------------------------ their slides
notes(t[1], "0:10. Our project generates workloads for agentic LLM serving. The first part composes "
            "whole recorded sessions to hit a target workload Φ. The second part, AgentGen, "
            "generates new sessions from real traces. Slides 2 to 7 are the mid-semester results; "
            "slides 8 to 13 are the final AgentGen experiments.")

set_text(shape(t[6], "Text 23"), "Recorded + AgentGen sessions + Φ")
set_text(shape(t[6], "Text 34"),
         "Scheduler: proposed. Adapter and trace replay: implemented. AgentGen: built, evaluated offline.")
set_text(shape(t[6], "TextBox 3637"), "Mid-semester report §2 · team draft, slides 9–11 · AgentGen (Dec 2026)")

# Status slide: third column becomes session generation.
set_text(shape(t[11], "Text 3"), "Replay and session generation work; the scheduler and GPU replay remain.")
set_text(shape(t[11], "Text 31"), "Session generation")
set_text(shape(t[11], "Text 33"), "AgentGen built and evaluated offline on 3 traces")
set_text(shape(t[11], "Text 35"), "Cap prompt size to remove outlier sessions")
set_text(shape(t[11], "Text 37"), "Choose h on data not used for scoring")
for src_name in ("Shape 27", "Text 28"):
    t[11].shapes._spTree.append(copy.deepcopy(shape(t[11], src_name)._element))
new_sq, new_tx = list(t[11].shapes)[-2:]
new_sq.left = shape(t[11], "Shape 36").left
new_tx.left = shape(t[11], "Text 37").left
new_sq.name, new_tx.name = "Shape 38", "Text 39"
for el in new_sq._element.iter(qn("a:srgbClr")):
    el.set("val", NAVY)
set_text(new_tx, "Agent harness: proposed")
set_text(shape(t[11], "TextBox 3940"),
         "Mid-semester report §2–3, §4.3 · team draft, slides 9–11 · AgentGen (Dec 2026)")
notes(t[11], "0:40. The trace adapter and the Qwen replay path worked at mid-semester. Still to do: "
             "joint selection and placement, and serving measurements. On the generation side, "
             "AgentGen is built and evaluated offline. Two fixes come next: a cap on prompt size, "
             "because a few generated sessions have absurd prompts and these inflate tail and memory "
             "estimates, and choosing h on data we do not score on. The agent harness is still a "
             "proposal. GPU replay of real and generated workloads (about 50 to 80 GPU-hours) is "
             "planned for the final report.")

# Takeaway: four points.
tk = t[12]
ys = [3.62, 4.34, 5.06, 5.78]
groups = [("Shape 4", "Text 5", "Text 6"), ("Shape 7", "Text 8", "Text 9"),
          ("Shape 10", "Text 11", "Text 12")]
for (sq, hd, bd), y in zip(groups, ys):
    shape(tk, sq).top = Inches(y + 0.12)
    shape(tk, hd).top = Inches(y)
    shape(tk, bd).top = Inches(y + 0.37)
for el in [copy.deepcopy(shape(tk, n)._element) for n in groups[2]]:
    tk.shapes._spTree.append(el)
sq4, hd4, bd4 = list(tk.shapes)[-3:]
sq4.name, hd4.name, bd4.name = "Shape 14", "Text 15", "Text 16"
sq4.top, hd4.top, bd4.top = Inches(ys[3] + 0.12), Inches(ys[3]), Inches(ys[3] + 0.37)
set_text(shape(tk, "Text 11"), "Generated sessions can extend the pool")
set_text(shape(tk, "Text 12"),
         "TTL choices within 3.2% of real-trace cost and no duplicates; capacity estimates not yet reliable.")
set_text(hd4, "Next")
set_text(bd4, "Φ-guided scheduler, an outlier cap for the generator, and GPU replay.")
notes(tk, "0:30. Matching request statistics is not enough for agentic workloads. Shifting whole "
          "sessions changes the concurrency profile while keeping each session intact. Sessions "
          "generated by AgentGen lead to the same TTL choices as real traces and add distinct "
          "sessions to a small pool, but they overestimate cache capacity on Copilot-Azure.")

# ------------------------------------------------------------ N1 growing the pool
header(n1, "Growing the session pool",
       "Each session is used at most once, so the pool limits which targets Φ can reach.",
       "Slide 6 constraint · agent harness: team draft, slides 9–11")
set_text(shape(n1, "Text 8"), "AgentGen (this work)")
set_text(shape(n1, "Text 9"), [
    "Learns session statistics from real traces and samples new sessions.", "",
    "Built; evaluated offline on 3 traces."])
set_text(shape(n1, "Text 11"), "Agent harness (proposed)")
set_text(shape(n1, "Text 12"), [
    "Runs a coding agent on set tasks and logs every LLM call.", "",
    "No results yet."])
set_text(shape(n1, "Text 14"), "Evaluated next")
set_text(shape(n1, "Text 15"),
         "Resemblance to real sessions, cache decisions, and use with small real pools.")
notes(n1, "0:45. The scheduler picks each session at most once, so the pool decides which targets "
          "are reachable. There are two ways to grow it. AgentGen learns from real traces and is "
          "what we evaluate next. The agent harness would run a real coding agent and record it; "
          "it is described in the appendix and has no results yet. The next slides ask three "
          "things: do generated sessions look like real ones, do they lead to the same cache "
          "settings, and do they help when only a few real sessions exist.")

# ------------------------------------------------------------ N2 pipeline + table
delete(n2, *GENERIC_CONTENT)
header(n2, "AgentGen: sessions generated from real traces",
       "Every stage is fitted on real traces; the output is a complete session tree.", SRC_GEN)
stages = [("Session features", "Take a real session's features; add noise of size h"),
          ("Calls", "Token counts, tool waits, pauses, compaction"),
          ("Subagents", "Spawn points and child sessions (from Weka)"),
          ("Prefix hashes", "Copied from similar real Weka sessions"),
          ("Output", "Weka or Mooncake format, read by AIPerf")]
x0, bw, gap, y0, bh = 0.70, 2.15, 0.29, 1.78, 1.18
for i, (hd, bd) in enumerate(stages):
    x = x0 + i * (bw + gap)
    box(n2, x, y0, bw, bh, fill=CARD, name=f"Stage {i + 1}")
    text(n2, x + 0.14, y0 + 0.10, bw - 0.28, 0.36, hd, size=14, color=NAVY, bold=True,
         name=f"Stage {i + 1} title")
    text(n2, x + 0.14, y0 + 0.48, bw - 0.28, 0.62, bd, size=12, color=SLATE,
         anchor=MSO_ANCHOR.TOP, name=f"Stage {i + 1} text")
    if i < len(stages) - 1:
        a = box(n2, x + bw + 0.06, y0 + bh / 2 - 0.09, 0.17, 0.18, fill=NAVY,
                kind=MSO_SHAPE.ISOSCELES_TRIANGLE, name=f"Arrow {i + 1}")
        a.rotation = 90
text(n2, 0.70, 3.06, 11.90, 0.30,
     "h = 0 reproduces the source session. Default h = 1.5.", size=12, color=SLATE, name="h note")
table(n2, 0.70, 3.50, 11.90, [3.40, 4.50, 4.00], [
    ["Trace", "Test set (30%)", "Metrics: good / neutral / bad"],
    ["TraceLab", "16 of 52 developers", "44 / 4 / 0"],
    ["Weka, with subagents", "118 of 393 root sessions", "38 / 13 / 0"],
    ["Copilot-Azure, 10% sample", "8,197 of 27,324 sessions", "3 / 42 / 2"],
], size=14, row_h=0.50)
text(n2, 0.70, 5.62, 11.90, 0.60, [
    "Good: within the spread between two real samples. Bad: no better than drawing each call independently."],
    size=12, color=SLATE, name="Table note")
notes(n2, "1:00. AgentGen samples a whole-session feature vector by taking a real session and adding "
          "noise; h sets how much. h = 0 gives back the real session, and the default is 1.5. "
          "Calls, subagents and prefix hashes are generated from that vector. "
          "Each metric compares generated sessions with held-out real sessions (sessions never used "
          "for fitting). Good means the error is within one standard deviation of the error between "
          "two real samples; bad means it is no better than generating each call independently. "
          "On TraceLab 44 of 48 metrics are good, on Weka 38 of 51, and no metric is bad on either. "
          "Copilot-Azure has 27,000 sessions, so two real samples agree very closely and the bar for "
          "good is much stricter; most metrics are neutral there. Several settings were tuned on "
          "these same splits, so the numbers are somewhat optimistic.")

# ------------------------------------------------------------ N3 decisions
figure_slide(
    n3, "Cache decisions made on generated sessions",
    "A TTL chosen on AgentGen sessions costs at most 3.2% extra on real sessions.", SRC_DEC,
    f"{FIG}/S_decision_regret.png",
    "Bar chart of the cost, on held-out real sessions, of cache settings chosen on resampled real "
    "sessions, AgentGen sessions and a request-level generator, for three decisions and three traces.",
    ["A setting is chosen on each workload, then applied to held-out real sessions.",
     "Bars: cost of that setting, mean of 10 splits; whiskers: sd. Lower is better.",
     "Request-level: each call drawn independently."],
    ["AgentGen: ≤ 3.2%", "Resampled: ≤ 3.0%", "Request-level: 16–97%"],
    result_head="Extra TTL cost, panel (b)")
notes(n3, "1:15. Each workload picks a cache setting, and we then measure what that setting costs on "
          "held-out real sessions. Decision a is the shortest TTL that gets within 2 points of the "
          "workload's own maximum hit ratio; the bar is how far the real sessions fall short of "
          "that target. Decision b is the TTL that minimises recompute cost plus memory cost, "
          "averaged over six memory prices; the bar is the extra cost over the best TTL. Decision c "
          "is the smallest LRU capacity within 2 points of the maximum; the bar is how far off the "
          "capacity is, in factors of two. Grey is the training sessions resampled with "
          "replacement, which is the standard alternative to generating. For TTLs, AgentGen is as "
          "good as resampling. The request-level generator has no growing context and almost no "
          "prefix reuse, so its settings are far off. Capacity on Copilot-Azure is the exception.")

# ------------------------------------------------------------ N4 capacity
figure_slide(
    n4, "Cache capacity on Copilot-Azure",
    "AgentGen sessions call for a 4× larger LRU cache than the real workload.", SRC_DEC,
    f"{FIG}/S_capacity_copilot_1min.png",
    "Hit ratio versus LRU cache capacity on Copilot-Azure at one session start per minute for held-out "
    "real sessions, resampled real sessions, AgentGen and a request-level generator.",
    ["Hit ratio vs. LRU capacity, 1 session start per minute.",
     "Line: mean of 10 splits; band: min–max. Grey lies under black.",
     "Dotted: smallest capacity within 2 points of the maximum (median of splits)."],
    ["Real: 4M tokens", "AgentGen: 16M", "Resampled: 4M"], result_head="Chosen capacity")
notes(n4, "1:00. The generated curve rises later than the real one, so the capacity that reaches the "
          "target is four times larger: 16 million tokens instead of 4 million. Resampled sessions "
          "give 4 million, as does the request-level generator, because its hit ratio saturates "
          "early at a low level. A likely cause is weak dependence between consecutive calls in "
          "the generated Copilot-Azure sessions, which also showed up in the resemblance metrics. "
          "We also tried steering the generator toward held-out developer groups; it did not move "
          "the cache curve reliably toward the real group (appendix).")

# ------------------------------------------------------------ N5 small pools
figure_slide(
    n5, "Generating from a small pool vs. resampling it",
    "With the default h, generated sessions are less accurate than resampling for pools of 25+.",
    SRC_ENR, f"{FIG}/S_small_pool_copilot.png",
    "Error against held-out sessions versus pool size for resampled real sessions and AgentGen at "
    "h = 1.5 and h = 0.5, for session shape and cache hit ratio.",
    ["n real sessions → 5,000-session workload, compared with held-out sessions.",
     "Lower is better. Line: median of 4–10 pools; band: interquartile range.",
     "Dashed: 5,000 fresh real sessions."],
    ["h = 1.5: worse for n ≥ 25", "h = 0.5: same session shape", "h = 0.5: cache error 1.5–3× higher"],
    result_head="Compared with resampling")
notes(n5, "1:00. Someone has n real sessions and needs 5,000. They can resample the n sessions, or fit "
          "AgentGen on them and generate. Session-shape error is the energy distance between the "
          "joint distribution of per-session features of the workload and of 40,000 held-out "
          "sessions. The right panel is the absolute error in cache hit ratio at a 5-minute TTL. "
          "The dashed line is what 5,000 fresh real sessions achieve, so nothing can do much "
          "better. With the default h the generator is worse than resampling from 25 sessions up. "
          "It also overestimates tails, for example the 99th percentile of session duration by 2 "
          "to 25 times, which points to the missing prompt cap. With h = 0.5 it matches resampling "
          "on session shape. We looked at h = 0.5 on the same splits we score on, so treat it as a "
          "lead. On TraceLab, where a pool is a set of whole developers, AgentGen and resampling "
          "were not distinguishable at any pool size.")

# ------------------------------------------------------------ N6 coverage
figure_slide(
    n6, "Coverage and duplicates from a 100-session pool",
    "Resampling 100 sessions stops at 28% coverage; generated sessions reach 58%.", SRC_ENR,
    f"{FIG}/S_coverage_pool100.png",
    "Share of held-out sessions covered versus workload size for fresh real sessions, resampled real "
    "sessions and AgentGen at h = 1.5 and h = 0.5, from pools of 100 real sessions.",
    ["Covered: a workload session lies within a fixed distance in feature space.",
     "Higher is better. Line: median of 3 pools; band: min–max."],
    ["Coverage: 58% vs. 28%", "Duplicates: 0% vs. 98%", "Near a real session: 49% vs. 87%"],
    result_head="AgentGen (h = 1.5) vs. resampled")
notes(n6, "0:50. A held-out session counts as covered if some workload session is within a fixed "
          "distance of it in standardized feature space. The distance is the one at which 1,000 "
          "fresh real sessions cover half of the held-out set. Resampling 100 sessions cannot cover "
          "more than those 100 do, so it flattens at 28%, and a 5,000-session workload is 98% exact "
          "copies. Generated sessions keep covering more as the workload grows, reaching 58%, which "
          "is what about 1,900 fresh real sessions would give. The cost is that only 49% of the "
          "default generator's sessions are close to any real session; with h = 0.5 it is 78%. "
          "For the scheduler, which uses each session once, distinct sessions matter.")

# ------------------------------------------------------------ appendix
delete(a1, *GENERIC_CONTENT)
header(a1, "Appendix: AgentGen experiment design",
       "Both experiments run offline in a cache simulator; no GPU.", SRC_DEC)
cols = [("Cache decisions", [
    "Workloads: held-out real, resampled training sessions, AgentGen, request-level",
    "TraceLab, Copilot-Azure sample, Weka; 10 splits each",
    "Decisions: TTL for a hit-ratio target; TTL minimising cost; LRU capacity",
    "Score: cost of the chosen setting on held-out real sessions",
    "Simulator matches agentgen.cachesim exactly (54 checks)"]),
    ("Small pools", [
    "Pool of n real sessions → 5,000-session workload",
    "Copilot-Azure: n = 5 to 27,324; 40,000 held-out sessions",
    "TraceLab: pools of 1 to 36 whole developers",
    "Methods: resampling, AgentGen (h = 1.5, 0.5), request-level",
    "Scores: distributions, hit ratios, tails, duplicates, coverage"])]
for i, (hd, items) in enumerate(cols):
    x = 0.70 + i * 6.05
    box(a1, x, 1.78, 5.85, 4.55, name=f"Design card {i + 1}")
    text(a1, x + 0.22, 1.92, 5.40, 0.45, hd, size=19, color=NAVY, bold=True)
    text(a1, x + 0.22, 2.45, 5.40, 3.75, items, size=14, color=INK, anchor=MSO_ANCHOR.TOP,
         space_after=8)
notes(a1, "Backup for questions on method.")

delete(a2, *GENERIC_CONTENT)
header(a2, "Appendix: three positions on generated sessions",
       "Which claim the final experiments support.",
       "decision/DECISION_NOTES.md · enrich/ENRICH_NOTES.md (Dec 2026)")
table(a2, 0.70, 1.80, 11.90, [2.70, 1.90, 7.30], [
    ["Claim", "Verdict", "Evidence"],
    ["Better than real traces", "Not supported", "Never beats resampling on cache decisions; steering fails its check."],
    ["Good enough to add to real traces", "Partly", "TTL cost ≤ 3.2%; at h = 0.5, matches resampling on small pools with 2× coverage."],
    ["Not sufficient", "For sizing", "Default h overestimates tails 2–25× and peak cache memory 3–6×; Copilot capacity 4×."],
], size=14, row_h=0.95)
text(a2, 0.70, 5.85, 11.90, 0.6,
     "Caveats: some settings tuned on the scoring splits; no GPU replay; start times come from the scheduler.",
     size=12, color=SLATE)
notes(a2, "Backup: the three positions discussed in the team, with the evidence for each.")

figure_slide(
    a3, "Appendix: steering toward developer groups",
    "Steering did not bring the cache curve closer to real developer groups.",
    "AgentGen what-if experiment, TraceLab, 10 splits",
    f"{FIGS}/C2_sanity_subpopulations.png",
    "Gap to each held-out developer group's real hit-ratio curve for resampled sessions, unsteered "
    "AgentGen and AgentGen steered to the group.",
    ["Held-out developers split at the median of one property.",
     "Bars: largest gap to the group's real hit-ratio-vs-TTL curve. Lower is better.",
     "“Real traces replayed” = resampled real sessions."],
    ["Closer in 34 of 60 cases", "Mean gap: 8.2 steered, 7.3 unsteered"])
notes(a3, "Backup. Steering reweights which real sessions are used as sources, toward a target value "
          "of one property. Against real held-out groups it did not help on average, so what-if "
          "curves from steering are statements about the generator, not predictions.")

figure_slide(
    a4, "Appendix: downstream estimates from small pools",
    "Peak cache memory from 25 sessions: resampled 0.82×, AgentGen 6.1× the real value.", SRC_ENR,
    f"{FIGS}/enrich_downstream.png",
    "Downstream estimates relative to real held-out sessions for resampled sessions and AgentGen "
    "from small pools.",
    ["Estimate divided by the value from held-out real sessions; 1 = exact.",
     "Dots: one workload each.",
     "“Replay” = resampled real sessions; n = pool size."],
    ["AgentGen, n = 25: 6.1×", "AgentGen, n = 1,000: 3.3×", "Resampled: 0.8–1.0×"],
    result_head="Peak cache memory vs. real")
notes(a4, "Backup. A few generated sessions with very large prompts dominate the memory estimates of "
          "the default generator; a prompt cap should fix most of this.")

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")

from pptx import Presentation as _P
_d = _P(OUT)
for idx in (18, 19, 20):
    tb = shape(_d.slides[idx - 1], "TextBox 2")
    r = tb.text_frame.paragraphs[0].runs[0]
    if not r.text.startswith("Appendix"):
        r.text = "Appendix: " + r.text
_d.save(OUT)
