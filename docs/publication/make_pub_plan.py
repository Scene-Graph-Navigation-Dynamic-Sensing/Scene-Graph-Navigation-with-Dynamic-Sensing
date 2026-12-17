from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT = str(__import__("pathlib").Path(__file__).resolve().parent / "publication_plan_2026-12-17.pdf")
ss = getSampleStyleSheet()
INK, ACC, MUTED, RULE, BAND = (colors.HexColor(c) for c in ("#1d2430", "#1f5fa8", "#5b6573", "#d5dbe3", "#eef3f9"))
H0 = ParagraphStyle("H0", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=INK,
                    alignment=TA_LEFT, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=10, leading=13, textColor=MUTED, spaceAfter=10)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=ACC,
                    spaceBefore=4, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=INK,
                    spaceBefore=8, spaceAfter=3)
P = ParagraphStyle("P", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=INK,
                   spaceAfter=4)
B = ParagraphStyle("B", parent=P, leftIndent=10, bulletIndent=0, spaceAfter=2)
CELL = ParagraphStyle("CELL", parent=P, fontSize=8.5, leading=11, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
NOTE = ParagraphStyle("NOTE", parent=P, fontSize=8.5, leading=11, textColor=MUTED)


def bullets(items):
    return [Paragraph(t, B, bulletText="•") for t in items]


def table(rows, widths, head=True):
    data = [[Paragraph(str(c), CELLB if (head and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), BAND))
    t.setStyle(TableStyle(st))
    return t


def footer(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(MUTED)
    c.drawString(18 * mm, 10 * mm, "FYP Group 08, Scene Graph Based Navigation With Dynamic Sensing. Publication plan, 17 Dec 2026")
    c.drawRightString(192 * mm, 10 * mm, f"{doc.page}")
    c.restoreState()


s = []
s += [Paragraph("Publication plan: three papers", H0),
      Paragraph("FYP Group 08, University of Moratuwa (ENTC). Scene Graph Based Navigation With Dynamic Sensing "
                "(Unitree Go2 Air, ZED 2i, Jetson Orin Nano). Written 17 December 2026.", SUB)]

s += [Paragraph("Summary", H1),
      table([["", "Paper", "Main claim", "Target venue", "Readiness"],
             ["1", "Recognition-free change hypotheses and change-centric prompts (plans A + B)",
              "Changes the detector never named can be found from geometry, searched for, and given to an LLM "
              "in a prompt that stays small", "RA-L (with the IROS 2027 option). Internal target 31 Jan 2027; "
              "IROS-option cutoff about 1 Mar 2027", "About 55%"],
             ["2", "The full system: scene-graph navigation with dynamic sensing on a Go2",
              "A complete on-robot pipeline that keeps its scene graph correct as the world changes, "
              "with a measured depth-error budget", "MERCon 2027 (6 pages); later a journal version", "About 50%"],
             ["3", "Piumal's work: identities, relations and descriptions through change",
              "Objects keep their identity and their relations when things move; short descriptions help "
              "re-identification and grounding", "Workshop 2027, then ICRA 2028 (deadline usually mid-Sep 2027)",
              "About 35%"]],
            [8, 42, 62, 42, 20]),
      Spacer(1, 6),
      Paragraph("<b>About RA-L:</b> RA-L has no fixed deadline and accepts submissions all year. The date that "
                "matters is the IROS 2027 presentation option, which follows the IROS paper deadline (1 March 2027 "
                "per the IEEE RAS listing). Papers are 6 pages, extendable to 8 for a charge. Check the current "
                "author instructions. Other dates in this plan come from earlier editions and need confirming on "
                "the official sites.", NOTE)]

# ---------------- Paper 1
s += [PageBreak(), Paragraph("Paper 1: recognition-free change hypotheses for language-driven object search", H1),
      Paragraph("Combines plan A (change hypotheses and search) and plan B (change-centric compact prompts). "
                "Working title: <i>Searching for what the detector never named.</i> Code: branch "
                "<font face='Courier'>feat/unrecognised-changes</font>. Lead: Ravindu.", P),
      Paragraph("What we present", H2)]
s += bullets([
    "<b>The gap.</b> Open-vocabulary search methods (HSGNav, CMAR-search, SSMG-Nav, PSG-Nav) learn about changes only "
    "from objects they recognise. Geometric change methods (STILL 2026, DyS2Change, Khronos) have no scene graph and "
    "never feed a planner. Scene-graph describers (ConceptGraphs, DAAAM) assume a static scene.",
    "<b>Method.</b> Per-voxel evidence (hit, seen through, occluded) gives three kinds of hypothesis without "
    "recognition: anonymous objects, <i>vanished</i> (memory geometry now seen through) and <i>appeared</i> (new "
    "geometry no detection explains, kept only where the memory saw the space empty). They enter the search "
    "ranking and the LLM planner as navigable entries.",
    "<b>Compact prompt (plan B).</b> A prompt built around changes, with relevance-selected objects and "
    "support/holds lines, keeps grounding accuracy at a quarter of the tokens and grows sublinearly.",
    "<b>When it works.</b> A depth-error budget: sensor depth fits covis's tolerance; monocular DA3 depth does not.",
    "<b>Optional, with Piumal as co-author:</b> his describer names each appeared region (\"a woven brown basket\"), so "
    "\"find the basket\" can match it. Describing only changed regions is cheap compared with describing every node."])
s += [Paragraph("Evidence we already have", H2),
      table([["Hypothesis", "Target", "Result", "Status"],
             ["H1a, unrecognised share", "at least 30% of changed objects not in the YOLOE memory", "16 of 33 (48%)", "Met"],
             ["H1b, observable", "at least 50% observable by depth", "11 of 16 (69%)", "Met"],
             ["H2, detection", "recall at least 50%; at most 1 false change per episode",
              "10/16 (62%); 1.1 per episode (0.5 in living rooms); precision 85%. Re-checked after the floor fixes: "
              "unchanged", "Mostly met; threshold tuned on the test set"],
             ["H3, search", "+20 points success on unrecognised moved targets; path at most 1.3x",
              "Offline ranking 4/28 to 7/28 within 3 places (+11). Isaac Sim trials running (room_0, 4 layouts)",
              "Not yet tested"],
             ["H4, prompt size", "at most 50% tokens, accuracy within 3 points, sublinear",
              "26% tokens; 49% vs 51% (p = 0.83); growth objects<super>0.39</super> vs objects<super>1.02</super>; 750 vs 19,257 tokens at 467 objects",
              "Met; format fixed after a first try"]],
            [30, 45, 72, 27])]
s += [Paragraph("Depth-error budget (2 sigma of the static two-view residual)", H2),
      table([["Depth + poses", "1 m", "2 m", "3 m"],
             ["Perfect depth + perfect poses", "1 cm", "1 cm", "1 cm"],
             ["Perfect depth + DROID-SLAM", "7 cm", "13 cm", "18 cm"],
             ["DA3 + perfect poses", "22 cm", "44 cm", "65 cm"],
             ["DA3 + DROID-SLAM", "29 cm", "58 cm", "86 cm"],
             ["covis default tolerance", "15 cm", "33 cm", "55 cm"]], [70, 30, 30, 30])]
s += [Paragraph("What we must do to make it a paper", H2),
      table([["#", "Task", "Why", "Status"],
             ["1", "Finish H3 in Isaac Sim; extend to 10-12 layouts; re-run lost (grey-camera) trials",
              "12 pairs cannot show significance even for a real 20-point gain", "Running"],
             ["2", "Baseline B3: detection-only belief search (HSGNav / CMAR-search style) on our planner",
              "Reviewers will expect a comparison with the method family we claim to beat", "Not started"],
             ["3", "Held-out check: new Infinigen episodes with the v6 threshold fixed",
              "v6 was tuned on the 7 test episodes", "Not started"],
             ["4", "Ablations: without vanished; without appeared; hypotheses in ranking only vs prompt too",
              "Shows each part matters", "Driver ready; flags needed"],
             ["5", "Plan B checks: a second LLM (Gemini or larger) and a held-out query split",
              "The compact format was fixed after its first result", "Not started"],
             ["6", "Real-robot evidence: real ZED 2i depth error; 10-15 lab changes with and without hypotheses",
              "Simulation only today; strongly advised", "Script ready"],
             ["7", "Related work and comparison: DAAAM, STILL, HSGNav, SuperMap, PSG-Nav, KeySG",
              "Positions the claim", "Notes exist"]],
            [7, 72, 66, 29])]
s += [Paragraph("Timeline", H2),
      table([["Dates", "Work"],
             ["17 Dec - 3 Jan", "Finish 4 H3 layouts and re-run lost trials; start layouts 5-12; build B3; generate held-out episodes"],
             ["5 Jan: go / no-go", "Clear H3 gain on unrecognised targets: keep 31 Jan. Otherwise move to the 1 Mar IROS + RA-L cutoff"],
             ["5 - 14 Jan", "B3 and ablation runs; held-out H2 check; plan B checks; one real-robot session if possible"],
             ["15 - 24 Jan", "Figures, method, experiments, related work"],
             ["25 - 31 Jan", "Supervisor review, fixes, submit (or continue to 1 Mar)"]], [35, 139]),
      Spacer(1, 4),
      Paragraph("<b>If H3 is flat:</b> recentre the paper on detection (H1, H2, depth budget, compact prompt) with "
                "search as a demonstration, and aim at ICRA 2028.", P)]

# ---------------- Paper 2
s += [PageBreak(), Paragraph("Paper 2: the full system, scene-graph navigation with dynamic sensing", H1),
      Paragraph("The whole project as one system paper. Owners: the whole team.", P),
      Paragraph("What we present", H2)]
s += bullets([
    "<b>Perception:</b> YOLOE-26 prompt-free detection, naming and embeddings in one pass; BoT-SORT 2D tracking; "
    "DoVSG-style instance fusion into a voxel map; support tree and relations.",
    "<b>Dynamic sensing (covis):</b> per-voxel hit / seen-through / occluded evidence, log-odds beliefs, Chow decisions "
    "with an \"unsure\" option, moves matched with a receptacle prior, per-object movement rates learned across visits, "
    "and a live mode that updates the graph while the robot moves.",
    "<b>Planning and navigation:</b> an LLM planner (Gemini, or a local Qwen) over the Room JSON with a YOLOE "
    "similarity tool; object search that marks places searched, verifies the target and writes back; Nav2 on the Go2.",
    "<b>Platform:</b> Unitree Go2 Air, ZED 2i, Jetson Orin Nano; an Isaac Sim digital twin of Replica rooms used for "
    "repeatable trials.",
    "<b>Findings worth reporting:</b> the depth-error budget (why sensor depth matters); the Infinigen change benchmark "
    "(covis vs DoVSG); grounding with relations (51% vs 30% names-only with a 7B local model)."])
s += [Paragraph("What we must do to make it a paper", H2),
      table([["#", "Task", "Why"],
             ["1", "End-to-end real-robot runs: map, change the room, update, search", "A system paper must show the system working"],
             ["2", "Timing on the Jetson (and which parts run on the server)", "On-board claims need numbers; USS-Nav is the comparison"],
             ["3", "Real ZED 2i depth error on a static scene", "Closes the depth budget for the real sensor"],
             ["4", "One table against DoVSG and a static map on the same episodes", "Shows what dynamic sensing adds"],
             ["5", "Short related work: ConceptGraphs, HOV-SG, Hydra, DoVSG, SSMG-Nav, USS-Nav", "Positions the system"]],
            [7, 92, 75]),
      Paragraph("Venue and timing", H2)]
s += bullets([
    "<b>MERCon 2027</b> (University of Moratuwa): 6 pages including references, IEEE template, double-blind. "
    "The 2027 dates are not out; in 2025 the paper deadline was mid-May. It fits after the FYP final evaluation "
    "(27 April 2027).",
    "<b>Later:</b> a journal version (Robotics and Autonomous Systems, or Autonomous Robots) once real-robot results "
    "exist, possibly merged with Paper 1's results."])

# ---------------- Paper 3
s += [PageBreak(), Paragraph("Paper 3: Piumal's work, identities, relations and descriptions through change", H1),
      Paragraph("Covers <font face='Courier'>tracking_3d</font>, the relations module, "
                "<font face='Courier'>unified_sg</font> (all by Piumal Nipun on main) and his object describer "
                "(SmolVLM LoRA and SmolDAM, on the server). Authorship and framing are his decision; this section "
                "is a proposal.", P),
      Paragraph("What exists today", H2),
      table([["Part", "What it does", "Results so far"],
             ["tracking_3d", "Persistent 3D identities through moves, carries and removals: DINOv3 + SigLIP appearance, "
              "3D shape fit, relocation of dormant objects, merging",
              "IDF1 0.960 vs 0.773 (repository chain); ID switches 142 vs 2,270; moved objects keeping their ID "
              "0.49 vs 0.27. Ground-truth masks, 8 sequences"],
             ["Relations", "RelateAnything head on the tracker's DINOv3, trained on 3RScan, plus 3D geometry; rules "
              "for relations when objects move (group moves, stale objects with last_parent)",
              "Support parent on 3DSSG (539 objects): geometry 84.4%, RelateAnything 81.4%, hybrid 88.9%"],
             ["unified_sg", "One frozen DINOv3 encoder for tracking, relations and naming heads",
              "M0 done. Best cue for moved objects: the name-aligned text token (0.43 vs 0.09-0.24)"],
             ["Object describer", "SmolVLM-500M fine-tuned (LoRA, DoRA, full) on Describe Anything data; four input "
              "designs. SmolDAM: short phrases from the K best views of a track, shared encoder, OCR",
              "LVIS test (500 objects): category hit 60%, CIDEr 0.41 (design D) vs 0.03 zero-shot. SmolDAM: encoder "
              "6-9 ms per crop; no accuracy yet"]],
            [24, 76, 74]),
      Paragraph("What we would present", H2)]
s += bullets([
    "<b>The gap:</b> relation-rich scene graphs (Relationship-Aware H3DSG, MomaGraph, Scene Graph Forests) assume a "
    "static scene; change-aware maps (SuperMap, MIF, Khronos) track objects but recompute or ignore relations.",
    "<b>Claim:</b> identity and relations support each other through change. Identity keeps relations correct (a cup "
    "found on a moved tray keeps its id and its <i>on</i> edge); relations and descriptions help identity (a support "
    "relation or a description re-identifies a moved object).",
    "<b>The describer's novelty is in its use, not in describing:</b> describing nodes is established (ConceptGraphs, "
    "SORT3D, DAAAM). What is new: descriptions as an identity cue for moved objects, and short planning-oriented phrases "
    "from a small model sharing the tracker's encoder, on board."])
s += [Paragraph("What we must do to make it a paper", H2),
      table([["#", "Task", "Why"],
             ["1", "External baselines: SuperMap- or Khronos-style re-association, DoVSG, SAM2 lifted to 3D",
              "Today the tracker is compared only with our own old chain"],
             ["2", "Results with YOLOE masks, not ground-truth masks (Replica, 3RScan)", "Real perception"],
             ["3", "A relation-through-change metric on the dynamic Infinigen episodes (per change type)",
              "The core new measurement; the ground truth already exists"],
             ["4", "Experiment: relations and descriptions as identity cues; measure moved objects keeping their ID",
              "Turns the claim into a result (today 0.49)"],
             ["5", "Describer on indoor robot views, against DAM-3B and YOLOE names; Jetson latency; grounding on the 98 queries",
              "LVIS photos are a different domain; DAAAM is the comparison"],
             ["6", "Wire tracking_3d into the mapping pipeline", "The robot must actually use it"]],
            [7, 97, 70]),
      Paragraph("Venue and timing", H2)]
s += bullets([
    "<b>2027 workshop</b> first (ICRA or IROS 2027 workshops on scene understanding or foundation models), with "
    "tasks 2-4.",
    "<b>ICRA 2028</b> (deadline usually mid-September 2027) with all tasks done. RA-L is possible if the results are strong.",
    "<b>Link to Paper 1:</b> describing appeared regions is a natural joint contribution; agree on co-authorship early."])

# ---------------- related work
s += [PageBreak(), Paragraph("Nearest prior work per paper", H1),
      table([["Paper", "Closest work", "How we differ"],
             ["1", "HSGNav (2026), CMAR-search and SSMG-Nav (ICRA 2026), PSG-Nav (ICML 2026)",
              "They update beliefs only from recognised detections; we add changes nobody named"],
             ["1", "STILL, \"Is It Still There?\" (Nov 2026); DyS2Change (WACV 2023); Khronos (RSS 2024)",
              "They detect, verify or caption changes, with no scene graph or search planner"],
             ["1", "KeySG (ICRA 2026), MSGNav (CVPR 2026), OmniVLN (2026)",
              "They shrink context in other ways; ours centres the prompt on changes, with a measured growth rate"],
             ["2", "ConceptGraphs (ICRA 2024), HOV-SG and Hydra, DoVSG, USS-Nav (2026)",
              "Change-aware updates and a depth-error budget on a quadruped"],
             ["3", "SuperMap (RSS 2026), Learning to Evolve MIF (RSS 2026)",
              "Identity under change, but no relations maintained through it"],
             ["3", "DAAAM (2025), ConceptGraphs, SORT3D, INHerit-SG",
              "Describe every node with a large VLM; ours is small, on board, and used for identity and changes"]],
            [12, 82, 80]),
      Spacer(1, 6),
      Paragraph("Sources were read at abstract level (DAAAM, STILL, INHerit-SG) or taken from search results and the "
                "team's paper notes (research_papers_2026/PAPER_GOALS.md). Read the method sections of DAAAM and STILL "
                "before writing related work.", NOTE)]


# ---------------- venues
s += [PageBreak(), Paragraph("Where to publish: conferences and journals", H1),
      Paragraph("Only the IROS 2027 and RSS 2027 dates were checked against 2027 listings. Other timings are typical "
                "patterns from earlier editions: confirm on each official site.", NOTE),
      Paragraph("Main robotics conferences", H2),
      table([["Venue", "Typical deadline", "Fit", "Suits"],
             ["IROS 2027 (Florence, Sep-Oct 2027)", "1 March 2027 (confirmed)", "Excellent: navigation, mapping, scene graphs", "Paper 1; Paper 3 if ready"],
             ["RA-L + IROS option", "Rolling; IROS option follows the IROS deadline", "Excellent: journal review plus a talk", "Paper 1 (first choice)"],
             ["ICRA 2028", "Usually mid-September 2027", "Excellent", "Paper 3; Paper 1 fallback"],
             ["RSS 2027", "Abstract 4 Dec 2026 (passed); final 16 Apr 2027", "High bar", "Not reachable this cycle"],
             ["CoRL 2027", "Usually late May", "Good with a learning angle", "Paper 3"],
             ["CASE, ROBIO, ICARCV", "Varies, usually early in the year", "Less competitive, IEEE", "Paper 2"],
             ["ECMR (odd years)", "Usually spring", "Good for mobile-robot mapping", "Paper 2; Paper 1 fallback"]],
            [44, 44, 50, 36]),
      Paragraph("Computer vision conferences", H2),
      table([["Venue", "Typical deadline", "Suits"],
             ["CVPR", "Usually November", "Paper 3, with strong benchmarks"],
             ["ICCV (odd years) / ECCV (even years)", "Usually March", "Paper 3"],
             ["3DV", "Usually mid-year", "Paper 3 (3D tracking, relations)"],
             ["WACV", "Two rounds, around July and September", "Paper 3; applied venue"],
             ["BMVC", "Usually spring", "Paper 3, shorter version"]], [60, 60, 54]),
      Paragraph("Workshops (4-6 pages, quick review; check each one's archival policy)", H2)]
s += bullets(["ICRA, IROS, RSS and CoRL 2027 workshops on scene understanding, semantic mapping, foundation models in "
              "robotics, or long-term autonomy. Deadlines usually 2-3 months before each conference.",
              "CVPR / ICCV workshops, for example OpenSUN3D (open-vocabulary 3D scene understanding).",
              "Suits: plan B alone, an early Paper 3, or the describer."])
s += [Paragraph("Journals", H2),
      table([["Journal", "Level", "Fit", "Suits"],
             ["IEEE Robotics and Automation Letters (RA-L)", "Top-tier letters, 6-8 pages, rolling", "Excellent", "Paper 1; Paper 3 later"],
             ["IEEE Transactions on Robotics (T-RO)", "Top", "Needs a large, mature body of work", "Merged Papers 1 + 3 with real-robot results, later"],
             ["International Journal of Robotics Research (IJRR)", "Top", "Long, mature systems work", "Same as T-RO"],
             ["Robotics and Autonomous Systems (Elsevier)", "Solid", "Good for systems", "Paper 2 journal version"],
             ["Autonomous Robots (Springer)", "Solid", "Navigation systems", "Paper 2 or a merged version"],
             ["Journal of Field Robotics", "Solid", "Needs real-world deployment", "Paper 2, with real-robot results"],
             ["Frontiers in Robotics and AI", "Mid, open access (fee)", "Moderate", "Paper 2 or 3"],
             ["IEEE Access", "Mid, open access (fee), fast", "Broad", "Paper 2 backup"],
             ["Sensors (MDPI)", "Mid, open access (fee)", "Sensing and depth", "A depth-budget paper, if split out"]],
            [56, 40, 40, 38]),
      Paragraph("Regional and local", H2),
      table([["Venue", "Notes", "Suits"],
             ["MERCon 2027 (University of Moratuwa)", "IEEE, 6 pages, double-blind; mid-May deadline in 2025", "Paper 2"],
             ["ICIIS (Sri Lanka)", "IEEE, applied", "Paper 2 backup"],
             ["ACRA (Australasian Conference on Robotics and Automation)", "Regional robotics community", "Paper 2 or early Paper 3"]],
            [66, 70, 38]),
      Paragraph("Recommended path", H2),
      table([["Paper", "First choice", "Fallback"],
             ["1. Change hypotheses + compact prompts", "RA-L with the IROS option (aim 31 Jan, cutoff about 1 Mar)", "ICRA 2028 or ECMR 2027"],
             ["2. Full system", "MERCon 2027", "ICIIS or ACRA; later Robotics and Autonomous Systems"],
             ["3. Piumal's work", "A 2027 workshop, then ICRA 2028 or WACV", "CoRL 2027 if the learned parts are strong; 3DV"]],
            [50, 66, 58]),
      Spacer(1, 5),
      Paragraph("<b>Fees:</b> IEEE Access, Frontiers and MDPI charge for open access. RA-L, T-RO, ICRA, IROS and "
                "Robotics and Autonomous Systems (non-open-access route) do not charge to publish, though RA-L charges "
                "for pages beyond 6. Ask the department whether it covers any fees.", NOTE)]

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=16 * mm, title="Publication plan: three papers", author="FYP Group 08")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
