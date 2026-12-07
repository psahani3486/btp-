"""
Generate the official NSUT B.Tech Project-I End-Sem Evaluation Report (.docx & .pdf)
matching the exact section checklist, front-page requirements, supervisor signature
certificate, running headers/footers, verified metrics/figures, and 15-20 page length.
"""

import json
import os
import subprocess
import time
import pypdf
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn


DOCX_OUT = os.path.abspath("report/BTP_Final_Evaluation_Report.docx")
PDF_OUT = os.path.abspath("report/BTP_Final_Evaluation_Report.pdf")
LOGO_PATH = os.path.abspath("report/assets/nsut_logo.png")


def load_verified_sweep():
    p = "experiments/verified_weights_sweep.json"
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"records": []}


# ---------------------------------------------------------------------------
# XML / Formatting Helpers
# ---------------------------------------------------------------------------

def _shade_cell(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_bottom_border(paragraph, color="CBD5E1", sz="6"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    pBdr.append(bottom)
    pPr.append(pBdr)


def _add_page_number_field(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _style_table(table, col_widths=None, center_cols=None):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    center_cols = set(center_cols or [])
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            _set_cell_margins(cell, top=75, bottom=75, left=110, right=110)
            if col_widths and c_idx < len(col_widths):
                cell.width = Inches(col_widths[c_idx])
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.15
                if c_idx in center_cols or r_idx == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in center_cols else p.alignment
            if r_idx == 0:
                _shade_cell(cell, "1E3A8A")
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.bold = True
                        r.font.name = "Times New Roman"
                        r.font.color.rgb = RGBColor(255, 255, 255)
                        r.font.size = Pt(10)
            else:
                if r_idx % 2 == 0:
                    _shade_cell(cell, "F8FAFC")
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.name = "Times New Roman"
                        r.font.size = Pt(9.8)
                        r.font.color.rgb = RGBColor(25, 35, 50)


def _h1(doc, text, page_break=False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    _set_bottom_border(p, color="1E3A8A", sz="8")
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(15)
    r.font.color.rgb = RGBColor(15, 23, 42)
    return p


def _h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.5)
    r.font.color.rgb = RGBColor(30, 58, 138)
    return p


def _p(doc, text, bold_prefix=None, space_after=6, justify=True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.38
    p.paragraph_format.space_after = Pt(space_after)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.bold = True
        rp.font.name = "Times New Roman"
        rp.font.size = Pt(11.5)
        rp.font.color.rgb = RGBColor(15, 23, 42)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(25, 35, 50)
    return p


def _bullet(doc, bold_lead, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.32
    p.paragraph_format.space_after = Pt(4)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_lead:
        r0 = p.add_run(bold_lead)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(11.2)
        r0.font.color.rgb = RGBColor(15, 23, 42)
    r1 = p.add_run(text)
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(11.2)
    r1.font.color.rgb = RGBColor(25, 35, 50)
    return p


def _equation_box(doc, eq_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(eq_text)
    r.italic = True
    r.bold = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(30, 58, 138)
    return p


def _caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(71, 85, 105)
    return p


# ---------------------------------------------------------------------------
# Document Builder
# ---------------------------------------------------------------------------

def build_document(sweep_data, toc_pages=None):
    doc = Document()

    sec = doc.sections[0]
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.85)
    sec.left_margin = Inches(0.95)
    sec.right_margin = Inches(0.95)
    sec.different_first_page_header_footer = True

    # Running Header (Pages 2+)
    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _set_bottom_border(hp, color="CBD5E1", sz="4")
    hr = hp.add_run("Multi-Granular Domain-Generalizable Person Re-Identification   |   NSUT")
    hr.font.name = "Times New Roman"
    hr.font.size = Pt(9.5)
    hr.font.color.rgb = RGBColor(100, 116, 139)

    # Running Footer (Pages 2+)
    ftr = sec.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp.add_run("Page ")
    fr1.font.name = "Times New Roman"
    fr1.font.size = Pt(9.5)
    fr1.font.color.rgb = RGBColor(100, 116, 139)
    fr_num = fp.add_run()
    fr_num.font.name = "Times New Roman"
    fr_num.font.size = Pt(9.5)
    fr_num.font.color.rgb = RGBColor(100, 116, 139)
    _add_page_number_field(fr_num)

    # =========================================================================
    # FRONT PAGE (Title, NSUT Logo, Students, Supervisor)
    # =========================================================================
    p_univ = doc.add_paragraph()
    p_univ.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_univ.paragraph_format.space_before = Pt(8)
    p_univ.paragraph_format.space_after = Pt(2)
    ru = p_univ.add_run("NETAJI SUBHAS UNIVERSITY OF TECHNOLOGY (NSUT)\n")
    ru.bold = True; ru.font.name = "Times New Roman"; ru.font.size = Pt(15); ru.font.color.rgb = RGBColor(15, 23, 42)
    rd = p_univ.add_run("Department of Computer Science\nNew Delhi – 110078")
    rd.bold = True; rd.font.name = "Times New Roman"; rd.font.size = Pt(12); rd.font.color.rgb = RGBColor(51, 65, 85)

    if os.path.exists(LOGO_PATH):
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(16)
        p_logo.paragraph_format.space_after = Pt(16)
        p_logo.add_run().add_picture(LOGO_PATH, width=Inches(1.65))

    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(14)
    rt = p_t.add_run("MULTI-GRANULAR DOMAIN-GENERALIZABLE\nPERSON RE-IDENTIFICATION")
    rt.bold = True; rt.font.name = "Times New Roman"; rt.font.size = Pt(19); rt.font.color.rgb = RGBColor(30, 58, 138)

    p_deg = doc.add_paragraph()
    p_deg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_deg.paragraph_format.space_after = Pt(22)
    rdeg = p_deg.add_run(
        "A B.Tech Project-I report submitted in partial fulfilment of the requirements\n"
        "for the degree of Bachelor of Technology\n"
        "(Mathematics and Computing)"
    )
    rdeg.italic = True; rdeg.font.name = "Times New Roman"; rdeg.font.size = Pt(11.5); rdeg.font.color.rgb = RGBColor(71, 85, 105)

    p_subh = doc.add_paragraph()
    p_subh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_subh.paragraph_format.space_after = Pt(6)
    rsh = p_subh.add_run("S U B M I T T E D   B Y")
    rsh.bold = True; rsh.font.name = "Times New Roman"; rsh.font.size = Pt(11); rsh.font.color.rgb = RGBColor(30, 58, 138)

    t_auth = doc.add_table(rows=4, cols=2)
    auth_rows = [
        ("Student Name", "Roll Number"),
        ("Gourav Singh", "2023UCM2336"),
        ("Pankaj", "2023UCM2368"),
        ("Ansh Kumar", "2023UCM2384"),
    ]
    for r_i, rv in enumerate(auth_rows):
        for c_i, v in enumerate(rv):
            t_auth.rows[r_i].cells[c_i].text = v
            t_auth.rows[r_i].cells[c_i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    _style_table(t_auth, col_widths=[2.7, 2.0], center_cols=[0, 1])

    p_sup = doc.add_paragraph()
    p_sup.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sup.paragraph_format.space_before = Pt(24)
    p_sup.paragraph_format.space_after = Pt(6)
    rsup_h = p_sup.add_run("U N D E R   T H E   S U P E R V I S I O N   O F\n\n")
    rsup_h.bold = True; rsup_h.font.name = "Times New Roman"; rsup_h.font.size = Pt(11); rsup_h.font.color.rgb = RGBColor(30, 58, 138)
    rsup_n = p_sup.add_run("[Supervisor Name]\n")
    rsup_n.bold = True; rsup_n.font.name = "Times New Roman"; rsup_n.font.size = Pt(12.5); rsup_n.font.color.rgb = RGBColor(15, 23, 42)
    rsup_d = p_sup.add_run("[Designation], Department of Computer Science\nNetaji Subhas University of Technology (NSUT), New Delhi\n\n")
    rsup_d.font.name = "Times New Roman"; rsup_d.font.size = Pt(11); rsup_d.font.color.rgb = RGBColor(51, 65, 85)
    rsup_dt = p_sup.add_run("December 2026")
    rsup_dt.bold = True; rsup_dt.font.name = "Times New Roman"; rsup_dt.font.size = Pt(12); rsup_dt.font.color.rgb = RGBColor(15, 23, 42)

    # =========================================================================
    # CERTIFICATE OF APPROVAL (For Supervisor Signature)
    # =========================================================================
    doc.add_page_break()
    _h1(doc, "CERTIFICATE OF APPROVAL")
    _p(
        doc,
        "This is to certify that the B.Tech Project-I report entitled \"Multi-Granular Domain-Generalizable Person "
        "Re-Identification\" submitted by Gourav Singh (2023UCM2336), Pankaj (2023UCM2368), and Ansh Kumar "
        "(2023UCM2384), is a bona fide record of the project work carried out by them in partial fulfilment of the "
        "requirements for the degree of Bachelor of Technology in Mathematics and Computing, Department of Computer "
        "Science, Netaji Subhas University of Technology (NSUT), New Delhi."
    )
    _p(
        doc,
        "The work presented in this report was carried out under my supervision and guidance during the academic "
        "session 2026–2027. To the best of my knowledge, the matter embodied in this report is the original work of "
        "the candidates and has not been submitted, in part or in full, to any other university or institute for the "
        "award of any other degree or diploma."
    )
    _p(
        doc,
        "I am satisfied with the progress and quality of the work reported herein, and I hereby approve this report "
        "for submission and evaluation towards the said degree.",
        space_after=36
    )

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(36)
    p_sig.paragraph_format.line_spacing = 1.4
    rs1 = p_sig.add_run("________________________________________\n")
    rs1.font.name = "Times New Roman"; rs1.font.size = Pt(11.5)
    rs2 = p_sig.add_run("[Supervisor Name]\n")
    rs2.bold = True; rs2.font.name = "Times New Roman"; rs2.font.size = Pt(11.5)
    rs3 = p_sig.add_run(
        "[Designation], Department of Computer Science\n"
        "Netaji Subhas University of Technology (NSUT)\n\n"
        "Date: ________________________"
    )
    rs3.font.name = "Times New Roman"; rs3.font.size = Pt(11.5)

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    doc.add_page_break()
    _h1(doc, "TABLE OF CONTENTS")
    toc_entries = [
        ("Certificate of Approval", toc_pages.get("CERTIFICATE OF APPROVAL", "2") if toc_pages else "2"),
        ("Table of Contents", toc_pages.get("TABLE OF CONTENTS", "3") if toc_pages else "3"),
        ("Abstract", toc_pages.get("Abstract", "4") if toc_pages else "4"),
        ("1. Introduction", toc_pages.get("1. Introduction", "5") if toc_pages else "5"),
        ("   1.1 Motivation", toc_pages.get("1.1 Motivation", "5") if toc_pages else "5"),
        ("   1.2 Objective", toc_pages.get("1.2 Objective", "6") if toc_pages else "6"),
        ("2. Literature Survey", toc_pages.get("2. Literature Survey", "7") if toc_pages else "7"),
        ("   2.1 Problem Statement", toc_pages.get("2.1 Problem Statement", "9") if toc_pages else "9"),
        ("3. Objective and Methodology", toc_pages.get("3. Objective and Methodology", "10") if toc_pages else "10"),
        ("   3.1 Architectural Objectives", toc_pages.get("3.1 Architectural Objectives", "10") if toc_pages else "10"),
        ("   3.2 Proposed Multi-Granular Framework", toc_pages.get("3.2 Proposed Multi-Granular Framework", "10") if toc_pages else "10"),
        ("   3.3 Datasets and Evaluation Protocol", toc_pages.get("3.3 Datasets and Evaluation Protocol", "11") if toc_pages else "11"),
        ("   3.4 Incremental Implementation (Phases 0–6)", toc_pages.get("3.4 Incremental Implementation (Phases 0–6)", "12") if toc_pages else "12"),
        ("   3.5 Loss Formulations & Survival Supervision", toc_pages.get("3.5 Loss Formulations & Survival Supervision", "13") if toc_pages else "13"),
        ("4. Simulation Platform and Requirements", toc_pages.get("4. Simulation Platform and Requirements", "14") if toc_pages else "14"),
        ("   4.1 Results and Discussion", toc_pages.get("4.1 Results and Discussion", "15") if toc_pages else "15"),
        ("5. Conclusion", toc_pages.get("5. Conclusion", "17") if toc_pages else "17"),
        ("6. References", toc_pages.get("6. References", "18") if toc_pages else "18"),
    ]
    t_toc = doc.add_table(rows=len(toc_entries) + 1, cols=2)
    t_toc.rows[0].cells[0].text = "Section"
    t_toc.rows[0].cells[1].text = "Page No."
    for i, (sec_name, pg_num) in enumerate(toc_entries, start=1):
        t_toc.rows[i].cells[0].text = sec_name
        t_toc.rows[i].cells[1].text = str(pg_num)
    _style_table(t_toc, col_widths=[5.4, 1.1], center_cols=[1])

    # =========================================================================
    # ABSTRACT
    # =========================================================================
    _h1(doc, "Abstract", page_break=True)
    _p(
        doc,
        "Person Re-Identification (Re-ID) is a fundamental computer vision task in multi-camera intelligent surveillance, "
        "aiming to associate and retrieve the same individual across spatially disjoint camera views. While deep metric "
        "learning frameworks achieve strong accuracy in controlled, single-domain benchmarks, real-world deployments "
        "suffer severely from two coupled bottlenecks: (1) physical occlusion caused by vehicles, luggage, pillars, or "
        "crowds, which corrupts holistic person representations; and (2) domain shift arising from variations in camera "
        "optics, lighting, viewpoints, and background distributions across unseen surveillance sites."
    )
    _p(
        doc,
        "To address both challenges simultaneously without relying on brittle auxiliary pose estimators or semantic "
        "human-parsing networks, this project develops an Occlusion-Aware, Multi-Granular, Domain-Generalizable Person "
        "Re-Identification framework. Built incrementally across seven structured phases (Phases 0–6) on a shared "
        "ResNet-50 backbone (modified with last_stride=1), the model extracts three complementary feature granularities: "
        "Global (whole-body average pooling), Local (four horizontal body stripes), and Fine (a 4x2 spatial patch grid), "
        "all projected into a unified 512-dimensional space. An Adaptive Feature Reliability Estimator (a lightweight MLP "
        "gate) dynamically predicts per-image Softmax weights R = [Rg, Rl, Rf] purely from branch embeddings at "
        "inference time, suppressing corrupted global cues and shifting attention toward unoccluded local and fine "
        "regions. Furthermore, a Gradient Reversal Layer (GRL) coupled with an adversarial Domain Discriminator removes "
        "camera-specific biases from the fused representation."
    )
    _p(
        doc,
        "On the Market-1501 benchmark, the final Phase 6 model achieves 91.95% Rank-1, 97.33% Rank-5, 98.40% Rank-10, "
        "and 79.14% mAP. Zero-shot evaluation across 80 unseen DukeMTMC-reID queries under controlled synthetic occlusion "
        "(0% to 70%) verifies that global reliance drops monotonically from 28.5% to 21.5% while local (37.9%) and fine "
        "(40.6%) branches dominate under heavy blockage. Finally, a full-stack interactive web application (FastAPI + "
        "PyTorch) validates real-time cross-camera retrieval on CUDA across 600 gallery candidates."
    )

    # =========================================================================
    # 1. INTRODUCTION (+ 1.1 Motivation, 1.2 Objective)
    # =========================================================================
    _h1(doc, "1. Introduction", page_break=True)
    _p(
        doc,
        "Modern urban surveillance infrastructures—spanning airports, railway stations, university campuses, and smart "
        "city intersections—generate vast streams of video across dozens of non-overlapping cameras. Tracking a person of "
        "interest across these disjoint views manually is slow, error-prone, and unscalable. Person Re-Identification "
        "(Re-ID) automates this process by learning discriminative visual embeddings that map different images of the "
        "same pedestrian close together in feature space while separating distinct individuals, regardless of camera angle "
        "or time gap."
    )
    _p(
        doc,
        "Standard Re-ID pipelines follow an open-set retrieval paradigm: training identities and testing identities are "
        "completely disjoint. During inference, a query crop from one camera is matched against a large gallery of crops "
        "captured by other cameras using Euclidean or cosine distance, discarding trivial same-camera detections. Although "
        "ResNet-based backbones trained with identity cross-entropy and batch-hard triplet losses perform reliably on "
        "clean crops within the same camera dataset, their accuracy degrades sharply when pedestrians are partially "
        "occluded or when the model is deployed in an unseen camera network."
    )

    _h2(doc, "1.1 Motivation")
    _p(
        doc,
        "In unconstrained surveillance environments, occlusion and domain variation rarely occur in isolation—they act "
        "simultaneously. Existing occlusion-aware Re-ID approaches attempt to solve partial visibility either by "
        "reconstructing occluded feature maps or by invoking external pose-estimation and human-parsing models to locate "
        "visible body landmarks. However, auxiliary pose estimators add significant compute overhead and frequently fail "
        "themselves under severe occlusion. Meanwhile, existing domain-generalization methods align feature distributions "
        "across camera domains but ignore partial occlusion altogether."
    )
    _p(
        doc,
        "A crucial observation motivates our architecture: the reliability of different feature granularities is not "
        "constant under occlusion. When only a small portion of a pedestrian is obscured, holistic global appearance "
        "remains informative. Under severe occlusion (such as a vehicle or crowd blocking the torso or legs), global "
        "average-pooled features absorb heavy obstacle noise, whereas localized horizontal stripes or fine-grained "
        "patches falling on visible regions (such as footwear, backpack straps, or upper clothing) retain clean identity "
        "signals. Consequently, fusing global, local, and fine representations with static equal weights degrades retrieval. "
        "This motivates an adaptive reliability estimator that weights granularities dynamically per image while "
        "learning domain-generalizable features."
    )

    _h2(doc, "1.2 Objective")
    _p(doc, "The primary objectives of this project are structured around four measurable engineering goals:")
    _bullet(doc, "Multi-Granular Representation: ",
            "Extract complementary Global, Local (4 horizontal stripes), and Fine (4x2 spatial grid) embeddings in a unified 512-dimensional space from a shared ResNet-50 backbone without external pose detectors.")
    _bullet(doc, "Occlusion-Aware Adaptive Fusion: ",
            "Design a lightweight reliability MLP that predicts per-image Softmax weights [Rg, Rl, Rf] purely from branch embeddings at test time, shifting importance away from corrupted branches without requiring test-time occlusion masks.")
    _bullet(doc, "Adversarial Domain Generalization: ",
            "Incorporate a Gradient Reversal Layer (GRL) and Domain Discriminator to strip camera-specific appearance biases so representations transfer zero-shot to unseen environments.")
    _bullet(doc, "Resource-Efficient & Interactive Deployment: ",
            "Keep training memory under 4 GB VRAM (RTX 3050 Laptop) via mixed precision and frozen-backbone modularity, and validate the system through an interactive FastAPI + PyTorch web demo.")

    # =========================================================================
    # 2. LITERATURE SURVEY (+ 2.1 Problem Statement)
    # =========================================================================
    _h1(doc, "2. Literature Survey", page_break=True)
    _p(
        doc,
        "To ground our architecture in recent state-of-the-art research, eight peer-reviewed publications spanning "
        "occluded Person Re-ID, multi-branch alignment, Vision Transformers, and domain-generalizable Re-ID were "
        "analyzed. Table 1 summarizes their mechanisms, datasets, and the specific research gaps motivating our work."
    )

    lit_rows = [
        ("Author & Year", "Paper & Core Idea", "Architecture Summary", "Identified Research Gap"),
        ("Ruibing Hou (2022)", "Feature Completion for Occluded Re-ID (RFC): Recovers occluded region features via spatial & temporal context.",
         "ResNet-50 -> APU region partition -> SRFC (spatial) + TRFC (temporal) -> Reverse projection.",
         "Focused strictly on feature completion; does not address cross-domain generalization."),
        ("Jiaxu Miao (2022)", "Identifying Visible Parts via Pose Estimation (PGFA): Uses landmarks to mask noise and match visible parts.",
         "ResNet-50 -> Pose estimator -> Pose-masked & pose-embedded branches -> Partial matching.",
         "Depends on external pose estimation; does not target unseen camera domains."),
        ("Shan Lin (2021)", "Multi-Domain Adversarial Feature Generalization: Learns universal domain-invariant Re-ID features.",
         "Backbone -> Adversarial Auto-Encoder -> MMD + Domain Discriminator + ID/Triplet losses.",
         "Strong domain generalization, but lacks occlusion-aware visible-part reasoning."),
        ("Zhipu Liu (2025)", "Multi-Model Synergy Perception (Open-World Re-ID): Splits biased sources into debiased sub-domains.",
         "Multi-source sub-domains -> Asynchronous training -> SSP + SDP distillation + part graph.",
         "Addresses domain imbalance without explicit occluded-part reliability weighting."),
        ("Weixuan Wang (2025)", "FRTANet: Pose-free local reconstruction and global twofold attention for occluded Re-ID.",
         "ResNet-50 -> Stage-4 MCAM+MPAM global attention + Stage-3 FRM local reconstruction.",
         "Pose-free occlusion handling, but omits domain generalization & discriminator."),
        ("Chunyan Lyu (2025)", "MBFA: Multi-branch alignment combining global, 7-part pose, and 5-part semantic parsing.",
         "ResNet-50 -> Global + Pose alignment (7 parts) + Semantic parsing (5 parts) fusion.",
         "Heavy dependence on auxiliary pose/parsing models; ignores domain shift."),
        ("Shoudong Han (2025)", "HEFormer: Separates ViT attention heads into general and anti-occlusion groups.",
         "ViT/TransReID -> AOL + Salient Head Suppression + Global Occlusion Evaluator + ADW.",
         "Evaluates occlusion globally; heavy ViT compute; lacks domain alignment."),
        ("Guoqing Zhang (2025)", "MAHATMA: Mask-aware hierarchical aggregation & diverse feature completion in ViT.",
         "ViT backbone -> Mask Info Embedding -> Hierarchical Aggregation -> Feature Completion.",
         "High multi-module complexity; lacks explicit unseen-domain invariance."),
    ]
    t_lit = doc.add_table(rows=len(lit_rows), cols=4)
    for r_i, rv in enumerate(lit_rows):
        for c_i, v in enumerate(rv):
            t_lit.rows[r_i].cells[c_i].text = v
    _style_table(t_lit, col_widths=[1.15, 1.85, 1.85, 1.75])
    _caption(doc, "Table 1: Comprehensive Literature Survey of Occluded and Domain-Generalizable Person Re-ID Methods.")

    _p(
        doc,
        "Critically examining Table 1 reveals a clear bifurcation in the literature: methods built for occlusion "
        "(RFC, PGFA, FRTANet, MBFA, HEFormer, MAHATMA) either incur heavy pose-estimation/Transformer overhead or "
        "assume training and testing occur in the same camera domain. Conversely, domain-generalization works (Lin et al., "
        "Liu et al.) assume uncorrupted full-body visibility. None combine lightweight, pose-free dynamic granularity "
        "weighting with adversarial camera-invariance."
    )

    _h2(doc, "2.1 Problem Statement")
    p_ps = doc.add_paragraph()
    p_ps.paragraph_format.left_indent = Inches(0.3)
    p_ps.paragraph_format.right_indent = Inches(0.3)
    p_ps.paragraph_format.space_before = Pt(6)
    p_ps.paragraph_format.space_after = Pt(10)
    p_ps.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    rps = p_ps.add_run(
        "\"Develop an occlusion-aware, multi-granular Person Re-Identification framework that dynamically adjusts "
        "the reliability of global, local, and fine-grained features according to occlusion severity while learning "
        "domain-generalizable identity representations for robust performance in unseen environments.\""
    )
    rps.bold = True; rps.italic = True; rps.font.name = "Times New Roman"; rps.font.size = Pt(11.5); rps.font.color.rgb = RGBColor(30, 58, 138)

    # =========================================================================
    # 3. OBJECTIVE AND METHODOLOGY
    # =========================================================================
    _h1(doc, "3. Objective and Methodology", page_break=True)

    _h2(doc, "3.1 Architectural Objectives")
    _p(
        doc,
        "Rather than attempting a monolithic black-box model from scratch, our methodology adopts an incremental "
        "ablation-driven engineering approach. Every new architectural module—metric triplet loss, multi-granular "
        "branching, adaptive reliability gating, and adversarial domain alignment—is introduced in its own isolated phase "
        "(Phases 0 through 6) with reproducible YAML configuration files so that every behavioral gain can be attributed "
        "precisely to a single design choice."
    )

    _h2(doc, "3.2 Proposed Multi-Granular Framework")
    _p(
        doc,
        "Figure 1 presents the complete end-to-end architecture of the proposed framework. Given an input RGB pedestrian "
        "image resized to 3 x 256 x 128, a shared ImageNet-pretrained ResNet-50 backbone extracts a high-resolution "
        "spatial feature tensor M of shape [B, 2048, 16, 8]. Preserving the 16 x 8 spatial resolution (via last_stride=1 "
        "in layer4) provides four times greater spatial granularity than standard ResNet classification backbones (8 x 4) "
        "at negligible parameter cost."
    )

    if os.path.exists("visualizations/architecture_diagram.png"):
        doc.add_picture("visualizations/architecture_diagram.png", width=Inches(6.4))
        _caption(doc, "Figure 1: Complete Proposed Architecture — Shared ResNet-50 Backbone, Multi-Granular Branches, Adaptive Reliability Estimator, and GRL Domain Discriminator.")

    _p(doc, "From the shared feature map M, three parallel pooling-and-projection branches capture complementary scales:")
    _bullet(doc, "Global Branch (g): ",
            "Applies Global Average Pooling (GAP) over M to yield a 2048-d vector, reduced via Linear(2048, 512) + BatchNorm1d into a 512-d whole-body representation.")
    _bullet(doc, "Local Branch (l): ",
            "Applies AdaptiveAvgPool2d((4, 1)) to partition the person vertically into 4 horizontal stripes (roughly corresponding to head, upper torso, lower torso, and legs), flattens the 8192-d concatenation, and projects it to 512-d.")
    _bullet(doc, "Fine Branch (f): ",
            "Applies AdaptiveAvgPool2d((4, 2)) to form an 8-region spatial patch grid (capturing left/right asymmetric details such as bags, logos, and footwear), flattening 16384-d and projecting to 512-d.")

    _p(
        doc,
        "All three embeddings live in a common 512-d metric space. They are L2-normalized individually (g_hat, l_hat, "
        "f_hat), concatenated into a 1536-d vector, and fed into the Reliability MLP (Linear(1536, 128) -> BatchNorm1d -> "
        "ReLU -> Linear(128, 3) -> Softmax). The predicted per-image reliability weights R = [Rg, Rl, Rf] sum to 1.0 "
        "and produce the adaptive retrieval vector F = Rg * g_hat + Rl * l_hat + Rf * f_hat. During Phase 6, F is passed "
        "both to the identity classifier/triplet metric head and through a Gradient Reversal Layer (GRL) into a 6-class "
        "Domain Discriminator."
    )

    _h2(doc, "3.3 Datasets and Evaluation Protocol")
    _p(
        doc,
        "Two benchmark multi-camera surveillance datasets are integrated into the framework via modular directory parsers "
        "(data/market1501.py and data/dukemtmc.py):"
    )
    ds_rows = [
        ("Dataset", "Role in Project", "Train Split", "Query Split", "Gallery Split", "Cameras"),
        ("Market-1501", "Source Training & In-Domain Eval", "12,936 imgs / 751 IDs", "3,368 imgs / 750 IDs", "Includes distractors (junk=-1 dropped)", "6"),
        ("DukeMTMC-reID", "Unseen Cross-Domain Target & Live Demo", "16,522 imgs / 702 IDs", "2,228 imgs / 702 IDs", "17,661 imgs / 1,110 IDs", "8"),
    ]
    t_ds = doc.add_table(rows=len(ds_rows), cols=6)
    for r_i, rv in enumerate(ds_rows):
        for c_i, v in enumerate(rv):
            t_ds.rows[r_i].cells[c_i].text = v
    _style_table(t_ds, col_widths=[1.1, 1.5, 1.15, 1.1, 1.15, 0.6], center_cols=[5])
    _caption(doc, "Table 2: Benchmark Datasets Used for Training, Occlusion Stress-Testing, and Cross-Domain Evaluation.")

    _p(
        doc,
        "Evaluation strictly adheres to the standard cross-camera Re-ID protocol implemented in evaluation/metrics.py: "
        "for each query image, gallery embeddings are sorted by ascending distance, and gallery detections sharing both "
        "the query's identity and the query's camera ID are removed as trivial matches. Performance is reported using "
        "Cumulative Matching Characteristic (CMC Rank-1, Rank-5, Rank-10) and Mean Average Precision (mAP)."
    )

    _h2(doc, "3.4 Incremental Implementation (Phases 0–6)")
    ph_rows = [
        ("Phase", "Module / Script", "Key Technical Design & Hyperparameters"),
        ("Phase 0", "data/build.py, sampler.py", "256x128 resize, ImageNet normalization, random flip (0.5), 10px pad-crop, PK-Sampler (P=8 IDs x K=4 imgs, batch=32)."),
        ("Phase 1", "models/backbone.py", "ResNet50Baseline (last_stride=1, GAP -> 2048-d), Cross-Entropy ID loss, Adam lr=3.5e-4, 60 epochs, AMP mixed precision."),
        ("Phase 2", "losses/triplet.py", "Added Batch-Hard Triplet Loss (margin=0.3, weight=1.0) over PK-sampled batches alongside Identity Cross-Entropy."),
        ("Phase 3", "data/occlusion.py", "RectangleOcclusion across 5 deterministic severity buckets: clean, 0-10%, 10-30%, 30-50%, and 50-70% image area."),
        ("Phase 4", "models/mgn.py", "MultiGranularNet: 3 branches (Global, Local 4x1, Fine 4x2) projected to 512-d, each with own BN + ID/triplet supervision (60 epochs)."),
        ("Phase 5", "models/reliability.py", "ReliabilityMGN: freezes Phase-4 MGN; trains Reliability MLP (1536->128->3) + fused classifier via survival supervision (30 epochs)."),
        ("Phase 6", "models/domain.py", "DomainGeneralizableModel: adds GRL (alpha=1.0) + DomainDiscriminator (512->256->6, dropout=0.5), domain_weight=0.1, 30 epochs."),
    ]
    t_ph = doc.add_table(rows=len(ph_rows), cols=3)
    for r_i, rv in enumerate(ph_rows):
        for c_i, v in enumerate(rv):
            t_ph.rows[r_i].cells[c_i].text = v
    _style_table(t_ph, col_widths=[0.85, 1.65, 4.1])
    _caption(doc, "Table 3: Incremental Phase-by-Phase Development Roadmap and Configuration Summary.")

    if os.path.exists("visualizations/occlusion_severity_levels.png"):
        doc.add_picture("visualizations/occlusion_severity_levels.png", width=Inches(5.6))
        _caption(doc, "Figure 2: Controlled Synthetic Occlusion Buckets Applied to DukeMTMC-reID Query Samples (Clean through 50–70%).")

    _h2(doc, "3.5 Loss Formulations & Survival Supervision")
    _p(
        doc,
        "A key finding during Phase 5 development was that optimizing an embeddings-only reliability gate purely with "
        "identity and triplet task losses (Attempt 1) caused the MLP to collapse into a constant one-hot selector on the "
        "Fine branch. Adding an MoE-style batch load-balancing penalty (Attempt 2) prevented collapse, but the resulting "
        "weights remained constant and noisy across occlusion levels. In Attempt 3 (our final Phase 5 design), we "
        "introduced train-time geometric survival supervision (data/occlusion_supervision.py), while keeping test-time "
        "inference strictly embeddings-only:"
    )
    _equation_box(doc, "s_branch = (1 / |C|) * sum_{c in C} (1 - occ_frac(c))^2 ,     target_R = s / sum(s)")
    _p(
        doc,
        "The quadratic exponent punishes diluted coarse regions more severely than localized patches: a single obstacle "
        "covering 40% of the body reduces the single Global cell survival to 0.36, whereas 4–5 out of 8 Fine cells remain "
        "completely clean (survival = 1.0). Clean images receive a uniform target (1/3, 1/3, 1/3). The composite "
        "training objective across Phases 5–6 combines four terms:"
    )
    _equation_box(doc, "L_total = L_ID(CE) + 1.0 * L_Triplet(margin=0.3) + 1.0 * L_Sup(target_R, R) + 0.1 * L_Domain(GRL(F), cam_id)")
    _p(
        doc,
        "Here, L_ID is cross-entropy identity loss, L_Triplet is batch-hard Euclidean triplet loss mining the farthest "
        "same-identity positive and closest different-identity negative in each PK batch, L_Sup is soft cross-entropy "
        "between target_R and predicted weights R, and L_Domain is camera classification loss backpropagated through "
        "the Gradient Reversal Layer (which multiplies gradients by -alpha during backpropagation)."
    )

    # =========================================================================
    # 4. SIMULATION PLATFORM AND REQUIREMENTS (+ 4.1 Results and Discussion)
    # =========================================================================
    _h1(doc, "4. Simulation Platform and Requirements", page_break=True)
    _p(
        doc,
        "All training, evaluation, and real-time web inference modules were engineered to operate efficiently on "
        "consumer-grade laptop GPU hardware as well as CPU fallback environments:"
    )
    plat_rows = [
        ("Component", "Specification / Version Used"),
        ("Hardware Accelerator", "NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM); CUDA-enabled PyTorch"),
        ("Programming Environment", "Python 3.12+ (Windows 11), PyTorch (>=2.1 / 2.11.0+cu128), TorchVision (>=0.16)"),
        ("Core Scientific Libraries", "NumPy, Pillow (PIL), OpenCV (cv2), Matplotlib, tqdm, PyYAML, scikit-learn, Pandas"),
        ("Memory Optimization", "Batch size 32 (P=8, K=4), Automatic Mixed Precision (AMP), Frozen Phase-4 MGN in Phases 5–6"),
        ("Interactive Demo Backend", "FastAPI + Uvicorn ASGI server (app/main.py), Pre-cached 512-d gallery index (app/engine.py)"),
        ("Interactive Demo Frontend", "HTML5, Tailwind CSS, JavaScript, animated SVG reliability donut chart, lightbox inspection"),
    ]
    t_pl = doc.add_table(rows=len(plat_rows), cols=2)
    for r_i, rv in enumerate(plat_rows):
        for c_i, v in enumerate(rv):
            t_pl.rows[r_i].cells[c_i].text = v
    _style_table(t_pl, col_widths=[2.1, 4.5])
    _caption(doc, "Table 4: Simulation Platform, Hardware Constraints, and Software Requirements.")

    _h2(doc, "4.1 Results and Discussion")
    _p(
        doc,
        "1) In-Domain Market-1501 Verification: The final Phase 6 checkpoint (checkpoints/phase6_domain_generalizable.pth, "
        "trained for 30 epochs) records strong closed-world retrieval accuracy on Market-1501, as summarized in Table 5."
    )
    m_rows = [
        ("Metric (Market-1501)", "Verified Value", "Interpretation"),
        ("Rank-1 Accuracy", "91.95%", "Correct pedestrian retrieved as the #1 top candidate across cameras"),
        ("Rank-5 Accuracy", "97.33%", "Correct identity appears within top 5 retrieved gallery detections"),
        ("Rank-10 Accuracy", "98.40%", "Correct identity appears within top 10 retrieved gallery detections"),
        ("mAP (Mean Average Precision)", "79.14%", "Area under precision-recall curve across all true gallery matches"),
        ("Domain Discriminator Accuracy", "72.81%", "6-camera classifier accuracy on the fused embedding during adversarial training"),
    ]
    t_m = doc.add_table(rows=len(m_rows), cols=3)
    for r_i, rv in enumerate(m_rows):
        for c_i, v in enumerate(rv):
            t_m.rows[r_i].cells[c_i].text = v
    _style_table(t_m, col_widths=[2.0, 1.1, 3.5], center_cols=[1])
    _caption(doc, "Table 5: Verified Market-1501 Retrieval Metrics Stored in Phase 6 Checkpoint.")

    _p(
        doc,
        "2) Measured Reliability Weight Shift Under Unseen-Domain Occlusion: To verify the central thesis claim on "
        "completely unseen surveillance cameras without any test-time occlusion labels, checkpoints/phase6_domain_generalizable.pth "
        "was evaluated across 80 DukeMTMC-reID query images spanning all five RectangleOcclusion severity buckets. "
        "Table 6 and Figure 3 report the exact measured mean reliability weights."
    )

    recs = sweep_data.get("records", [])
    w_rows = [("Severity Bucket", "Global Weight (Rg)", "Local Weight (Rl)", "Fine Weight (Rf)", "Observed Shift")]
    for rec in recs:
        b = rec["bucket"]
        note = "Baseline distribution" if b == "clean" else ("Fine + Local dominant" if b == "50-70%" else "Global attenuating")
        w_rows.append((b, f"{rec['rg']*100:.1f}%", f"{rec['rl']*100:.1f}%", f"{rec['rf']*100:.1f}%", note))
    t_w = doc.add_table(rows=len(w_rows), cols=5)
    for r_i, rv in enumerate(w_rows):
        for c_i, v in enumerate(rv):
            t_w.rows[r_i].cells[c_i].text = v
    _style_table(t_w, col_widths=[1.2, 1.25, 1.25, 1.25, 1.65], center_cols=[0, 1, 2, 3])
    _caption(doc, "Table 6: Measured Mean Predicted Reliability Weights Across Occlusion Buckets (DukeMTMC-reID, N=80 Queries).")

    if os.path.exists("visualizations/real_weights_vs_occlusion.png"):
        doc.add_picture("visualizations/real_weights_vs_occlusion.png", width=Inches(5.6))
        _caption(doc, "Figure 3: Measured Shift in Predicted Reliability Weights [Rg, Rl, Rf] as Synthetic Occlusion Increases (N=80 DukeMTMC Queries).")

    _p(
        doc,
        "As Figure 3 demonstrates, the learned MLP exhibits a clean, monotonic behavioral shift even on an unseen "
        "dataset: Global silhouette reliance falls by 7.0 percentage points (from 28.5% on clean queries down to 21.5% "
        "at 50–70% severe occlusion), while Local stripes increase from 35.2% to 37.9% and Fine grid patches rise from "
        "36.3% to 40.6%. Together, Local and Fine granularities carry 78.5% of the retrieval decision under severe blockage."
    )

    _p(
        doc,
        "3) Qualitative Cross-Domain Retrieval & Live Web Studio Verification: Figure 4 illustrates real Top-5 gallery "
        "retrievals on unseen DukeMTMC-reID queries before and after applying 30–50% synthetic occlusion. On ID #5, all "
        "5/5 retrieved candidates remain correct even when the upper torso is heavily occluded (Rg drops 27% -> 25%, "
        "Rf rises 39% -> 40%). On ID #21, even when the lower legs are obscured, Rank #1 (59.9% similarity) and Rank #4 "
        "correctly match ID #21. On ID #19—which already contains natural vehicle occlusion in the raw dataset—an "
        "orange vehicle distractor (ID #27) ranks #1 while Ranks #2–#5 match ID #19 cleanly, illustrating both the "
        "strength of adaptive gating and the real-world challenge of background-object distractors."
    )

    if os.path.exists("visualizations/real_retrieval_qualitative.png"):
        doc.add_picture("visualizations/real_retrieval_qualitative.png", width=Inches(6.2))
        _caption(doc, "Figure 4: Qualitative Cross-Domain Retrieval on Unseen DukeMTMC-reID (Green Border = Correct Identity Match, Red = Mismatch).")

    _p(
        doc,
        "Furthermore, the deployed FastAPI + PyTorch web application (OmniSight) was verified across 16 distinct "
        "pedestrian queries against a 600-image DukeMTMC-reID gallery pool on CUDA GPU: 14 out of 16 identities matched "
        "at Rank-1 (including PID #46 at 92.9% similarity and PID #5 at 91.4%), and 16 out of 16 matched within Top-10 "
        "at ~80.8 ms latency per query, passing 4/4 automated end-to-end tests (scripts/test_end_to_end.py)."
    )

    _p(
        doc,
        "4) Honest Limitations & Engineering Trade-Offs: Four transparent limitations define the current scope: "
        "(a) Single-Source Camera-Adversarial DG: the Phase-6 discriminator was trained across Market-1501's 6 cameras "
        "(cam_acc = 72.81%), rather than multi-dataset source training; (b) Frozen Backbone in Phases 5–6: freezing MGN "
        "isolated gating gains cleanly within 4 GB VRAM, though joint unfreezing could yield further adaptation; "
        "(c) Branch-Level Gating: predicting 3 branch weights is lightweight and interpretable, whereas per-stripe gating "
        "could mask individual occluded bands; and (d) Full 17,661-gallery DukeMTMC and Market-1501 Phase 1–5 comparative "
        "sweeps remain to be logged in full on GPU."
    )

    # =========================================================================
    # 5. CONCLUSION
    # =========================================================================
    _h1(doc, "5. Conclusion", page_break=True)
    _p(
        doc,
        "In this B.Tech Project-I work, we designed, implemented, and validated an occlusion-aware, multi-granular, "
        "domain-generalizable Person Re-Identification framework that directly fulfills the formulated problem statement. "
        "By combining a high-resolution ResNet-50 backbone (last_stride=1) with Global, Local (4-stripe), and Fine "
        "(4x2 grid) branches, the framework preserves localized discriminative cues when holistic body appearance is "
        "compromised."
    )
    _p(
        doc,
        "Through systematic ablation across Phases 0–6, we resolved reliability-gate collapse using train-time geometric "
        "survival supervision while preserving strictly embeddings-only inference at test time, and integrated an "
        "adversarial Gradient Reversal Layer + Domain Discriminator to suppress camera bias. The resulting model "
        "achieves 91.95% Rank-1 and 79.14% mAP on Market-1501, demonstrates verified monotonic weight adaptation "
        "(Rg: 28.5% -> 21.5%, Rf: 36.3% -> 40.6%) on unseen DukeMTMC-reID queries under severe occlusion, and operates "
        "in real time inside an interactive web studio."
    )
    _p(
        doc,
        "For future work, immediate zero-retraining accuracy boosts include Horizontal Flip Test-Time Augmentation and "
        "k-Reciprocal Re-Ranking, while architectural extensions include multi-source training (combining Market-1501 "
        "and CUHK03), Instance-Batch Normalization (ResNet50-IBN-a) or MixStyle layers, per-stripe spatial reliability "
        "gating, and Vision Transformer (TransReID / CLIP-ReID) backbones for video-based surveillance."
    )

    # =========================================================================
    # 6. REFERENCES
    # =========================================================================
    _h1(doc, "6. References")
    refs = [
        "[1] K. He, X. Zhang, S. Ren, and J. Sun, \"Deep Residual Learning for Image Recognition,\" in Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 770–778, 2016.",
        "[2] A. Hermans, L. Beyer, and B. Leibe, \"In Defense of the Triplet Loss for Person Re-Identification,\" arXiv preprint arXiv:1703.07737, 2017.",
        "[3] L. Zheng, L. Shen, L. Tian, S. Wang, J. Wang, and Q. Tian, \"Scalable Person Re-Identification: A Benchmark,\" in Proc. IEEE Int. Conf. on Computer Vision (ICCV), pp. 1116–1124, 2015.",
        "[4] E. Ristani, F. Solera, R. Zou, R. Cucchiara, and C. Tomasi, \"Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking,\" in Proc. ECCV Workshops, pp. 17–35, 2016.",
        "[5] G. Wang, Y. Yuan, X. Chen, J. Li, and X. Zhou, \"Learning Discriminative Features with Multiple Granularities for Person Re-Identification,\" in Proc. ACM Multimedia (ACM MM), pp. 274–282, 2018.",
        "[6] Y. Ganin and V. Lempitsky, \"Unsupervised Domain Adaptation by Backpropagation,\" in Proc. Int. Conf. on Machine Learning (ICML), pp. 1180–1189, 2015.",
        "[7] Z. Zhong, L. Zheng, D. Cao, and S. Li, \"Re-ranking Person Re-identification with k-Reciprocal Encoding,\" in Proc. CVPR, pp. 1318–1327, 2017.",
        "[8] R. Hou, B. Ma, H. Chang, X. Gu, S. Shan, and X. Chen, \"Feature Completion for Occluded Person Re-Identification,\" IEEE Trans. on Pattern Analysis and Machine Intelligence (TPAMI), 2022.",
        "[9] J. Miao, Y. Wu, P. Liu, Y. Ding, and Y. Yang, \"Pose-Guided Feature Alignment for Occluded Person Re-Identification,\" in Proc. ICCV / TPAMI, 2022.",
        "[10] S. Lin, C.-T. Li, and A. C. Kot, \"Multi-Domain Adversarial Feature Generalization for Person Re-Identification,\" IEEE Trans. on Image Processing (TIP), vol. 30, pp. 1596–1607, 2021.",
        "[11] Z. Liu et al., \"Multi-Model Synergy Perception for Open-World Person Re-Identification,\" 2025.",
        "[12] W. Wang et al., \"FRTANet: Feature Reconstruction and Twofold Attention for Occluded Person Re-Identification,\" 2025.",
        "[13] C. Lyu et al., \"Multi-Branch Feature Alignment Network for Misaligned and Occluded Person Re-Identification,\" 2025.",
        "[14] S. Han et al., \"Enhance Heads in Vision Transformer for Occluded Person Re-Identification (HEFormer),\" 2025.",
        "[15] G. Zhang et al., \"Mask-Aware Hierarchical Aggregation Transformer for Occluded Person Re-Identification (MAHATMA),\" 2025.",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(rf)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.color.rgb = RGBColor(25, 35, 50)

    os.makedirs(os.path.dirname(DOCX_OUT), exist_ok=True)
    doc.save(DOCX_OUT)


def export_pdf_with_word(docx_path, pdf_path):
    ps_script = f"""
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $word.Documents.Open('{docx_path}')
$doc.Fields.Update() | Out-Null
$doc.ExportAsFixedFormat('{pdf_path}', 17)
$doc.Close($false)
$word.Quit()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)


def detect_toc_pages(pdf_path):
    reader = pypdf.PdfReader(pdf_path)
    targets = [
        "CERTIFICATE OF APPROVAL",
        "TABLE OF CONTENTS",
        "Abstract",
        "1. Introduction",
        "1.1 Motivation",
        "1.2 Objective",
        "2. Literature Survey",
        "2.1 Problem Statement",
        "3. Objective and Methodology",
        "3.1 Architectural Objectives",
        "3.2 Proposed Multi-Granular Framework",
        "3.3 Datasets and Evaluation Protocol",
        "3.4 Incremental Implementation (Phases 0–6)",
        "3.5 Loss Formulations & Survival Supervision",
        "4. Simulation Platform and Requirements",
        "4.1 Results and Discussion",
        "5. Conclusion",
        "6. References",
    ]
    found = {}
    for p_idx, page in enumerate(reader.pages, start=1):
        if p_idx <= 3:
            if p_idx == 2:
                found["CERTIFICATE OF APPROVAL"] = 2
            elif p_idx == 3:
                found["TABLE OF CONTENTS"] = 3
            continue
        txt = page.extract_text() or ""
        norm = " ".join(txt.split())
        for t in targets:
            if t not in found and t in norm:
                found[t] = p_idx
    return len(reader.pages), found


if __name__ == "__main__":
    sweep = load_verified_sweep()
    print("[1/3] Building initial DOCX...")
    build_document(sweep, toc_pages=None)
    print("[2/3] Exporting PDF via Microsoft Word to extract exact page numbers...")
    export_pdf_with_word(DOCX_OUT, PDF_OUT)
    total_pages, toc_map = detect_toc_pages(PDF_OUT)
    print(f"      Initial total pages: {total_pages}")
    print("      Detected TOC map:", toc_map)
    print("[3/3] Rebuilding DOCX & PDF with exact calibrated Table of Contents...")
    build_document(sweep, toc_pages=toc_map)
    export_pdf_with_word(DOCX_OUT, PDF_OUT)
    final_pages, _ = detect_toc_pages(PDF_OUT)
    print(f"DONE! Final report -> {DOCX_OUT} and {PDF_OUT} | Exact Total Pages: {final_pages}")
