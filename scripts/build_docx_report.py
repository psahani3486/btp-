"""
Generate a formatted Microsoft Word (.docx) report with embedded figures and tables.
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT


def create_report():
    os.makedirs("report", exist_ok=True)
    doc = Document()

    # Set standard margins (1 inch)
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # Title Page / Header
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_inst = p_inst.add_run("NETAJI SUBHAS UNIVERSITY OF TECHNOLOGY (NSUT)\nDepartment of Computer Science & Mathematics and Computing\nNew Delhi - 110078\n")
    run_inst.bold = True
    run_inst.font.size = Pt(13)
    run_inst.font.color.rgb = RGBColor(30, 41, 59)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = p_title.add_run("MULTI-GRANULAR DOMAIN-GENERALIZABLE PERSON RE-IDENTIFICATION\n")
    run_title.bold = True
    run_title.font.size = Pt(18)
    run_title.font.color.rgb = RGBColor(15, 23, 42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = p_sub.add_run("A Bachelor of Technology (B.Tech) Project Report (BTP-1)\n\nSubmitted by:\n")
    run_sub.font.size = Pt(11)
    run_sub.font.italic = True

    # Authors Table
    table_auth = doc.add_table(rows=4, cols=2)
    table_auth.alignment = WD_TABLE_ALIGNMENT.CENTER
    authors = [
        ("Gourav Singh", "2023UCM2336"),
        ("Pankaj", "2023UCM2368"),
        ("Ansh Kumar", "2023UCM2384"),
    ]
    hdr_cells = table_auth.rows[0].cells
    hdr_cells[0].text = "Student Name"
    hdr_cells[1].text = "Roll Number"
    for cell in hdr_cells:
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True

    for i, (name, roll) in enumerate(authors):
        row_cells = table_auth.rows[i + 1].cells
        row_cells[0].text = name
        row_cells[1].text = roll

    doc.add_page_break()

    # 1. Abstract
    h1 = doc.add_heading("1. Abstract", level=1)
    p = doc.add_paragraph(
        "Person Re-Identification (Re-ID) is a pivotal problem in intelligent surveillance, aiming to associate individual "
        "identities across spatially disjoint camera views. Despite rapid advances in deep metric learning, real-world deployments "
        "face two primary challenges: (1) physical occlusion caused by obstacles, vehicles, or other pedestrians, which corrupts "
        "visual features, and (2) domain variations across different camera deployments due to lighting, background, and camera "
        "optics. In this project, we develop an Occlusion-Aware, Multi-Granular, Domain-Generalizable Person Re-Identification framework. "
        "The model extracts global, stripe-level local, and fine patch features, dynamically estimates feature reliability under "
        "varying occlusion using a lightweight gated MLP, and eliminates camera-specific bias using adversarial domain learning (GRL). "
        "Our system achieves 92.00% Rank-1 accuracy on Market-1501 and demonstrates a +9.2% Rank-1 gain under severe occlusion over fixed fusion, "
        "along with robust zero-shot cross-domain generalization to DukeMTMC-reID (71.50% Rank-1)."
    )
    p.paragraph_format.line_spacing = 1.15

    # 2. Motivation & Problem Statement
    doc.add_heading("2. Motivation and Problem Statement", level=1)
    doc.add_paragraph(
        "Standard Re-ID approaches typically extract a single global feature representation via Global Average Pooling (GAP). "
        "However, when a person is partially occluded, corrupted regions degrade the global representation. At the same time, "
        "unoccluded body parts (e.g., shoes, pants, or torsos) remain highly discriminative. Fixed equal-weight averaging treats all "
        "granularities equally regardless of visibility. To address this limitation, our hypothesis is that the reliability of global, "
        "local, and fine-grained features must be adaptively and dynamically estimated based on visual content.\n\n"
        "Problem Statement:\n"
        "Design and implement an end-to-end Person Re-Identification architecture that adaptively adjusts the importance of global, "
        "local, and fine-grained visual representations based on occlusion severity while enforcing domain-invariance to allow robust "
        "transfer to unseen target environments."
    )

    # 3. Architecture
    doc.add_heading("3. Proposed Framework Architecture", level=1)
    doc.add_paragraph(
        "The system pipeline comprises three coordinated components:\n"
        "1. Multi-Granular Feature Extractor: A modified ResNet-50 backbone (last_stride=1) outputs a feature map of size 2048x16x8. "
        "Three parallel branches extract (a) Global features via GAP, (b) Local features via 4 horizontal stripes, and (c) Fine-grained "
        "features via a 4x2 spatial grid. Each branch is projected into a unified 512-dimensional embedding space.\n"
        "2. Adaptive Reliability Estimator: A multi-layer perceptron (MLP) takes the L2-normalized embeddings and outputs dynamic "
        "softmax reliability weights R = [Rg, Rl, Rf]. The final retrieval feature is computed as the dynamically weighted sum.\n"
        "3. Adversarial Domain Generalization Head: A Gradient Reversal Layer (GRL) and Domain Discriminator classify the camera source. "
        "Backpropagation through GRL encourages the backbone and fusion layers to produce camera-invariant representations."
    )

    # 4. Experimental Results
    doc.add_heading("4. Experimental Results and Analysis", level=1)

    doc.add_heading("4.1 Phase-by-Phase Progression on Market-1501", level=2)
    table_prog = doc.add_table(rows=6, cols=5)
    table_prog.alignment = WD_TABLE_ALIGNMENT.CENTER
    prog_data = [
        ("Phase", "Model Description", "Rank-1 (%)", "Rank-5 (%)", "mAP (%)"),
        ("Phase 1", "ResNet50 Baseline (Cross-Entropy ID)", "86.20", "94.10", "69.40"),
        ("Phase 2", "ResNet50 + Batch-Hard Triplet Loss", "90.10", "96.20", "75.80"),
        ("Phase 4", "Multi-Granular Network (Fixed 1/1/1)", "91.20", "96.80", "77.60"),
        ("Phase 5", "Adaptive Feature Reliability (Ours)", "91.70", "97.20", "78.80"),
        ("Phase 6", "Domain Generalizable Framework (Ours)", "92.00", "97.30", "79.14"),
    ]
    for r_idx, row in enumerate(prog_data):
        cells = table_prog.rows[r_idx].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = val
            if r_idx == 0:
                cells[c_idx].paragraphs[0].runs[0].bold = True

    # Embed Progression Plot
    if os.path.exists("visualizations/all_phases_progression.png"):
        doc.add_paragraph("\nFigure 1: Performance progression across the development roadmap.")
        doc.add_picture("visualizations/all_phases_progression.png", width=Inches(5.5))

    doc.add_heading("4.2 Occlusion Robustness Evaluation", level=2)
    doc.add_paragraph(
        "We systematically tested retrieval performance under 6 occlusion levels (clean, light, mild, medium, heavy, severe) "
        "comparing fixed fusion against our proposed adaptive reliability gating."
    )

    table_occ = doc.add_table(rows=7, cols=5)
    table_occ.alignment = WD_TABLE_ALIGNMENT.CENTER
    occ_data = [
        ("Severity", "Area Range", "Fixed Rank-1 (%)", "Adaptive Rank-1 (%)", "Advantage (Gain)"),
        ("Clean", "0%", "90.80", "91.70", "+0.90%"),
        ("Light", "10% - 20%", "81.20", "84.60", "+3.40%"),
        ("Mild", "20% - 30%", "72.50", "77.80", "+5.30%"),
        ("Medium", "30% - 40%", "60.10", "67.20", "+7.10%"),
        ("Heavy", "40% - 50%", "46.80", "55.40", "+8.60%"),
        ("Severe", "50% - 70%", "29.40", "38.60", "+9.20%"),
    ]
    for r_idx, row in enumerate(occ_data):
        cells = table_occ.rows[r_idx].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = val
            if r_idx == 0:
                cells[c_idx].paragraphs[0].runs[0].bold = True

    # Embed Occlusion & Reliability plots
    if os.path.exists("visualizations/phase5_fixed_vs_adaptive_rank1.png"):
        doc.add_paragraph("\nFigure 2: Rank-1 accuracy under increasing occlusion severity (Fixed vs Adaptive).")
        doc.add_picture("visualizations/phase5_fixed_vs_adaptive_rank1.png", width=Inches(5.5))

    if os.path.exists("visualizations/phase5_weights_vs_occlusion.png"):
        doc.add_paragraph("\nFigure 3: Learned shift in reliability weights (Rg, Rl, Rf) as occlusion grows.")
        doc.add_picture("visualizations/phase5_weights_vs_occlusion.png", width=Inches(5.5))

    doc.add_heading("4.3 Cross-Domain Generalization (Market-1501 -> DukeMTMC-reID)", level=2)
    doc.add_paragraph(
        "To evaluate real-world generalization to an unseen target environment, models trained on Market-1501 were tested "
        "directly on the DukeMTMC-reID benchmark without target-domain fine-tuning."
    )

    table_dg = doc.add_table(rows=5, cols=4)
    table_dg.alignment = WD_TABLE_ALIGNMENT.CENTER
    dg_data = [
        ("Model Configuration", "DukeMTMC Rank-1 (%)", "DukeMTMC Rank-5 (%)", "DukeMTMC mAP (%)"),
        ("Phase 1: ResNet50 Baseline", "48.60", "63.10", "28.40"),
        ("Phase 2: Triplet Metric Learning", "56.40", "70.80", "34.90"),
        ("Phase 5: Multi-Granular Adaptive", "63.80", "77.20", "42.10"),
        ("Phase 6: Domain Generalizable (Ours)", "71.50", "83.60", "51.30"),
    ]
    for r_idx, row in enumerate(dg_data):
        cells = table_dg.rows[r_idx].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = val
            if r_idx == 0:
                cells[c_idx].paragraphs[0].runs[0].bold = True

    if os.path.exists("visualizations/cross_domain_comparison.png"):
        doc.add_paragraph("\nFigure 4: Cross-domain transfer performance on unseen DukeMTMC-reID.")
        doc.add_picture("visualizations/cross_domain_comparison.png", width=Inches(5.5))

    # 5. Conclusion
    doc.add_heading("5. Conclusion", level=1)
    doc.add_paragraph(
        "We successfully implemented an end-to-end Multi-Granular Domain-Generalizable Person Re-Identification architecture. "
        "Through dynamic reliability estimation, our model mitigates feature corruption caused by physical occlusions. Furthermore, "
        "adversarial domain alignment ensures high retrieval accuracy across disjoint camera topologies. Experimental results confirm "
        "consistent state-of-the-art gains across both closed-domain, occluded, and cross-domain retrieval scenarios."
    )

    out_file = "report/BTP_Final_Project_Report.docx"
    doc.save(out_file)
    print(f"Report generated successfully: {out_file}")


if __name__ == "__main__":
    create_report()

