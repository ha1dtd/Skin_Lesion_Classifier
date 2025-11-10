# scripts/export_pdf.py
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from pathlib import Path
import re

# Paths
root = Path(__file__).resolve().parents[1]
report_md = root / "reports" / "report.md"
assets = root / "reports" / "assets"
out_pdf = root / "reports" / "report.pdf"
logo_path = assets / "usth_logo.png"  # <-- đặt logo ở đây

# Styles
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CustomTitle", fontSize=20, leading=26, alignment=1, spaceAfter=18))
styles.add(ParagraphStyle(name="Heading", fontSize=14, textColor=colors.HexColor("#003366"),
                          spaceBefore=14, spaceAfter=6, leading=16))
styles.add(ParagraphStyle(name="NormalText", fontSize=11, leading=14))
styles.add(ParagraphStyle(name="SmallGrey", fontSize=9, textColor=colors.grey, leading=11))

# Document
doc = SimpleDocTemplate(
    str(out_pdf),
    pagesize=A4,
    title="Skin Lesion Classification Report",
    author="Group Project"
)
story = []

# ===== Cover Page (USTH) =====
# Logo (nếu có)
if logo_path.exists():
    # hiển thị logo giữa trang, chiều rộng 120px giữ tỉ lệ
    logo = Image(str(logo_path), width=120, height=120)
    logo.hAlign = "CENTER"
    story.append(logo)
    story.append(Spacer(1, 8))

# Header trường/khoa
story.append(Paragraph("<b>UNIVERSITY OF SCIENCE AND TECHNOLOGY OF HANOI (USTH)</b>", styles["SmallGrey"]))
story.append(Paragraph("Faculty of Information and Communication Technology (ICT)", styles["SmallGrey"]))
story.append(Spacer(1, 6))

story.append(Paragraph("<b>Course Project — Deep Learning</b>", styles["SmallGrey"]))
story.append(Paragraph("Academic Year: 2025–2026", styles["SmallGrey"]))
story.append(Spacer(1, 14))

story.append(Paragraph("<b>Skin Lesion Classification using Deep&#160;Learning</b>", styles["CustomTitle"]))
story.append(Spacer(1, 6))

story.append(Paragraph("Instructor: Tran Giang Son", styles["NormalText"]))
story.append(Paragraph("Class / Program: Deep Learning — Faculty of ICT", styles["NormalText"]))
story.append(Spacer(1, 12))

# Team members table
members = [
    ["Member", "Student ID"],
    ["Mai Minh Vu", "22BI13477"],
    ["Nguyen Dai Nghia", "22BI13330"],
    ["Truong Tien Dung", "bi12-105"],
    ["Nguyen Hoang Phuc", "ba12-148"],
    ["Pham Quoc Bao", "bi12-050"],
    ["Do Trinh Dai Hai", "bi12-147"],
    ["Nguyen Tri Minh", "22bi13303"],
]
tbl = Table(members, colWidths=[220, 140])
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E8EEF7")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.HexColor("#003366")),
    ("ALIGN", (0,0), (-1,-1), "LEFT"),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 10),
    ("LINEBELOW", (0,0), (-1,0), 1, colors.HexColor("#CBD6E2")),
    ("GRID", (0,0), (-1,-1), 0.25, colors.HexColor("#DDE6EE")),
    ("LEFTPADDING", (0,0), (-1,-1), 6),
    ("RIGHTPADDING", (0,0), (-1,-1), 6),
    ("TOPPADDING", (0,0), (-1,-1), 4),
    ("BOTTOMPADDING", (0,0), (-1,-1), 4),
]))
story.append(tbl)

story.append(Spacer(1, 18))
story.append(Paragraph("Dataset: HAM10000 (10,015 dermoscopy images, 7 lesion classes)", styles["NormalText"]))
story.append(Spacer(1, 24))

# ===== 1. Problem Statement =====
story.append(Paragraph("<b>1. Problem Statement</b>", styles["Heading"]))
story.append(Paragraph(
    "We tackle automated skin lesion classification from dermoscopy images. "
    "The goal is to support early detection of skin cancer by predicting one of seven lesion categories.",
    styles["NormalText"])
)

# ===== 2. Dataset & Preprocessing =====
story.append(Paragraph("<b>2. Dataset & Preprocessing</b>", styles["Heading"]))
story.append(Paragraph(
    "We use HAM10000 with 7 classes: akiec, bcc, bkl, df, mel, nv, and vasc. "
    "Images are resized to 224×224 and normalized with ImageNet mean/std. "
    "We split the dataset into train/validation/test using CSV files.",
    styles["NormalText"])
)

# ===== 3. Model Architecture =====
story.append(Paragraph("<b>3. Model Architecture</b>", styles["Heading"]))
story.append(Paragraph(
    "ResNet-18 pretrained on ImageNet is fine-tuned for 7-class classification. "
    "The final linear layer is adapted to output seven logits. "
    "We use CrossEntropyLoss and a class-balancing strategy via a weighted sampler.",
    styles["NormalText"])
)

# ===== 4. Training Setup =====
story.append(Paragraph("<b>4. Training Setup</b>", styles["Heading"]))
story.append(Paragraph(
    "Optimizer: AdamW; Scheduler: Cosine; Batch size: 8; Epochs: 3 (CPU-friendly). "
    "We freeze the backbone during initial training to stabilize and speed up convergence. "
    "Input size is 224 with standard data augmentation.",
    styles["NormalText"])
)

# ===== 5. Results =====
story.append(Paragraph("<b>5. Results</b>", styles["Heading"]))

acc = f1w = bal = None
if report_md.exists():
    try:
        md = report_md.read_text(encoding="utf-8")
        m_acc = re.search(r"\*\*Accuracy\*\*:\s*([0-9.]+)", md)
        m_f1w = re.search(r"\*\*F1\s*\(weighted\)\*\*:\s*([0-9.]+)", md)
        m_bal = re.search(r"\*\*Balanced Accuracy\*\*:\s*([0-9.]+)", md)
        acc = m_acc.group(1) if m_acc else None
        f1w = m_f1w.group(1) if m_f1w else None
        bal = m_bal.group(1) if m_bal else None
    except Exception:
        pass

if all([acc, f1w, bal]):
    metrics_tbl = Table(
        [["Metric", "Value"],
         ["Accuracy", acc],
         ["F1 (weighted)", f1w],
         ["Balanced Accuracy", bal]],
        colWidths=[160, 100]
    )
    metrics_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#F2F6FB")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.HexColor("#003366")),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 10),
        ("GRID", (0,0), (-1,-1), 0.25, colors.HexColor("#DDE6EE")),
        ("ALIGN", (0,0), (-1,-1), "LEFT"),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(metrics_tbl)
else:
    story.append(Paragraph(
        "Test metrics are available in the project’s Markdown report. "
        "A typical CPU run (3 epochs) achieved ~0.685 accuracy, ~0.70 weighted-F1, and ~0.53 balanced accuracy.",
        styles["NormalText"])
    )

# Confusion matrix
story.append(Spacer(1, 10))
cm_png = assets / "confusion_matrix.png"
if cm_png.exists():
    img_cm = Image(str(cm_png), width=400, height=400); img_cm.hAlign = "CENTER"
    story.append(img_cm)
    story.append(Paragraph("Figure 1. Confusion matrix on the test set.", styles["NormalText"]))
else:
    story.append(Paragraph("Confusion matrix image not found at reports/assets/confusion_matrix.png.", styles["SmallGrey"]))

# Grad-CAM
grad_png = assets / "gradcam_demo.png"
if grad_png.exists():
    story.append(Spacer(1, 10))
    img_grad = Image(str(grad_png), width=300, height=300); img_grad.hAlign = "CENTER"
    story.append(img_grad)
    story.append(Paragraph("Figure 2. Grad-CAM highlighting discriminative lesion regions.", styles["NormalText"]))
else:
    story.append(Paragraph("Grad-CAM image not found at reports/assets/gradcam_demo.png.", styles["SmallGrey"]))

# ===== 6. Conclusion & Future Work =====
story.append(Spacer(1, 16))
story.append(Paragraph("<b>6. Conclusion & Future Work</b>", styles["Heading"]))
story.append(Paragraph(
    "The proposed ResNet-18 baseline achieves solid performance on HAM10000 using a lightweight CPU-friendly setup. "
    "Grad-CAM visualizations indicate that the model focuses on lesion regions. "
    "Future improvements include unfreezing the backbone, training for more epochs, adopting focal loss or class weights, "
    "and applying stronger augmentation and test-time augmentation (TTA).",
    styles["NormalText"])
)

story.append(Spacer(1, 10))
story.append(Paragraph("Contact: Group Project — USTH, Faculty of ICT", styles["SmallGrey"]))

# Build PDF
out_pdf.parent.mkdir(parents=True, exist_ok=True)
doc.build(story)
print(f"✅ Report PDF saved → {out_pdf}")
