from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCX = Path(r"C:/Users/you/Desktop/肖琬睿-初稿(1)-按评语修改.docx")
DEFAULT_OUT = Path(r"C:/Users/you/Desktop/肖琬睿-初稿(1)-第四章结果回填.docx")
EVAL_DIR = ROOT / "outputs" / "evaluation"


METHOD_KEYS = {
    "Noisy": "NOISY",
    "谱减法": "SS",
    "维纳滤波": "WIENER",
    "CRN": "CRN",
    "DCCRN": "DCCRN",
}


def fmt(value: str) -> str:
    try:
        return f"{float(value):.4f}"
    except ValueError:
        return value


def read_metric_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["方法"]: row for row in csv.DictReader(handle)}


def read_complexity_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["模型"]: row for row in csv.DictReader(handle)}


def replace_all(doc: Document, old: str, new: str) -> None:
    for paragraph in doc.paragraphs:
        if old in paragraph.text:
            paragraph.text = paragraph.text.replace(old, new)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    if old in paragraph.text:
                        paragraph.text = paragraph.text.replace(old, new)


def find_paragraph(doc: Document, needle: str):
    for paragraph in doc.paragraphs:
        if needle in paragraph.text:
            return paragraph
    return None


def insert_paragraph_after(paragraph, text: str = ""):
    new_xml = OxmlElement("w:p")
    paragraph._p.addnext(new_xml)
    new_p = paragraph._parent.add_paragraph()
    new_p._p = new_xml
    if text:
        new_p.text = text
    return new_p


def add_picture_after(paragraph, image_path: Path, caption: str) -> None:
    if paragraph is None or not image_path.exists():
        return
    pic_p = insert_paragraph_after(paragraph)
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_p.add_run().add_picture(str(image_path), width=Cm(15.5))
    cap_p = insert_paragraph_after(pic_p, caption)
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap_p.runs:
        run.font.size = Pt(10.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill chapter 4 metric placeholders in the revised thesis docx.")
    parser.add_argument("--docx", type=Path, default=DEFAULT_DOCX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metric_path = args.eval_dir / "tab_4_1_metrics.csv"
    complexity_path = args.eval_dir / "tab_3_1_model_complexity.csv"
    if not metric_path.exists():
        raise FileNotFoundError(f"Missing {metric_path}. Run evaluate.py first.")

    shutil.copy2(args.docx, args.output)
    doc = Document(args.output)

    metric_rows = read_metric_rows(metric_path)
    for method, key in METHOD_KEYS.items():
        if method not in metric_rows:
            continue
        row = metric_rows[method]
        replace_all(doc, f"{{PESQ_{key}}}", fmt(row["PESQ"]))
        replace_all(doc, f"{{STOI_{key}}}", fmt(row["STOI"]))
        replace_all(doc, f"{{SI_SDR_{key}}}", fmt(row["SI-SDR"]))

    if complexity_path.exists():
        complexity_rows = read_complexity_rows(complexity_path)
        for model in ["CRN", "DCCRN"]:
            if model in complexity_rows:
                replace_all(doc, f"{{{model}_PARAMS}}", complexity_rows[model]["参数量"])
                replace_all(doc, f"{{{model}_MACS}}", complexity_rows[model]["近似MACs/2s片段"])

    figure_specs = [
        ("在低 SNR 条件下", "fig_4_1_low_snr_spectrogram.png", "图4-1 低 SNR 样本的语谱图对比"),
        ("在中高 SNR 条件下", "fig_4_2_mid_high_snr_spectrogram.png", "图4-2 中高 SNR 样本的语谱图对比"),
        ("图4-3“CRN 与 DCCRN 增强结果的差异谱图”", "fig_4_3_crn_dccrn_difference.png", "图4-3 CRN 与 DCCRN 增强结果的差异谱图"),
    ]
    for needle, filename, caption in figure_specs:
        add_picture_after(find_paragraph(doc, needle), args.eval_dir / filename, caption)

    doc.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
