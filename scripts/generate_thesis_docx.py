from pathlib import Path
import re

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Mm, Pt


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(r"C:\Users\you\Desktop\毕业论文撰写格式模板-2025版.docx")
OUTPUT = ROOT / "docs" / "基于深度学习的音频信号增强算法研究-按模板格式-终稿整理版.docx"

FRONT_MATTER = ROOT / "docs" / "front_matter_draft.md"
CHAPTER1 = ROOT / "docs" / "chapter1_introduction_draft.md"
CHAPTER2 = ROOT / "docs" / "chapter2_related_theory.md"
CHAPTER3 = ROOT / "docs" / "chapter3_model_design_and_implementation.md"
CHAPTER4 = ROOT / "docs" / "chapter4_experiment_and_results.md"
CONCLUSION = ROOT / "docs" / "conclusion_and_prospect.md"
REFERENCES = ROOT / "docs" / "references_draft.md"
ACKNOWLEDGEMENTS = ROOT / "docs" / "acknowledgements_draft.md"
APPENDIX_A = ROOT / "docs" / "appendix_a_draft.md"
APPENDIX_B = ROOT / "docs" / "appendix_b_draft.md"


def set_run_font(run, font_name, east_asia=None, size=12, bold=False):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia or font_name)
    run.font.size = Pt(size)
    run.bold = bold


def set_page_layout(doc: Document):
    if TEMPLATE.exists():
        tpl = Document(TEMPLATE)
        src = tpl.sections[0]
        for section in doc.sections:
            section.top_margin = src.top_margin
            section.bottom_margin = src.bottom_margin
            section.left_margin = src.left_margin
            section.right_margin = src.right_margin
            section.header_distance = src.header_distance
            section.footer_distance = src.footer_distance
            section.page_width = src.page_width
            section.page_height = src.page_height
    else:
        for section in doc.sections:
            section.top_margin = Mm(23)
            section.bottom_margin = Mm(22)
            section.left_margin = Mm(19)
            section.right_margin = Mm(19)


def add_text_paragraph(
    doc: Document,
    text: str,
    font_name="宋体",
    east_asia="宋体",
    size=12,
    bold=False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    line_spacing=1.4,
    first_line_indent_pt=24,
    space_before=0,
    space_after=0,
):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    if first_line_indent_pt:
        p.paragraph_format.first_line_indent = Pt(first_line_indent_pt)
    run = p.add_run(text.strip())
    set_run_font(run, font_name, east_asia, size, bold)
    return p


def add_center_title(doc: Document, text: str, size=16, font_name="黑体", east_asia="黑体"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(text.strip())
    set_run_font(run, font_name, east_asia, size, True)
    return p


def add_chapter_heading(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text.strip())
    set_run_font(run, "黑体", "黑体", 15, True)  # 小三号
    return p


def add_section_heading(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(text.strip())
    set_run_font(run, "黑体", "黑体", 14, True)  # 四号
    return p


def add_subsection_heading(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(text.strip())
    set_run_font(run, "黑体", "黑体", 12, False)  # 小四号
    return p


def parse_front_matter(path: Path):
    data = {}
    current = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("## "):
            current = line[3:].strip()
            data[current] = []
            continue
        if current is not None:
            data[current].append(line)

    def join_paragraphs(lines):
        paras = []
        buf = []
        for line in lines:
            if not line.strip():
                if buf:
                    paras.append("".join(buf).strip())
                    buf = []
            else:
                buf.append(line.strip())
        if buf:
            paras.append("".join(buf).strip())
        return paras

    return {
        "cn_abstract": join_paragraphs(data.get("中文摘要", [])),
        "cn_keywords": " ".join(data.get("中文关键词", [])).strip(),
        "en_abstract": join_paragraphs(data.get("English Abstract", [])),
        "en_keywords": " ".join(data.get("Keywords", [])).strip(),
    }


def add_cover(doc: Document):
    add_text_paragraph(doc, "分类号：                                            密    级：", first_line_indent_pt=0)
    add_text_paragraph(doc, "学校代号：    10538                                   学    号：", first_line_indent_pt=0)
    for _ in range(4):
        doc.add_paragraph()
    add_center_title(doc, "本科毕业（学士学位）论文", size=16, font_name="黑体", east_asia="黑体")
    for _ in range(2):
        doc.add_paragraph()
    add_center_title(doc, "基于深度学习的音频信号增强算法研究", size=18, font_name="宋体", east_asia="宋体")
    for _ in range(4):
        doc.add_paragraph()
    fields = [
        "学生姓名：",
        "指导教师：",
        "培养学院：",
        "年级专业：",
        "提交日期：",
    ]
    for field in fields:
        add_text_paragraph(doc, field, first_line_indent_pt=0, align=WD_ALIGN_PARAGRAPH.LEFT)


def add_declaration_pages(doc: Document):
    doc.add_page_break()
    add_center_title(doc, "原创性声明", size=16, font_name="黑体", east_asia="黑体")
    doc.add_paragraph()
    add_text_paragraph(
        doc,
        "本人郑重声明：所呈交的本科毕业论文是在指导教师指导下独立完成的研究成果。除文中已经注明引用的内容外，本论文不包含任何他人已经发表或撰写过的研究成果。对本文的研究做出重要贡献的个人和集体，均已在文中以明确方式标明。本人完全意识到本声明的法律后果由本人承担。",
        font_name="宋体",
        east_asia="宋体",
        size=12,
        line_spacing=1.4,
    )
    doc.add_paragraph()
    add_text_paragraph(doc, "学生签名：", first_line_indent_pt=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    add_text_paragraph(doc, "日期：", first_line_indent_pt=0, align=WD_ALIGN_PARAGRAPH.RIGHT)

    doc.add_page_break()
    add_center_title(doc, "关于毕业论文使用授权的说明", size=16, font_name="黑体", east_asia="黑体")
    doc.add_paragraph()
    add_text_paragraph(
        doc,
        "本人完全了解学校关于保存、使用毕业论文的相关规定，同意学校保留并向有关部门或机构送交论文的复印件和电子版，允许论文被查阅和借阅。本人授权学校可以将本论文的全部或部分内容编入有关数据库进行检索，可以采用影印、缩印或扫描等复制手段保存和汇编本论文。",
        font_name="宋体",
        east_asia="宋体",
        size=12,
        line_spacing=1.4,
    )
    doc.add_paragraph()
    add_text_paragraph(doc, "学生签名：", first_line_indent_pt=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    add_text_paragraph(doc, "指导教师签名：", first_line_indent_pt=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    add_text_paragraph(doc, "日期：", first_line_indent_pt=0, align=WD_ALIGN_PARAGRAPH.RIGHT)


def add_abstract_pages(doc: Document, front):
    doc.add_page_break()
    add_center_title(doc, "基于深度学习的音频信号增强算法研究", size=16, font_name="黑体", east_asia="黑体")
    add_center_title(doc, "摘  要", size=16, font_name="黑体", east_asia="黑体")
    doc.add_paragraph()
    for para in front["cn_abstract"]:
        add_text_paragraph(doc, para, font_name="宋体", east_asia="宋体", size=12, line_spacing=1.4)
    doc.add_paragraph()
    p = doc.add_paragraph()
    run1 = p.add_run("关键词：")
    set_run_font(run1, "黑体", "黑体", 14, True)
    run2 = p.add_run(front["cn_keywords"].replace("；", "; "))
    set_run_font(run2, "宋体", "宋体", 12, False)
    p.paragraph_format.line_spacing = 1.4

    doc.add_page_break()
    add_center_title(doc, "Research on Audio Signal Enhancement Algorithms Based on Deep Learning", size=16, font_name="Times New Roman", east_asia="Times New Roman")
    add_center_title(doc, "Abstract", size=16, font_name="Times New Roman", east_asia="Times New Roman")
    doc.add_paragraph()
    for para in front["en_abstract"]:
        add_text_paragraph(
            doc,
            para,
            font_name="Times New Roman",
            east_asia="Times New Roman",
            size=12,
            line_spacing=1.4,
            first_line_indent_pt=0,
        )
    doc.add_paragraph()
    p = doc.add_paragraph()
    run1 = p.add_run("Keywords: ")
    set_run_font(run1, "Times New Roman", "Times New Roman", 14, True)
    run2 = p.add_run(front["en_keywords"])
    set_run_font(run2, "Times New Roman", "Times New Roman", 12, False)
    p.paragraph_format.line_spacing = 1.4


def add_toc_placeholder(doc: Document):
    doc.add_page_break()
    add_center_title(doc, "目   录", size=15, font_name="黑体", east_asia="黑体")
    doc.add_paragraph()
    toc_lines = [
        "第1章 绪论………………………………………………………………………… 1",
        "第2章 相关理论与关键技术……………………………………………………… 4",
        "第3章 CRN与DCCRN语音增强模型设计与实现………………………………… 9",
        "第4章 实验设计与结果分析……………………………………………………… 15",
        "结论与展望……………………………………………………………………… 20",
        "参考文献………………………………………………………………………… 22",
        "致谢……………………………………………………………………………… 24",
        "附录A 代码框架与运行说明…………………………………………………… 25",
        "附录B 结果回填与终稿核对说明……………………………………………… 27",
    ]
    for line in toc_lines:
        add_text_paragraph(doc, line, first_line_indent_pt=0, line_spacing=18 / 12)


def add_markdown_body(doc: Document, path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    paragraph_buffer = []
    math_buffer = []
    in_math = False

    def flush_paragraph():
        nonlocal paragraph_buffer
        if paragraph_buffer:
            text = "".join(x.strip() for x in paragraph_buffer).strip()
            if text:
                add_text_paragraph(doc, text, font_name="宋体", east_asia="宋体", size=12, line_spacing=1.4)
            paragraph_buffer = []

    def flush_math():
        nonlocal math_buffer
        if math_buffer:
            text = " ".join(x.strip() for x in math_buffer).strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.4
            run = p.add_run(text)
            set_run_font(run, "Times New Roman", "Times New Roman", 12, False)
            math_buffer = []

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("# "):
            flush_paragraph()
            flush_math()
            add_chapter_heading(doc, line[2:].strip().replace("初稿", ""))
            continue
        if line.startswith("## "):
            flush_paragraph()
            flush_math()
            add_section_heading(doc, line[3:].strip())
            continue
        if line.startswith("### "):
            flush_paragraph()
            flush_math()
            add_subsection_heading(doc, line[4:].strip())
            continue
        if line.strip() == "$$":
            flush_paragraph()
            if in_math:
                flush_math()
                in_math = False
            else:
                in_math = True
            continue
        if in_math:
            if line.strip():
                math_buffer.append(line)
            continue
        if not line.strip():
            flush_paragraph()
            continue
        paragraph_buffer.append(line)

    flush_paragraph()
    flush_math()


def build_doc():
    doc = Document()
    set_page_layout(doc)

    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)

    front = parse_front_matter(FRONT_MATTER)

    add_cover(doc)
    add_declaration_pages(doc)
    add_abstract_pages(doc, front)
    add_toc_placeholder(doc)
    doc.add_page_break()
    add_markdown_body(doc, CHAPTER1)
    doc.add_page_break()
    add_markdown_body(doc, CHAPTER2)
    doc.add_page_break()
    add_markdown_body(doc, CHAPTER3)
    doc.add_page_break()
    add_markdown_body(doc, CHAPTER4)
    doc.add_page_break()
    add_markdown_body(doc, CONCLUSION)
    doc.add_page_break()
    add_markdown_body(doc, REFERENCES)
    doc.add_page_break()
    add_markdown_body(doc, ACKNOWLEDGEMENTS)
    doc.add_page_break()
    add_markdown_body(doc, APPENDIX_A)
    doc.add_page_break()
    add_markdown_body(doc, APPENDIX_B)
    return doc


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    build_doc().save(OUTPUT)
    print(OUTPUT)
