import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


CORE7_FIGURES = [
    "fig01_cleaning_funnel.png",
    "fig05_wordcloud_overall.png",
    "fig08_sentiment_pie.png",
    "fig10_sentiment_time_trend.png",
    "fig13_topic_distribution_pie.png",
    "fig16_topic_sentiment_heatmap.png",
    "fig17_pain_points_top10.png",
]

AWARD_CN7_FIGURES = [
    "fig05_wordcloud_overall.png",
    "fig07_cooccurrence_network.png",
    "fig08_sentiment_pie.png",
    "fig10_sentiment_time_trend.png",
    "fig13_topic_distribution_pie.png",
    "fig16_topic_sentiment_heatmap.png",
    "fig17_pain_points_top10.png",
]

FIGURE_SETS = {
    "core7": CORE7_FIGURES,
    "award_cn7": AWARD_CN7_FIGURES,
}


def str2bool(value: str) -> bool:
    v = str(value).strip().lower()
    if v in {"1", "true", "yes", "y"}:
        return True
    if v in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def set_style_fonts(style, ascii_font: str, east_asia_font: str) -> None:
    style.font.name = ascii_font
    rfonts = style._element.rPr.rFonts
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:cs"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia_font)


def is_table_separator(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(re.fullmatch(r":?-{3,}:?", c.strip()) for c in cells)


def parse_table_block(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows = []
    idx = start
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        raw = lines[idx].strip().strip("|")
        cells = [c.strip() for c in raw.split("|")]
        rows.append(cells)
        idx += 1
    if len(rows) >= 2 and is_table_separator(rows[1]):
        rows = [rows[0]] + rows[2:]
    return rows, idx


def setup_doc_style(
    doc: Document,
    style_profile: str,
    heading_font_zh: str,
    body_font_zh: str,
) -> None:
    if style_profile != "award_simple":
        raise ValueError("Only style profile 'award_simple' is supported.")

    normal = doc.styles["Normal"]
    set_style_fonts(normal, ascii_font="Times New Roman", east_asia_font=body_font_zh)
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)

    heading1 = doc.styles["Heading 1"]
    set_style_fonts(heading1, ascii_font=heading_font_zh, east_asia_font=heading_font_zh)
    heading1.font.bold = True
    heading1.font.size = Pt(16)
    heading1.paragraph_format.space_before = Pt(10)
    heading1.paragraph_format.space_after = Pt(8)

    heading2 = doc.styles["Heading 2"]
    set_style_fonts(heading2, ascii_font=heading_font_zh, east_asia_font=heading_font_zh)
    heading2.font.bold = True
    heading2.font.size = Pt(14)
    heading2.paragraph_format.space_before = Pt(8)
    heading2.paragraph_format.space_after = Pt(6)

    heading3 = doc.styles["Heading 3"]
    set_style_fonts(heading3, ascii_font=heading_font_zh, east_asia_font=heading_font_zh)
    heading3.font.bold = True
    heading3.font.size = Pt(12)
    heading3.paragraph_format.space_before = Pt(6)
    heading3.paragraph_format.space_after = Pt(4)


def add_markdown_to_doc(
    doc: Document,
    md_path: Path,
    figure_set: str,
    include_wordcloud: bool,
) -> tuple[int, int]:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    base_dir = md_path.parent

    if figure_set not in FIGURE_SETS:
        raise ValueError(f"Unsupported figure_set: {figure_set}")
    allowed_figures = set(FIGURE_SETS[figure_set])
    if not include_wordcloud:
        allowed_figures.discard("fig05_wordcloud_overall.png")

    figure_count = 0
    table_count = 0

    idx = 0
    image_pat = re.compile(r"!\[(.*?)\]\((.*?)\)")
    while idx < len(lines):
        line = lines[idx].rstrip()
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        if stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(), level=1)
            idx += 1
            continue
        if stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=2)
            idx += 1
            continue
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=3)
            idx += 1
            continue

        image_match = image_pat.fullmatch(stripped)
        if image_match:
            alt, rel_path = image_match.groups()
            img_path = (base_dir / rel_path).resolve()
            fig_name = Path(rel_path).name

            # Keep document focused: only include selected figure set.
            if fig_name not in allowed_figures:
                idx += 1
                continue
            if fig_name == "fig05_wordcloud_overall.png" and not include_wordcloud:
                idx += 1
                continue
            if not img_path.exists():
                raise FileNotFoundError(f"Figure not found: {img_path}")

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run()
            run.add_picture(str(img_path), width=Inches(5.9))

            # Add a centered caption line from image alt text.
            cap = doc.add_paragraph(alt)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

            figure_count += 1
            idx += 1
            continue

        if stripped.startswith("|"):
            table_rows, next_idx = parse_table_block(lines, idx)
            if table_rows:
                col_count = max(len(r) for r in table_rows)
                table = doc.add_table(rows=len(table_rows), cols=col_count)
                table.style = "Table Grid"
                table.alignment = WD_TABLE_ALIGNMENT.CENTER

                for r_i, row in enumerate(table_rows):
                    for c_i in range(col_count):
                        value = row[c_i] if c_i < len(row) else ""
                        cell = table.cell(r_i, c_i)
                        cell.text = value
                        if r_i == 0 and cell.paragraphs and cell.paragraphs[0].runs:
                            cell.paragraphs[0].runs[0].bold = True

                table_count += 1
            idx = next_idx
            continue

        numbered = re.match(r"^(\d+)\.\s+(.*)", stripped)
        if numbered:
            doc.add_paragraph(numbered.group(2), style="List Number")
            idx += 1
            continue

        if stripped.startswith("- "):
            doc.add_paragraph(stripped[2:].strip(), style="List Bullet")
            idx += 1
            continue

        p = doc.add_paragraph(stripped)
        # Keep captions/sources/table titles compact; body text uses first-line indent.
        if stripped.startswith("图") or stripped.startswith("表"):
            p.paragraph_format.first_line_indent = Pt(0)
        else:
            p.paragraph_format.first_line_indent = Pt(24)
        idx += 1

    return figure_count, table_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Export full crawler chapter markdown to DOCX.")
    parser.add_argument(
        "--input-md",
        type=str,
        default="project/output/reports/crawler_full_chapter_for_merge.md",
    )
    parser.add_argument(
        "--output-docx",
        type=str,
        default="project/output/reports/crawler_full_chapter_for_merge.docx",
    )
    parser.add_argument("--mode", type=str, default="national_award_core")
    parser.add_argument("--include_wordcloud", type=str2bool, default=True)
    parser.add_argument("--figure_set", type=str, default="core7")
    parser.add_argument("--expected-tables", type=int, default=None)
    parser.add_argument("--style-profile", type=str, default="award_simple")
    parser.add_argument("--heading-font-zh", type=str, default="黑体")
    parser.add_argument("--body-font-zh", type=str, default="宋体")
    args = parser.parse_args()

    if args.mode != "national_award_core":
        raise ValueError("Only mode 'national_award_core' is supported in this exporter.")
    if args.figure_set not in FIGURE_SETS:
        raise ValueError("Only figure_set 'core7' or 'award_cn7' is supported in this exporter.")

    input_md = Path(args.input_md)
    output_docx = Path(args.output_docx)
    if not input_md.exists():
        raise FileNotFoundError(f"Input markdown not found: {input_md}")

    doc = Document()
    setup_doc_style(
        doc=doc,
        style_profile=args.style_profile,
        heading_font_zh=args.heading_font_zh,
        body_font_zh=args.body_font_zh,
    )
    fig_count, table_count = add_markdown_to_doc(
        doc=doc,
        md_path=input_md,
        figure_set=args.figure_set,
        include_wordcloud=args.include_wordcloud,
    )

    expected_figures = len(FIGURE_SETS[args.figure_set])
    if not args.include_wordcloud and "fig05_wordcloud_overall.png" in FIGURE_SETS[args.figure_set]:
        expected_figures -= 1
    if args.expected_tables is not None:
        expected_tables = int(args.expected_tables)
    elif args.figure_set == "award_cn7":
        expected_tables = 4
    else:
        expected_tables = 3
    if fig_count != expected_figures:
        raise RuntimeError(f"Unexpected figure count: {fig_count}, expected {expected_figures}")
    if table_count != expected_tables:
        raise RuntimeError(f"Unexpected table count: {table_count}, expected {expected_tables}")

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_docx))
    print(f"done: {output_docx}")
    print(f"figures={fig_count}, tables={table_count}")


if __name__ == "__main__":
    main()
