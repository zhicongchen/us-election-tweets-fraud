"""Build the submission files for Political Communication from paper_draft.md.

paper_draft.md stays the single source. This script produces, in ../submission/:
    manuscript_anonymized.docx  double-spaced 12-pt Times, 1-inch margins, page numbers;
                                author block removed; tables (each on its own page) and a
                                list of figure captions after the references
    title_page.docx             title, author details, word count, statements
    figures/Figure_<n>.png      one file per figure (300 dpi originals)
    word_count.txt              the count reported on the title page

The journal's limit is 8,000 words including the abstract, tables, references, and
captions; the script reports that total. Requires pandoc and python-docx.

Run from the project root:
    python analysis/build_submission.py
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

CODES_DIR = Path(__file__).resolve().parent
ROOT = CODES_DIR.parent
SOURCE = ROOT / "paper_draft.md"
OUT = ROOT / "submission"
PAGE_BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'

# Fill these in before submitting (kept out of the anonymized manuscript).
AUTHOR = {
    "name": "Zhicong Chen",
    "affiliation": "Department of Communications and New Media, National University of Singapore",
    "email": "[corresponding author email]",
    "orcid": "[ORCID]",
}


def words(text):
    return len(re.findall(r"\b[\w'’%.-]+\b", text))


def split_source(text):
    """Return (title, body, tables, figures) from the markdown source."""
    text = re.sub(r"<!--\s*Author block.*?-->\s*", "", text, flags=re.S)
    title = re.search(r"^# (.+)$", text, flags=re.M).group(1).strip()
    body = text[text.index("## Abstract"):]
    tables, figures = [], []

    def grab(match):
        block = match.group(1).strip()
        if block.startswith("![") or "![" in block:
            m = re.search(r"!\[(.*?)\]\((.*?)\)", block, flags=re.S)
            figures.append((m.group(1).strip(), m.group(2).strip()))
        elif block.startswith("**Table"):
            tables.append(block)
        else:
            return match.group(0)
        return ""

    body = re.sub(r"<!--\s*(.*?)\s*-->", grab, body, flags=re.S)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return title, body, tables, figures


def ai_statement(text):
    """The manuscript's generative-AI statement, so the title page repeats it verbatim."""
    return re.search(r"^\*\*Use of generative AI\.\*\* (.+)$", text, flags=re.M).group(1).strip()


def reference_docx(path):
    """pandoc's default reference document restyled to the journal's format."""
    subprocess.run(["pandoc", "-o", str(path), "--print-default-data-file", "reference.docx"], check=True)
    doc = docx.Document(str(path))
    for style in doc.styles:
        if style.type != 1:
            continue
        font = style.font
        font.name = "Times New Roman"
        font.size = Pt(12)
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(attr), "Times New Roman")
        for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if fonts.get(qn(theme_attr)) is not None:
                del fonts.attrib[qn(theme_attr)]
        if style.name.startswith("Heading") or style.name == "Title":
            font.bold = True
            font.italic = False
            font.color.rgb = None
        paragraph = style.paragraph_format
        paragraph.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        paragraph.space_after = Pt(0)
    for section in doc.sections:
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Inches(1))
        add_page_number(section)
    doc.save(str(path))


def add_page_number(section):
    paragraph = section.footer.paragraphs[0] if section.footer.paragraphs else section.footer.add_paragraph()
    paragraph.alignment = 1
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)


def pandoc(markdown, target, reference):
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as handle:
        handle.write(markdown)
        source = handle.name
    subprocess.run(["pandoc", source, "-f", "markdown", "-o", str(target), "--reference-doc", str(reference)], check=True)
    Path(source).unlink()


def main():
    text = SOURCE.read_text(encoding="utf-8")
    title, body, tables, figures = split_source(text)
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    main_text = body.split("## References")[0]
    references = body.split("## References")[1].split("## Appendices")[0]
    figures.sort(key=lambda item: int(re.match(r"Figure (\d+)", item[0]).group(1)))
    figure_prefix = re.compile(r"^Figure (\d+)\.\s*")
    captions = [f"**Figure {figure_prefix.match(cap).group(1)}.** " + figure_prefix.sub("", cap) for cap, _ in figures]
    count = words(main_text) + words(references) + sum(words(t) for t in tables) + sum(words(c) for c in captions)

    manuscript = [f"# {title}", "", body.rstrip(), ""]
    if tables:
        manuscript += [PAGE_BREAK, "", "## Tables", ""]
        for i, table in enumerate(tables):
            if i:
                manuscript += [PAGE_BREAK, ""]
            manuscript += [table, ""]
    if captions:
        manuscript += [PAGE_BREAK, "", "## Figure Captions", ""] + [c + "\n" for c in captions]

    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "reference.docx"
        reference_docx(reference)
        pandoc("\n".join(manuscript), OUT / "manuscript_anonymized.docx", reference)
        title_page = "\n".join([
            f"# {title}", "",
            f"{AUTHOR['name']}  ", f"{AUTHOR['affiliation']}  ", f"Email: {AUTHOR['email']}  ", f"ORCID: {AUTHOR['orcid']}", "",
            f"**Word count:** {count:,} (abstract, main text, tables, figure captions, and references).", "",
            "**Corresponding author:** " + AUTHOR["name"], "",
            "**Disclosure statement:** The author reports no conflict of interest.", "",
            "**Funding:** No funding was received.", "",
            "**Use of generative AI:** " + ai_statement(text), "",
            "**Acknowledgments:** [Optional.]", "",
        ])
        pandoc(title_page, OUT / "title_page.docx", reference)

    for caption, path in figures:
        number = re.match(r"Figure (\d+)", caption).group(1)
        shutil.copyfile(ROOT / path, OUT / "figures" / f"Figure_{number}{Path(path).suffix}")
    (OUT / "word_count.txt").write_text(f"{count}\n", encoding="utf-8")
    print(f"wrote {OUT} | words (journal definition): {count:,} of 8,000 | tables: {len(tables)} | figures: {len(figures)}")


if __name__ == "__main__":
    main()
