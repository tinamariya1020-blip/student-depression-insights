"""
build_ppt.py
============
Creates Project_Presentation.pptx in the current working directory.

Run:  python build_ppt.py

Requirements: python-pptx>=1.0  (add to requirements.txt)
"""

from __future__ import annotations

import os
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt, Emu
from pptx.util import Cm
from PIL import Image

# ---------------------------------------------------------------------------
# Constants / Theme
# ---------------------------------------------------------------------------
SLIDE_WIDTH = Inches(13.333)   # 16:9
SLIDE_HEIGHT = Inches(7.5)

# Theme colours
DARK_BLUE = RGBColor(0x1A, 0x37, 0x6C)   # title bar
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT    = RGBColor(0x1F, 0x97, 0xD4)   # accent blue
TEXT_DARK = RGBColor(0x1A, 0x1A, 0x2E)
GRAY_BOX  = RGBColor(0xF0, 0xF4, 0xFA)
BORDER_GRAY = RGBColor(0xAA, 0xAA, 0xAA)
PLACEHOLDER_FILL = RGBColor(0xF8, 0xF8, 0xF8)

TITLE_FONT_SIZE  = Pt(32)
BODY_FONT_SIZE   = Pt(20)
SMALL_FONT_SIZE  = Pt(16)
CAPTION_FONT_SIZE = Pt(14)

# ---------------------------------------------------------------------------
# Screenshot catalogue (all expected screenshots)
# ---------------------------------------------------------------------------
SCREENSHOT_DIR = Path("screenshots")

SCREENSHOT_FILES = {
    "bob_plan":        SCREENSHOT_DIR / "bob_plan.png",
    "bob_code":        SCREENSHOT_DIR / "bob_code.png",
    "bob_debug":       SCREENSHOT_DIR / "bob_debug.png",
    "bob_cleaning":    SCREENSHOT_DIR / "bob_cleaning.png",
    "bob_implement":   SCREENSHOT_DIR / "bob_implement.png",
    "output_overview": SCREENSHOT_DIR / "output_overview.png",
    "output_risk":     SCREENSHOT_DIR / "output_risk.png",
    "output_insights": SCREENSHOT_DIR / "output_insights.png",
}

inserted: list[str] = []
placeholders: list[str] = []


# ---------------------------------------------------------------------------
# Helper: add a solid rectangle shape
# ---------------------------------------------------------------------------
def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=1.0):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE = 1
        left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


# ---------------------------------------------------------------------------
# Helper: add a text box
# ---------------------------------------------------------------------------
def add_textbox(slide, text, left, top, width, height,
                font_size=BODY_FONT_SIZE, bold=False, color=TEXT_DARK,
                align=PP_ALIGN.LEFT, italic=False):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = font_size
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txBox


# ---------------------------------------------------------------------------
# Helper: title bar across top of slide
# ---------------------------------------------------------------------------
def add_title_bar(slide, title_text: str, subtitle_text: str = ""):
    """Dark-blue bar at the top with white title text."""
    bar_height = Inches(1.25)
    bar = add_rect(slide, 0, 0, SLIDE_WIDTH, bar_height, DARK_BLUE)

    # Title text inside bar
    txBox = slide.shapes.add_textbox(Inches(0.3), Inches(0.1), Inches(12.5), Inches(0.9))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = title_text
    run.font.size = TITLE_FONT_SIZE
    run.font.bold = True
    run.font.color.rgb = WHITE

    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        r2 = p2.add_run()
        r2.text = subtitle_text
        r2.font.size = Pt(16)
        r2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xFF)


# ---------------------------------------------------------------------------
# Helper: slide number at bottom-right
# ---------------------------------------------------------------------------
def add_slide_number(slide, number: int, total: int):
    add_textbox(
        slide,
        f"{number} / {total}",
        left=Inches(12.0), top=Inches(7.1),
        width=Inches(1.2), height=Inches(0.35),
        font_size=Pt(11), color=RGBColor(0x88, 0x88, 0x88),
        align=PP_ALIGN.RIGHT,
    )


# ---------------------------------------------------------------------------
# Helper: bullet list
# ---------------------------------------------------------------------------
def add_bullets(slide, bullets: list[str], left, top, width, height,
                font_size=BODY_FONT_SIZE):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(4)
        p.space_after = Pt(4)
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = font_size
        run.font.color.rgb = TEXT_DARK


# ---------------------------------------------------------------------------
# Helper: insert screenshot or draw placeholder rectangle
# ---------------------------------------------------------------------------
def insert_image_or_placeholder(slide, key: str,
                                 left, top, width, height):
    path = SCREENSHOT_FILES.get(key)
    if path and path.exists():
        # Fit image inside the box preserving aspect ratio
        try:
            with Image.open(path) as im:
                iw, ih = im.size
            ar = iw / ih
            box_ar = width / height
            if ar > box_ar:
                fit_w = width
                fit_h = Emu(width / ar)
            else:
                fit_h = height
                fit_w = Emu(height * ar)
            # Centre inside the box
            x_off = left + (width - fit_w) // 2
            y_off = top + (height - fit_h) // 2
            slide.shapes.add_picture(str(path), x_off, y_off, fit_w, fit_h)
            inserted.append(str(path))
        except Exception as e:
            _draw_placeholder(slide, key, left, top, width, height, note=str(e))
    else:
        fname = path.name if path else key
        _draw_placeholder(slide, key, left, top, width, height)
        placeholders.append(fname)


def _draw_placeholder(slide, key: str, left, top, width, height, note=""):
    # Dashed gray rectangle
    shape = slide.shapes.add_shape(1, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = PLACEHOLDER_FILL
    shape.line.color.rgb = BORDER_GRAY
    shape.line.width = Pt(1.5)
    shape.line.dash_style = 4   # DASH

    fname = SCREENSHOT_FILES[key].name if key in SCREENSHOT_FILES else key
    label = f"Insert screenshot: {fname}"
    if note:
        label += f"\n({note})"
    txBox = slide.shapes.add_textbox(
        left + Inches(0.1), top + height // 2 - Inches(0.3),
        width - Inches(0.2), Inches(0.6)
    )
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = label
    run.font.size = Pt(13)
    run.font.italic = True
    run.font.color.rgb = BORDER_GRAY


# ---------------------------------------------------------------------------
# Helper: coloured info-box
# ---------------------------------------------------------------------------
def add_info_box(slide, text: str, left, top, width, height,
                 bg=GRAY_BOX, font_size=Pt(18)):
    box = add_rect(slide, left, top, width, height, bg, ACCENT, border_pt=1.5)
    txBox = slide.shapes.add_textbox(
        left + Inches(0.12), top + Inches(0.08),
        width - Inches(0.25), height - Inches(0.15)
    )
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = text
    run.font.size = font_size
    run.font.color.rgb = TEXT_DARK


# ===========================================================================
# Slide builders
# ===========================================================================

def slide_01_title(prs):
    """Title slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # Full background dark blue
    bg = add_rect(slide, 0, 0, SLIDE_WIDTH, SLIDE_HEIGHT, DARK_BLUE)

    # Accent strip
    add_rect(slide, 0, Inches(5.6), SLIDE_WIDTH, Inches(0.08), ACCENT)

    # Main title
    txBox = slide.shapes.add_textbox(Inches(0.8), Inches(1.2), Inches(11.6), Inches(1.6))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "Student Depression Insights"
    run.font.size = Pt(44)
    run.font.bold = True
    run.font.color.rgb = WHITE

    # Subtitle
    txBox2 = slide.shapes.add_textbox(Inches(0.8), Inches(2.9), Inches(11.6), Inches(0.6))
    tf2 = txBox2.text_frame
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = "Statistical Analysis and Interactive Dashboard"
    r2.font.size = Pt(22)
    r2.font.italic = True
    r2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xFF)

    # Divider line
    add_rect(slide, Inches(3.5), Inches(3.65), Inches(6.3), Inches(0.04), ACCENT)

    # Student info block
    info_lines = [
        "Student Name: [YOUR NAME]",
        "Registered Email ID: [YOUR EMAIL]",
        "College Name: [YOUR COLLEGE]",
    ]
    txBox3 = slide.shapes.add_textbox(Inches(0.8), Inches(3.9), Inches(11.6), Inches(1.5))
    tf3 = txBox3.text_frame
    tf3.word_wrap = True
    for i, line in enumerate(info_lines):
        p3 = tf3.paragraphs[0] if i == 0 else tf3.add_paragraph()
        p3.alignment = PP_ALIGN.CENTER
        p3.space_before = Pt(6)
        r3 = p3.add_run()
        r3.text = line
        r3.font.size = Pt(20)
        r3.font.color.rgb = RGBColor(0xE8, 0xF0, 0xFF)

    # Slide number
    add_slide_number(slide, 1, TOTAL_SLIDES)


def slide_02_description(prs):
    """Project Title and Description."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "Project Title and Description")

    desc = (
        "This project analyses a dataset of 4,997 students to identify academic, "
        "lifestyle, and background factors associated with depression. "
        "Statistical techniques — including Mann-Whitney U tests, chi-square tests, "
        "and logistic regression — are applied to quantify each factor's association "
        "with the Depression outcome. "
        "An interactive Streamlit dashboard presents the findings through filterable "
        "charts and a personalised risk-score calculator."
    )
    add_textbox(slide, desc,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(12.5), height=Inches(1.5),
                font_size=Pt(18), color=TEXT_DARK)

    # Problem statement box
    ps_text = (
        "Problem Statement: Understand which academic, lifestyle, and background "
        "factors are linked to student depression and present the findings in "
        "an interactive dashboard."
    )
    add_info_box(slide, ps_text,
                 left=Inches(0.4), top=Inches(3.0),
                 width=Inches(12.5), height=Inches(1.1),
                 font_size=Pt(18))

    # Disclaimer
    add_textbox(slide,
                "⚠  Three social media columns (Social Media Hours Per Day, "
                "Content Watched, Social Activity Level) are simulated and are "
                "not real findings.",
                left=Inches(0.4), top=Inches(4.3),
                width=Inches(12.5), height=Inches(0.7),
                font_size=Pt(16), italic=True,
                color=RGBColor(0x99, 0x44, 0x00))

    add_slide_number(slide, 2, TOTAL_SLIDES)


def slide_03_planning(prs):
    """IBM Bob: Planning and Setup."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "IBM Bob Development", "Phase 1 · Planning and Setup")

    bullets = [
        "Wrote plan.md with a step-by-step modelling roadmap",
        "Wrote AGENTS.md with coding rules, data rules, and evaluation criteria",
        "Created requirements.txt listing all project dependencies",
        "Set up the Python virtual environment and installed packages",
        "Used Bob Plan mode to design the analysis pipeline",
    ]
    add_bullets(slide, bullets,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(6.6), height=Inches(3.0),
                font_size=Pt(19))

    insert_image_or_placeholder(slide, "bob_plan",
                                 left=Inches(7.2), top=Inches(1.35),
                                 width=Inches(5.9), height=Inches(5.6))

    add_slide_number(slide, 3, TOTAL_SLIDES)


def slide_04_code(prs):
    """IBM Bob: Code Development."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "IBM Bob Development", "Phase 2 · Code Development")

    bullets = [
        "Bob Agent mode generated analysis.py end-to-end",
        "Descriptive statistics: means, medians, std dev per group",
        "Hypothesis tests: Mann-Whitney U, chi-square with BH correction",
        "Correlation matrices: Pearson and Spearman",
        "All charts saved at 300 dpi to reports/figures/",
    ]
    add_bullets(slide, bullets,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(6.6), height=Inches(3.0),
                font_size=Pt(19))

    insert_image_or_placeholder(slide, "bob_code",
                                 left=Inches(7.2), top=Inches(1.35),
                                 width=Inches(5.9), height=Inches(5.6))

    add_slide_number(slide, 4, TOTAL_SLIDES)


def slide_05_debug(prs):
    """IBM Bob: Debugging."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "IBM Bob Development", "Phase 3 · Debugging")

    bullets = [
        "Fixed Streamlit server hanging the Bob task (background=True flag)",
        "Fixed the wrong CSV file being read (modified vs cleaned)",
        "Corrected statistical claims that did not match the actual data",
        "Resolved import errors and missing-column exceptions",
        "Iterated with Bob Agent mode until all tests passed cleanly",
    ]
    add_bullets(slide, bullets,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(6.6), height=Inches(3.0),
                font_size=Pt(19))

    insert_image_or_placeholder(slide, "bob_debug",
                                 left=Inches(7.2), top=Inches(1.35),
                                 width=Inches(5.9), height=Inches(5.6))

    add_slide_number(slide, 5, TOTAL_SLIDES)


def slide_06_cleaning(prs):
    """IBM Bob: Data Cleaning and Corrections."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "IBM Bob Development", "Phase 4 · Data Cleaning and Corrections")

    bullets = [
        "Removed rows where CGPA = 0 or rating columns = 0 (3 rows dropped)",
        "Fixed City column typos and stray-quote artefacts",
        "Corrected report: sleep is a weak factor (rank-biserial r = -0.077)",
        "Corrected report: family history only slightly raises risk (61.3% vs 55.9%)",
        "Corrected report: age 31+ has the LOWEST depression rate (41.8%)",
    ]
    add_bullets(slide, bullets,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(6.6), height=Inches(3.0),
                font_size=Pt(18))

    insert_image_or_placeholder(slide, "bob_cleaning",
                                 left=Inches(7.2), top=Inches(1.35),
                                 width=Inches(5.9), height=Inches(5.6))

    add_slide_number(slide, 6, TOTAL_SLIDES)


def slide_07_implementation(prs):
    """IBM Bob: Implementation."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "IBM Bob Development", "Phase 5 · Implementation")

    bullets = [
        "Built dashboard.py with 5 tabs and sidebar filters",
        "Tab 1: Overview — class balance & dataset summary",
        "Tab 2–3: Risk factors — ordinal heat maps and violin plots",
        "Tab 4: Insights — top findings with Plotly bar charts",
        "Tab 5: Risk Calculator — personalised score from user inputs",
    ]
    add_bullets(slide, bullets,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(6.6), height=Inches(3.0),
                font_size=Pt(19))

    insert_image_or_placeholder(slide, "bob_implement",
                                 left=Inches(7.2), top=Inches(1.35),
                                 width=Inches(5.9), height=Inches(5.6))

    add_slide_number(slide, 7, TOTAL_SLIDES)


def slide_08_dashboard(prs):
    """Project Outcome: Dashboard."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "Project Outcome", "Interactive Dashboard")

    # Two screenshots side by side
    img_top = Inches(1.4)
    img_h   = Inches(5.0)
    img_w   = Inches(6.1)

    insert_image_or_placeholder(slide, "output_overview",
                                 left=Inches(0.3), top=img_top,
                                 width=img_w, height=img_h)
    # caption
    add_textbox(slide, "Overview tab — class balance and dataset summary",
                left=Inches(0.3), top=Inches(6.5),
                width=img_w, height=Inches(0.5),
                font_size=CAPTION_FONT_SIZE, italic=True,
                color=RGBColor(0x55, 0x55, 0x55), align=PP_ALIGN.CENTER)

    insert_image_or_placeholder(slide, "output_risk",
                                 left=Inches(6.9), top=img_top,
                                 width=img_w, height=img_h)
    add_textbox(slide, "Risk Calculator tab — personalised depression risk score",
                left=Inches(6.9), top=Inches(6.5),
                width=img_w, height=Inches(0.5),
                font_size=CAPTION_FONT_SIZE, italic=True,
                color=RGBColor(0x55, 0x55, 0x55), align=PP_ALIGN.CENTER)

    add_slide_number(slide, 8, TOTAL_SLIDES)


def slide_09_findings(prs):
    """Project Outcome: Key Findings."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "Project Outcome", "Key Findings")

    findings = [
        "Suicidal thoughts: strongest predictor — 80.2% depression rate (Cramér's V = 0.564)",
        "Academic Pressure: depression rises from 50.0% (level 1) to 85.8% (level 5)",
        "Financial Stress: dose-response — 31.5% at stress 1 vs 81.2% at stress 5",
        "Study Satisfaction: low satisfaction → 72.6%; high satisfaction → 44.2%",
        "Age 18–22 highest risk (69.6%); age 31+ lowest risk (41.8%)",
    ]
    add_bullets(slide, findings,
                left=Inches(0.4), top=Inches(1.4),
                width=Inches(7.1), height=Inches(4.4),
                font_size=Pt(18))

    insert_image_or_placeholder(slide, "output_insights",
                                 left=Inches(7.7), top=Inches(1.35),
                                 width=Inches(5.4), height=Inches(5.0))

    # Limitation note
    add_textbox(slide,
                "⚠  These are associations, not causes — causal direction cannot be inferred.",
                left=Inches(0.4), top=Inches(6.9),
                width=Inches(12.5), height=Inches(0.4),
                font_size=Pt(14), italic=True,
                color=RGBColor(0x99, 0x44, 0x00))

    add_slide_number(slide, 9, TOTAL_SLIDES)


def slide_10_github(prs):
    """GitHub Repository."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "GitHub Repository")

    # Big URL
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(12.3), Inches(0.9))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "Public repository: [PASTE GITHUB URL HERE]"
    run.font.size = Pt(26)
    run.font.bold = True
    run.font.color.rgb = ACCENT

    # Repo contents
    add_textbox(slide, "Repository contains:",
                left=Inches(0.5), top=Inches(2.6),
                width=Inches(12.0), height=Inches(0.4),
                font_size=Pt(20), bold=True, color=TEXT_DARK)

    files_list = [
        "analysis.py                — EDA, hypothesis tests, 300 dpi charts",
        "dashboard.py               — 5-tab Streamlit dashboard",
        "student_depression_dataset_cleaned.csv   — 4,997 rows, 16 columns",
        "requirements.txt           — all Python dependencies",
        "reports/insights_report.md — full findings report",
        "plan.md / AGENTS.md        — project plan and coding rules",
        "build_ppt.py               — this presentation script",
    ]
    add_bullets(slide, files_list,
                left=Inches(0.6), top=Inches(3.1),
                width=Inches(12.2), height=Inches(3.8),
                font_size=Pt(17))

    add_slide_number(slide, 10, TOTAL_SLIDES)


# ===========================================================================
# Main
# ===========================================================================
TOTAL_SLIDES = 10


def build():
    prs = Presentation()
    prs.slide_width  = SLIDE_WIDTH
    prs.slide_height = SLIDE_HEIGHT

    slide_01_title(prs)
    slide_02_description(prs)
    slide_03_planning(prs)
    slide_04_code(prs)
    slide_05_debug(prs)
    slide_06_cleaning(prs)
    slide_07_implementation(prs)
    slide_08_dashboard(prs)
    slide_09_findings(prs)
    slide_10_github(prs)

    out_path = Path("Project_Presentation.pptx")
    prs.save(str(out_path))
    print(f"\n[OK]  Saved: {out_path.resolve()}\n")

    print("=" * 55)
    print("Screenshots INSERTED:")
    if inserted:
        for s in inserted:
            print(f"  [+] {s}")
    else:
        print("  (none -- all were placeholders)")

    print("\nScreenshots as PLACEHOLDERS (file not found):")
    if placeholders:
        for s in placeholders:
            print(f"  [ ] {s}")
    else:
        print("  (none -- all were real images)")
    print("=" * 55)


if __name__ == "__main__":
    build()
