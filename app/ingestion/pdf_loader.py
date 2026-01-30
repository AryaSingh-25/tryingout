import pdfplumber
import re


def extract_text_from_pdf(file_path: str) -> list:
    """
    Extract text from a PDF file page-wise and return
    paragraph-like blocks with font metadata.

    Output format matches docx_loader output as closely as possible.
    """

    paragraphs = []

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(
                use_text_flow=True,
                keep_blank_chars=False,
                extra_attrs=["size", "fontname"]
            )

            if not words:
                continue

            current_line = []
            current_font_size = None
            bold_found = False

            for w in words:
                text = w.get("text", "").strip()
                if not text:
                    continue

                size = w.get("size")
                fontname = w.get("fontname", "")

                if current_font_size is None:
                    current_font_size = size

                # line break heuristic based on font-size change
                if size and current_font_size and abs(size - current_font_size) > 0.6:
                    paragraphs.append({
                        "text": " ".join(current_line),
                        "style": "PDF",
                        "font_size": current_font_size,
                        "bold": bold_found
                    })
                    current_line = []
                    bold_found = False
                    current_font_size = size

                if "bold" in fontname.lower():
                    bold_found = True

                current_line.append(text)

            if current_line:
                paragraphs.append({
                    "text": " ".join(current_line),
                    "style": "PDF",
                    "font_size": current_font_size,
                    "bold": bold_found
                })

    return paragraphs


def detect_pdf_headings(paragraphs: list) -> list:
    """
    Detect headings in PDF text using font size + numbering heuristics.
    """

    font_sizes = [p["font_size"] for p in paragraphs if p.get("font_size")]
    avg_font = sum(font_sizes) / len(font_sizes) if font_sizes else 12.0

    for p in paragraphs:
        text = p["text"].strip()

        p["is_heading"] = False
        p["heading_type"] = "normal"
        p["heading_level"] = None
        p["is_list_item"] = False

        # Numbered subsections (1.1, 2.3.4)
        if re.match(r"^\d+(\.\d+)+", text):
            p["is_heading"] = True
            p["heading_type"] = "subsection"
            p["heading_level"] = 2
            continue

        # Numbered sections (1., 2.)
        if re.match(r"^\d+\.\s+", text):
            p["is_heading"] = True
            p["heading_type"] = "section"
            p["heading_level"] = 1
            continue

        # Font-size-based heading
        if (
            p.get("font_size")
            and p["font_size"] >= avg_font + 1.5
            and len(text) < 120
        ):
            p["is_heading"] = True
            p["heading_type"] = "section"
            p["heading_level"] = 1
            continue

    return paragraphs
