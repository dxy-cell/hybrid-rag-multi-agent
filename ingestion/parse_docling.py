import argparse
from pathlib import Path
from docling.document_converter import DocumentConverter
from config import RAW_PDF_DIR, PARSED_MD_DIR


def parse_pdfs(input_dir: Path = RAW_PDF_DIR, output_dir: Path = PARSED_MD_DIR) -> None:
    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] No PDF files found in {input_dir}")
        return

    converter = DocumentConverter()
    output_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in pdf_files:
        out_md = output_dir / f"{pdf_path.stem}.md"
        print(f"[INFO] Parsing {pdf_path.name} ...")
        result = converter.convert(str(pdf_path))
        md_text = result.document.export_to_markdown()
        out_md.write_text(md_text, encoding="utf-8")
        print(f"[OK] Saved -> {out_md}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse PDFs to structured Markdown with Docling.")
    parser.add_argument("--input_dir", type=Path, default=RAW_PDF_DIR)
    parser.add_argument("--output_dir", type=Path, default=PARSED_MD_DIR)
    args = parser.parse_args()
    parse_pdfs(args.input_dir, args.output_dir)
