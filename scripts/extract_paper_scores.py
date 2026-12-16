"""Extract titles, datasets, and reported accuracy/F1/AUC/Dice metrics from 4th_year_Papers PDFs."""

import re
from pathlib import Path
from pypdf import PdfReader

PAPERS_DIR = Path(r"C:\Users\DELL\Downloads\4th_year_Papers")
KW_RE = re.compile(
    r"(accuracy|balanced accuracy|macro|f1|auc|roc|dice|dsc|ham10000|isic|ph2|pad-ufes|\d{2}\.\d{1,2}\s*%)",
    re.IGNORECASE,
)


def main() -> None:
    for pdf_path in sorted(PAPERS_DIR.glob("*.pdf")):
        print("=" * 80)
        print(f"FILE: {pdf_path.name}")
        try:
            reader = PdfReader(str(pdf_path))
            print(f"PAGES: {len(reader.pages)}")
            full_pages = []
            for idx, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").replace("\n", " ")
                txt = re.sub(r"\s+", " ", txt).strip()
                full_pages.append((idx + 1, txt))

            # Print first 500 chars of page 1 for title/authors/abstract
            if full_pages:
                print(f"P1_HEAD: {full_pages[0][1][:550]}")

            # Extract metric-dense snippets across pages (skipping references)
            hits = []
            for pnum, txt in full_pages:
                if "references" in txt.lower()[:120] and pnum > len(full_pages) - 3:
                    continue
                for sent in re.split(r"(?<=[.!?])\s+", txt):
                    if len(sent) > 320:
                        sent = sent[:320] + "..."
                    if KW_RE.search(sent) and re.search(r"\d", sent):
                        # Filter out obvious reference citations
                        if re.search(r"\[\d+\]|et al\.,\s*\d{4}", sent) and "%" not in sent and "proposed" not in sent.lower():
                            continue
                        hits.append(f"[p.{pnum}] {sent}")
            # Prioritize abstract/conclusion/proposed hits
            pri = [h for h in hits if any(k in h.lower() for k in ["propos", "achiev", "obtain", "outperform", "result", "abstract", "our model", "accuracy of", "f1"])]
            shown = (pri[:10] if pri else hits[:10])
            for h in shown:
                print("  " + h)
        except Exception as e:
            print(f"ERROR: {e}")


if __name__ == "__main__":
    main()
