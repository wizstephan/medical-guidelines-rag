"""Write every PDF page as one JSON line (doc_id, page, text).

Used to read the documents page by page when writing the evaluation questions.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from medrag.config import get_settings
from medrag.documents import load_specs, read_pdf_pages


def main() -> None:
    s = get_settings()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else s.data_dir / "pages.jsonl.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for spec in load_specs(s.documents_config):
            for p in read_pdf_pages(s.pdf_dir / f"{spec.id}.pdf", spec.id):
                f.write(
                    json.dumps(
                        {"doc_id": p.doc_id, "page": p.page, "text": p.text}, ensure_ascii=False
                    )
                    + "\n"
                )
                n += 1
    print(f"wrote {n} pages to {out}")


if __name__ == "__main__":
    main()
