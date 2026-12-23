"""Step 1: download the WHO PDFs listed in configs/documents.yaml into data/pdfs/."""

from __future__ import annotations

import sys

from medrag.config import get_settings
from medrag.documents import download, load_specs, sha256


def main() -> int:
    s = get_settings()
    failed = 0
    for spec in load_specs(s.documents_config):
        try:
            path = download(spec, s.pdf_dir)
            print(
                f"ok   {spec.id:32s} {path.stat().st_size / 1e6:6.1f} MB  sha256={sha256(path)[:12]}"
            )
        except Exception as exc:
            failed += 1
            print(f"FAIL {spec.id}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
