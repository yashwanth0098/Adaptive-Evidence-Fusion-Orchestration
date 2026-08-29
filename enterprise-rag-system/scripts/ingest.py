"""Convenience entrypoint: python scripts/ingest.py [domain ...]

Builds (or rebuilds) the FAISS index for each domain from its source PDF.
Must be run once before main.py can answer questions.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.build_index import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:] or None)
