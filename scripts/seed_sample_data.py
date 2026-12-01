import json
from pathlib import Path

from src.config import CHUNKING_STRATEGY
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS_DIR = PROJECT_ROOT / "data" / "sample_corpus"
SAMPLE_CORPUS_ID = "phase5-demo"


def main():
    summary = run_pipeline(
        raw_dir=SAMPLE_CORPUS_DIR,
        strategy=CHUNKING_STRATEGY,
        replace_existing=True,
        corpus_id=SAMPLE_CORPUS_ID,
        run_evaluation=False,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    if summary.get("failed", 0) or summary.get("successful", 0) != summary.get("total_files", 0):
        raise SystemExit("Sample corpus indexing did not complete successfully.")


if __name__ == "__main__":
    main()
