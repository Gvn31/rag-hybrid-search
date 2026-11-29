import os
from pathlib import Path

import boto3

from src.config import (
    AWS_REGION,
    S3_BUCKET_NAME,
    S3_RAW_PREFIX,
    SUPPORTED_DOCUMENT_TYPES,
)
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw"))


def main():
    if not S3_BUCKET_NAME:
        raise RuntimeError("Set S3_BUCKET_NAME before indexing S3 documents")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=AWS_REGION)
    paginator = s3.get_paginator("list_objects_v2")
    downloaded = 0

    for page in paginator.paginate(
        Bucket=S3_BUCKET_NAME,
        Prefix=S3_RAW_PREFIX,
    ):
        for item in page.get("Contents", []):
            key = item["Key"]
            filename = Path(key).name
            if not filename or Path(filename).suffix.casefold() not in SUPPORTED_DOCUMENT_TYPES:
                continue
            target = RAW_DATA_DIR / filename
            s3.download_file(S3_BUCKET_NAME, key, str(target))
            downloaded += 1

    if downloaded == 0:
        print(f"No documents found in s3://{S3_BUCKET_NAME}/{S3_RAW_PREFIX}")
        return

    result = run_pipeline(
        raw_dir=RAW_DATA_DIR,
        run_evaluation=False,
        replace_existing=True,
    )
    print(result)


if __name__ == "__main__":
    main()
