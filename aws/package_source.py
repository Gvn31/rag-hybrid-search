import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = Path(os.environ.get("TEMP", "/tmp")) / "rag-hybrid-source.zip"
INCLUDE_PATHS = (
    Path("src"),
    Path("scripts"),
    Path("data/sample_corpus"),
    Path("requirements.txt"),
    Path("Dockerfile"),
    Path(".dockerignore"),
)


def main():
    with ZipFile(ARCHIVE_PATH, "w", compression=ZIP_DEFLATED) as archive:
        for relative_path in INCLUDE_PATHS:
            full_path = PROJECT_ROOT / relative_path
            if not full_path.exists():
                raise FileNotFoundError(f"Required build file not found: {relative_path}")
            if full_path.is_file():
                archive.write(full_path, relative_path.as_posix())
                continue
            for path in full_path.rglob("*"):
                if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    print(ARCHIVE_PATH)


if __name__ == "__main__":
    main()
