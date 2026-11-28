"""Kod, ölçülmüş sonuçlar ve uygulama için bağımlılıksız teslim paketi."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
FILES = [".gitignore", ".gitattributes", "README.md", "requirements.txt", "requirements-lock.txt", "config.json",
         "train.py", "app.py", "evaluate_photos.py", "build_submission.py"]
FOLDERS = ["cv_project", "docs", "tests", "real_photos", "results/main"]


def collect_files():
    files = [ROOT / p for p in FILES]
    folders = [*FOLDERS]
    if (ROOT / "results/real_photos").is_dir():
        folders.append("results/real_photos")
    for directory in folders:
        files += [p for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    required = ["results/main/best.pt", "results/main/results.json", "results/main/REPORT.md",
                "results/main/learning_curves.png", "results/main/confusion_matrix.png", "results/main/test_examples.png"]
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    missing += [p for p in required if not (ROOT / p).is_file()]
    if missing:
        raise ValueError("Eksik gerekli dosyalar: " + ", ".join(sorted(set(missing))))
    return sorted(set(files))


def check_links(files):
    included = {p.resolve() for p in files}
    for path in files:
        if path.suffix != ".md":
            continue
        content = re.sub(r"```[\s\S]*?```", "", path.read_text(encoding="utf-8"))
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", content):
            target = target.strip().strip("<>")
            if re.match(r"[a-zA-Z][\w+.-]*:", target) or target.startswith("#"):
                continue
            resolved = (path.parent / unquote(target.split("#")[0])).resolve()
            if resolved not in included:
                raise ValueError(f"Eksik yerel Markdown hedefi: {path.relative_to(ROOT)} → {target}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dist/computer-vision-odev2.zip")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        files = collect_files()
        check_links(files)
    except ValueError as error:
        parser.error(str(error))
    print(f"Dosya ve bağlantı kontrolü geçti: {len(files)} dosya")
    if args.check_only:
        return
    if args.output.exists():
        parser.error("ZIP mevcut; farklı --output seçin.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        for path in files:
            relative, content = path.relative_to(ROOT).as_posix(), path.read_bytes()
            archive.writestr(f"computer_vision_odev2/{relative}", content)
            records.append({"path": relative, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        archive.writestr("computer_vision_odev2/MANIFEST.json", json.dumps({"files": records}, indent=2, ensure_ascii=False))
    with ZipFile(args.output) as archive:
        if archive.testzip():
            raise ValueError("ZIP CRC kontrolü başarısız.")
        for row in records:
            if hashlib.sha256(archive.read("computer_vision_odev2/" + row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("ZIP dosya özeti eşleşmedi: " + row["path"])
    print(f"Doğrulanmış ZIP: {args.output}; {args.output.stat().st_size/1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
