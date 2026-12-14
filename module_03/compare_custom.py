"""Проверка отдельного набора документов, полученного через GigaChat."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import corpus_loader
import ingestion
import vector_store as vs
import compare

def main():
    directory = Path(__file__).parent
    sample = directory / "custom"
    vs.QUESTIONS = json.loads((sample / "questions.json").read_text(encoding="utf-8"))["questions"]
    with TemporaryDirectory() as tmp:
        corpus_loader.CORPUS_DIR = Path(tmp)
        for src in (sample / "corpus").glob("*.json"):
            shutil.copyfile(src, Path(tmp) / src.name)
        sources = list((directory / "data" / "corpus").glob("EXT-*.json"))
        if len(sources) != 4:
            raise RuntimeError("Выполните parse_documents.py для загрузки четырёх источников")
        for src in sources:
            shutil.copyfile(src, Path(tmp) / src.name)
        print("Документов", len(corpus_loader.load_documents()), "записей", len(corpus_loader.load_records()))
        compare.main()


if __name__ == "__main__":
    main()
