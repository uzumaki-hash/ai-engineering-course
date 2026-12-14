"""Модуль 3, Занятие 5 (часть А) — парсинг публичных нормативных документов в корпус."""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path

import requests
from pypdf import PdfReader

# Из длинного документа берём не больше 50 страниц: для учебного корпуса
# этого достаточно, а индексация не растягивается на часы.
MAX_PAGES = 50

# Если на страницу приходится меньше этого числа символов, текстового слоя
# в PDF скорее всего нет (это скан) — файл отбраковываем.
MIN_CHARS_PER_PAGE = 200

# Страницы короче этого в корпус не кладём: обложка, разделитель, пустой
# оборот. Записи из двух слов только мешают поиску.
MIN_CHARS_PER_RECORD = 80

BASE_DIR = Path(__file__).parent
SOURCES_DIR = BASE_DIR / "data" / "sources"
CORPUS_DIR = BASE_DIR / "data" / "corpus"

# Журнал происхождения загруженных документов.
FETCH_LOG = SOURCES_DIR / "fetch_log.json"

# ====================================================================
#  ИСТОЧНИКИ КОРПУСА
# ====================================================================

SOURCES = [
    {
        "url": "http://mos.gosnadzor.ru/about/documents/Приказ РТН № 461 от 26.11.2020.pdf",
        "file": "ext_fnp461.pdf",
        "doc_id": "EXT-FNP-461",
        "type": "нормативный документ",
        "title": "ФНП: Правила безопасности при работе с подъёмными сооружениями (приказ Ростехнадзора № 461)",
        "date": "2020-11-26"
    },
    {
        "url": "https://files.stroyinf.ru/Data/784/78426.pdf",
        "file": "ext_gost32601.pdf",
        "doc_id": "EXT-GOST-32601",
        "type": "нормативный документ",
        "title": "ГОСТ 32601-2022: Насосы центробежные для нефтяной, нефтехимической и газовой промышленности",
        "date": "2022"
    },
    {
        "url": "https://gostbank.metaltorg.ru/data/norms_/jr/12.pdf",
        "file": "ext_reglament_truboprovody.pdf",
        "doc_id": "EXT-REGL-TRUB",
        "type": "нормативный документ",
        "title": "Регламент технического обслуживания и ремонта технологических трубопроводов",
        "date": ""
    },
    {
        "url": "https://www.perco.ru/download/documentation/rus/Reglament-TO.pdf",
        "file": "ext_reglament_to.pdf",
        "doc_id": "EXT-REGL-TO",
        "type": "нормативный документ",
        "title": "Регламент технического обслуживания оборудования (PERCo)",
        "date": ""
    }
]

# Поля записи источника — для проверки заполнения данных.
SOURCE_FIELDS = ("url", "file", "doc_id", "type", "title")


def unfilled_sources() -> list:
    """Записи SOURCES, в которых остались незаполненные поля."""
    bad = []
    for i, s in enumerate(SOURCES, 1):
        missing = [f for f in SOURCE_FIELDS if not str(s.get(f, "")).strip()]
        if missing:
            bad.append((i, missing))
    return bad


# ====================================================================
#  СКАЧИВАНИЕ И ПРОИСХОЖДЕНИЕ ФАЙЛА
# ====================================================================

def sha256(path: Path) -> str:
    """Контрольная сумма файла.

    Через полгода придётся отвечать на вопрос «это тот же документ, по которому
    мы отвечали в июле?». Ответ даёт только хэш — имя файла и размер совпадут
    и у новой редакции.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_log() -> dict:
    if FETCH_LOG.exists():
        return json.loads(FETCH_LOG.read_text(encoding="utf-8"))
    return {}


def write_log(log: dict):
    FETCH_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2),
                         encoding="utf-8")


def remember_fetch(name: str, url: str, path: Path):
    log = read_log()
    log[name] = {
        "url": url,
        "retrieved_at": time.strftime("%Y-%m-%d"),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }
    write_log(log)


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size:
        print(f"    уже на диске: {dest.name}")
        return True
    try:
        response = requests.get(url, timeout=60, headers={"User-Agent":"Mozilla/5.0 (learning-project)"})
        response.raise_for_status()
        if not response.content.startswith(b"%PDF-"):
            print("Получен файл другого формата")
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(response.content)
        remember_fetch(dest.name, url, dest)
        return True
    except requests.RequestException as error:
        print(f"Ошибка загрузки {dest.name}: {type(error).__name__}")
        return False


# ====================================================================
#  ИЗВЛЕЧЕНИЕ ТЕКСТА
# ====================================================================

def clean_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_pages(pdf_path: Path) -> tuple:
    """Извлекает текст постранично (не больше MAX_PAGES страниц).

    Возвращает (список записей, число обработанных страниц, всего страниц).
    Запись — это {"page": номер, "section": None, "text": текст страницы}.
    Решение об отбраковке принимает вызывающий код.
    """
    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    pages = reader.pages[:MAX_PAGES]

    records = []
    for number, page in enumerate(pages, 1):
        # extraction_mode="layout" сохраняет пробелы между словами:
        # обычный режим на многих русских PDF рвёт каждое слово на свою строку.
        text = clean_text(page.extract_text(extraction_mode="layout") or "")
        if len(text) >= MIN_CHARS_PER_RECORD:
            records.append({"page": number, "section": None, "text": text})

    return records, len(pages), total


def has_text_layer(text: str, pages: int) -> bool:
    return pages > 0 and len(text) >= MIN_CHARS_PER_PAGE * pages


# ====================================================================
#  СБОРКА ФАЙЛА КОРПУСА
# ====================================================================

def write_corpus_file(meta: dict, records: list, pdf_path: Path) -> Path:
    """Пишет документ корпуса: метаданные, происхождение файла и записи."""
    log = read_log().get(pdf_path.name, {})
    doc = {
        "doc_id": meta["doc_id"],
        "type": meta["type"],
        "title": meta["title"],
        "equipment": [],
        "version": "",
        "date": meta.get("date", ""),
        "source_file": f"sources/{pdf_path.name}",
        "source_url": log.get("url", meta.get("url", "")),
        "retrieved_at": log.get("retrieved_at", ""),
        "sha256": log.get("sha256") or sha256(pdf_path),
        "records": records,
    }

    out = CORPUS_DIR / f"{meta['doc_id']}.json"
    # ensure_ascii=False — иначе кириллица уедет в \uXXXX-последовательности
    # и корпус станет нечитаемым; indent=2 — чтобы в git было видно построчный дифф.
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    return out


def process_pdf(pdf_path: Path, meta: dict) -> bool:
    """Полный цикл для одного PDF: страницы -> проверка слоя -> файл корпуса."""
    try:
        records, pages, total = extract_pages(pdf_path)
    except Exception as e:
        print(f"    ОТБРАКОВАН: {pdf_path.name} — файл не читается как PDF ({e})")
        return False

    text = "\n".join(r["text"] for r in records)

    if not has_text_layer(text, pages):
        print(f"    ОТБРАКОВАН: {pdf_path.name} — в PDF нет текстового слоя "
              f"(это скан: {len(text)} симв. на {pages} стр.).")
        print("    Такой файл нужно сначала распознать (OCR) — "
              "в этом задании сканы не обрабатываем.")
        return False

    out = write_corpus_file(meta, records, pdf_path)
    pages_note = f"{pages} из {total}" if total > pages else str(total)
    print(f"    OK: {out.name} — страниц {pages_note}, записей {len(records)}, "
          f"{len(text)} символов")
    return True


# ====================================================================
#  РЕЖИМЫ ЗАПУСКА
# ====================================================================

def run_from_sources() -> tuple:
    """Режим по умолчанию: взять PDF из data/sources, недостающие — скачать.

    Маленькие документы лежат в репозитории, и для них шаг скачивания
    пропускается. Большой ГОСТ (75 МБ) в репозиторий не кладут — он
    качается сюда же при первом запуске.
    """
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    ok, rejected = 0, 0
    for meta in SOURCES:
        print(f"\n[{meta['doc_id']}] {meta['title']}")
        pdf_path = SOURCES_DIR / meta["file"]
        if not download(meta["url"], pdf_path):
            rejected += 1
            continue
        if process_pdf(pdf_path, meta):
            ok += 1
        else:
            rejected += 1
    return ok, rejected


def run_from_dir(folder: Path) -> tuple:
    """Режим --local: обработать все PDF из указанной папки."""
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        print(f"В папке {folder} нет PDF-файлов.")
        return 0, 0

    ok, rejected = 0, 0
    for i, pdf_path in enumerate(pdfs, 1):
        print(f"\n[{i}/{len(pdfs)}] {pdf_path.name}")
        # Известным файлам (совпало имя с SOURCES) оставляем их метаданные,
        # остальным — собираем метаданные из имени файла.
        meta = next(
            (s for s in SOURCES if s["file"] == pdf_path.name),
            {
                "file": pdf_path.name,
                "doc_id": f"EXT-LOCAL-{i:02d}",
                "type": "нормативный документ",
                "title": pdf_path.stem.replace("_", " ").replace("-", " "),
                "date": "",
            },
        )
        if process_pdf(pdf_path, meta):
            ok += 1
        else:
            rejected += 1
    return ok, rejected


def main():
    parser = argparse.ArgumentParser(description="Парсинг PDF в учебный корпус")
    parser.add_argument("--local", metavar="ПАПКА",
                        help="взять PDF из своей папки вместо data/sources")
    args = parser.parse_args()

    unfilled = unfilled_sources()
    if unfilled and not args.local:
        print("в списке SOURCES остались пустые поля.")
        for i, missing in unfilled:
            print(f"  запись {i}: не заполнено — {', '.join(missing)}")
        sys.exit(1)

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"ПАРСИНГ ДОКУМЕНТОВ В КОРПУС (не больше {MAX_PAGES} страниц с документа)")
    print("=" * 78)

    if args.local:
        folder = Path(args.local)
        if not folder.is_dir():
            print(f"Папка не найдена: {folder}")
            sys.exit(1)
        ok, rejected = run_from_dir(folder)
    else:
        ok, rejected = run_from_sources()

    print("\n" + "=" * 78)
    print(f"ИТОГ: в корпус попало {ok}, отбраковано/не скачалось {rejected}")
    print(f"Файлы корпуса: {CORPUS_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
