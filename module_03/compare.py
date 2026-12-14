"""Сравнение поиска по целым документам и трём способам нарезки."""
from pathlib import Path
from tempfile import TemporaryDirectory
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import ingestion as ing
import vector_store as vs


def main():
    model = SentenceTransformer(ing.MODEL_NAME)
    vs.baseline_whole_documents(model)
    with TemporaryDirectory() as temp:
        ing.MANIFEST_PATH = Path(temp) / "manifest.json"
        for size, overlap in [(600, 150), (600, 0), (400, 100)]:
            ing.CHUNK_SIZE, ing.OVERLAP = size, overlap
            client = QdrantClient(":memory:")
            try:
                manifest, _ = ing.build_index(client, model)
                print(size, overlap, manifest["chunks"])
                vs.check_questions(client, model, ing.ALIAS)
                vs.threshold_report(client, model, ing.ALIAS)
                if (size, overlap) == (600, 150):
                    for query in vs.QUERIES[-2:]:
                        for kind in (None, "регламент"):
                            print("Фильтр", kind)
                            vs.show(vs.search(client, model, query, ing.ALIAS, doc_type=kind), query)
            finally:
                client.close()


if __name__ == "__main__":
    main()
