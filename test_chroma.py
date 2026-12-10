"""Quick verification script for the persistent ChromaDB store used by RAGLab."""

import sys

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    from app.core.config import settings
except ModuleNotFoundError as exc:
    print(f"Missing dependency '{exc.name}' in active Python ({sys.executable}).")
    print("Select or run the project's 'venv' environment instead:")
    print(r"  .\venv\Scripts\python.exe test_chroma.py")
    sys.exit(1)


def main() -> None:
    persist_dir = settings.resolve_dir(settings.CHROMA_DB_DIR)
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )

    collection = client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collections = [f"{col.name} ({col.count()} vectors)" for col in client.list_collections()]

    print("ChromaDB connected successfully!")
    print("Persist directory:", persist_dir)
    print("Available collections:", collections)
    print("Active collection:", collection.name)
    print("Vector count:", collection.count())


if __name__ == "__main__":
    main()
