
import logging

import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.rag_doc_ingestion.config.doc_ingestion_settings import DocIngestionSettings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

settings = DocIngestionSettings()

logger.info("Loading HuggingFace embedding model...")
embed_model = HuggingFaceEmbedding()


def build_vector_store_from_documents():
    try:
        docs_dir_path = settings.DOCUMENTS_DIR
        vector_store_path = settings.VECTOR_STORE_DIR
        collection_name = settings.COLLECTION_NAME

        logger.info("Loading PDF documents from: %s", docs_dir_path)

        loader = SimpleDirectoryReader(
            input_dir=docs_dir_path,
            required_exts=[".pdf"]
        )

        documents = loader.load_data()

        logger.info("Total documents/pages loaded: %s", len(documents))

        if not documents:
            raise ValueError("No PDF documents were loaded.")

        parser = SimpleNodeParser.from_defaults(
            chunk_size=1024,
            chunk_overlap=50
        )

        logger.info("Splitting documents into chunks...")
        nodes = parser.get_nodes_from_documents(documents)

        logger.info("Total chunks created: %s", len(nodes))

        if not nodes:
            raise ValueError("No chunks were created from the PDFs.")

        logger.info("Connecting to ChromaDB...")

        db = chromadb.PersistentClient(path=vector_store_path)

        try:
            db.delete_collection(name=collection_name)
            logger.info("Deleted existing collection: %s", collection_name)
        except Exception:
            logger.info("No existing collection found. Creating a new one.")

        chroma_collection = db.create_collection(name=collection_name)

        vector_store = ChromaVectorStore(
            chroma_collection=chroma_collection
        )

        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )

        logger.info("Generating embeddings and storing chunks...")

        VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            embed_model=embed_model
        )

        stored_chunks = chroma_collection.count()

        logger.info("Ingestion completed successfully.")
        logger.info("Collection: %s", collection_name)
        logger.info("Stored chunks: %s", stored_chunks)

        return 0

    except Exception:
        logger.exception("Document ingestion failed.")
        return 1


if __name__ == "__main__":
    build_vector_store_from_documents()
