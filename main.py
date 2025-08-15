import os
from dotenv import load_dotenv
from weave import EmbeddingService


def main():
    load_dotenv()

    embedding_service = EmbeddingService()

    test_text = "This is a sample text for embedding generation."
    embedding = embedding_service.get_embedding(test_text)

    print(f"Generated embedding for: '{test_text}'")
    print(f"Embedding dimension: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")


if __name__ == "__main__":
    main()
