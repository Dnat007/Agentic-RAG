import sqlite3
import json
import numpy as np
from pathlib import Path


class SemanticCache:

    def __init__(self, embeddings, threshold=0.90):
        self.embeddings = embeddings
        self.threshold = threshold
        self.cache_dir = Path("data/cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "semantic_cache.db"

        self.create_table()

    def create_table(self):
        with sqlite3.connect(self.db_path) as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT UNIQUE,
                    embedding TEXT,
                    answer TEXT
                )
            """)

    def get_embedding(self, question):
        embedding = self.embeddings.embed_query(question)
        return np.array(embedding)

    def search(self, question):
        query_embedding = self.get_embedding(question)
        with sqlite3.connect(self.db_path) as connection:

            records = connection.execute("""
                SELECT question, embedding, answer
                FROM semantic_cache
            """).fetchall()

        best_score = -1
        best_answer = None

        for stored_question, stored_embedding, answer in records:
            stored_vector = np.array(json.loads(stored_embedding))
            similarity = np.dot(query_embedding,stored_vector) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(stored_vector)
            )

            if similarity > best_score:
                best_score = similarity
                best_answer = answer

        if best_score >= self.threshold:
            print(f"[CACHE HIT] Similarity: {best_score:.4f}")
            return best_answer

        print(f"[CACHE MISS] Best similarity: {best_score:.4f}")
        return None

    def store(self, question, answer):
        embedding = self.get_embedding(question)
        embedding_json = json.dumps(embedding.tolist())

        with sqlite3.connect(self.db_path) as connection:

            connection.execute("""
                INSERT OR IGNORE INTO semantic_cache
                (question, embedding, answer)
                VALUES (?, ?, ?)
            """, (
                question,
                embedding_json,
                answer
            ))

        print("[CACHE] Response stored successfully.")