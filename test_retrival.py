from app.shared.create_embedding import create_embedding
from app.config import settings
from app.querying.retrieval.retrieve_chunks import retrieve_chunks


query = "Who founded SpaceX?"

query_vector = create_embedding(
    [query],
    purpose="query"
)[0]

results = retrieve_chunks(query_vector)

assert len(query_vector) == settings.embedding_dimensions
assert len(results) == 3, "Expected three retrieved chunks"
assert all(
    result["payload"] is not None
    and {"text", "filePath", "paragraphIndex"} <= result["payload"].keys()
    and result["payload"]["paragraphIndex"] >= 1
    for result in results
), "Retrieved payload does not match the indexing format"

assert all(
    first["score"] >= second["score"]
    for first, second in zip(results, results[1:])
), "Results must be ranked by descending similarity"


for result in results:
    print("Score:", result["score"])
    print("Payload:", result["payload"])
    print("-" * 50)

print("Dense retrieval test passed.")
