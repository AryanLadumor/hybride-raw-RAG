from app.shared.create_embedding import create_embedding
from app.querying.retrieval.retrieve_chunks import retrieve_chunks


query = "Who founded SpaceX?"

query_vector = create_embedding(
    [query],
    purpose="query"
)[0]

results = retrieve_chunks(query_vector)

for result in results:
    print("Score:", result["score"])
    print("Payload:", result["payload"])
    print("-" * 50)