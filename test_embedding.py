from app.shared.create_embedding import create_embedding

texts = [
    "Elon Musk founded SpaceX.",
    "Sam Altman is the CEO of OpenAI."
]

embeddings = create_embedding(texts)

print("Total embeddings:", len(embeddings))

print("Vector dimensions:", len(embeddings[0]))

print("First 10 values:", embeddings[0][:10])