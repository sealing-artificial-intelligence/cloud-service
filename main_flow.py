from sentence_transformers import SentenceTransformer

sentence_transformer = SentenceTransformer("all-MiniLM-L6-v2")

def main_classic(query):
    from humanoid import codebook_data, codes, find_nearest_quantized_embedding_index_human, answers
    embedding_query = sentence_transformer.encode(query, convert_to_numpy=True)
    idx = find_nearest_quantized_embedding_index_human(query=embedding_query, codebook_data=codebook_data, codes = codes)
    return answers[idx]

def main_trivia(query):
    from trivia import codebook_data, codes, find_nearest_quantized_embedding_index_trivia, answers
    embedding_query = sentence_transformer.encode(query, convert_to_numpy=True)
    idx = find_nearest_quantized_embedding_index_trivia(query=embedding_query, codebook_data=codebook_data, codes = codes)
    return answers[idx]

def main_chef(query):
    from chef import codebook_data, codes, find_nearest_quantized_embedding_index_chef, answers
    embedding_query = sentence_transformer.encode(query, convert_to_numpy=True)
    idx = find_nearest_quantized_embedding_index_chef(query=embedding_query, codebook_data=codebook_data, codes = codes)
    return answers[idx]

def main_science(query):
    from science import codebook_data, codes, find_nearest_quantized_embedding_index_science, answers
    embedding_query = sentence_transformer.encode(query, convert_to_numpy=True)
    idx = find_nearest_quantized_embedding_index_science(query=embedding_query, codebook_data=codebook_data, codes = codes)
    return answers[idx]