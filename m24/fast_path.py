"""Single-text specialization for FastEmbed's SqrtTfStaticEmbedding. In-memory prototype."""
import numpy as np


def single_raw_embed(model, documents):
    """Preserve the normal FastEmbed batch path and sqrt pooling for repeated IDs."""
    if len(documents) != 1:
        return type(model).raw_embed(model, documents)
    model._ensure_model()
    if (model.token_mapping is not None or model.weights is None or
            model.embeddings.dtype != np.int8 or not model.SQRT_TERM_FREQUENCY or
            not model.ADD_SPECIAL_TOKENS or model.SKIP_UNKNOWN_TOKENS):
        return type(model).raw_embed(model, documents)
    ids = model.tokenizer.encode(documents[0], add_special_tokens=True).ids
    if not ids:
        return type(model).raw_embed(model, documents)
    counts = dict.fromkeys(ids)
    if len(counts) == len(ids):
        index = np.asarray(ids, dtype=np.int64)
        weights = model.weights[index]
    else:
        from collections import Counter
        freq = Counter(ids)
        index = np.fromiter(freq, dtype=np.int64, count=len(freq))
        weights = model.weights[index] * np.sqrt(
            np.fromiter(freq.values(), dtype=np.float32, count=len(freq))
        )
    vec = weights @ model.embeddings[index]
    return (vec / max(np.linalg.norm(vec), 1e-12))[None, :]
