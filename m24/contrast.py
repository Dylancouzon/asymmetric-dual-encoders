"""One projected training step per row over an isolated vocabulary. No benchmark input."""
import numpy as np
from scipy.special import softmax
from universal import LEX, compile_models, get_vectors, sha


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)


def gradients(x, bias, docs, teacher, batch=512):
    # Divide logits by temperature. Step sizes absorb the common gradient scale.
    for i in range(0,len(x),batch):
        sl = slice(i,i+batch)
        pred = softmax((unit(x[sl]+bias) @ docs.T)/.05,axis=1)
        target = softmax((teacher[sl] @ docs.T)/.05,axis=1)
        expected = pred @ docs
        yield np.stack([docs[sl]-expected, target@docs-expected, docs.mean(0)-expected])
        if i % (batch*10)==0:
            print(i,flush=True)


def variants(w, inputs):
    inputs["training"] = sha(__file__)
    d,inputs["lex_doc"] = get_vectors("lex_doc")
    t,inputs["lex_query"] = get_vectors("lex_query")
    x = w[LEX]
    steps = np.concatenate(list(gradients(x,w[101]+w[102],d[LEX],t[LEX])),axis=1)
    z = unit(x)
    for name,g in zip(("identity","soft","repel"),steps,strict=True):
        tangent = g-(g*z).sum(axis=1,keepdims=True)*z
        for lr in (.25,1.):
            yield f"{name}{lr}",unit(z+lr*tangent)*np.linalg.norm(x,axis=1,keepdims=True)


if __name__ == "__main__":
    compile_models("u2",variants)
