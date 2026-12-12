"""U42 query encoder. No training or retrieval inputs beyond the fixed model."""
from collections import Counter
import numpy as np
from safetensors.numpy import load_file
from scipy.sparse import csr_matrix
from public_words import N,M,OUT,BASE,sha,read,inventory,tokenizer


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


def matrix(rows,width):
    ids = np.concatenate(rows)
    x = csr_matrix((np.ones(len(ids),"f"),ids,np.cumsum([0]+list(map(len,rows)))),shape=(len(rows),width))
    x.sum_duplicates()
    np.sqrt(x.data,out=x.data)
    return x


def weights(path):
    t = load_file(path)
    return t["embeddings"]*t["weights"][:,None]


class PublicZero:
    def __init__(self):
        self.meta = m = read(OUT/"table.json")
        if (m["input"]!=read(OUT/"input.json") or m["script"]!=sha("m24/public_table.py")
            or m["table"]!=sha(OUT/"plain.safetensors") or m["fallback"]!=sha(OUT/"fallback.npz")):
            raise ValueError("model")
        self.tok = tokenizer()
        self.labels = [self.tok.id_to_token(k) for k in range(N)]
        self.cont = [s.startswith("##") for s in self.labels]
        _,_,ptr,ids = inventory()
        self.keys = {tuple(ids[a:b].tolist()):N+i for i,(a,b) in enumerate(zip(ptr,ptr[1:]))}
        if len(self.keys)!=M:
            raise ValueError("keys")
        self.w = weights(OUT/"plain.safetensors")
        with np.load(OUT/"fallback.npz") as f:
            self.beta = f["q"]*f["s"][:,None]
        if self.w.shape!=(N+M,1024) or self.beta.shape!=(2*N,1024):
            raise ValueError("dimensions")
        np.testing.assert_array_equal(self.w[:N],weights(BASE/"model.safetensors"))

    def parse(self,ids):
        if ids[0]!=101 or ids[-1]!=102 or len(ids)>512:
            raise ValueError("tokens")
        row = [101]
        missing = Counter()
        i = 1
        while i<len(ids)-1:
            j = i+1
            while j<len(ids)-1 and self.cont[ids[j]]:
                j += 1
            word = tuple(ids[i:j])
            key = self.keys.get(word)
            if key is not None:
                row.append(key)
            else:
                row.extend(word)
                if len(word)>1:
                    s = "".join(self.labels[k].removeprefix("##") for k in word)
                    if s.isascii() and s.isalpha() and 4<=len(s)<=32:
                        missing[word] += 1
            i = j
        return row+[102],missing

    def adjust(self,missing):
        delta = np.zeros(1024,"f")
        for g,n in missing.items():
            raw = sum(np.sqrt(np.float32(c))*self.w[k] for k,c in Counter(g).items())
            scale = np.sqrt(np.float32(n))*np.linalg.norm(raw+self.w[101]+self.w[102])
            v = self.beta[list(g)].mean(0)+.5*(self.beta[N+g[0]]-self.beta[N+g[-1]])
            delta += scale*v
        return delta

    def parts(self,texts):
        orig = [e.ids for e in self.tok.encode_batch_fast(texts)]
        rows,missing = zip(*(self.parse(ids) for ids in orig))
        delta = np.stack([self.adjust(h) for h in missing])
        return orig,matrix(rows,len(self.w)),delta

    def encode(self,texts):
        _,x,delta = self.parts(texts)
        return normalized(x@self.w+delta)
