"""D19. FastEmbed query-only adapter for the trusted local U57 research build."""
import ctypes as ct
from pathlib import Path
import sys
import threading
import numpy as np
from tokenizers import Tokenizer
from fastembed import TextEmbedding
from fastembed.common.model_description import DenseModelDescription,ModelSource
from fastembed.common.safetensors_utils import load_safetensors
from fastembed.common.types import Device
from fastembed.text.text_embedding_base import TextEmbeddingBase
from term_native import TermZero,Terms,Assets,FIELDS,SIDE,LIB,MODELS,N,sha,validate

NAME = "local/constella-zero-m24"
MODEL = "44759213a808d9d20578ee404c18a47fdade7c8268c6d0a068c8ac7734781fcb"
LIBRARY = "1a471ecf3e411cd476c15e5d4bab31d9f986f15dc2b134363198f3ffadd609a2"
DEFAULT = Path("work/m24/fastzero")


class MappedTerms(TermZero):
    def __init__(self,root):
        model = root/"model.safetensors"
        vocab = root/"tokenizer.json"
        if (sys.byteorder!="little" or sha(vocab)!=MODELS["tokenizer.json"] or sha(model)!=MODEL
            or sha(LIB)!=LIBRARY):
            raise ValueError("unrecognized D19 asset")
        self.tok = Tokenizer.from_file(str(vocab))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        if self.tok.get_vocab_size()!=N:
            raise ValueError("tokenizer")
        self.arrays = a = load_safetensors(model,mmap=True)
        a["flags"] = a["flags"].view("<u2")
        if any(x.flags.writeable or not isinstance(x,np.memmap) for x in a.values()):
            raise ValueError("requires read-only mapping")
        validate(a,2,514460)
        self.assets = Terms(Assets(*[a[k].ctypes.data for k in FIELDS],2),*[a[k].ctypes.data for k in SIDE])
        self.run = ct.CDLL(str(LIB.resolve())).encode_terms
        self.run.argtypes = [ct.POINTER(Terms),ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
        self.run.restype = ct.c_int


class ZeroQueries(TextEmbeddingBase):
    @classmethod
    def _list_supported_models(cls):
        return [DenseModelDescription(model=NAME,sources=ModelSource(url=DEFAULT.absolute().as_uri()),
            model_file="model.safetensors",additional_files=["tokenizer.json"],dim=1024,
            license="internal research",size_in_GB=.507,description="U57 query encoder for the Stella index")]

    def __init__(self,model_name,cache_dir=None,threads=None,providers=None,cuda=Device.AUTO,
                 device_ids=None,lazy_load=False,specific_model_path=None,local_files_only=True,**kwargs):
        super().__init__(model_name,cache_dir,threads,local_files_only=True)
        if (model_name.lower()!=NAME or providers or cuda not in (Device.AUTO,False) or device_ids
            or not local_files_only or kwargs or threads not in (None,1)):
            raise ValueError("D19 supports only local CPU inference")
        self.path = Path(specific_model_path) if specific_model_path else DEFAULT
        self._lock = threading.Lock()
        self._native = None
        if not lazy_load:
            self.warmup()

    def warmup(self,lengths=None):
        if self._native is None:
            with self._lock:
                if self._native is None:
                    self._native = MappedTerms(self.path)

    def query_embed(self,query,batch_size=256,parallel=None,**kwargs):
        if parallel not in (None,1) or batch_size<1 or kwargs:
            raise ValueError("unsupported query options")
        self.warmup()
        for text in ([query] if isinstance(query,str) else query):
            if not isinstance(text,str):
                raise TypeError("expected query text")
            yield self._native.encode(text)

    def token_count(self,texts,**kwargs):
        self.warmup()
        return sum(len(self._native.tok.encode(s).ids) for s in ([texts] if isinstance(texts,str) else texts))

    def passage_embed(self,*args,**kwargs):
        raise ValueError("Use the frozen Stella document encoder for passages")

    def embed(self,*args,**kwargs):
        raise ValueError("Use query_embed for queries and Stella for documents")


class LocalTextEmbedding(TextEmbedding):
    """Isolated registry. Stock FastEmbed stays unchanged."""
    EMBEDDINGS_REGISTRY = [ZeroQueries]

    def __init__(self,model_name=NAME,**kwargs):
        super().__init__(model_name=model_name,**kwargs)
