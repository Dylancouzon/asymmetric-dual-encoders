"""Profile stock dispatch. Enable ORT profiling without changing provider choices."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from onnxruntime.capi.onnxruntime_pybind11_state import Fail
import numpy as np
import onnxruntime as ort
import fastembed
from nano import ROOT,BASE,CPU,NAME,read,save,sha,norm,session,raw,TextEmbedding

MAIN = "0873d9c029ba57d761dd18eaa768d20151a2260e"
MAIN_DIR = ROOT/"main"
if os.getenv("M25_PACKAGE")=="M6":
    MAIN = "12fa81769817ab89d6e17735c07ed7e0590a616c"
    MAIN_DIR = ROOT/"main-m6"
CORE = "CoreMLExecutionProvider"


def source(build):
    file = Path(fastembed.__file__).resolve()
    if build=="main":
        root = MAIN_DIR
        assert file.is_relative_to(root.resolve())
        assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==MAIN
        return MAIN
    assert build=="release" and fastembed.__version__=="0.9.1" and "site-packages" in file.parts
    return fastembed.__version__


def probe(build,tag,provider,batch):
    revision = source(build)
    p = ROOT/tag
    expected = read(ROOT/"baseline.json")["files"].copy()
    if tag=="layer4":
        expected["model.onnx"]="6db8b1d69b8f13ca316f189529bff33a9405f3dcb211aee64dd79f60eb0b2857"
    assert all(sha(p/key)==h for key,h in expected.items())
    ref = session(p)
    texts = (["hello world","red bicycle with basket","how does a heat pump work?",
              "A short passage."]*4)[:batch]
    if batch==9:
        texts = ["", "hello", "plain query","é","test"]+[" ".join(["word"]*(i-2)) for i in (511,512,513,600)]
    cache = ROOT/f"cache-{build}-{tag}-{provider}"
    sessions = []
    init = ort.InferenceSession.__init__
    def profile(self,path_or_bytes,sess_options=None,*args,**kwargs):
        opt = sess_options if sess_options is not None else ort.SessionOptions()
        opt.enable_profiling = True
        opt.profile_file_prefix = str(ROOT/"logs"/f"trace-{os.getpid()}-{len(sessions)}")
        init(self,path_or_bytes,opt,*args,**kwargs)
        sessions.append(self)
    ort.InferenceSession.__init__ = profile
    try:
        kw = dict(coreml_lengths=[64]) if build=="main" and provider==CORE else {}
        m = TextEmbedding(NAME,specific_model_path=str(p.resolve()),local_files_only=True,
                          cache_dir=str(cache.resolve()),providers=[provider],threads=4,**kw)
        try:
            x = np.stack(list(m.query_embed(texts,batch_size=batch)))
        except Fail as error:
            if provider!=CORE or "CoreML" not in str(error):
                raise
            for s in sessions:
                s.end_profiling()
            print(build,tag,provider,batch,"FAIL",str(error)[:500],flush=True)
            save(ROOT/f"profile-{build}-{tag}-{provider}-{batch}.json",
                 dict(source=sha(__file__),fastembed=revision,ort=ort.__version__,model=expected["model.onnx"],
                      requested=provider,batch=batch,passed=False,error="Core ML prediction failed",
                      error_hash=digest_error(str(error))))
            return
    finally:
        ort.InferenceSession.__init__ = init
    traces = []
    for s in sessions:
        events = read(s.end_profiling())
        kernels = [e["args"] for e in events if e.get("cat")=="Node" and e["args"].get("provider")]
        traces.append(dict(providers=s.get_providers(),runs=sum(e.get("name")=="model_run" for e in events),
                           executions=dict(Counter(k["provider"] for k in kernels)),
                           ops=dict(Counter(k["provider"]+"/"+k["op_name"] for k in kernels))))
    assert any(t["executions"] for t in traces)
    tok = m.model.tokenizer
    tok.no_padding()
    rows = [tok.encode(t).ids for t in texts]
    y = norm(raw(ref,rows)[0])
    assert x.shape==y.shape and x.dtype==np.float32
    if batch==9:
        assert list(map(len,rows))[-4:]==[511,512,512,512]
    err = float(abs(y-x).max())
    cos = float((norm(y.astype(float))*norm(x.astype(float))).sum(1).min())
    dev = float(abs(np.linalg.norm(x,axis=1)-1).max())
    rec = dict(source=sha(__file__),fastembed=revision,ort=ort.__version__,model=expected["model.onnx"],
               requested=provider,batch=batch,traces=traces,dtype=str(x.dtype),lengths=list(map(len,rows)),
               max_error=err,min_cosine=cos,max_norm_error=dev,passed=err<=1e-5 and cos>=.9999 and dev<=1e-5)
    print(build,tag,provider,batch,[t["executions"] for t in traces],err,cos,flush=True)
    save(ROOT/f"profile-{build}-{tag}-{provider}-{batch}.json",rec)


def digest_error(message):
    import hashlib
    return hashlib.sha256(message.encode()).hexdigest()


if __name__=="__main__":
    for name in ("nano","layer4"):
        for provider in (CPU,CORE):
            for count in ((1,16,9) if provider==CPU else (1,16)):
                probe(sys.argv[1],name,provider,count)
