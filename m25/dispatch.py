"""Profile only the E5 retained fit. The native encoder still chooses provider and batching."""
from providers import CORE,CPU,source,session,TextEmbedding,NAME,ROOT,sha,read,save,ort,raw,norm,Fail,digest_error
from collections import Counter
import numpy as np
import os
import sys


def dispatch(build,provider,b,tag):
    path=ROOT/tag
    r=read("m25/"+{"C4":"","K2":"idf_","M6":"m6_"}[tag]+"export.json")
    assert {p.name:sha(p) for p in path.iterdir()}==r["files"]
    ref=session(path)
    texts=(["hello world","red bicycle with basket","how does a heat pump work?","A short passage."]*4)[:b]
    if b==9:
        texts=["","hello","plain query","é","test"]+[" ".join(["word"]*(i-2)) for i in (511,512,513,600)]
    sessions=[]
    old=ort.InferenceSession.__init__
    def profile(self,model,sess_options=None,*args,**kwargs):
        opt=sess_options if sess_options is not None else ort.SessionOptions()
        opt.enable_profiling=True
        opt.profile_file_prefix=str(ROOT/"r2"/"logs"/f"trace-{os.getpid()}-{b}-{provider}-{len(sessions)}")
        old(self,model,opt,*args,**kwargs)
        sessions.append(self)
    meta=dict(version=source(build),provider=provider,script=sha(__file__),graph=r["files"]["model.onnx"],
              batch=b,passed=False,traces=[])
    ort.InferenceSession.__init__=profile
    try:
        kw=dict(coreml_lengths=[64]) if build=="main" and provider==CORE else {}
        m=TextEmbedding(NAME,specific_model_path=str(path.resolve()),local_files_only=True,
                        cache_dir=str((ROOT/f"cache-{build}-{tag}-{provider}").resolve()),providers=[provider],threads=4,**kw)
        x=np.stack(list(m.query_embed(texts,batch_size=b)))
    except Fail as error:
        if provider!=CORE or "CoreML" not in str(error):
            raise
        meta.update(error="Core ML prediction failed",digest=digest_error(str(error)))
    finally:
        ort.InferenceSession.__init__=old
        for s in sessions:
            events=read(s.end_profiling())
            nodes=[a["args"] for a in events if a.get("cat")=="Node" and a["args"].get("provider")]
            meta["traces"].append(dict(providers=s.get_providers(),runs=sum(a.get("name")=="model_run" for a in events),
                ops=dict(Counter(a["provider"]+"/"+a["op_name"] for a in nodes))))
    if "error" not in meta:
        assert any(t["ops"] for t in meta["traces"])
        tok=m.model.tokenizer
        tok.no_padding()
        rows=[tok.encode(t).ids for t in texts]
        if b==9:
            assert list(map(len,rows[-4:]))==[511,512,512,512]
        y=norm(raw(ref,rows)[0])
        assert x.shape==y.shape and x.dtype==np.float32
        err=float(abs(y-x).max())
        cos=float((norm(y.astype(float))*norm(x.astype(float))).sum(1).min())
        unit=float(abs(np.linalg.norm(x,axis=1)-1).max())
        meta.update(max_error=err,min_cos=cos,norm_error=unit,passed=err<=1e-5 and cos>=.9999 and unit<=1e-5)
    print(build,provider,b,meta["passed"],flush=True)
    return meta


if __name__=="__main__":
    build=sys.argv[1]
    tag=sys.argv[2] if len(sys.argv)>2 else "C4"
    prefix={"C4":"","K2":"idf_","M6":"m6_"}[tag]
    if os.getenv("M25_PACKAGE")=="M6":
        assert tag=="M6" and build=="main"
        prefix="m6_current_"
    results=[dispatch(build,p,b,tag) for p in (CPU,CORE) for b in ((1,16,9) if p==CPU else (1,16))]
    save(ROOT/"r2"/f"{prefix}dispatch-{build}.json",results)
