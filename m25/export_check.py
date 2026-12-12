"""Recompute layer-four contributions from the untouched backbone output."""
import numpy as np
import onnx
from onnx import helper,numpy_helper
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail

from nano import BASE,ROOT,CPU,model,norm,read,save,sha,package
from providers import CORE,source


def check():
    assert source("release")=="0.9.1"
    assert package()==read("m25/baseline.json")["files"]
    spec = read("m25/extra.json")["inputs"]["exports"]
    p = ROOT/"layer4"
    assert sha(p/"model.onnx")==spec["4"]
    g = onnx.load(BASE/"model.onnx")
    concat,mul,add = g.graph.node[-3:]
    h = concat.output[0]
    g.graph.output.append(helper.make_tensor_value_info(h,onnx.TensorProto.FLOAT,[None,None,1152]))
    weights = {t.name:t for t in g.graph.initializer}
    w = numpy_helper.to_array(weights[mul.input[1]]).astype(float)
    b = numpy_helper.to_array(weights[add.input[0]]).astype(float)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    s = ort.InferenceSession(g.SerializeToString(),sess_options=opt,providers=[CPU])
    m = model(p)
    texts = ["","red bike","12? 6!","é","hello world"]+[" ".join(["word"]*(n-2)) for n in (511,512,513,600)]
    batch = m.model.tokenizer.encode_batch(texts)
    mask = np.array([e.attention_mask for e in batch],dtype=np.int64)
    ids = np.array([e.ids for e in batch],dtype=np.int64)
    assert mask.sum(1).tolist()[-4:]==[511,512,512,512]
    hidden = s.run([h],{"input_ids":ids,"attention_mask":mask})[0]
    pooled = (hidden*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
    y = norm(pooled@w+b+.2*(pooled[:,768:]@w[768:]))
    rec = dict(source=sha(__file__),artifact=spec["4"],errors={},release_coreml16={})
    for k in (1,2,9):
        x = np.stack(list(m.query_embed(texts,batch_size=k)))
        assert x.dtype==np.float32
        err = float(abs(x-y).max())
        c = float((norm(x.astype(float))*y).sum(1).min())
        dev = float(abs(np.linalg.norm(x,axis=1)-1).max())
        assert err<1e-5 and c>=.9999 and dev<1e-5
        rec["errors"][k]=dict(max_abs=err,cosine=c,norm_error=dev)
    short = ["hello world","red bicycle with basket","how does a heat pump work?","A short passage."]*4
    for name in ("nano","layer4"):
        try:
            x = np.stack(list(model(ROOT/name,CORE).query_embed(short,batch_size=16)))
        except Fail as exc:
            if "CoreML" not in str(exc):
                raise
            rec["release_coreml16"][name]="prediction failed without profiling"
        else:
            ref = np.stack(list(model(ROOT/name).query_embed(short,batch_size=16)))
            rec["release_coreml16"][name]=dict(max_abs=float(abs(x-ref).max()))
    print(rec)
    save(ROOT/"export_check.json",rec)


if __name__=="__main__":
    check()
