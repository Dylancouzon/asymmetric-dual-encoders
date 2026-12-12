"""U15. Synthetic-only contrasts for a single publishable static table."""
import json
from pathlib import Path
import time

import numpy as np
from prepare import ROOT,REV,sha,get_vectors
from universal import base,BASE,LEX,TOK,MODEL

OUT = ROOT/"u15"
FRAMES = ("What does {} mean in this context?", "How can I find information about {}?",
          "Compare {} with other alternatives.", "What is the difference between these options and {}?")


def encode():
    import torch
    import teacher as t
    from tokenizers import Tokenizer
    if t.TEACHER_REV!=REV or t.DEVICE!="mps" or sha(BASE/"tokenizer.json")!=TOK:
        raise ValueError("teacher identity")
    OUT.mkdir(exist_ok=True)
    tok,model = t.load_teacher(dtype=torch.float16)
    original = Tokenizer.from_file(str(BASE/"tokenizer.json"))
    if any(tok.convert_ids_to_tokens(j)!=original.id_to_token(j) for j in range(30522)):
        raise ValueError("token ids")
    dense = t.load_post_dense(t.SPEC)
    rec = dict(script=sha(__file__),teacher=REV,code=sha("m7src/teacher.py"),prefix=t.QUERY_PREFIX,
               tokenizer=TOK,torch=torch.__version__,device="MPS",dtype="fp16",files={})
    def ids(s):
        return tok(s,add_special_tokens=False)["input_ids"]
    neutral = ids("something")
    if len(neutral)!=1:
        raise ValueError("placeholder")
    for i,frame in enumerate(FRAMES):
        path = OUT/f"frame{i}.npy"
        receipt = path.with_suffix(".json")
        left,right = frame.split("{}")
        prefix = [tok.cls_token_id,*ids(t.QUERY_PREFIX+left)]
        suffix = [*ids(right),tok.sep_token_id]
        if tok(t.QUERY_PREFIX+frame.format("something"))["input_ids"]!=prefix+neutral+suffix:
            raise ValueError("template boundary")
        fingerprint = dict(frame=frame,script=rec["script"],code=rec["code"],prefix=prefix,suffix=suffix)
        if receipt.exists():
            existing = json.loads(receipt.read_text())
            if existing!={**fingerprint,"sha":sha(path)}:
                raise ValueError("resume")
            rec["files"][frame] = existing
            print("resumed",frame,flush=True)
            continue
        @torch.no_grad()
        def batch(indices):
            b = torch.tensor([prefix+[k]+suffix for k in indices],device="mps")
            mask = torch.ones_like(b)
            hidden = model(input_ids=b,attention_mask=mask).last_hidden_state
            return t.pool_project_normalize(hidden,mask,"mean",dense).cpu().numpy()
        start = time.monotonic()
        reference = batch(neutral)
        probe = batch(range(999,1031))
        vectors = []
        for j in range(999,30522,128):
            block = batch(range(j,min(j+128,30522)))
            if j==999:
                if np.min(np.sum(block[:32]*probe,axis=1))<.999:
                    raise ValueError("batch check")
            if not np.allclose(np.linalg.norm(block,axis=1),1,atol=1.e-5):
                raise ValueError("nonfinite")
            vectors.append(block-reference)
            if (j-999)%5120==0:
                print("frame",i,j-999,time.monotonic()-start,flush=True)
        with path.open("xb") as f:
            np.save(f,np.vstack(vectors))
        rec["files"][frame] = {**fingerprint,"sha":sha(path)}
        with receipt.open("x") as f:
            json.dump(rec["files"][frame],f)
    with (OUT/"frames.json").open("x") as f:
        json.dump(rec,f,indent=2)


if __name__=="__main__":
    encode()
