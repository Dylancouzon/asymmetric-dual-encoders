"""U29. Check the independent one-tokenizer prototype against the full U16 computation."""
from pathlib import Path
import json
import numpy as np

from local_zero import ExperimentalZero,sha,ROOT
from directions import norm
from probe_scores import evaluate
from rule_scores import models
from rules import flatten,predict
from screen import TASKS,TextEmbedding


def load(rec):
    encoder = ExperimentalZero()
    _,trees,_,tok = models()
    union = TextEmbedding("Qdrant/constella-zero",specific_model_path=str((ROOT/"words/union").resolve()),local_files_only=True)
    ptr,flat = encoder.arrays[2:4]
    rec.update(script=sha(__file__),build=encoder.build,u16=sha("m24/u16.json"),parity={})
    def check(name,texts):
        bags = [e.ids for e in tok.encode_batch_fast(texts)]
        actual = [e.ids for e in encoder.tok.encode_batch_fast(texts)]
        changed = []
        for i,(source,expanded) in enumerate(zip(bags,actual,strict=True)):
            ids = []
            for k in expanded[1:-1]:
                if k<30522:
                    ids.append(k)
                else:
                    ids.extend(flat[ptr[k-30522]:ptr[k-30521]].tolist())
            if source[1:-1]!=ids[:510]:
                changed.append(i)
        a = np.stack(list(union.query_embed(texts,batch_size=64)))
        ref = norm(a+predict(trees["correction"],*flatten(bags)))
        new = np.stack([encoder.encode(t) for t in texts])
        lengths = np.linalg.norm(new,axis=1)
        np.testing.assert_allclose(lengths,1,atol=1.e-6)
        rec["parity"][name] = dict(n=len(texts),mismatched_ids=len(changed),
                    max_abs=float(np.max(np.abs(ref-new))),max_l2=float(np.max(np.linalg.norm(ref-new,axis=1))),
                    l2_gt_1e_5=int((np.linalg.norm(ref-new,axis=1)>1.e-5).sum()))
        print(name,rec["parity"][name],flush=True)
        return dict(union_rules=ref,local=new)
    vocab = json.loads((ROOT/"words/union/tokenizer.json").read_text())["added_tokens"]
    examples = [""," ","[CLS] [SEP] [MASK]","नमस्ते","来週の金曜日","👋","x "*700,"!?!.","\x00","zero zero zero"]
    for i in np.linspace(5,len(vocab)-1,32,dtype=int):
        s = vocab[i]["content"]
        examples.extend([s,s.upper(),"–"+s+"?",s+"_x",s+"s",s+"—"+s,"ü"+s,s+"\u0301","["+s+"]",s+"9",
                         (s+" ")*520])
    check("boundary",examples)
    return lambda task,texts,z:check(task,texts)


if __name__=="__main__":
    evaluate("u29",load,[("local","v1"),("local","union_rules")])
    counts = {}
    with np.load("m24/u29.npz") as new,np.load("m24/u16.npz") as ref:
        for task in TASKS:
            orig = ref[task+"_union_rules"]
            np.testing.assert_array_equal(new[task+"_union_rules"],orig)
            counts[task] = int((new[task+"_local"]!=orig).any(1).sum())
    print("changed hit patterns",counts)
