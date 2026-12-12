"""Integration check against the independent experiment and unmodified FastEmbed main."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fastembed import TextEmbedding
from build_table import build_table
import shared as s
from fold import inputs


def main():
    texts = json.loads(Path("work/m15_1/fit_texts.json").read_text())
    ids = np.random.default_rng(20261211).permutation(len(texts))[:4096]
    calibration = [texts[i] for i in ids]
    data, docs = inputs("fiqa")
    ref = json.loads(Path("m24/fold.json").read_text())["sets"]["fiqa"]
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)/"model"
        for invalid in [docs[:1],np.zeros((2,1024)),np.full((2,1024),np.nan),docs[:2,:512]]:
            try:
                build_table(s.snap, ["a","b"], invalid, calibration, dest)
            except ValueError:
                assert not dest.exists()
            else:
                raise AssertionError("invalid vectors accepted")
        info = build_table(s.snap, data["doc_texts"], docs, calibration, dest)
        try:
            build_table(s.snap, [], docs, calibration, dest)
        except FileExistsError:
            pass
        else:
            raise AssertionError("existing output accepted")
        model = TextEmbedding("Qdrant/constella-zero",specific_model_path=str(dest),local_files_only=True)
        assert type(model.model).__name__ == "SqrtTfStaticEmbedding"
        v = np.stack(list(model.query_embed(data["q_texts"],batch_size=32)))
        scores = s.score(v,data["q_ids"],docs,data["doc_ids"],data["qrels"])
        ndcg = float(np.mean([scores.get(i,0.) for i in data["q_ids"]]))
        assert abs(ndcg-ref["ndcg"]["folded_int8"])<.0005
        print(dict(info,ndcg=ndcg,original=ref["ndcg"]["folded_int8"],
                   sha=s.sha_file("m24/build_table.py")))


if __name__=="__main__":
    main()
