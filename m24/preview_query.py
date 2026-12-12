"""Local D19 preview command, launched with isolated Python on this Mac."""
import json
import os
from pathlib import Path
import sys


def main():
    if len(sys.argv)<3:
        raise SystemExit("Usage: query 'one query' ['another query' ...]")
    root = Path(__file__).resolve().parent
    os.chdir(root)
    sys.path[:0] = [str(root/"m24"),sys.argv[1]]
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",ORT_DISABLE_TELEMETRY="1")
    from fastzero import LocalTextEmbedding
    encoder = LocalTextEmbedding()
    for vec in encoder.query_embed(sys.argv[2:]):
        print(json.dumps(vec.tolist(),allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    main()
