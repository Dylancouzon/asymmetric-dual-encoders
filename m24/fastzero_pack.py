"""D19. Convert trusted U57 assets once. Do not load executable code from a model."""
from pathlib import Path
import shutil
import sys
import numpy as np
from safetensors.numpy import save_file
from fastembed.common.safetensors_utils import load_safetensors
from term_native import OUT,TermZero,read,sha
from public_words import save

DEST = Path("work/m24/fastzero")
REF = "0d8b1f7acf732d6c79c30c0db51fde720dae232654ee9959c75e564427ee7703"


def pack():
    src = Path("m24/u57.json")
    if sha(src)!=REF or read(OUT/"build.json")!=read(src)["build"] or sys.byteorder!="little":
        raise ValueError("locked build")
    frozen = TermZero("terms2")
    a = dict(frozen.arrays)
    a["flags"] = a["flags"].view("<i2")
    DEST.mkdir(exist_ok=False)
    model = DEST/"model.safetensors"
    save_file(a,str(model))
    shutil.copyfile(OUT/"tokenizer.json",DEST/"tokenizer.json")
    b = load_safetensors(model,mmap=True)
    if sorted(a)!=sorted(b):
        raise ValueError("names")
    sizes = {}
    for k,v in a.items():
        x = b[k]
        if v.shape!=x.shape or v.dtype!=x.dtype or x.flags.writeable or not x.flags.aligned:
            raise ValueError(("layout",k))
        np.testing.assert_array_equal(x.view("u1"),v.view("u1"))
        sizes[k] = int(v.nbytes)
    meta = dict(u57=REF,source=sha(__file__),model=sha(model),tokenizer=sha(DEST/"tokenizer.json"),
                library=sha(OUT/"terms.dylib"),sizes=sizes,bytes=sum(p.stat().st_size for p in
                (model,DEST/"tokenizer.json",OUT/"terms.dylib")))
    save(DEST/"conversion.json",meta)
    print(meta)


if __name__=="__main__":
    pack()
