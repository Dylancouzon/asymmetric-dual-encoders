"""G18. Private arm64 research artifact, only for the pinned local trusted build."""
import ctypes as ct
import mmap
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from safetensors.numpy import save_file
from fastzero import Assets,Terms,FIELDS,SIDE,MODELS,TermZero,ZeroQueries,LocalTextEmbedding,Tokenizer,load_safetensors
from public_words import read,save,sha
import row_io as io
from generalize import frozen

ROOT = Path("m24")
OUT = Path("work/m24/compact_zero")
MODEL = OUT/"model.safetensors"
TOKENIZER = OUT/"tokenizer.json"
LIB = OUT/"single.dylib"
LOCK = ROOT/"compact_build.json"
REMOVED = {"rest","residual","alpha"}


def pack(a):
    x = a["features"]
    key = a["tree"][...,0]
    v = a["threshold"]
    t = v.copy()
    bits = np.zeros((len(x),120),"u1")
    raw = np.ascontiguousarray(x[:,[0,4]]).view("u1")
    code = []
    pos = checks = 0
    for c in range(23):
        if c in (0,4):
            continue
        use = key==c
        thresholds = np.unique(v[use])
        width = len(thresholds).bit_length()
        if width>8 or pos+width>120:
            raise ValueError("layout")
        z = np.searchsorted(thresholds,x[:,c]).astype("u1")
        t[use] = np.searchsorted(thresholds,v[use])
        bits[:,pos:pos+width] = (z[:,None]>>np.arange(width))&1
        j,shift = divmod(pos,8)
        line = f"buf[{8+j}]"
        if shift+width>8:
            line += f" | (unsigned(buf[{9+j}])<<8)"
        code.append(f"out[{c}]=float((({line})>>{shift})&{2**width-1});")
        pos+=width
    packed = np.column_stack((raw,np.packbits(bits,axis=1,bitorder="little")))
    if packed.shape!=(len(x),23):
        raise ValueError("packing")
    np.testing.assert_array_equal(packed[:,:8],raw)
    restored = np.unpackbits(packed[:,8:],axis=1,bitorder="little")
    pos = 0
    for c in range(23):
        if c in (0,4):
            continue
        thresholds = np.unique(v[key==c])
        size = len(thresholds).bit_length()
        bins = restored[:,pos:pos+size]@(1<<np.arange(size))
        ref = x[:,c].astype("d")
        for i,split in enumerate(thresholds):
            np.testing.assert_array_equal(bins<=i,ref<=split)
            checks+=len(ref)
        pos+=size
    return packed,t,code,checks


def compile_reader(code):
    src = io.OUT/"slots.cpp"
    if sha(src)!=read(ROOT/"row_slots.json")["build"]["compiled"]:
        raise ValueError("S4 reader")
    s = src.read_text()
    start = s.index("    float steps[16];",s.index("static void probe("))
    end = s.index("static float predict_term",start)
    s = s[:start]+"""
    if(!first){ std::copy_n(a,dim,b); return; }
    float steps[16]; const float *step=fetch(m.scale+16*k,steps);
    uint8_t row[512]; const uint8_t *p=fetch(m.centers+512*k,row);
    for(int j=0;j<512;j++){
        b[2*j]=step[j/32]*((p[j]&15)-7);
        b[2*j+1]=step[j/32]*((p[j]>>4)-7);
    }
}
static void unpack_features(const Terms &m,int id,float *out){
    uint8_t buf[23];
    fetch(reinterpret_cast<const uint8_t*>(m.features)+23*id,buf);
    std::memcpy(out,buf,4);
    std::memcpy(out+4,buf+4,4);
"""+"\n".join(code)+"\n}\n"+s[end:]
    for old,new in [
        ("float row[23]; const auto *z=fetch(m.features+23*id,row);","float z[23]; unpack_features(m,id,z);"),
        ("float row[23]; std::copy_n(fetch(m.features+23*keys[i],row),23,x);","unpack_features(m,keys[i],x);")]:
        if s.count(old)!=1:
            raise ValueError(old)
        s = s.replace(old,new)
    cpp = OUT/"single.cpp"
    cpp.write_text(s)
    subprocess.run(io.FLAGS+[str(cpp),"-o",str(LIB)],check=True)
    return dict(source=sha(src),generated=sha(cpp),flags=io.FLAGS)


def build():
    if LOCK.exists() or MODEL.exists():
        raise FileExistsError("use a clean private directory")
    OUT.mkdir(mode=0o700,exist_ok=True)
    parent = frozen()
    a = {k:v for k,v in parent.arrays.items() if k not in REMOVED}
    a["flags"] = a["flags"].view("<i2")
    a["features"],a["threshold"],code,count = pack(a)
    info = compile_reader(code)
    save_file(a,str(MODEL))
    shutil.copyfile(io.DEFAULT/"tokenizer.json",TOKENIZER)
    check = load_safetensors(MODEL,mmap=True)
    if set(check)!=set(a):
        raise ValueError("names")
    for k,v in a.items():
        if v.dtype!=check[k].dtype or v.shape!=check[k].shape or check[k].flags.writeable:
            raise ValueError("layout")
        np.testing.assert_array_equal(check[k].view("u1"),v.view("u1"))
    files = {p.name:dict(sha=sha(p),bytes=p.stat().st_size) for p in (MODEL,TOKENIZER,LIB)}
    r = dict(source=sha(__file__),compiler=info,parent=sha(ROOT/"shared_row.json"),decisions=count,
             files=files,bytes=sum(z["bytes"] for z in files.values()),extra_rows=len(a["extra"]))
    save(LOCK,r)
    print(r,flush=True)


class Single(TermZero):
    def __init__(self):
        r = read(LOCK)
        if (sys.byteorder!="little" or r["source"]!=sha(__file__) or
            r["files"][TOKENIZER.name]["sha"]!=MODELS["tokenizer.json"] or
            any(sha(p)!=r["files"][p.name]["sha"] for p in (MODEL,TOKENIZER,LIB))):
            raise ValueError("requires the local validated G18 package")
        self.tok = Tokenizer.from_file(str(TOKENIZER))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=512)
        self.file = MODEL.open("rb")
        self.mapping = mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)
        self.arrays = a = {k:np.ndarray(t.shape,t.dtype,buffer=self.mapping,offset=t.offset)
                           for k,t in load_safetensors(MODEL,mmap=True).items()}
        if any(v.flags.writeable or not v.flags.aligned for v in a.values()):
            raise ValueError("alignment")
        a["flags"] = a["flags"].view("<u2")
        self.assets = Terms(Assets(*(a[k].ctypes.data for k in FIELDS),2),
                            *(None if k in REMOVED else a[k].ctypes.data for k in SIDE))
        run = ct.CDLL(str(LIB.resolve())).encode_rows
        run.argtypes = [ct.POINTER(Terms),ct.c_void_p,ct.c_int]+[ct.c_void_p]*5+[ct.c_int,ct.c_size_t]
        run.restype = ct.c_int
        start = np.frombuffer(self.mapping,dtype="u1").ctypes.data
        f = self.file
        self.run = lambda *values:run(*values,f.fileno(),start)


class CompactQueries(ZeroQueries):
    def warmup(self,lengths=None):
        with self._lock:
            if self._native is None:
                self._native = Single()


class CompactEmbedding(LocalTextEmbedding):
    EMBEDDINGS_REGISTRY = [CompactQueries]


if __name__=="__main__":
    if sys.argv[1]=="build":
        build()
    elif sys.argv[1]=="query":
        print(next(CompactEmbedding().query_embed(sys.argv[2])).tolist())
    else:
        raise ValueError("command")
