"""S1 frozen D19 transfer compression and static split-preserving packing."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np


ROOT = Path("m24")
ASSETS = Path("work/m24/fastzero")
MODEL = ASSETS / "model.safetensors"
TOKENIZER = ASSETS / "tokenizer.json"
LIBRARY = Path("work/m24/term_native/terms.dylib")
OUT = ROOT / "pack_check.json"
RAW_COLUMNS = {0, 4}
CHUNK = 1024 * 1024


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_header(path, sizes):
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
        start = stream.tell()
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if tensors.keys() != sizes.keys():
        raise ValueError("tensor identity")
    fields = sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0])
    tail = 0
    for name, spec in fields:
        first, last = spec["data_offsets"]
        if first != tail or last - first != sizes[name]:
            raise ValueError(("invalid layout", name))
        tail = last
    if start + tail != path.stat().st_size:
        raise ValueError("model size")
    return start, header.get("__metadata__", {}), fields


def load_tensor(start, fields, name, label, dtype):
    spec = dict(fields)[name]
    first, last = spec["data_offsets"]
    if spec["dtype"] != label or np.prod(spec["shape"]) * np.dtype(dtype).itemsize != last - first:
        raise ValueError(name)
    return np.memmap(MODEL, mode="r", dtype=dtype, offset=start + first, shape=tuple(spec["shape"]))


def thresholds_by_feature(tree, threshold):
    if tree.shape != (2, 64, 61, 3) or threshold.shape != (2, 64, 61) or not np.isfinite(threshold).all():
        raise ValueError("tree shape or threshold")
    splits = [[] for _ in range(56)]
    for nodes, values in zip(tree.reshape(-1, 61, 3), threshold.reshape(-1, 61), strict=True):
        pending = [(0, 0)]
        seen = set()
        while pending:
            node, depth = pending.pop()
            if not 0 <= node < 61 or node in seen:
                raise ValueError("tree layout")
            seen.add(node)
            feature, left, right = nodes[node]
            if feature == -1:
                continue
            if not 0 <= feature < len(splits) or depth >= 6:
                raise ValueError("split layout")
            splits[feature].append(values[node])
            pending.extend(((left, depth + 1), (right, depth + 1)))
    return splits


def pack_features(features, splits):
    rows, width = features.shape
    if width != 23 or not np.isfinite(features).all():
        raise ValueError("static features")
    payload = bytearray()
    columns = []
    decisions = 0
    for i in range(width):
        values = features[:, i].astype("<f4")
        thresholds = np.unique(splits[i])
        first = len(payload)
        mode = "raw" if i in RAW_COLUMNS else "index"
        width_bits = 32 if mode == "raw" else len(thresholds).bit_length()
        if mode == "raw":
            payload.extend(values.tobytes())
            decoded = np.frombuffer(payload[first:], dtype="<f4")
            np.testing.assert_array_equal(decoded.view("<u4"), values.view("<u4"))
            for threshold in thresholds:
                np.testing.assert_array_equal(decoded.astype("f8") <= threshold, values.astype("f8") <= threshold)
        elif width_bits:
            reference = values.astype("f8")
            bins = np.searchsorted(thresholds, reference, side="left")
            for bit in range(width_bits):
                payload.extend(np.packbits((bins >> bit) & 1, bitorder="little"))
            plane_bytes = (rows + 7) // 8
            planes = np.frombuffer(payload[first:], dtype="u1").reshape(width_bits, plane_bytes)
            bits = np.unpackbits(planes, axis=1, count=rows, bitorder="little")
            decoded = np.zeros(rows, dtype="i4")
            for bit, plane in enumerate(bits):
                decoded |= plane.astype("i4") << bit
            np.testing.assert_array_equal(decoded, bins)
            for index, threshold in enumerate(thresholds):
                np.testing.assert_array_equal(decoded <= index, reference <= threshold)
        else:
            mode = "unused"
        decisions += rows * len(thresholds)
        columns.append(dict(column=i, mode=mode, bits=width_bits, thresholds=len(thresholds),
                            splits=len(splits[i]), offset=first, bytes=len(payload) - first))
    return payload, dict(rows=rows, columns=columns, comparisons=decisions)


def chunks(path):
    with path.open("rb") as stream:
        while data := stream.read(CHUNK):
            yield data


def candidate(start, metadata, fields, payload, layout):
    header = {"__metadata__": dict(metadata, static_features=json.dumps(layout, separators=(",", ":")))}
    offset = 0
    for name, spec in fields:
        if name != "features":
            first, last = spec["data_offsets"]
            header[name] = dict(spec, data_offsets=[offset, offset + last - first])
            offset += last - first
    header["features_packed"] = dict(dtype="U8", shape=[len(payload)], data_offsets=[offset, offset + len(payload)])
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    yield struct.pack("<Q", len(raw)) + raw
    with MODEL.open("rb") as stream:
        for name, spec in fields:
            if name == "features":
                continue
            first, last = spec["data_offsets"]
            stream.seek(start + first)
            remaining = last - first
            while remaining:
                data = stream.read(min(remaining, CHUNK))
                if not data:
                    raise ValueError("truncated tensor")
                remaining -= len(data)
                yield data
    for offset in range(0, len(payload), CHUNK):
        yield payload[offset:offset + CHUNK]


def transfer(parts, level):
    def copy(source, writer=None):
        digest = hashlib.sha256()
        size = 0
        for block in source:
            if writer is not None:
                writer.write(block)
            digest.update(block)
            size += len(block)
        return dict(bytes=size, sha256=digest.hexdigest())

    def push(source, writer):
        with writer:
            return copy(source, writer)

    def blocks(stream):
        while block := stream.read(CHUNK):
            yield block

    with subprocess.Popen(["zstd", "-q", f"-{level}", "-T1", "--check", "-c"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as compress:
        with subprocess.Popen(["zstd", "-q", "-d", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as decode:
            with ThreadPoolExecutor(max_workers=2) as workers:
                raw = workers.submit(push, parts, compress.stdin)
                packed = workers.submit(push, blocks(compress.stdout), decode.stdin)
                output = copy(blocks(decode.stdout))
                original = raw.result()
                archived = packed.result()
            if compress.wait() or decode.wait() or original != output:
                raise ValueError("zstd byte round trip")
    return dict(level=level, uncompressed=original, compressed=archived, decoded=output)


def run():
    start_time = time.monotonic()
    if OUT.exists() or sys.byteorder != "little":
        raise ValueError("existing receipt or host byte order")
    receipt = json.loads((ROOT / "d19.json").read_bytes())
    expected = receipt["conversion"]
    if json.loads((ASSETS / "conversion.json").read_bytes()) != expected:
        raise ValueError("D19 conversion")
    actual = {k: sha(p) for k, p in (("model", MODEL), ("tokenizer", TOKENIZER), ("library", LIBRARY))}
    if any(expected[k] != v for k, v in actual.items()) or expected["source"] != sha(ROOT / "fastzero_pack.py"):
        raise ValueError("frozen source")
    sizes = {k: p.stat().st_size for k, p in (("model", MODEL), ("tokenizer", TOKENIZER), ("library", LIBRARY))}
    if sum(sizes.values()) != expected["bytes"]:
        raise ValueError("package bytes")
    start, metadata, fields = read_header(MODEL, expected["sizes"])
    features = load_tensor(start, fields, "features", "F32", "<f4")
    tree = load_tensor(start, fields, "tree", "I32", "<i4")
    threshold = load_tensor(start, fields, "threshold", "F64", "<f8")
    splits = thresholds_by_feature(tree, threshold)
    payload, layout = pack_features(features, splits)
    extra = sizes["tokenizer"] + sizes["library"]
    original = [transfer(chunks(MODEL), level) for level in (3, 9)]
    for z in original:
        if z["uncompressed"] != dict(bytes=sizes["model"], sha256=actual["model"]):
            raise ValueError("original uncompressed model")
        z["transfer_package_bytes"] = z["compressed"]["bytes"] + extra
    packed = transfer(candidate(start, metadata, fields, payload, layout), 3)
    packed["transfer_package_bytes"] = packed["compressed"]["bytes"] + extra
    packed["installed_package_bytes"] = packed["uncompressed"]["bytes"] + extra
    result = dict(
        method=sha(ROOT / "PACK.md"), d19=sha(ROOT / "d19.json"), script=sha(__file__),
        implementation={name: sha(ROOT / name) for name in ("fastzero.py", "fastzero_pack.py", "term_native.py", "term_native.cpp")},
        zstd=subprocess.check_output(["zstd", "--version"], text=True).strip(), numpy=np.__version__,
        assets=actual, asset_bytes=sizes, tensor_bytes=expected["sizes"], original_package_bytes=expected["bytes"],
        original_zstd=original, static_raw_bytes=int(features.nbytes), static_packed_bytes=len(payload),
        layout=layout, packed_zstd=packed, seconds=time.monotonic() - start_time,
    )
    if result["seconds"] > 300:
        raise TimeoutError("S1 cap")
    with OUT.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("original_package_bytes", "static_raw_bytes", "static_packed_bytes", "seconds")}))


if __name__ == "__main__":
    run()
