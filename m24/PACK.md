# S1 storage check

Measure the pinned D19 `model.safetensors` with single-threaded Zstandard levels 3 and 9. Verify each decoded stream against the original SHA-256. Report model bytes and package bytes with the original tokenizer and native library alongside them.

Separately represent the 23 static features for inference. Preserve columns 0 and 4 as FP32 because native query arithmetic reads their values. Encode each other column as the index of the first split threshold greater than or equal to the value. Use sorted unique FP64 thresholds from both frozen tree sets, with little-endian packed bit planes. Omit a column only when no tree split reads it. Decode the bins and verify every comparison against the original FP32 feature promoted to FP64. Keep the original tree and threshold arrays so a loader can recover the split indices.

Measure the exact serialized size of this alternative using Safetensors with an opaque feature tensor and a layout record. Verify its streamed compression independently. This representation preserves comparisons and the two raw columns. A new loader would be required to use it. No runtime, relevance, or memory measurement is part of S1.
