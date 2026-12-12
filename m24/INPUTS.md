# U57 terms2 inputs and release checks

The [model lock](LOG.md#model-lock-december-12-2026-at-0228-new-york-time) fixes one package. Its [build receipt](u57.json) records the native assets. The [input replay](d20.json) reproduced every extra lexical key and all 131,072 training token sequences. This replay used the original preparation code. It did not repeat teacher inference or fitting. The source notices below are for review before distribution.

## Sources for attribution

| Source | Use and record |
|---|---|
| Qdrant, [Constella Zero v1](https://huggingface.co/Qdrant/constella-zero/tree/d06c1cc2b0cbf77be922459bfffe063873e69a3b), MIT on the model card | We reused the tokenizer and int8 rows, adjusted lexical directions, and retained original rows for reconstruction. [Release identities](constella.json) cover both table formats. |
| NovaSearch, [stella_en_400M_v5](https://huggingface.co/NovaSearch/stella_en_400M_v5/tree/ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20), MIT on the model card | We used its prompted query embeddings offline for single terms, shuffled word groups, and screened questions. The frozen document encoder uses mean pooling and the 1,024-dimensional projection. [File hashes](transfer_pins.json) pin its implementation. |
| English Wikipedia contributors, [December 1, 2026 title export](https://dumps.wikimedia.org/enwiki/20261201/), [Wikimedia terms](https://dumps.wikimedia.org/legal.html), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | We reduced main-namespace titles to counts of individual words and alphanumeric forms. Counts informed vocabulary selection and term weights. We also generated short strings and numbers. The 131,072 generated derivatives from U48 are excluded from U57. |
| Rajpurkar, Zhang, Lopyrev, and Liang, [SQuAD](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | We selected 65,536 training questions. The term predictors use Stella-derived targets. No answer or passage supervision entered this step. |
| Amazon Science, [Shopping Queries Dataset](https://github.com/amazon-science/esci-data), [Apache 2.0](https://github.com/amazon-science/esci-data/blob/main/LICENSE), [pinned ESCI files](https://huggingface.co/datasets/tasksource/esci/tree/8113b17a5d4099e20243282c926f1bc1a08a4d13) | We selected 65,536 US training queries. US test queries supplied exclusions only. No product text or judgment entered the fit. |

The [U54 preparation](natural_input.py) rejects the M7 held-out IDs, duplicate or excluded normalized questions and token bags, and four-word sequences shared with development. It verifies compatibility with the prompted teacher tokenizer. The [U56 receipt](u56.json) contains source hashes, IDs as aggregate digests, selected counts, and the teacher prompt. U57 does not import earlier experimental corrections learned from the historical query mix. Development data informed design and selection. All new transfer data stayed outside fitting.

## Outstanding decisions

1. Preserve all relevant notices in the eventual model card and distribution. Apply the project's [recorded position on attribution](../research/m7-data-licensing.md). Have the release owner check the notices and the terms for derived weights, teacher outputs, tokenizer, and runtime dependencies. The declared licenses alone do not constitute commercial clearance.
2. Document inherited teacher and v1 exposure separately from the new training inputs. The [historical availability audit](../m15/PROVENANCE_AUDIT.md#what-is-outside-git-or-still-incomplete) identifies an unavailable fitting list. The new inventory and transfer overlap checks cannot certify past training exclusions.
3. Keep the native library in the trusted runtime. Review packaged code on each supported architecture, including precision, malformed inputs, concurrency, startup and memory. The local adapter requires this particular Mac build. A clean installation cannot use it through the stock FastEmbed registry.
4. Keep evidence from adaptive tasks separate from external transfer. Any future candidate needs fresh evidence. No repeated selection on these measurements can establish broad generalization.
