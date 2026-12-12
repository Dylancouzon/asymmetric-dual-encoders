# M24 experiment log

## December 11, 2026

All results here are exploratory. Each macro gives equal weight to each dataset. The exact-search comparisons use identical frozen Stella document vectors within each dataset.

1. Decomposed existing scores on 12 nonreserved datasets. Both systems found judged relevant documents on queries accounting for 61% of the net gap. See [diagnostic.json](diagnostic.json).
2. Measured per-query teacher-assisted token weighting. Nonnegative projection improved the four-set mean by 0.0210. ArguAna contributed most of the gain. This requires Stella online and only diagnoses possible improvements.
3. Tested cheap conditional scalars and class-pair vectors on the Mac. See [context notes](context.md) and [class-pair notes](pairs.md).
4. Tested collection-specific posting statistics. Two separately normalized sums with weight 0.25 improved all four datasets, from 0.4205 to 0.4539. Weight 0.5 gave 0.4530. A control using only inverse document frequency gave 0.4278. See [lexical.json](lexical.json).

### Next test, written before the two additional sets

Use the 0.25 mixture on FiQA and TREC-COVID without changing it. Compare a single int8 table by replacing the ratio of the two query norms with its median on 4,096 fixed unlabeled M15.1 training queries. Keep square-root counts, special rows, and the v1 loader. Include an IDF-only control and a control that breaks the document-to-term association. Record any regressions. This extends a pilot on known benchmarks. It cannot confirm generalization.

### Scale check, written before scoring NQ

Keep the same coefficient and 4,096 calibration texts. Use exact search on all 2,681,468 NQ documents and 3,452 queries. Compare v1, the single folded int8 table, and the matched IDF control. Check the cached vectors, document order, and scores against the existing NQ receipt. Benchmark encoding separately. NQ is known-test and its questions have a different distribution from the six. Use no NQ labels during construction.

### Update sensitivity, planned after the scale check

Test how much of the gain depends on including the relevant documents when computing term statistics. Split FiQA and SciFact documents at random into two equal parts. Build a separate table on each half. Search the entire collection both times. For queries with one judged relevant document, compare the half containing that document with the other half. Use labels only for analysis after both rankings exist. This simulates incomplete coverage, not chronological drift.

### Results and implementation checks

- [Six sets](fold.json) improved from 0.4339 to 0.4766. The two additional sets improved from 0.4609 to 0.5187. Every individual dataset improved.
- [NQ](nq.json) improved from 0.5173 to 0.5317. The single-table coefficient used the same calculation as on the six.
- [FastEmbed main](fastembed_main.json) matched the reference within 4.48e-8 over 4,110 inputs. The single-query prototype reduced median encoding time from 36.29 to 31.79 microseconds on the adapted table. No upstream files changed.
- [The FiQA graph](check_graph.json) recovered +0.0413 nDCG@10 using the standard FastEmbed path. Both median requests took about 0.57 ms.
- [Partial coverage](coverage.json) helped even when the build excluded the only judged relevant document. Including it helped more.
- The standalone builder reproduced the exact FiQA result with FastEmbed. No corpus-specific table was retained. The Mac ran all jobs. The WSL host appeared offline.

The first teacher probe used a Git blob ID as a SHA-256. We verified the Git ID separately and pinned the file hash. The offline datasets loader lacked the TREC-COVID Arrow cache. We used the matching local Parquet and public frozen labels. The initial summary indexed a dictionary as a list. The corrected run reproduced the individual scores and generated the complete receipt. The first six query-ID inspections were logged retrospectively. Later reads used the existing automatic audit trail.

## December 11, 2026. Scope correction before the universal experiments

Dylan requires one published model. Exclude all previous M24 results from selection. The earlier choice to tune on known tests makes those results unsuitable for a model decision. Keep the scores and code for the audit trail. Use the Mac only. Run quick experiments first, then review tangible findings. Leave all earlier protected surfaces closed.

### U1. Can a fixed table recover lexical matching?

Use only released v1 and the frozen teacher to build each model. Compare equalized row norms, partial removal of common directions, and a lexical correction. For the latter, encode every vocabulary ID as its own Stella document. Center these vectors across the vocabulary and blend their unit directions into v1. Compare the same construction using isolated prompted query vectors. Test small and moderate mixtures. Quantize each alternative once. Use the same bytes for every task. No data from the tasks may enter a build.

Use two development tasks outside BEIR. Score all SQuAD v1 validation questions against every distinct context. Count only the source paragraph. For ESCI, take the first 1,024 unique US query IDs in SHA-256 order of decimal ID across all four test shards. Pool all their products, use titles only, and count every Exact judgment. Report missing titles and zero-positive queries. Exclude zero-positive queries from the mean. Use exact normalized dot product, deterministic ties, nDCG@10, and per-task differences against v1. Retain paired per-query results. These are development proxies. Both sources contributed training splits to v1. Neither gives exhaustive judgments or independent release evidence. Limit the first screen to 20 minutes. Review a promising gain before relying on it.

The default environment failed before the first vector with a Transformers v5 attention-mask argument error. Use the existing M15.1 Mac environment for Stella. A metadata check found multiple titles for 328 product IDs, with no inconsistent judgments per query and product. Before scoring, choose the lexicographically first nonempty title per ID regardless of the judgment. For U1, keep IDs below 999 unchanged. Test norm exponents 0, 0.5, and 1.5 relative to the median, half removal of the top eight centered row directions, and centered document or query unit directions at 0.15 and 0.5 times each row norm.

### U1 extension, before any scores

Add the M7 development forums for physics and programming. Both have prior selection exposure. They test transfer beyond the v1 training source families. Keep every query, every positive, and enough other documents to reach 4,096 documents per forum. Sort additional document IDs by SHA-256. Use complete text with normal Stella truncation. This creates two easier, reduced development tasks. Report all four differences separately. Use no scores from any previous test.

### U2. Teach Zero to separate similar terms without a corpus

After the first two U1 tasks and before either forum score, test a different training signal. For each vocabulary ID from 999 on, use its isolated Stella document vector as the target. Train one contrastive update against the entire isolated document vocabulary. Include a soft target using Stella's prompted query distribution and a control that only subtracts the confusing terms. Start from v1 including its two special rows. Use temperature 0.05, and project the update onto the tangent plane of the original lexical row. Keep its norm fixed. Compare steps 0.25 and 1.0. Keep all eight U1 alternatives and evaluate the six U2 alternatives across all four tasks. This is an adaptive development search. Stop after 10 minutes for this screen.

### U3. Share evidence between spelling variants before serving

After U2 on SQuAD and ESCI, before forum scores, test a different route. Treat inflected and hyphen-free English word forms as related only where both exist as standalone tokens. Use no external dictionary. Compare spelling alone against a filter that also requires agreement in Stella document space. Move each row 25% or 50% toward its neighbors and keep its norm. Include two controls scaling all continuation rows by 0.75 or 1.25. Use the same four development tasks. Cap this test at five minutes.

### Descriptive uncertainty

For the complete U1 to U3 screen, retain all paired outcomes. Verify task, query, comparator, tokenizer, and artifact identity across runs. Compute 5,000 paired bootstrap draws per task with seed 20261211. Resample SQuAD by article title to account for shared context. Elsewhere resample queries. Combine draws with equal task weights. Report pointwise 95% ranges as diagnostics only. Multiple adaptive comparisons, overlapping products and forum documents, prior selection, and domain choice prevent confirmatory interpretation. Use the lowest task delta alongside the mean.

### D1. Where would following Stella help?

After the U1 to U3 comparison, run Stella with its official retrieval prompt on the same queries. Reuse all document vectors and the exact scorer. Compare against the same v1 hit receipts. Split the mean difference into the positive and negative contributions across questions. Report the mean and paired uncertainty under the same sampling scheme. Treat this as an analysis of potential supervision, never as an online route or a ceiling on supervised learning. Budget five minutes on the Mac.

### D2. External tests of Constella Zero v1 and its teacher

On December 11 Dylan allowed additional external evaluation data. Test the released v1 table against the prompted Stella encoder on the complete MLQuestions dev split and TempReasonL1 test split from MTEB. These probe technical answer matching and date arithmetic. Neither dataset enters training, candidate selection, or calibration. Use both full corpora, exact nDCG@10, and the same prompt and pooling as D1. Verify binary judgments, query coverage, document references, and place titles before text when present. Check normalized query overlap with the four M24 development tasks. Keep the older protected files closed. No claim about independence from teacher training. Use no new publication claim. Cap this diagnostic at ten minutes.

Pre-score data audit found identical document texts under multiple IDs in MLQuestions. For 415 of 1,500 questions, another ID has the same text as the positive. Retain all official judgments and add a sensitivity check that collapses byte-identical formatted documents to their first sorted ID. Remap positives to that ID. Show both analyses. For both tasks count query collisions after Zero tokenization and pooling, including how often they map to different positive texts.

### D2 robustness check, after the external results

Reconstruct both D2 metrics using direct rank counting against each single positive. Check the released NumPy encoder and float64 dot products using the same cached document vectors. Keep the original FastEmbed float32 results primary. Report any sensitivity, particularly from duplicate documents. The two independent code paths use the same source loader.

### Outcomes and review

See [all development variants](comparison.json), [D1](teacher_check.json), [D2](external.json), and the [float64 rank check](check_external.json). No variant improved all four tasks. The two forum source files matched the M7 development manifest for IDs, document texts, and judgments. The published Qdrant snapshot, weight hashes, and tokenizer Git blob matched the local base. D2 used no training, tuning, or adapter. The second implementation matched every top-ten positive rank. The Mac completed all runs.

One independent essential-only review checked the D2 duplicate and date findings. I checked the reported access log against the brief. The reviewer read the global and project CLAUDE.md, instructions-m24.md, this log, prepare.py, forums.py, external_data.py, external.py, universal.py, screen.py, compare.py, constella.json, and external.json only. No protected reads, edits, network, or tests. No result-changing issue. I retained the similarity of the two gaps as a descriptive observation. The review covered only this diagnostic. No registered trial or release review took place.

## December 11, 2026. V2 proceeds independently of the paper

Dylan authorized local work on the Mac and optional WSL. The historical Linux node appeared offline. The Mac has the pinned model, development vectors, and approved training source. Use this machine now. No release or publication.

### U4. Selective supervision on real judged pairs

Question: does selectively learning Stella's ranking help the same Zero table generalize beyond its training source? Compare v1 against matched training runs with hard labels only, labels plus Stella on all pairs, and labels plus Stella only where v1 misorders the pair and Stella orders it correctly. Freeze the tokenizer, count rule, 1024 dimensions, and special rows. Export one int8 file for each arm and evaluate it unchanged across the four U1 tasks. This is a small adaptive experiment. No confirmation. Stop this pilot after 15 minutes.

Use only the M7-pinned tasksource/esci train split (US, Exact vs Irrelevant, titles only). Respect M7's held-out query rule. Exclude exact normalized development texts, overlapping question n-grams, duplicate query bags, and development product IDs. Use the four M24 development tasks for exclusion, without consulting their scores. Select up to 8,192 queries by hash, at most two products per class per query. Form every retained positive-negative combination. Keep D2 and all protected data closed. This sample lacks the historical full protected-set screen. Use it for method development only. No pilot weights are releasable. Record actual training sizes and how often each supervision rule activates.

Use binary cross entropy on cosine margin divided by 0.05. Add an equal-weight soft teacher loss on eligible pairs with the same denominator as the hard loss. Match the number of passes and batch order. Also test matched-count random teacher supervision to separate selection from dosage. Track the effective drift of v1 rows. Exact nDCG@10, equal-weight development mean and worst task delta, all changes reported. Use the U1 paired interval method. Check cheap pilot mechanics before larger training.

Before any U4 scores, add a hard-label replay control. On pairs where v1 is wrong and Stella is right, the soft term can simply increase the weight of a known mistake. Test that explanation by doubling the hard loss on precisely those pairs. Train four full-batch steps with one common learning rate. Scale the first hard-only step to 1.25% relative RMS over active rows, after inverse square-root token frequency preconditioning. Limit cumulative row movement to 10% of its initial norm. Fix eligibility masks at v1. Use seed 20261211 for the random control. Score one final checkpoint per arm. Quantize before any retrieval comparison.

### U4 result and U5 plan

The four-task mean changed by +0.00001 with selective supervision. On these shopping training pairs, Stella corrected 596 v1 errors but made 856 errors where v1 was right. V1 has seen training from this source. These are in-sample counts. The tiny activation rate offers little leverage. Retain all five results in u4.json. No evidence of an upgrade.

U5 changes the training source and contrast. Can full-list training on the approved SQuAD train split offer more useful supervision? Use 2,048 distinct source paragraphs in hash order and up to 8,192 questions in ID hash order. Apply M7 held-out rules and exclude M24 development texts, normalized query matches, shared question grams, and duplicate token bags. Use the source paragraph as positive. Treat all other paragraphs as unjudged alternatives. Compare hard cross entropy, hard plus Stella distribution everywhere, hard plus Stella distribution when Stella corrects v1's wrong top one, matched random, and hard replay. Keep U4 optimizer settings and temperature. Also test teacher-only learning to diagnose whether hard supervision helps. Run on the Mac for at most ten minutes. Preserve the same int8 path and four exploratory evaluation tasks. This is not a comparison between data sources under matched training conditions.

### U5 robustness check, before repeat runs

U5 hard labels plus all teacher distributions gave +0.00118 across four development tasks, with a pointwise interval of −0.00018 to +0.00252. All four point estimates were positive. One development screen cannot establish improvement. The original random 2,048 paragraphs span most of the 442 training articles. They leave too few untouched articles to match the bank size. Instead prepare B and C from two disjoint halves of the article titles, split by alternating SHA-256 order. Exclude original U5 paragraphs and query bags from both. No overlap of article titles between B and C. Both can share titles with U5. Use the same sampling rule and loss for the labels and every arms. Keep all training outcomes. Test against the same v1, task by task, and report paired every-minus-labels differences. These repeats vary the training sample only. No new test surface. Budget ten minutes on the Mac.

### U5 control for learning rate

After B and before C scores, check whether the improvement simply comes from a larger update. On all three samples repeat labels alone with the learning rate chosen by bisection to match final pre-quantization drift of the labels-plus-Stella arm. Use training statistics only. Keep the same four steps, cap, corpus, and scoring. Report both controls regardless of sign. This extra diagnostic is exploratory. Allow five minutes.

### U5 independent review and overlap sensitivity

The reviewer found a mismatch between the shorthand in the log and the code. The U4 and U5 exclusion compared four-word sequences only between two short questions and eight-word sequences only between two long questions. It did not check four-word sequences across the eight-word length boundary. I verified the code and audited the reported access log. The reviewer read only the global and local CLAUDE.md, instructions-m24.md, this log, judgments, paragraphs, listwise, selective, prepare, forums, screen, universal, compare, test_listwise, and the U5 summary and source and forum JSONs. No other data access. The reviewer found no other material issue.

Before the overlap counts, audit all four training samples against all four development sets. Count normalized matches, same token bags, shared eight-grams, shared four-grams across lengths, and any four-gram overlap. Repeat the main comparison of full teacher plus labels and labels alone on the three paragraph banks after excluding every query sharing any four-gram. Preserve document vectors, which use disjoint paragraphs. This stricter diagnostic will overexclude generic wording. It cannot certify historical protected-set screening. Retain the original results. Compare against v1 on the same development tasks. Budget five minutes.

The overlap sensitivity reran all three SQuAD samples. The reviewer passed the focused recheck of the code and counts. I verified the reported access list against the brief. It comprised the two CLAUDE files, this log, overlap.py and its JSON, judgments, paragraphs, listwise, forums, and prepare only. Original and stricter results remain exploratory. No release review has occurred.

### D3. Which capacity limit matters at +0.020?

Dylan set a minimum average gain of +0.020 and accepts incremental gains that survive testing. Use absolute four-task macro nDCG@10 against v1 for development. This choice is an interpretation of the target. Later confirmation requires fresh domains. The U5 results fall far short. Stop tuning the loss.

Before observing D3, ask whether better weighting alone has enough room. Project each prompted Stella query onto the cone of v1 rows present in the query by nonnegative least squares. Also try signed least squares. Test what happens if we add only the orthogonal residual outside the existing rows to the original v1 vector. Check 25% and 50% residual strength plus full strength. Include full Stella as a reference. Measure exact scores, teacher alignment, and conflicting orderless query bags with disjoint known positives. These diagnostics use teacher outputs at query time. None is a candidate or a bound on nDCG. The least-squares optimum is for teacher approximation only. Do not train on these queries or use labels to compute vectors. Budget five minutes.

### U6. Add new directions using a second static lookup

D3 measured +0.00600 for nonnegative teacher projection, +0.00486 for signed projection and +0.03577 for adding one quarter of the component outside the span. These require online Stella. They diagnose a limitation of reweighting existing rows. They neither establish achievable gains nor rule out other retrieval objectives.

Before testing any new architecture, train a second static table on the four strictly filtered training samples. Predict the component of Stella outside each training query's v1 rows. Give each token a fixed 128-byte code from random projections of its v1 row. Sum the codes, threshold by sign and group into 32 four-bit lookups. Compare orderless codes against codes that also weight tokens by relative position. The ordered variant uses the same global sums in half its lookups and the first-minus-last contrast in the rest. All projections and fitting happen offline. Regress the missing vectors onto these lookup IDs with ridge penalty 256. Quantize both the codes and correction rows to int8. Test a full predicted correction without tuning. Include a mean-vector control and check for an improvement in teacher approximation. Preserve all four task results and paired query outcomes. This prototype changes the pooling implementation and is outside stock FastEmbed. Test whether it warrants integration. Budget five minutes. No task-specific tables, teacher at inference, or online matrix multiplication.

D3 review found no material issue. I checked the reported access list against the brief. It contained the global and project CLAUDE files, instructions-m24.md, this log, capacity, universal, screen, prepare, forums, compare, teacher_check, and capacity.json only. The reviewer verified the projection and cautioned against reading either diagnostic as a deployable improvement.

U6 trained on 27,329 questions after strict exclusions. The extra lookups hurt mean nDCG@10 even though cosine rose on all four tasks. Stop this design. Verify sensitivity to order on a synthetic reversal and independently reconstruct D3's signed projection on a sample. Record these as implementation checks only.

The synthetic projection test initially assumed that normalizing the zero NNLS solution returns the v1 vector. The code explicitly falls back to v1. The corrected test checks the optimality condition and fallback separately. No real query had zero as the NNLS optimum. A separate pseudoinverse matched 128 sampled projections to within 3e-15. The ordered U6 path distinguishes the synthetic reversal. This is a mechanics check only.

### D4. Can static phrase lookups provide the missing context?

Before spending time fitting more architectures, estimate the potential and coverage of a four-token phrase table. Partition each development query from the left into blocks of four ordinary WordPiece IDs. Keep final short blocks. Encode each block separately with the same prompted Stella, once, for this diagnostic only. Compare normalized sums of block vectors weighted by the v1 block norm, and v1 plus the weighted component of each block outside its own v1 token span. Use the original full-query norm as scale for that correction. No teacher access or development-derived dictionary can enter a published model.

Compare perfect access to those vectors against an eligibility mask built only from contiguous one- to four-token windows of the 27,329 strictly filtered training queries. Count exact keys, token coverage, and full-query coverage. In the masked correction, missing keys contribute zero. The mask takes eligible keys only from the filtered training queries. Development text can exclude training queries and thus reduce coverage. Match the same token ID sequences at inference, without using document vectors for routing. Keep every arm, including single-block questions which can amount to evaluating Stella itself under perfect coverage. Report results by length. This tests whether investment in offline phrase encodings is plausible. No new fit on evaluation data. Time cap ten minutes on Mac.

D4 review confirmed the two estimates and identified one qualification. The original text said that evaluation queries never influence eligibility. More precisely, development questions exclude training questions during screening. This can reduce phrase coverage. All eligible keys come from the remaining training data. The reviewer accessed only the global and local CLAUDE files, instructions-m24.md, this log, blocks.py, block_scores.py, overlap.py, universal.py, screen.py, prepare.py, forums.py, compare.py and blocks.json. I checked that list against the brief. Treat +0.03192 with perfect coverage as diagnostic only. The four filtered samples deliver −0.00242.

### U7. Can decision trees replace the embedding table?

Dylan opened the query architecture while preserving the existing Stella index and standard Qdrant retrieval. Test a compiled ensemble of scalar regression trees that directly computes each output coordinate from binary text features. Its input uses BERT token IDs, adjacent pair hashes, boundary indicators, and length. The standalone path has no token-vector table. Train a second set to predict Stella minus v1, testing whether rules can help when exact lexical evidence is already available. Use the same 27,329 training queries as U6 and the same four development tasks. No inference on documents, no matrix multiplies or teacher at query time. This is CPU work. Measure it against the v1 FastEmbed API at batch one. Use four boosted depth-eight trees per output with minimum eight training rows per leaf and shrinkage 0.5. Verify predictions with an independent interpreter. A poor result measures this fit on these inputs only. Budget ten minutes. Record the timings separately from quality.

### U7 timing and Qdrant compatibility

On this Mac, compare batch-one query encoding on a fixed sample of 128 queries per development task with three interleaved warm passes. Time tokenization, feature generation, evaluation, and normalization. Use FastEmbed for v1. The correction timing includes the two calls in the prototype. Use exact quality on all four tasks separately. To isolate Qdrant mechanics, use an unmodified temporary copy of the existing 57,638-point binary index. Send 32 vectors from each of the four development samples through ordinary dense query_points. Measure top-ten overlap with exact original-vector retrieval on this same graph. Compare defaults, ef 64 with 2x oversampling and rescoring, ef 256 with 4x and rescoring, and ef 256 ignoring quantization. Use v1 for the sweep and smoke both rule paths. No benchmark queries or relevance labels from the index collection. This is a deployment check with unrelated queries, never model quality. Keep the original storage untouched.

### U7 follow-up before repeats

The correction gained +0.00246 with a small negative shopping delta. A review of the scalar tree implementation and scoring found no material issue. I checked the reviewer's access log. It comprised the two CLAUDE files, instructions-m24.md, this log, rules.cpp, rules.py, rule_scores.py, screen.py, compare.py, directions.py, overlap.py and u7.json only. Repeat with two disjoint halves of the training rows, splitting by SHA-256 of each orderless token bag. Compare the original correction and both half fits to a fixed mean correction learned on the full training data. Test whether the rule gains repeat at half support. No hyperparameter search. Budget three minutes. Keep all failures.

The Qdrant smoke test accepted v1 and both new encoders on a disposable copy. The search parameter sweep used only v1 and 128 unrelated development queries. The graph remained fixed. Top-ten overlap with exact search measures the approximation error of the index. Never add that change to the model's nDCG gain.

### Direct composition check

The correction repeated at +0.00237 and +0.00264 on disjoint halves. Test whether incremental changes add anything in the actual combined encoder. Add the unchanged U7 correction to each strictly screened U5 labels-plus-teacher table before final normalization. Compare each combination directly with v1, the U7 correction over v1, and its matching U5 table. Never average the model vectors across banks. Keep the correction as trained against v1. These are adaptive exploratory comparisons. Do not choose a winning bank. Use all three and the paired uncertainty procedure. Budget three minutes.

### Outcome

The two half-sample correction models gained +0.00237 and +0.00264. The fixed mean correction gained +0.00057. Combining the rule correction with the three strict U5 tables gave +0.00175 on average. This was lower than adding the correction to v1. No model approached the +0.020 target. See V2.md for the limitations. The Mac ran all jobs. The WSL address timed out on Tailscale and SSH. The local hostname did not resolve. No SSH, Tailscale, Qdrant, or release configuration changed.

### December 11, 2026. U8 before scoring

Does a ranking target help the U7 trees? Can a cheap ordered composition step recover more? Use exactly the U7 screened queries and teacher vectors. Keep U7 as the vector target control. For the ranking target take the negative gradient through L2 normalization at v1. Mix equal parts labels and teacher probabilities at temperature 0.05. Average Exact versus Irrelevant pairs within each shopping query. Use each training question's source paragraph among its own 2,048 candidates for SQuAD. Other paragraphs are unjudged. Scale each bank's gradient to match the RMS length of its teacher residual. Check the formula by finite differences.

Compare both targets with and without one additive correction after the trees. Group normalized v1 lexical rows into 64 spherical clusters with 12 iterations from seed 20261211. Regress remaining training error on ordered adjacent class pairs with start and end markers. Count each pair once per query. Use ridge 64, no intercept, and one lookup per distinct pair before final normalization. Check reversed text and measure how often unseen lexical pairs map to seen class pairs. Report every arm versus v1 and U7, plus the paired effect of composition for each target. Use all four development tasks and the existing paired bootstrap. Preserve binary hits. Cap at ten minutes on Mac. These are exploratory comparisons.

### U8 outcome and December 11 U9 plan

All U8 arms fell below the existing U7 control on average. Stop this approach. See u8.json. Verify the paired receipts independently from the retained binary hits.

U9 asks if a shared projection can update rare or unseen terms without fitting an independent vector for each. Fit ridge regression to predict the Stella residual from normalized v1 queries. Compare v1 features alone with adding centered Stella isolated-token query and document vectors. Match each added vocabulary's lexical row RMS to v1. Sum each view with v1 pooling weights and divide by the v1 sum length. These linear terms fold into one static table exactly before quantization. Compare a third variant adding position, using the difference of early and late v1 rows divided by the same length. Exclude the two special markers from that difference. This last arm needs a second table and custom pooling.

Use U7 training only. Select the ridge penalty per arm from 16, 64, and 256 by equal-bank mean teacher cosine on a deterministic training fifth. Group SQuAD by source paragraph within each bank and ESCI by query. Refit on all kept rows and quantize every compiled table to row-scaled int8. Replay each single table with stock FastEmbed. Check the positional encoder on a reversed example, verify compiled algebra, and compare every arm with v1 and U7 on the same exact tasks. Report paired pointwise intervals and controls. Test the actual combination of both single tables separately with the fixed U7 correction. Cap at ten minutes on Mac. No release inference.

### GPU readiness on December 11

Smoke the pinned offline teacher on synthetic short and long strings at two batch budgets, with a separate warmup. Exercise the Mac path locally. Require actual CUDA availability and report peak allocation, free VRAM, and allocator retries before WSL work. Use the same teacher, prefix, and precision as the existing training cache. This checks functionality only. Do not infer training throughput from synthetic data. Cap at two minutes after the weights are cached.

### December 11. U9 outcome and breadth rule

Close U9. All three tables or pooling schemes averaged below v1. Both direct combinations with the U7 correction lost about 0.013. The verifier recomputed all nine U8 and 14 U9 contrasts from binary hits. The pinned synthetic teacher smoke passed on MPS. CUDA remains untested. The old Tailscale entry was offline.

Dylan requested breadth. Give each new mechanism one bounded comparison. Stop when a result falls below the existing lead or remains indistinguishable from noise. Reopen only with a material new mechanism, evidence, or a confirmed defect. Review tangible findings before relying on them.

### U10. Change parsing, keep all v1 weights

Can segmentation errors explain enough of the gap to merit a new tokenizer? For alphabetic words split into multiple WordPieces, run dynamic programming over the existing vocabulary. Minimize piece count, then squared length imbalance, then token ID sequence. Test standard continuation pieces and a compound split into standalone words of at least three letters. Keep unsplit words intact. For compound splits require no increase in piece count. Retain the original if no path exists. Use original v1 repetition weighting and a single exact search. Include a diagnostic that picks the best of v1 and the two alternatives for each query using labels. This exact upper bound applies only to routing among these three outputs. It can never count as a model. Cap three minutes on Mac.

### U11. Nonlinear pooling with no new token parameters

Separate question. Do interactions between coordinates within the query help? Test normalized elementwise signed square root after pooling, and the same power in a randomly rotated basis. Implement the orthogonal rotation with a signed Walsh-Hadamard transform, seed 20261211, and invert after applying the power. Keep 75% v1 plus 25% of the normalized result and normalize again. These use the same frozen v1, no fitting, and one standard request. Distinguish these prototypes from stock FastEmbed. Score U10 and U11 versus v1 and U7 separately with the same task and bootstrap procedure. Cap three minutes.

### December 11. U12 on the shared Mac Studio

Use the private directory created for M24 on the Studio. Keep scoring and labels on the laptop. Send screened training vectors and numeric v1 inputs only, with temporary copies removed after verification. Limit BLAS to four threads, lower priority by 15, and use one job. No GPU or shared environment changes.

Before developing a fast encoder, does a nonlinear similarity function on complete queries transfer at all? Use exact kernel ridge regression on training v1 vectors with a degree-two polynomial kernel (1 + dot)^2 and penalty 16. Predict teacher minus v1. Compare the matched dot-product kernel, same penalty, on identical training rows. This is a diagnostic, since the full dual form would compare every input with thousands of training vectors. Never serve it. Use all U7 training rows if 512 and 2,048 row trials pass and load allows. Cap at 12 minutes and 32 GiB. Check direct equation residuals and compare to the independently compiled linear U9 control before quantization. Report all deltas versus v1, U7, and between kernels on the four development sets. Keep U10 to U12 exploratory.

### U12 resource amendment before launch

Dylan requested at least half of the otherwise idle Studio. Raise the BLAS thread budget to 15 of 30 and allow up to 128 GiB. Retain low priority, load checks, one isolated process, and the existing model and contrasts. Allocate what the calculation needs. The input transfer is still running. No U12 scores or fits have run.

### December 11. Split the Studio before either job starts

Dylan asked about concurrent work. Split the same 15-thread budget between independent U12 and U13 while the laptop runs D5. Give U12 eight threads, U13 seven. Keep all numerical inputs read-only. No model or scoring change for U12. Use a separate scratch file for each output.

### D5. Is preserving word order necessary for teacher gains?

Test whether the information a bag of WordPieces retains can still support useful relevance. Keep the Stella prompt and markers intact. Put the remaining token IDs into a fixed canonical order by a seeded vocabulary permutation. Preserve counts exactly and verify identity against Zero's visible bag. Compare the same teacher with each intact word's pieces kept together and word groups permuted by their token sequences. Report prompt truncation or token mismatches. Both cases use online Stella and are diagnostics only. Check the unmodified forward pass against the original teacher. Report exact scores on all four tasks with paired intervals against v1 and Stella. A loss includes distribution shift from reordering. This cannot prove the causal value of syntax. Cap six minutes on laptop MPS.

### U13. Can a distribution shift be fixed without mixing dimensions?

On the Studio fit scalar quantile transport from v1 to teacher marginals, independently for each of the 1,024 coordinates, on the same 27,329 screened rows. Use 129 equally spaced quantiles with linear interpolation and clip to fitted endpoints. Include a matched affine mean and standard deviation control. Apply to v1 vectors, normalize, and score both on the laptop. This uses no document vectors or labels at fit time. Measure against v1 and U7 with the same paired procedure. Cap five minutes and 8 GiB. Stop on no signal.

### U12 pre-score validation failure

NumPy 2.0.2 on the Studio warned about divide by zero, invalid values, and overflow in matrix products. The full fit produced finite vectors and relative dual equation error 3.51e-14. The local check failed on 229 of 13,833,216 coordinates at tolerance 2e-6. The laptop formed its Gram matrix and response products in float32 before upcasting. The Studio formed both in double. Recheck locally in double at the same tolerance. Independently solve the transposed dual system for 16 fixed rows with Cholesky and compare predictions. Keep the original U10 and U11 scorer unchanged. No scores were observed for U12.

### December 11. U10 to U13 and D5 outcomes

Stop the four model families. No deployable arm beat U7. Even a label-assisted choice among the three U10 tokenizations gained only 0.00537. The U12 double-precision check matched all linear coordinates within 3.73e-9. An independent Cholesky solve using 16 held output positions matched polynomial predictions within 3.54e-9. The laptop verified all 48 U8 through U13 and D5 contrasts from binary hits. The two Studio jobs overlapped, used a private environment and lower priority, and ended cleanly. Removed temporary numeric inputs and outputs there after local verification. D5 gained 0.04695 with shuffled word groups and 0.01692 with shuffled pieces. Both require online Stella. Neither contrast isolates syntax. I checked the independent reviewer's access against the brief. Only the two CLAUDE files, instructions-m24.md, this D5 log entry, order_probe.py, probe_scores.py, blocks.py, screen.py, compare.py, teacher_check.py, prepare.py, forums.py, m7src/teacher.py, and d5.json were read. No execution or other access. No essential finding.

### Overnight scope and U14 before fitting

Prioritize a releasable static model. Use diverse, independent experiments. Keep full BEIR for reporting with a frozen candidate only. Reserve fresh unseen domains for a separate confirmation. Preserve the access ban and the commercial data rules. No publishing or modifying v1.

Can a larger vocabulary preserve word identities at unchanged inference complexity? Build whole-word entries from the approved M7 training query stand-in, validated by text hash. Exclude every query that matches a development bag, exact normalized text, or any four-word sequence. Never build vocabulary from development inputs. Include multi-piece ASCII alphabetic training words of length 4 through 32, up to 65,536 distinct words by frequency then alphabetic order. Freeze the vocabulary before evaluation. Probe these words offline with the teacher's query prompt. Compare a segmentation-only control with a correction that adds half the difference between the whole-word teacher vector and the mean of isolated teacher pieces, scaled by the v1 word-plus-marker sum length. Quantize both to int8 and use the actual FastEmbed static implementation. Keep exact scores, coverage, and a paired contrast versus the control. Check added-token behavior. Stop if the measured gain fails to beat U7. These pilots still lack the original protected fingerprints. Cap 12 minutes.

### December 11. U15 synthetic counterfactuals

A separate direction avoids fitting on any real query text. Use only the released v1 rows, tokenizer, frozen Stella, and four hand-written generic frames. Ask which vector changes the teacher makes when a single token replaces a neutral placeholder. Build the same vocabulary into two kinds of prompts, asking a question and completing a comparison, at early and late positions. Precompute the four differences for each lexical row. Center each across the vocabulary and average. Convert to row-norm-matched unit directions. Add 25% of this direction to the v1 unit direction and restore the old norm. Test a matched control using centered isolated Stella query vectors with identical scaling and quantization. Keep all special rows bit-identical. No actual training or evaluation texts enter this build. Report each against v1 and U7 and the difference between them. Cap 20 minutes. No extra runs based on task scores.

The fixed placeholder cancels algebraically after centering. The identified comparison is contextual versus isolated lexical directions. Do not attribute any difference to the choice of placeholder. Use the original v1 embedding and weight bytes for the special rows.

### U14 follow-up before reading any repeat scores

All four task deltas were positive. The independent reviewer reported no essential scoring issue. The reviewer's read list matched the allowlist except for trailing source context through line 142 of m15src/m15_1_isotropy.py instead of only the requested fit-list section. The extra context was source only. No protected path, result, work data, network, edits, or experiment execution. Recheck the core claim independently from the saved artifacts. Keep the lack of the original screen and per-source verification explicit.

Split added words into disjoint halves by SHA-256 parity. Test the correction on each half separately with unchanged baseline segmentation for the rest. These are complementary vocabulary coverage checks, not training seeds. Test the actual full U14 table with the already fitted U7 correction, using the original U7 tokenizer for the trees. Compare the combined candidate directly to each parent and v1. Include one mechanistic control at unit coefficient, matching the full isolated-word difference instead of half. Avoid choosing a coefficient on these sets. Measure file sizes and warm FastEmbed batch-one latency with 128 fixed queries per task, warmups and three interleaved passes. Verify hits from a second reconstruction. Cap six minutes.

### U16 and U17 before scaling up, December 11

U14 improved by +0.00212 and +0.00176 with complementary half vocabularies. The full change plus U7 gained +0.00730 directly. The coefficient-one contrast with 0.5 included zero. Keep the original 0.5 coefficient. Test calibration on a different source. Build up to 131,072 multi-piece words solely from pinned SQuAD training paragraphs and US ESCI training titles. Keep M7 held-out rows and test product IDs out. Exclude development documents by normalized text, plus development questions, bags and four-grams from training questions. Compare this independent document vocabulary, U14, and the union. Retain a separate combined union plus U7. Test disjoint extra words directly versus U14. Never train or select from BEIR or diagnostic test data. Cap 35 minutes and 2 GiB of derived word tables.

U17 tests a different idea. Can we approximate a phrase without a dictionary of complete phrases? Mine adjacent pairs of alphabetic words, each a single ordinary token, from the same training documents. Choose up to 65,536 pairs by count with lexical tie breaks. For the frozen teacher compute a finite difference for their joint effect relative to the mean of the two isolated probes. Use one half of that difference times the v1 pair-plus-marker sum length. Add the int8 correction once per unique matched pair before normalization. Test over v1 and over U14. The model uses one static auxiliary file and needs an encoder change. Cap 20 minutes. Keep the two mechanisms separate. The build uses training data exclusively. Missing historical decontamination still excludes release.

### Verification details

U14 composition review confirmed the inference and exact comparison. The reported reads were the two CLAUDE files, instructions-m24.md, the U14 sections of this log, m24/{word_repeat,word_scores,probe_scores,rule_scores,rules,screen,compare}.py and m24/{u14_repeat,u14,u7}.json. The heading filter also showed the earlier U14 paragraph. No protected reads, execution or edits. The reviewer identified the need to count the extra U7 file and finish the independent reconstruction. check_combined.py first looked for the tree hash in the inputs record. That failed before computing any scores. The corrected check verifies the linked U7 receipt and tree hash. Its NumPy traversal and top-k selection reproduced all 135,090 binary hits. The combined prototype uses two tokenizers and at least 128,203,727 bytes before the original tokenizer and runtime.

U15 closed. Its four synthetic contexts lost 0.00147 on average. For U16 and U17, the Studio verified all ten pinned model files against local SHA-256 digests. Both shape checks passed. Token IDs alone went to the worker. U17 uses the length of the unnormalized original v1 sum to convert the pair correction into the same units for both normalized parents. No corpus information is available at inference.

### D6 before diagnostic access on December 11

U16 grew the static gain to +0.00695 and the combined gain to +0.01001. U17 lost 0.00105 versus its U14 parent. Stop pair lookups. Before adding another vocabulary, test whether coverage alone warrants more work. This diagnostic explicitly uses the development queries to ask about an ideal vocabulary. Keep it isolated from every deployable build and all training. Give the U16 union every missing ASCII alphabetic multi-piece input word of length 4 to 32 observed on the four development tasks. Apply the unchanged U14 rule with coefficient 0.5. Score the resulting artifact and its fixed U7 combination against the respective U16 parents. Compare against v1. This measures the result of saturating coverage on this sample, never an achievable model or an upper bound on other methods. Use a separate diagnostic directory and never export. Cap five minutes.

### U16 verification and D6 result

The independent U16 review found no essential issue. I checked its read log against the exact brief. It included the two CLAUDE files, instructions-m24.md, the U16 and verification sections of LOG.md, m24/{mine_vocab,vocab_worker,vocab_scores,word_repeat,word_scores,probe_scores,judgments,overlap,screen,compare,rule_scores,prepare,forums}.py, u16.json and u14_repeat.json only. No execution or other access. The U16 worker and laptop agreed on 28,237 shared words to a minimum cosine of 0.9999989. D6 explicitly used development inputs. Its gain of +0.01472 with rules is still short of the target. Stop pure vocabulary scaling. Keep its directory isolated.

### U18 before fitting

Can we retain the U7 benefit without running any trees at query time? Regress the fixed U7 correction in raw sum units on the 4,096 most frequent union token rows in a sample of 65,536 U14-screened training queries, selected uniformly with seed 20261211. Use a ridge penalty of 64. Compare with a constant offset fitted in the same raw units on the same texts, split between the two special tokens. Leave every unchanged int8 row byte-identical. Use stock FastEmbed. Score against v1, the actual U16 table and U16 plus rules. Check the benefit on domains and the median and p95 batch-one cost. A useful result here can cut the inference cost even if the gain over v1 remains below 0.020. Cap five minutes on the laptop.

### Deployment screen before measuring

Dylan rules out large latency regressions, including 2×. The live rules took 116.6 µs against v1's 32.0 µs in U18. Retire them as a release path. Do not chase the uncertain 0.00165 compiled increment over U16. Retain it as a cost reference.

U19 tests a compact alternative to added token metadata. Train-free export. Use the same word rows from U16's training-document-only variant at three nested sizes of 16,384, 32,768 and 65,536 extra rows by training frequency. Append whole tokens to the base WordPiece vocabulary instead of creating an added-token object per word. This may change how longer unknown words split. Include a 32,768-word added-token control. Report exact quality versus v1 and the full U16 document model. Test the same CPU stack against all three tables and the control, the U14 table, the U16 document and union tables, and U18, using fresh processes. Use the laptop on AC without concurrent local model fits. Compare warm batch-one median and p95 on a fixed seeded panel, incremental process footprint and tokenizer plus weight size. Separate timing from exact relevance. No release inference from a noisy single timing. Cap ten minutes.

### End-to-end latency before observing requests

Dylan clarified that total retrieval latency controls the decision. Restore live rules for this test. On an isolated copy of the existing 57,638-point binary graph, start at raw query text and stop when point IDs and scores are available. Use a warm local gRPC connection, a single client request at a time, no payload or returned vectors. Include v1, U19 wp64, U16 union, U18 compiled, and both wp64 and union with original U7. Use 128 seeded queries from each development task, no relevance labels or known-test queries. Interleave the models and parameters in two randomized passes. Test collection defaults, 2x with ef=64, 4x with ef=256 returning 10 points, and 4x with ef=256 returning 100 points. All explicit overfetch modes use native original-vector rescoring. No external reranker. Record raw stage and total timings, paired ratios of median and p95, and the unchanged collection state. Compare U19 wp64 with and without rules by exact search separately. Cap five minutes. This single-node reference does not predict production load.

### U20 before inference refactor

The 4x native rescore test measured a 29.5% median increase with U16 and live rules for ten results, 15.0% for 100 results. U19 wp64 with rules reached +0.00933. Can the same functions run faster? Compile every tree to an ordered list of leaves and index the false-branch leaf intervals by feature. Present features disable those intervals. The first remaining leaf is the original output. Check every correction coordinate on all four development tasks and synthetic sequences bit for bit against U7 before timing. No weight or query change. Repeat the same end-to-end measurement with original and packed traversal and v1 interleaved. Keep the original report. Cap five minutes.

### U20 result and audit

The compact packed model's median overhead was 8.5% for ten results and 4.1% for 100 at 4x. The larger packed model added 9.0% and 4.2%. I verified all per-mode medians, p95 values, relative timings, array hashes, and query-order permutations for the two timing experiments. The independent reviewer found no essential issue. Its access matched the brief exactly. Only the two CLAUDE files, instructions-m24.md, timing and U20 sections of this log, and m24/{masks.cpp,masks.py,e2e.py,native_search.py,rules.py,rules.cpp,rule_scores.py,masks.json,e2e.json,compact_rule.json} were read. No edits, tests, network, delegation, or protected reads. This is a single-client laptop comparison. The model's bigger file and tokenizer cost remain relevant.

### U21 before teacher work

Can we train the table on the marginal contribution of a word to the whole meaning? For 32,768 screened training queries from the U18 subset, select up to four distinct single-piece lexical tokens deterministically per query. Omit each token from the teacher's prompted input, one at a time. Retain only unique occurrences originally surrounded by whole boundaries and unchanged by compact tokenization. Subtract the change in the normalized U19 student vector from the teacher's change, multiply by the full student's raw sum length, and average by token with 32 pseudo-observations at zero. Update only touched rows and quantize to int8. Test the static change and the actual combination with unchanged U7. Compare each with the corresponding wp64 parent. No D6 inputs, development texts, document encodings, or labels in targets. Cap 20 minutes and 40 GiB on the Studio. Stop if no substantive improvement.

### U21 outcome

Stop. The Studio encoded 150,310 sequences, including 118,216 deletion variants from 32,094 eligible queries. The updated table changed mean nDCG@10 by −0.00004 relative to wp64 and by −0.00390 after adding the same rules to both. The paired verifier checked all four contrasts and the parent hits matched. Removed the temporary Studio input and output after local verification.

### December 11 at 21:56. D7 before inspection

Identify where the compact model falls short and where it beats Stella. Recompute score differences from existing packed hits for wp64 with rules, v1, and the original teacher. Use the same four tasks with equal weights. Partition by original and compact word fragmentation, by query length in original lexical tokens (1 to 5, 6 to 10, and 11 or more), by presence of digits or internal capitals, and by whether any relevant neighbor appeared at rank ten or better in the compact output. Break down the teacher gap by mutually exclusive hit transitions and rank changes. Use contributions to each task's total gap rather than pooling queries across tasks. Do not fit or select from individual development examples. Bound three minutes. This is a descriptive diagnosis.

D7 input check failed. The initial fragmentation output assigned 100% of examples to intact. The fast tokenizer interface supplied token IDs but no usable token strings. Preserve the first script and unusable result under work/m24/gap_empty_tokens.*. Determine continuation pieces from ID-to-token tables and cross-check against ordinary tokenization for every query before reuse.

### D7 result and U22 before any fitting

On the four reused development tasks, Stella's remaining mean advantage was 0.07068. Questions where both systems found a judged hit supplied +0.04465 of the gap. Teacher-only hits contributed +0.02935 and compact-only hits −0.00332. Intact WordPieces accounted for +0.03492 and long queries for +0.03643. These are overlapping slices with different domain mixes. Do not interpret them as causal.

U22 changes the optimization target. Fit one static table against the rank positions where both systems already find something, using a differentiable approximation to reciprocal log rank. Use the existing three training paragraph banks separately and preserve the strict overlap exclusions. The positive is the source paragraph and other paragraphs remain unjudged. Use a smooth count of competitors above the positive, sigmoid temperature 0.01. Minimize one minus the smooth reciprocal log rank, discounting all ranks without a hard cutoff. Compare to cross entropy at 0.05 with the same per-row regularization and the same total movement in embedding space. Train with U7's original, fixed per-query correction inside both losses. Test all three banks separately, updating only compact lexical rows seen in training. Four full gradient steps. After preconditioning on inverse square root of count, normalize each step to 1.25% of active row Frobenius norm and cap total displacement of each row at 10% of its initial length. Match the moves between arms per bank by scaling the larger final displacement down to the smaller before quantization. This yields six separate int8 artifacts. No choosing a bank. Verify both gradients numerically. Score each over v1 and the complete wp64 plus U7 parent using exact retrieval. Report the average effect across banks with paired uncertainty and task effects. Stop on weak results. Cap 12 minutes.

### U22 outcome and U23 before fitting on December 11

U22 closed. Across the three bank fits the rank loss changed nDCG by −0.00004 relative to the compact rule model. Cross entropy changed it by +0.00034. Both intervals include zero. All 12 per-fit contrasts were checked from binary flags. Matched movement refers to the pre-quantization update.

U23 tests whether a fixed lexical decoder for Stella can transfer across arbitrary document collections. Use only the wp64 tokenizer's single-token ASCII alphabetic words and their original WordPiece segmentations. Construct synthetic documents of 16 distinct words by shuffling the entire vocabulary without replacement 32 times, seed 20261211. Distribute the last incomplete group evenly. Each word occurs exactly once per pass. Use the frozen document encoder with no prompt. Average the centered document vectors containing each word. Fit two directions. The first uses normalized centroids. The second solves a pooled covariance system with isotropic regularization equal to the mean eigenvalue to penalize ambiguous directions. Compare with a centered isolated-document probe for each word using the same teacher and vocabulary. Blend each into 25% of its original row norm, preserving each row's total norm before int8 quantization. Keep untested rows and all special rows identical. Directly test every static table with the unchanged rules on all four tasks. Test the covariance model alone as a control. Preserve the compact parent hits, per-arm uncertainty, and the uncorrected parent. No customer fitting, labels, or development queries enter the synthetic generator. This inherits the exploratory wp64 vocabulary provenance. Cap 35 minutes on the isolated Studio. Use a four-pass checkpoint after two initial batch tests, with a memory and load guard. Do not inspect retrieval scores before 32 passes.

### D8. December 11 before any diagnostic probes

Is there enough value in a pair effect after whole word expansion? Probe Stella with each complete word and every adjacent pair in each development query, also in reversed pair order. Group original WordPieces by continuation markers. Include punctuation as individual groups. This deliberately reads development inputs, stays on the laptop, and cannot train anything, define a dictionary, or supply release weights. Cache only per-query aggregates. The effect is the prompted pair minus the mean of two prompted singletons. Sum effects divided by twice the square root of the number of edges, add to the unit compact vector and the unchanged U7 correction, then normalize. Test forward, reverse, symmetric average, and only the antisymmetric half difference. For an indication of feasible coverage, also try forward restricted to edges touching one of 64 common original word IDs from the U18 filtered training sample. Count only single-piece boundary IDs, keep the same denominator and never derive the 64 from development. Report every arm against the actual U19 with U7 and v1. No selection within these arms. Limit to 20 minutes. If the gain is small even with every probe, stop this decomposition.

### U23 outcome and version control

The Studio encoded 87,281 isolated words and 174,592 documents. Across 21,745 shared IDs, the lowest cosine against the laptop isolated-word control was 0.99999976. Isolated probes changed the compact model with rules by −0.00099. Centered group averages changed it by −0.00036. The covariance decoder changed it by +0.00124 with a pointwise 95% interval of −0.00063 to +0.00309. Its direct comparison with v1 was +0.01057. This is inconclusive as an increment. Do not promote the decoder or tune its shrinkage. All eight contrasts passed the independent hit check. The shared worker's temporary data were removed after transfer and verification.

Dylan authorized regular commits and pushes. The m24-zero-v2 branch starts from 5ad9e9fc. Keep the unrelated figure changes and output folder out of the branch. No model publishing.

### U24 before model fitting

Test whether a word plays a different role depending on a nearby common word. Learn an ordered bilinear correction by ridge regression with fixed sparse factors. Use the pinned stand-in list and matching prompted teacher cache. Verify hashes and full sequence order first. Use all and only the U14-filtered rows. Exclude the same exact texts, bags and four-word windows. No development probes, documents or targets enter the fit. The missing historical screen still makes these exploratory.

Select 32 most frequent single-token alphabetic words on this training set as context markers. Form 128 principal directions from centered unit compact lexical rows, weighting each vocabulary row equally. Retain the eight strongest signed loadings per word, normalized to unit length. Each non-marker contributes its sparse vector to its nearest marker on either side, weighted by inverse square root of distance and divided by square root of lexical length. Regress the residual between prompted Stella and the normalized compact model with fixed U7 on those sparse features. Keep bags without markers unchanged. Compare independent left and right coefficients, tied sides, and one tied matrix across all markers and both sides. Constrain the regression with a penalty of 64 times the identity. Use at most 8,192 rows of 1,024 floats for the ordered correction. No learned online projection of an input embedding, model call or search change. Test against the compact combination and v1, including the paired difference due to order. Verify sparse and direct feature assembly and small ridge solves. Bound 30 minutes in the private Studio directory with up to 15 threads. Send only screened numeric features and targets to the worker. Use the exact local screen. Stop for noise or a gain confined to one task.

### U25 before any sketches

The literature agent suggested [Pham and Pagh's TensorSketch](https://www.rasmuspagh.net/papers/tensorsketch.pdf). Its access matched the two CLAUDE files, instructions-m24.md, m24/V2.md and excerpts of m24/LOG.md plus public literature. No other reads or changes. Test interactions among the beginning, middle, and end of a query. Split the compact lexical IDs into three contiguous regions as evenly as possible, giving earlier regions one extra token when needed. Skip queries shorter than three tokens. Sum rows within each region, normalize each, and use independent signed hashes per region, width 1,024. A circular convolution by real FFT approximates the ordered tensor product. Compare the sum of the same sketches divided by the square root of three. Regress each against the same screened U24 residual with penalty 256 and no intercept. Repeat both for seeds 20261211 and 20261212. Verify the hash product on a tiny explicit tensor, compare the model with the parent and v1, and judge repeatability without selecting a seed. A dense online regression over the sketch is a cost diagnostic until measured. Send only screened numeric training sequences, static rows and teacher residuals. Keep texts, development data, and scoring on the laptop. Bound 20 minutes on the Studio. Run after the U24 solve. Stop on noise.

### D8 outcome and U24/U25 host amendment before solves

Full pair coverage gained +0.01448 over the compact combination and +0.02381 over v1. Reversing pairs cut the gain over the parent to +0.00741. The common subset yielded +0.00357 over the parent. All 11 paired contrasts verified. None of these is a deployable model. Only the teacher knows every input pair. Seek an approximation from licensed text independent of these inputs.

Uploading the U25 arrays to the Studio transferred only 23 MiB in the first 45 seconds. Cancel this upload. Run the unchanged U24 solve and both U25 fits locally, using the same inputs and equations. This saves bandwidth for offline teacher probing on the Studio. Keep the same caps for the compute steps.

### D8 review, U24 outcome and U26 before probing

The independent reviewer confirmed D8 arithmetic and identified no essential issue. Its access matched the two CLAUDE files, instructions-m24.md, D8 section of LOG.md, m24/{edge_effects,probe_scores,words,blocks,screen,compare,rule_scores,prepare,forums,rules}.py and m24/{d8,compact_rule}.json only. No execution, network, edits or other reads. The 64 anchors come from training. Their neighbors' values still depend on development queries. Reversing pairs is a model comparison, not a causal test of syntax.

U24 closed. Ordered regression added +0.00017 to the compact combination, with a paired interval from −0.00081 to +0.00119. Tied sides lost 0.00029, and a shared matrix lost 0.00123. All eight contrasts verified. The laptop solved the largest problem in 3.2 seconds.

U26 tests the deployable part of D8. Extract every distinct adjacent pair in the 307,244 screened training queries using original WordPiece groups. Include punctuation. Order by frequency with lexical ID tie break. Never consult the D8 diagnostic outputs, keys or evaluation texts in the builder. Encode the two singleton groups and the concatenated pair offline under the pinned Stella query prompt. Compute the forward difference from D8 and store in int8 with one float32 scale per pair. Score the first 131,072 pairs and the entire dictionary on the compact combination with D8's denominator, even for uncovered edges. Use original tokens for both lookup and U7. Report coverage and file costs. The full dictionary measures whether a compression effort is justified. Check extracted group IDs, replay a sample of retrieved values against independently computed probes, and verify both baselines. Use the Studio for this offline training branch. Cap at 30 minutes of compute and 20 GiB of worker files. Save resumable shards with hashes and guard memory and load. Keep this exploratory.

### U25 outcome

Stop the three-region sketch. Two independent hashes changed the compact combination by +0.00063 and −0.00018. The first beat its additive control. Neither beat the unchanged parent clearly. Checked all ten contrasts from saved binary hits. The initial transfer stopped at 39 MiB. The two partial Studio inputs were removed. All U25 fitting and scoring ran on the laptop.

### U27 before accessing U26 results

Can we recover the effect of unknown pairs without storing a pair dictionary? On the 779,799 unique training edges only, decompose the float reconstruction of each U26 vector into a shared offset, a left-word effect and a right-word effect. Use eight alternating ridge updates with eight pseudo-observations per role, no frequency weighting. Start at the global average with zero individual effects. In each sweep update left, right, then intercept. Verify that the objective decreases. Apply to every edge, including unknown words whose individual effects default to zero. Compare a tied-orientation control formed by averaging the two fitted roles for each word. Add a third variant using the exact 131,072 frequent edges where available with ordered role estimates elsewhere. Test the direct, entirely dictionary-free models and the hybrid with the same D8 normalization on the compact combination. Use the fixed U26 small dictionary as a control. Quantize role effects to int8. Report coverage, sizes and contrasts. Stop unless a tangible improvement survives. Bound 15 minutes locally. No development keys in training.

### U26 and U27 results

The teacher encoded 95,445 singletons and 779,799 pairs in 386 seconds on the Studio. On 512 evenly spaced pair IDs the minimum cosine between the stored int8 change and the independent laptop change was 0.999937. The complete dictionary stored 809,114,992 bytes of flat arrays before a lookup structure. It covered 69.8% of edges on SQuAD, 49.9% on ESCI, 54.9% on Physics, and 55.7% on Programmers. Relative to the compact combination, the 131,072-pair and full dictionaries changed the average by −0.00046 and −0.00066. Drop both. The shared machine's temporary copies were removed after rechecking the output and all 49 shards.

Crossed role estimates were worse. Ordered effects changed the parent by −0.00425, tied effects by −0.00374, and the hybrid by −0.00090. The independent verifier checked all 14 U26 and U27 comparisons. Seven synthetic tests passed. Stop. The frequency of a pair in the training set does not suffice to capture the D8 gain.

### D9 before decomposition

Use only the existing diagnostic vectors and training dictionary to estimate what is missing. Subtract the complete U26 correction from D8 to approximate the contribution of absent edges. This includes the small quantization and execution difference for covered edges. Keep the denominator and final normalization fixed. Decompose that difference into the least-squares projection onto all active raw wp64 rows and its orthogonal remainder. Report both components and the full difference independently. Also compare the compact model with all D8 edges after deliberately removing the U26 component. The latter is the same as adding the full difference. Check D8 and U26 controls by exact packed hits. No fitting, model construction or reuse beyond diagnosis. Cap five minutes.

### D9 result and U28 plan

Adding just the difference between perfect D8 and the U26 dictionary changed the compact combination by +0.01132. Its component in the span of the active rows changed it by −0.00026. The orthogonal remainder changed it by +0.01174. We verified all eight contrasts. This is a development-text diagnostic. The difference contains quantization effects and the gains need not add. End pair lookups here.

U28 tests a different offline objective. Learn per-word directions that the current model cannot express on unseen combinations. In each of 64 passes, shuffle the U23 alphabetic vocabulary and form groups of four words. Balance the last group by using three words in three groups. Encode those synthetic queries with the prompted teacher and their original WordPiece segmentations. Each word must occur once per pass. Compute the compact raw sum with both special rows. First target its unit-vector error relative to Stella. For a second target, project that error off the span of all active compact rows in the group, including both special rows. Multiply both targets by the length of the raw sum. Center the contributions per pass across word occurrences. Average by word and use half this estimate to adjust its row. Match the total size of the two updates by scaling the larger down. Use the same fixed U7 rules. Report each against the compact combination, each other, and v1. Also test each disjoint 32-pass half of the orthogonal update for stability. No customer data, development probes, fetched documents, or labels enter synthetic targets. Only the existing compact training vocabulary, row bytes and fixed teacher determine the adjustment. No use of D9 inputs or scores beyond motivating the target choice. This differs from U23, which estimated document directions and mixed their unit vectors. Test projection by SVD on a sample. Use seed 20261212. Check two batch sizes and checkpointing, monitor errors, and cap computation at 40 minutes on the Studio. Keep transfers small with numeric IDs, the relevant quantized rows, and float16 mean updates. Stop on weak gains.

### U29 before speed work

Can the strongest supported prototype run with one tokenizer? Give the experimental runner only the U16 union static bundle, the U20 packed rules and a numeric map from each added word to its original segmentation. Generate the map once from the training vocabulary. Tokenize the input once with the expanded tokenizer. Accumulate the static vectors with square root counts. Expand the added words back to original IDs for the unchanged rule evaluator and truncate that expansion at 510 lexical IDs. Never replace the original evidence with an assumed equivalence. Check the lexical ID reconstruction on every development query plus boundary cases, and report any differences. Use a native CPU loop for the additional work. Verify exact quality separately, including paired changes versus the original U16 implementation. This is a local prototype outside stock FastEmbed. Ship nothing. Limit implementation and checks to 20 minutes.

Measure text through IDs and scores for this prototype and stock FastEmbed v1 on the same loopback graph as U20. Test one and four simultaneous requests with shared warmed Python client and model, native 4x oversampling, ef 256 and original-vector rescoring. Use limits ten and 100. Use all 512 timing queries once per cell per pass, four passes with random cell order. Each lane issues its next request after the previous one completes. Report median, p95, and overall throughput per cell. Keep timing records and exact quality separate. Include encoding time and file costs. No external reranker or payload. Use this to decide how much online compute we can afford. This is a local sensitivity test only. Bound ten minutes.

### U29 validation before follow-up costs

One shared client showed nearly equal medians at concurrency one, with a 23% higher p95 for U29 with four simultaneous 100-hit requests. This last setting varied across passes. Before interpreting it, replicate that setting with four persistent independent worker processes, one client and one encoder per worker, in the same disposable server setup. Use all 512 panel queries per pass, alternate which model goes first across six passes, and include an identical frozen v1-vector replay through the client as a serving control. Timing starts from text for the models and from a previously encoded array for replay. Report total throughput and median and p95 times by pass. This changes both client and process isolation. It does not identify one cause. Cap five minutes. Preserve the original run. Independently recompute all original timing metrics, and check private memory in two fresh process launches per encoder, in opposite orders.

### U29 outcome and review

The one-tokenizer runner reproduced all 135,090 binary relevance flags from U16 plus U7. It uses 240,473,016 bytes for model files. Four threads at 100 hits showed a 23% p95 increase. The independent processes did not reproduce that pattern. The process run kept eight workers resident, with four active at a time. V1 replay came last in each pass. Its p95 of 2.478 ms varied, so no subtraction can isolate encoding. Verified timing arrays, receipt hashes, lane order, permutations, pass statistics and throughput. The fresh-process measurements address the reviewer's memory concern. After warmup, resident memory rose by 368.8 to 369.0 MB and private memory by 338.3 to 338.5 MB for U29. V1 rose by 49.5 to 49.7 MB and 47.4 to 47.6 MB, respectively. These are changes from pre-load memory, not peak process usage.

Both independent review reads matched their briefs. Each read only the two CLAUDE files, instructions-m24.md, U29 sections of LOG.md and its named files in m24. The first read local_zero.cpp, local_zero.py, local_check.py, local_speed.py, masks.cpp, masks.py, probe_scores.py, native_search.py, rule_scores.py, screen.py, rules.py, u29.json, u29_speed.json, masks.json and u16.json. The cost follow-up read local_audit.py, local_process.py, local_speed.py, local_zero.py, native_search.py, u29_audit.json, u29_speed.json and u29_process.json. No execution, tests, edits, network, delegation or other reads. No remaining essential issue identified. The matched relevance flags do not imply identical document rankings.
