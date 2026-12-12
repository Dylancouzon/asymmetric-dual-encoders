# Nano V2, second research round

December 12, 2026. Continue from 15fd46b8806d7f861bdf5bf902ec51610add6b26. Preserve the [first decision](FINDINGS.md) and [rules](../instructions-m25.md). Keep development separate from external transfer, BEIR and the fixed stress panel. Preserve the existing release policy. Never train on benchmark queries or tune on the earlier stress results. No customer inputs, corpus adaptation, extra index, or remote inference at serving time.

## Decision and budget

Can continued learning recover information lost before the published projection? First reproduce the trainable graph from the shipped artifact. Use existing M24 training receipts and M25 loaders. A new training framework is unnecessary. Spend up to 20 minutes on graph parity and up to ten minutes per cheap screen. Use one local process with conservative threads. Restrict Studio use to agreed windows. Stop on a resource guard or parity failure. A move to an expensive run needs two reviews of the complete executor.

The original research targets and loss limits remain unchanged. Only the two old development tasks can inform an initial repeat. Use full document matrices and the same 1,024 query IDs per task, and retain all losses. Reuse paired bootstrap draws and report fit seeds separately. Require direct tests of combined changes. Use no prior transfer task, BEIR input or stress score to select. Fresh confirmation requires an independent registration. Treat this continuation as exploratory.

## R2.1. Locate the bottleneck before training

Use [U56](https://github.com/Dylancouzon/asymmetric-dual-encoders/blob/67de1de9be6bd0db94cca584bf3f2d4ffdaeba5c/m24/u56.json) rows from both licensed sources with balanced deterministic splits. Shuffle each source independently with seed 251213. Use the first 8,192 per source for this screen, the next 2,048 per source for the diagnostic, and leave the rest available. The diagnostic estimates behavior on additional training-distribution strings. It cannot confirm generalization. Use [Nano's layer contract](../m10src/nano10.py) and [the historical recipe](../m13/build_config.json).

* A1. Reconstruct all attention and feed-forward operations from the frozen ONNX constants. Require CPU agreement within 1e-5 on single, mixed, long and boundary cases, and inspect MPS parity separately. Otherwise stop before training.
* A2. Measure how much error lies outside the range of individual projection blocks and their unions. An orthonormal projection of target vectors gives a geometric bound. Use no query labels. Stop a proposed reduction if the bound is below Nano's measured cosine.
* A3. Fit a residual correction on pooled layers 12, 8 and 4 before the head. Compare with the same regression from normalized output. This tests whether normalization or the final map loses predictive information. Use training-only RMS scaling and ridge equal to 0.1 times the row count. Treat unrestricted fits as diagnostics. Never deploy an over-cap correction.
* A4. Test each of mean layer two, mean layer six, mean layer ten, layer twelve CLS, final SEP, per-channel standard deviation and mean absolute deviation as alternatives to the existing readout. This asks whether position or dispersion adds missing information. Use the same train and diagnostic rows. Fit only training residuals.
* A5. Test whether the three head branches predict different errors on short and long strings. Compare a single linear correction against a split at eight non-special tokens. The split is fixed before inspection.
* A6. Compare directions that the current mean pooling discards. Use content-only mean, the difference of special-token and content means, and last-minus-first content token. Keep empty-input behavior defined. Use no serving-time teacher.

Measure held-out change in teacher cosine and in agreement with teacher similarities to disjoint training anchors. These are mechanism tests. Require a positive effect in both sources before pursuing a result for its own sake. A failure does not stop independently motivated learning, ranking or robustness work. Record actual nDCG for viable changes before inferring a retrieval benefit.

## R2.2. Validate the readout screens

December 12, 2026. Add the fixed head bias to each span to obtain a conservative upper bound for the affine map. For B1 and B2, regress the residual on pooled layer six or eight alone. Use the A3 ridge rule and 4,096 rows per source at each original fit seed. These fits add 394,240 parameters with a folded intercept. Measure exhaustive retrieval on both development tasks. Use the original development stops. Cap each at ten minutes. Treat any pass as preliminary until export and independent review.

## R2.3. Learn inside Nano

December 12, 2026. Test whether gradients inside attention and token representations can recover information that the linear screens cannot. Use [query alignment](https://aclanthology.org/2023.sustainlp-1.23/) and [EmbedDistill](https://arxiv.org/abs/2301.12005) as motivation. [Self-teaching for typos](https://arxiv.org/abs/2204.00716) motivates a paired clean target. [Cross-variation experiments](https://aclanthology.org/2024.findings-emnlp.248/) warn that narrow corruption training can harm other queries.

Train on 4,096 distinct U56 rows per source per seed from the A training split. Fix the order by seed and use AdamW, zero weight decay, batch 64, gradient norm cap one, one pass with constant learning rate. Use clean Stella cosine loss. Use the unchanged trainable graph. Screen seed 25 first. For mixed views replace half the training inputs in expectation. Keep the clean teacher fixed. No teacher call at inference. Decode only for edits and verify the original token round trip. Record the changed fraction. Do not train on previous stress strings.

* C1 updates the projection at 0.00003. It controls for the optimizer versus the analytic correction.
* C2 updates all layer normalization parameters at 0.0001. This tests internal rescaling with minimal capacity.
* C3 updates the whole model at 0.000003. This tests whether deeper updates help on clean text.
* C4 uses C3 with one random interior character deletion or duplication in a word. Test whether context repairs fractured tokens.
* C5 uses C3 with an extra space inside an alphabetic word. Test whether equivalent subwords recover the intact word.
* C6 uses C3 with a masked input token. Test context recovery without choosing a spelling model.
* C7 uses C3 with a uniform mixture of C4, C5 and a short irrelevant request prefix. Test breadth against specialized augmentation.

Use the first 512 diagnostic rows per source. Compare clean cosine and two unseen edits against the same clean targets. Substitute a character or remove punctuation and function words. Keep numbers, negations, and boundary tokens in the latter. Report actual changes and unchanged rows. These edits approximate input shifts and can change meaning. Also measure exact clean development retrieval for each arm. Run two further fits for a clean gain of at least 0.002 or a mean spelling cosine gain above 0.005 with both clean task losses smaller than 0.010. Only the original three-fit rule permits a repeat. Stop after ten minutes per fit. Keep code, digests, predictions and losses private except for aggregate receipts. Save full weights only for follow-up. Smoke 32 and 64 rows and verify resumed optimization before extending.

## R2.4. Teach document preferences

December 12, 2026. A small direction change can reorder close documents even if it hurts query cosine. Test score geometry, relevance labels and their conflicts on U5 paragraphs and U4 titles. Match U56 teacher targets by identical source and complete token sequence. Reject duplicate matches. Use authenticated training documents only. Keep the existing overlap exclusions. Record the eligible count and row hashes. Stop if either source has fewer than 4,096 rows. For each task sample 4,096 queries by seed. Repeat the C3 optimizer and seed rule. Cap each fit at ten minutes. A score-only [distillation study](https://arxiv.org/abs/2607.11465) motivates the scale control. These rows and the teacher differ from that study.

* D1 uses the clean alignment loss on the new subset as a matched control.
* D2 matches centered scores on the positive and 15 other training documents. For each query take the first labeled positive and the highest-scoring other documents under the teacher. Remove all other known positives. These alternatives can contain unjudged positives. This loss uses teacher scores alone.
* D3 matches the direction of those centered scores. Dividing by the row norm tests whether high variance rows dominate.
* D4 matches the teacher softmax distribution at temperature 0.03 on the same rows. This tests whether focusing on the top matters.
* D5 uses binary relevance with one positive and one hard training negative at temperature 0.03. Use only explicitly irrelevant alternatives on shopping and another paragraph for questions. Select the highest-scoring negative under Nano.
* D6 combines D5 with clean query alignment to limit drift. Add 0.05 times the label loss to cosine distance.
* D7 uses the same formula but suppresses the label term when the teacher disagrees with the label. Test whether disagreements identify ambiguous training rows.
* D8 tests the opposite mechanism. Train the label term only where the teacher ranks the negative at least as high. This asks whether correcting teacher mistakes beats imitation.

Report disagreement rates, per-source changes and direct comparisons with Nano. Follow the C pilot rule and original three-fit stops. The A diagnostic is excluded from claims about D because matched rows can overlap. Use clean development gain alone for D triage.

## R2.5. Does spelling transfer survive retrieval and export?

December 12, 2026. C4, C5 and C7 passed the spelling trigger. Repeat all three on clean queries at the two additional seeds. Use the original three-fit rule unchanged. Independently of that outcome, freeze C4 seed 25 for an engineering diagnostic. This is the first qualifying arm by number. Never promote it from the diagnostic.

E1 tests whether clean-target spelling agreement transfers to exact nDCG. E2 checks the cost on brief inputs. E3 checks query noise outside the edit generator. Use rows 256 through 511 in original development order on each task. Use the first eligible substitution from the randomized sub routine with seed 251215, the brief routine and the literal request suffix " thanks in advance". Use the same labels and compare against Nano on identical edits. Count changed strings. Also report the unedited control. Use the original statistic and pairing. Treat these as dependent stress tests only. Stop any robustness claim on a nonpositive change or conflicting task directions. Cap scoring at ten minutes. Do not select on any of these results.

E4 replays that exact fit and requires identical weights before testing the export. Write changed parameters into a private copy of the original ONNX graph. Require maximum absolute error at most 0.00001, cosine at least 0.9999, finite unit vectors, boundary truncation, and mixed batches. Verify deployed parameter count and the six files. Stop on any mismatch. Do not change the document side.

## R2.6. Measure teacher headroom

December 12, 2026. The direct clean retrieval effect of a better approximation depends on where Stella differs from Nano. Test F1, replacing the query by the actual prompted Stella vector, and F2, moving halfway toward that vector before normalization. Only use the two verified M24 query matrices named query_squad and query_esci. Never train on those rows. Neither diagnostic can ship. Use the same development screens. Attribute the total gain and loss by paired query and report the frequency of ties in utility. A halfway gain below 0.003 weakens the case for additional pure alignment at this scale. A full gain below 0.010 motivates learning beyond teacher-only alignment. This is a reference for interpolation. It gives no upper bound on supervised retrieval. Cap at ten CPU minutes.

## R2.7. Query-dependent architecture

December 12, 2026. Test six architectures that change the meaning of the pooled vector while retaining the same tokenizer and one vector per query. The first round changed one global layer weight. Here each query can select different channels. [Query-dependent dimension selection](https://aclanthology.org/2026.acl-long.849/) motivates testing the idea. Use only U56 training targets, the R2.1 cached features, and pooled statistics obtainable from the deployed encoder. Train with CPU AdamW at 0.001, zero weight decay, batch 128, two epochs on 4,096 examples per source. Train the added parameters alone, starting from the original output. Use seeds 25, 26, 27 and the original three-fit screen. Run all three fits if the first improves both source cosines on the A diagnostic and decreases both anchor errors. Keep exact scores separate from cosine. No deployed component may exceed the remaining 459,328 parameters. Limit each screen to ten minutes.

* G1 learns a scalar gate for each of the three layer contributions, using a 32-unit bottleneck on the concatenated pooled states. It tests specialization by context.
* G2 learns a separate gate per channel of the concatenated hidden state. It tests finer control before projection.
* G3 learns an output channel gate driven by the query. It tests dimension salience without extra information from internal states.
* G4 adds a residual from a nonlinear 128-unit bottleneck on the concatenated pooled states. This tests nonlinear bias.
* G5 predicts the same residual from within-query dispersion and the difference between the special tokens and text. It tests information discarded by mean pooling.
* G6 predicts a residual from differences between adjacent blocks of the existing readout. It tests whether disagreement among early and late representations helps.

Use tanh gates centered at one with a maximum deviation of 0.25 and a residual scaling of 0.01. Use GELU inside the bottleneck. Keep the original linear head. Compare diagnostic similarity errors to the fixed 1,024 A anchors. Stop at the first failed criterion. Any successor must pass artifact parity including empty inputs and batch independence.

## R2.8. Isolate denoising and protect intact queries

December 12, 2026. C4, C5 and C7 repeated a clean loss. Test whether intact queries must move to repair an edited word. Keep the C4 batches, targets and first seed. Train for one pass of 8,192 strings. Use clean Nano as a constraint rather than an extra deployed network. For architecture variants freeze the original weights. Use a single 32-unit bottleneck and one pass at inference. No lexicon or second query encoder may ship.

* H1 trains only the word embeddings with C4 at 0.00003. This tests whether subword meanings alone can repair an edit.
* H2 trains the lowest four blocks plus embeddings at 0.000003. This locates recovery before the first head input.
* H3 trains only blocks nine through twelve at 0.000003. This checks whether later context can recover meaning while preserving both earlier head inputs.
* H4 uses C4 with an additional four times the clean Nano cosine distance on unedited examples. This tests whether stability regularization prevents damage.
* H5 updates the full encoder toward clean Nano outputs for edited strings and original Nano outputs for the rest. This isolates self-distillation from continued teacher alignment.
* H6 inserts a residual bottleneck after the fourth block. This lets the two later blocks of the head inherit corrected features. Train only the bottleneck at 0.001.
* H7 adds a WordPiece continuation indicator to the bottleneck input and restricts the update to words split into multiple pieces. Include the initial token before a continuation. Derive the fixed 30,522 indicators from the shipped tokenizer. Count them conservatively toward the cap. This tests explicit control of false corrections on intact words.
* H8 combines H7 with the H4 stability penalty. Compare H8 directly against each constituent and Nano. Do not add separate deltas.

Use seed 25, AdamW, no weight decay, batch 64 and norm cap one. Require at least 0.005 mean improvement on the fixed substitution diagnostic and clean cosine losses under 0.0005 on both sources before scoring these robustness arms. Only a clean development gain of 0.002 earns two further fits under the original three-fit rule. Require direct clean nDCG and messy evaluation for any claim. Cap each fit at ten minutes. Stop for gradient disagreement with CPU above 0.001 relative error. Verify 8 and 64 mixed examples per path before fitting. Use the training-only masked mean and first special-token fallback for empty input where needed.

## E5. Separate retained checkpoint diagnostic

December 12, 2026. E4 failed its exact replay rule before export. Keep that failure. Test whether a newly fitted C4 recipe at seed 28 yields a verifiable export and a consistent response to the three E edits. Keep this checkpoint before measuring it. Match the serialized parameters to their in-memory digest after reloading and enforce E4 parity unchanged. Use the E panel, budget and stops. Do not pool its results with the earlier three fits. Treat all outcomes as diagnostics.

## R2.9. Restore discrimination during denoising

December 12, 2026. E5 found no retrieval gain from direct clean-target alignment. [Typo-robust contrastive retrieval](https://aclanthology.org/2023.acl-short.95/) suggests that aligning an edited question can still lose the distinction from nearby questions. [Multi-positive training](https://arxiv.org/abs/2403.10939) motivates simultaneous views. Both studies use different systems. Test whether the same issue appears with a fixed document tower.

Use only the authenticated R2.4 bank. Each group has one clean row and two views. Create C4 character and C5 fragmentation variants from the corresponding U56 training row. Never use development negatives. Use batch 32 groups, one pass, AdamW at 0.000003, no decay and gradient clipping at one. Set temperature 0.03 on document pairs. Contrastive views use 0.07. Compare against Nano. Record clean alignment, mean positive and negative margin and exact nDCG on the two clean development tasks. Limit each fit to ten minutes. Use seed 25 first. Require +0.002 clean mean before refitting. Require the original rule for any advance. No robustness claim follows from a loss proxy.

* I1 uses the average teacher alignment loss on the three views, controlling for the change of data and batch size.
* I2 adds the D6 supervised loss on the original training pair for each view. Test whether explicit document pressure corrects the discrepancy.
* I3 adds contrast among neighboring questions to I1. For each view, average the log probabilities of its two partners among the other 95 views. Weight this term by 0.02. Exclude groups with the same source and same positive document from negatives.
* I4 combines I2 and I3 directly. Compare to both constituent models. Never add separate gains.
* I5 trains on intact strings alone with two simultaneous teacher score losses. Combine the D4 distribution loss and the D6 label term with clean alignment, scaling the distribution loss by 0.1 and the pair loss by 0.05. This asks whether ranking objectives with opposite task tradeoffs can help when learned together.
* I6 uses I5 with the edited views as well. This tests whether the teacher's top alternatives retain information the binary label misses.

Inspect exact scores and per-task losses. Pin the first training step at two group sizes and check the independent scalar objective before extending. Keep any passing checkpoint private.

## R2.10. Scale clean learning and change the training signal

December 12, 2026. The [historical recipe](../m13/build_config.json) budgets 200 million examples. Eight thousand new rows may suffice to change behavior but fail to teach a transferable improvement. Test six distinct training signals at four times the C dose. Screen on the exact clean development tasks. Keep the A diagnostic rows completely out of fitting. Draw a fresh fixed 16,384 rows per source from the other U56 rows at seed 25. No test embeddings or judgments enter the bank. Use the verified U4 product and U5 passage matrices as training anchors only. They do not represent customer collections.

* J1 scales C3. Repeat direct teacher alignment with one shuffled pass over the larger sample.
* J2 tests retrieval pressure without labels. Use the top 16 teacher-scored training documents from the query's source. Add 0.1 times teacher softmax KL at 0.03 to alignment. This extends D4 to independent queries without forcing a known positive.
* J3 tests disagreement sampling. Use the union of eight teacher and eight incumbent highest-scoring documents. Fill duplicates with the next distinct teacher choices. Use the same loss as J2. This asks whether explicitly demoting Nano's false positives helps.
* J4 tests cross-domain transfer. Apply J2 on the opposite source. This removes nearly all direct matches while retaining topic and entity directions.
* J5 tests an original correction to the anchor objective. Subtract the mean predicted score error over queries separately for each of 256 fixed anchors per source in each batch. Match centered document scores. Add 100 times this mean square error to cosine loss. This penalizes query-dependent distortions while ignoring a common document bias.
* J6 tests gradient allocation to difficult examples. Weight each query's cosine distance by its initial cosine error divided by the training mean. Clip the multiplier to [0.5, 2]. Keep the same rows. This separates allocation from sampling.

Use full-model AdamW at 0.000003, batch 64, no decay and norm cap one. Keep exact weights before evaluation. Independently verify the anchor construction, gradients at two batch sizes and resumed optimization. Cap each job at ten minutes and check resource guards throughout. Require two reviews of the complete executor before the extended sweep. Require a mean clean gain of 0.002 to repeat the exact recipe at seeds 26 and 27. Apply the original three-fit rule thereafter. Stop weak signals. Keep the clean improvement target unchanged.

## E6. Retained checkpoint deployment diagnostic

December 12, 2026. Check whether learned values in the unchanged graph preserve the measured dispatch and cost profile. Reuse the first-round fixed panel and Qdrant snapshot. Compare the retained seed 28 diagnostic against Nano in FastEmbed 0.9.1 and the pinned main build with matching provider requests. Recheck BGE CPU encoding in each build. Profile provider execution separately. Use the same 128 queries for three randomized blocks. Report Core ML failures separately. Use the original proposed cost criteria. Stop at the end of the agreed M5 window. This measurement has no role in quality selection.

## R2.11. Change token pooling using document supervision

December 12, 2026. The published output averages contextual token projections. It can overcount a word split into several pieces and underweight a discriminative token. Test whether document supervision can teach a better pooling rule. Reuse the training-only bank from D. Each query still requires one encoder pass and one vector. Every arm uses the unchanged document index. The model may multiply per-token output inside the graph before FastEmbed applies its standard mean and normalization. No separate service or lexical index may ship.

* K1 uses one vote per WordPiece word. Divide all pieces of each word by its number of pieces. Keep special tokens at weight one. Count the inferred continuation mask as 30,522 auxiliary entries.
* K2 estimates token specificity from the occurrence count across D training queries. Weight tokens by the square root of smoothed inverse document frequency divided by its vocabulary median. Count 30,522 learned entries. Keep special tokens at weight one.
* K3 measures contextual distinctness. Add 0.5 times the cosine distance from the mean token to the token weight. Test whether atypical tokens contribute more than redundant ones.
* K4 learns one scalar attention logit per contextual token with a linear map on the frozen 1,024-dimensional output. Use teacher alignment alone as a control.
* K5 learns the same map with the clean joint I5 objective.
* K6 predicts the logit from the token deviation from the mean and its elementwise product with the normalized mean. Use a 32-unit GELU hidden layer. Use the clean joint objective. Test whether context changes which tokens matter.
* K7 directly combines K1 with K5 in a trained model. Compare it against each constituent. Keep query-independent token counts inside the model budget.
* K8 uses a single learned scalar per vocabulary entry with the clean joint objective. Test whether context is necessary to reweight terms.

Use verified ONNX outputs on CPU. Train each learned variant on the 8,192 D rows with batch 64, shuffle seed 25, two epochs of AdamW at 0.001 with no decay. Initialize the final map to zero. Use weights one plus 0.5 times tanh of the logit. Normalize each contextual token before applying the learned map. Verify the unweighted baseline on both tasks. Cap each test at ten minutes. Use exact task nDCG and original stops. Require 0.002 on learned pilots before two further fits. Deterministic variants require 0.003 and nonnegative effects on both tasks. No comparison with edited queries can replace a failed clean result.

## R2.12. Test complementary pooling signals directly

December 12, 2026. K2 gave positive changes on both pilot tasks. K3, a deterministic measure of token distinctness inside one query, also moved both in the same direction. Their explanations differ. Rare words need not be unusual in the current sentence. The two rules could also overweight the same token. Use one direct combination L1 if K2 repeats a positive mean on each of three seeds with no negative task average. Multiply the unchanged K2 and K3 weights, then normalize the sum of contextual token vectors. No strength sweep. Keep all three K2 tables fixed. Compare directly with Nano, K2 and K3 using identical query IDs and paired draws. Test each seed. Cap the three clean scores at ten minutes.

Only consider L1 for a disjoint repeat if it clears the original three-fit rule and beats each component in mean. Apply the existing thresholds unchanged to each standalone method. No direct promotion from this screen. Keep all held-out and stress material closed for selection. If no method qualifies, use the fixed seed 25 K2 diagnostic only for mixed-batch export checks and a predeclared stress diagnostic. No selection from diagnostic performance.

## R2.13. Check the simplest repeated gain in the actual runtime

December 12, 2026. K2 and L1 stopped before disjoint selection. L1 beat K2 by only 0.000057 with a paired interval spanning zero. Freeze K2 seed 25 for a private compatibility check. Never tune it on the outcome. Use one 30,522-row float32 table in ONNX. Multiply each output token by the training-only weight. Stock masked mean and normalization remove the common pooling denominator. Verify raw vectors, mixed batches, boundary truncation, and all 2,048 clean development queries against independent weighted means. Count all parameters and package bytes. Use the same E edits on rows 256 through 511 with unchanged seeds. This is a known stress panel. Report paired point changes and intervals. Reuse E6 dispatch and serving controls in a separate confirmed window. Stop on any parity, compatibility, cost or resource failure. Cap each check at ten minutes. The original three-fit stop stands regardless of these diagnostics.

## R2.14. Distinguish specificity from domain bias

December 12, 2026. K2 observed only 10,788 of 30,522 tokens in seed 25. The median weight was one. The table downweights frequent terms while leaving unseen terms at one. Test whether that effect depends on domain-specific frequency or on giving the boundary tokens extra relative weight. Avoid task-specific routing. Keep the same rule for every query and collection.

* M1 learns document frequency separately on the two approved training sources. Take the larger token weight across sources. Suppress terms only when they are common in both. This tests whether cross-domain agreement protects jargon.
* M2 estimates general frequency on all 131,072 U56 training questions. It tests whether better coverage removes sampling noise. Use this fixed bank as a diagnostic only.
* M3 assigns each boundary token the average content weight in the same query. This isolates K2 from the increase in relative special-token emphasis. Keep empty input defined.
* M4 sets the weight of every subword in a split word to the largest rarity weight in that word. This protects rare identifiers from common suffix penalties. Preserve the number of token contributions.
* M5 estimates specificity using only the approved U4 and U5 training documents. Count titles and paragraphs independently, with one vote per token per training document. Use the same smoothed rule. Require authenticated original source texts. Stop if aligned text is unavailable. Never estimate on a target collection.
* M6 applies the original K2 weights to the frozen I5 seed 25 graph. The two hypotheses operate at different places in the encoder. Test directly whether the clean ranking update survives the fixed pooling change. Treat this as a pilot requiring separate refits.

Use the same IDF formula throughout. Fit M1, M3 and M4 for all three original bank seeds directly. The largest deployed vocabulary table is 30,522 floats. Count any extra WordPiece flags separately. Cap each test at ten minutes. Keep the original 0.003 three-fit rule plus a positive paired point difference over K2 before pursuing a compound method. Apply the 0.002 pilot trigger to M6. These probes can falsify an explanation. They cannot reopen a failed earlier arm. Avoid strength sweeps. Keep the original target and release gates.

## M6 repeat procedure

December 12, 2026. Only M6 met the refit trigger. Apply the original I5 optimizer and joint loss to the two independent D sampling seeds 26 and 27. Use each seed's own K2 table. Keep the earlier seed 25 predictions and match their exact ranks. Evaluate all three I5 controls and all three combinations against Nano. Recompute paired differences against K2 and I5. Use the 0.003 mean, nonnegative task means and three positive per-fit means. Require a positive mean difference from K2 and I5. If eligible, use the first seed 25 artifact on the next disjoint development block. No changes to the model, table or recipe after this selection. No transfer or confirmation based on these diagnostics alone.

## R2.15. Frozen disjoint development repeat

December 12, 2026. Freeze M6 fit 25 from [the three-fit report](m6.json) with the corresponding [K2 table](idf.json). Use no edits or query-dependent switches. The reference remains the [original Nano package](baseline.json). Export the existing checkpoint through the verified graph writer and insert the fixed Gather and Mul from K2. Compare stock FastEmbed against the independent masked weighted mean and the saved development rankings. Stop on parity failure. Repeat stock provider, stress, and cost checks separately from selection. Allow ten minutes per check.

Take the next 1,024 eligible SQuAD validation IDs by the existing hash order. Exclude all paragraphs used in the initial 1,024 questions. Retain the same complete paragraph matrix. For US ESCI take the next 1,024 eligible IDs after U1. Exclude the other session's G11 and G19 panel without using its predictions. Require at least one product with a single title across US test rows whose title is absent from the authenticated complete G11 product list. This proves the query was outside that panel. Report any extra exclusions. Include all titled products for selected queries. Preserve the original product ID and minimum title convention, Exact relevance, and all other grades as zero. Check questions, ID overlap, and nonempty positives. On both tasks exclude duplicate token bags against the original panels, the U56 bank, and earlier selected rows. Treat all remaining rows as exposed development. The other session screened ESCI for text changes. Teacher exposure and historical training overlap remain possible.

Reproduce Nano independently before comparing M6. Use original scoring, grouping, and uncertainty. No other model can compete on these rows. Require at least +0.003 on average and nonnegative changes on both tasks to call this a repeat. Require the proposed +0.010 and positive lower bound before any external evaluation. A miss stops this model. Keep results separate from prior selection. No further tuning on either panel. Test natural shopping inputs unchanged. Report a descriptive slice containing punctuation or numbers. Do not use any slice for decisions. Check approved teacher inputs and private shard digests, two real batch sizes and shard resume before encoding. Cap teacher encoding at ten minutes.

## R2.16. Check what robustness means

December 12, 2026. A general quality gain can persist after substitutions even if a model still loses as much from the edit as Nano. Check that distinction using only the existing E arrays. For each query subtract the intact M6 minus Nano gain from the edited gain. Average by task and use the same paired cluster resampling. Keep all three edit types including unchanged strings. Report the change in each model's score from each edit. This is an exploratory interpretation of observed scores. No selection or new claim about real traffic follows. Cap the analysis at two minutes.

## R2.17. Check approximate search over the whole serving panel

December 12, 2026. The 16-query prefix in the timing run showed lower approximate neighbor overlap for M6. Measure the remaining 112 queries once, and reproduce the first 16 separately. On main CPU, compare each frozen model's normal top ten with its own exact unquantized top ten from the same stock collection. Use single-text requests, the original order, and no label access. Report the prefix, remaining queries, and all 128. Bootstrap paired query differences with 10,000 draws, seed 251212. Stop after this one panel or two minutes. This measures neighbor fidelity on a mixed-domain workload. It has no role in model selection.

## R2.18. Check all frozen CPU outputs on main

December 12, 2026. The selection and repeat used the released FastEmbed CPU path. Verify the complete output matrices on the same repeat texts with both revisions of the runtime under the same settings. Require output shape, float32, unit norm, maximum coordinate error 0.00001, and minimum cosine 0.9999. Report byte identity separately. Use no new relevance scores, editing or model selection. Cap each pass at two minutes.
