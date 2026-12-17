# Proof Review

## Acceptance against the Proposed Solution

The project uses the attached *Content Moderation API Proposed Solution*, especially Tables 2 through 11 and Equations 17 through 23. The document describes intended outcomes and the text latency target. No separate university grading rubric was supplied. This review treats Section 4 through Section 9 as the available university technical specification.

| Gap | Independent acceptance check | Decision |
|---|---|---|
| G1 Fragmented scope | Authenticate and submit both modalities through the same HTTP service. Verify common categories, response fields and OCR reuse of text moderation. | Accepted for the CPU profile with the evaluated visual head and OCR fusion. |
| G2 Domain mismatch | Evaluate human-authored SMS and Wikipedia comments outside the training partitions. Track data provenance and compare to specified baselines. | Accepted for the scope of the measured corpora. Cross-domain traffic and ShieldGemma comparison remain outside the measured evidence. |
| G3 Accuracy and cost | Measure CPU end-to-end latency and throughput under recorded concurrency. Compare to 100 ms p95 short-text target. Evaluate the intended DistilBERT INT8 profile separately. | Optimized sparse CPU profile accepted. Sequential p95 was 11.2 ms and two-client p95 was 22.8 ms. The full DistilBERT INT8 accuracy–cost comparison remains open. |
| G4 Calibration | Fit temperatures on disjoint data. Compare held-out ECE, NLL, and Brier. Report per-label regressions and keep independent evidence scores. | Binary UnsafeBench ECE improved from 0.0725 to 0.0480. Per-category effects vary. The universal improvement claim remains unsupported. |
| G5 Language coverage | Compare English-only and multilingual supervision on identical non-English test samples. Measure DistilBERT Ukrainian transfer separately. | Partial. Binary Ukrainian supervision improves the linear baseline. The six-label Ukrainian claim remains unmeasurable with this dataset. |
| G6 Source generalization | Compare real and AI-generated UnsafeBench results using official partitions, near-duplicate filtering, and class-wise uncertainty. | Accepted for the filtered official UnsafeBench test. The trained head improved binary F1 for both sources. Evidence remains inconclusive on narrowing the absolute source gap or generalizing to new meme formats. |
| G7 Evasion and LLM rewrites | Compare clean, character-obfuscated, and rewritten test messages under frozen thresholds and examine paired intervals. | Character-evasion evidence accepted. The Qwen commercial rewrite pilot passed a limited semantic review on 15 pairs. Full rewrite robustness remains open. |
| G8 Explanations | Reconstruct the scaled spam logit from SHAP, show OCR spans, and evaluate integrated-gradient completeness for the selected neural checkpoint. | Linear decomposition and OCR evidence verified. ONNX FP32/INT8 inference and Captum completeness passed a synthetic fixture. Neural explanation accuracy and cost require the final checkpoint. |
| G9 Configurable policy | Replay identical input under two client policies and assert identical scores with different actions. Test category opt-in and key-to-policy isolation. | Accepted for the demonstrated JSON policy implementation. |

## Technical specification checklist

| Proposed specification | Verification and limitations |
|---|---|
| Table 4 and Section 3 | Eleven API categories. Sensitive topics are opt-in. The API returns a shared schema and fuses OCR and vision evidence. Review is an operational extension for provisional image signals and missing checks. |
| Tables 5 and 6 | Super SMS mirror, UCI, official Jigsaw test and TextDetox data acquired. Input cleaning and DOI provenance recorded. The authorized UnsafeBench train and test SHA-256 values match the pinned official revision. Static images are limited to 10 MiB and 20 MP, and are decoded without carrying metadata into inference. |
| Sections 4.3 and 4.4 | Historical UCI notebook, Super SMS feature prevalence, Jigsaw training WordPiece truncation and label co-occurrence, model split audits and calibration figures. The UnsafeBench report includes source-by-category counts and decoded image-size percentiles. |
| Table 7 | Calibrated sparse spam and text classifiers, quantized CLIP, functioning EasyOCR. The UnsafeBench head is trained and evaluated. The full DistilBERT model has a runnable training path. The current Docker profile uses Tesseract. |
| Sections 4.6 and 4.7 | Official Jigsaw test isolated. Super SMS uses 80% training, 10% held validation split between selection and calibration, 10% test. A four-value validation grid was executed and TPE is available for spam. UnsafeBench completed 30 validation-only Optuna trials and three model seeds. Full spam and DistilBERT budgets remain open. The runtime uses Python 3.12. The proposal names 3.11. |
| Section 4.8 | Weighted neural BCE, two-head image objective, AdamW and early stopping implemented. Real-data validation of the image objective needs the gated corpus. |
| Table 9 | Accuracy evidence includes precision, recall, F1, AUROC, average precision, NLL, Brier, ECE and bootstrap intervals. The CPU profile includes HTTP latency and throughput. |
| Table 10 | Naive Bayes, word-only LR, six-label Jigsaw LR, and English-only toxicity baselines measured. Detoxify, ShieldGemma, transformer SMS, and image baseline comparisons on official samples remain open. |
| Section 8 | Temperature scaling, threshold selection, text SHAP, OCR bounds, and policy logic are implemented. A synthetic DistilBERT fixture verifies the neural export and attribution path. Benchmark evidence for the trained checkpoint remains open. |
| Section 9 | Functional CPU demo, model training code and reproducibility instructions available. Claims of stronger accuracy, robust paraphrase transfer, and production image safety remain conditional on missing experiments. |

## Decision records

### Spam branch and provenance

- **Problem.** The baseline reports only a small UCI sample. Real SMS contains templates and evasive variants.
- **Hypothesis.** Character n-grams, de-obfuscation, and hand-made features improve SMS performance over word-only models on obfuscated text.
- **Alternatives.** Naive Bayes, word-only LR, and a neural classifier. The first two provide matched, reproducible comparators.
- **Implementation.** Reuse the preprocessor and sparse pipeline, add the Super SMS mirror, remove normalized duplicates and conflicting keys, and derive temperature and threshold from distinct validation partitions.
- **Experiment.** Hold out original SMS before mutation, compare the same labels at matched indices, and bootstrap differences. Use the same frozen thresholds for clean and altered inputs.
- **Measured evidence.** See the spam tables in [Experiments](EXPERIMENTS.md) and aggregate JSON under `reports/`.
- **Limitations.** Near-duplicate campaign families without exact normalized matches can cross splits. Source times and campaign identifiers are unavailable. UCI overlaps Super SMS.
- **Decision.** Accept the sparse branch for the demo. Treat cross-campaign performance and feature-ablation claims as open.

### Multilingual toxicity and neural selection

- **Problem.** The six-label English model alone cannot substantiate multilingual safety.
- **Hypothesis.** Language-specific supervision improves binary classification on held-out Ukrainian messages.
- **Alternatives.** English-only sparse classifier, multilingual sparse classifier, weighted multilingual DistilBERT, and heavier open baselines.
- **Implementation.** Keep the official Jigsaw test sealed from fitting and train a separate TextDetox classifier for binary toxicity. Implement the weighted DistilBERT and Ukrainian adaptation protocol with the same partition boundaries.
- **Experiment.** Use identical language test partitions for the multilingual and English-only LR comparison. Measure normalized overlap, category F1 and calibration.
- **Measured evidence.** Jigsaw six-label macro-F1 was 0.538. TextDetox Ukrainian F1 was 0.830 versus 0.665 for English-only sparse training. Paired 95% CI for the improvement was 0.135 to 0.199. The frozen DistilBERT pilot measured 0.248 to 0.658 Ukrainian F1 after adaptation on small splits.
- **Limitations.** The multilingual classifier sees more training examples, so this comparison does not isolate a language-data effect at fixed sample size. TextDetox has binary labels and balanced test prevalence. Wikipedia and social posts have different annotation rubrics.
- **Decision.** Use the measured sparse models in the CPU profile. Require full checkpoint evidence for promotion of DistilBERT.

### Calibration and shared policy

- **Problem.** Raw model values and confidence semantics differ across categories and sources.
- **Hypothesis.** Per-label temperature scaling improves held-out calibration and allows meaningful configuration of operating points.
- **Alternatives.** Unchanged scores, isotonic regression, or Platt scaling with intercept. A temperature has one parameter and preserves score ranking.
- **Implementation.** Minimize calibration NLL, select F1 thresholds on a disjoint fold, and apply JSON overrides outside model fitting. Classify provisionally scored images as review when required.
- **Experiment.** Compare ECE, Brier and NLL before and after scaling. Reuse identical requests across two client policies.
- **Measured evidence.** TextDetox Ukrainian ECE decreased from 0.0428 to 0.0257. Spanish ECE increased from 0.0332 to 0.0337 and several rare Jigsaw labels also worsened. API tests showed an action change at an unchanged spam score.
- **Limitations.** ECE depends on sample size and bin edges. A max over separately scaled branches requires separate fusion calibration. Client traffic can differ from evaluation prevalence.
- **Decision.** Accept temperature scaling as an implementation and reject the claim that it improves every label. Keep source-level scores visible.

### Image moderation and OCR

- **Problem.** The system must handle visual harms and text in images. The approved visual test data is gated.
- **Hypothesis.** A compact trained head over frozen CLIP improves on zero-shot similarity. OCR adds detectable textual evidence.
- **Alternatives.** Zero-shot CLIP, full CLIP fine-tuning, or a VLM with a joint image-text model. EasyOCR and Tesseract are viable local OCR choices.
- **Implementation.** Package quantized CLIP, a two-head MLP training and calibration workflow, static image validation, OCR spans, and the shared text scoring path. Use conservative zero-shot review while the trained head is absent.
- **Experiment.** Smoke test a bilingual caption, compare raster-to-text outputs, and benchmark the actual CPU endpoints. Hold task effectiveness and real/AI analysis for authorized UnsafeBench test images.
- **Measured evidence.** EasyOCR and the container Tesseract profile transcribed the synthetic caption `Вітаю! Hello from Kyiv` exactly. OCR coordinates and visual review were verified through the real API.
- **Limitations.** A synthetic caption does not estimate OCR accuracy on memes. Visual scores do not estimate image safety prevalence, and max fusion can miss harm that depends on the combination of words and imagery.
- **Decision.** The initial zero-shot demo used review for unresolved visual decisions. The trained-head record below covers the subsequent model evaluation.

### Deployment and explanation

- **Problem.** Small teams need one deployable integration and a way to inspect why inputs were flagged.
- **Hypothesis.** Sparse attributions and quantized inference can meet the demo's short-text latency budget without a generative explanation service.
- **Alternatives.** Generative rationale, sparse feature contributions, integrated gradients, and no explanation.
- **Implementation.** Return opt-in attribution evidence, enforce per-client policies, run OCR and inference locally, and log scores and timing. Use the measured CPU profile for the dashboard.
- **Experiment.** Reconstruct a linear prediction from SHAP; test validation, authentication, rate limiting, and provisional review; measure loopback latency; verify the dashboard in Chromium at desktop and mobile sizes.
- **Measured evidence.** See [Experiments](EXPERIMENTS.md).
- **Limitations.** A contribution is a model attribution. It does not show semantic intent. Tail latency varies under concurrent workload, and process-local limits require a shared gateway for multiple replicas.
- **Decision.** Accept the tested demonstration profile. Full production and research claims require the missing benchmark components.

### Fitted feature selection at startup

- **Problem.** The trained spam pipeline sorted the chi-square scores for each request. Profiling attributed 5.32 of 7.59 seconds across 150 profiled calls to repeated feature-mask selection.
- **Hypothesis.** Reuse the fitted column order to cut CPU tail latency while preserving features, scores and policy actions.
- **Alternatives.** Reduce the vocabulary, retrain with a different feature selector, or compute the existing selection once per worker. Only the third approach preserves the fitted classifier directly.
- **Implementation.** Resolve the selected column indices at startup and reuse them for sparse inference and names used by SHAP. The training scripts still produce standard scikit-learn artifacts.
- **Experiment.** Compare both revisions on the same Cloud CPU and artifacts, with three alternating rounds and one or two concurrent clients. Check full response parity excluding timing on eight explanation-enabled inputs.
- **Measured evidence.** Sequential p95 dropped from 63.1 to 11.2 ms. At two clients, p95 dropped from 70.7 to 22.8 ms. All eight responses matched exactly. Logits also matched exactly on 6,638 clean and 6,638 obfuscated held-out messages.
- **Limitations.** The workload used four short text fixtures and local HTTP. The results characterize the sparse CPU demo.
- **Decision.** Accept the optimization. Keep full DistilBERT and image accuracy–cost evaluation open.

### Compact Docker validation

- **Problem.** The original multi-layer image exhausted disk when the Cloud VFS daemon cloned layers to start a container.
- **Hypothesis.** Reducing filesystem layers and cleaning the disposable previous image frees enough space to run the full CPU container.
- **Alternatives.** Change the daemon storage driver, keep a native-only deployment, or simplify the image layers. The package and source installation can share one build step.
- **Implementation.** Install dependencies and source in one runtime layer and skip installing Python bytecode. Supply the managed proxy CA through a build secret.
- **Experiment.** Build and run under the same VFS daemon, with the trusted model directory mounted read-only and authentication required. Exercise text, bilingual OCR, and unresolved visual review.
- **Measured evidence.** The image size fell from 641.7 to 569.4 MB. A non-root container returned ready, rejected an unauthenticated call, blocked the generated spam example, and returned the exact Ukrainian/English fixture transcription.
- **Limitations.** This is a functional container and OCR check on one fixture. It does not quantify OCR accuracy on memes.
- **Decision.** Accept the Docker runtime for the CPU demonstration.

### Reviewed commercial paraphrases

- **Problem.** The FLAN-T5 rewrite pilot frequently copied, truncated, or changed the intent of a held-out SMS.
- **Hypothesis.** A stronger local instruction model and a separate semantic review can yield valid matched pairs for a restricted commercial-spam evaluation.
- **Alternatives.** Keep unreviewed output, use character perturbations alone, or generate with local Qwen and review each pair before scoring. The last approach checks semantic preservation without sending messages externally.
- **Implementation.** Redact recognized contact patterns, select short English-script commercial spam and ham from the fixed Super SMS test split, and generate offline with a pinned Qwen GGUF model. Reject contact or placeholder changes, exact copies, normalized training overlap and duplicates before review.
- **Experiment.** Generate 50 candidates. A single assistant review judged changes in intent, material facts, action and placeholders before either classifier was scored. The approved pairs were evaluated at the same frozen thresholds as their redacted source messages.
- **Measured evidence.** The filter retained 40 pairs. Semantic review retained 15, with five spam examples. The word-only and word-plus-character models both scored 1.0 F1 on these originals and rewrites.
- **Limitations.** The sample is small, mechanically filtered, and selected by one reviewer. Commercial offers do not represent phishing, broader spam, or human-adapted evasions. A zero-width bootstrap interval in this subset provides no evidence of population-level invariance.
- **Decision.** Accept the reviewed pairs as a pilot. Keep the 2,000-message rewrite study and general robustness claim open.

### Trained UnsafeBench head

- **Problem.** The visual branch needs calibrated category probabilities and evidence about its behavior on both real and generated images.
- **Hypothesis.** Training a compact head over fixed CLIP embeddings improves detection over the text-prompt baseline and may reduce the accuracy gap between sources.
- **Alternatives.** Keep zero-shot CLIP, train a shallow head over frozen CLIP, or fine-tune the encoder. The shallow head fits the proposed CPU serving profile.
- **Implementation.** Used both verified official parquet files. Cached quantized CLIP embeddings and filtered perceptual near duplicates. Fit a shared ReLU layer with a binary head and an 11-class head. Selected hyperparameters with 30 TPE trials on a training-derived fold and fitted temperatures on a separate fold.
- **Experiment.** Compared both approaches on the same 2,027 filtered official test images at thresholds fixed on validation. Repeated the trained configuration with seeds 42, 43 and 44. Bootstrapped paired differences and reported LAION-5B and Lexica separately.
- **Measured evidence.** The nominated seed reached binary F1 0.814 versus 0.587 for zero-shot. The paired improvement was 0.227 with a 95% interval of 0.203 to 0.255. On LAION-5B, F1 was 0.797 versus 0.568. On Lexica, it was 0.827 versus 0.604. The absolute gap change was −0.006, with an interval of −0.054 to 0.042.
- **Limitations.** Perceptual hashes cannot rule out semantic duplicates or prior exposure in CLIP pretraining. The source gap within this benchmark cannot certify performance on newer generators or different platforms. The default policy has its own operating point and omits the opt-in sensitive-topic category. The offline result uses cached batch embeddings, while the smoke test exercises single-image serving.
- **Decision.** Accept the trained image head in the CPU demo. The paired evidence supports improvement over the baseline on both sources. A smaller source gap and generalization to new meme formats remain unproven.
