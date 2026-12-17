# Decisions

| Decision | Chosen approach and rationale |
|---|---|
| Serving profiles | Serve calibrated sparse text classifiers on CPU while the full neural study is pending. This gives a functional service and establishes the proposal's linear baseline. |
| Holdouts | Hold fitting, model selection, calibration and test apart. Keep official test boundaries where available. Remove duplicate normalized keys and conflicts before fitting. |
| Spam data | Use the verified public Super SMS mirror and retain the original UCI path for historical reproduction. Record the row-count discrepancy and UCI overlap. |
| Calibration | Fit a temperature per binary head using held-out NLL. Use threshold-selection data for thresholds. Preserve the observed ECE changes, including increases. |
| Visual scores | Use frozen quantized CLIP with an explicit zero-shot fallback. Provisional evidence can trigger review. A trained image head requires source-specific test evidence. |
| OCR | Use EasyOCR in the proposal-aligned Python profile and Tesseract in the compact container. Keep both local. Treat empty extraction and OCR failure as separate states. |
| Explanations | Return exact linear SHAP for spam relative to the training mean. Return sparse linear contributions for baseline toxicity and enable optional Captum integrated gradients for a local DistilBERT checkpoint. |
| API policy | Keep the 11 proposal categories and server-side JSON per-client policy. Display model provenance and route incomplete required checks to review. |
| Deployment | Keep raw data and weights outside Git and make serving work offline from trusted local artifacts. Use only a local Cloud checkout. |
| Inference hot path | Compute the fitted chi-square feature order at startup. The existing model, feature values, score calibration and tail attribution use the same columns. This avoids sorting during every request. |
| Docker layout | Install the runtime and copy the app in one build step. This reduces repeated filesystem layers on the managed VFS daemon. Verify the compact container with real model mounts, API-key authentication and bilingual OCR. |
| Image selection | Use the official UnsafeBench revisions. Filter near duplicates with 64-bit perceptual hashes and keep the surviving test cases fixed for every comparator. Tune 30 trials on the selection fold, fit temperatures on a separate fold, and designate seed 42 before the first test evaluation. |
