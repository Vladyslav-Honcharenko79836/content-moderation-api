# Roadmap

| Milestone | Acceptance evidence | State |
|---|---|---|
| Reproduce the upstream SMS baseline | Historical script and upstream tests | Preserved |
| Validate the CPU profile | Held-out model metrics, API tests, browser interaction and container smoke test | Completed for the sparse CPU profile |
| Measure serving optimization | Match legacy scores and explanations and repeat the same text workload against both revisions | Completed. See Experiments. |
| Profile the training data | Jigsaw label co-occurrence and WordPiece truncation, and Super SMS feature frequencies | Completed for text and UnsafeBench images. |
| Complete the image study | Authorized UnsafeBench official partitions, calibrated two-head model, zero-shot baseline, real versus AI metrics and intervals | Completed for the official benchmark after near-duplicate filtering. |
| Complete the DistilBERT study | Full Jigsaw training with three seeds, same-test linear and Detoxify results, Ukrainian transfer, INT8 parity and short-text latency | Requires a longer accelerator run |
| Finish the robustness study | Balanced, held-out character and LLM rewrite suites, independent semantic review, paired intervals | Character suite measured. Rewrite claims depend on label audit. |
| Confirm university acceptance | Review all listed gaps and Section 4 through Section 9 requirements against measured evidence | See Proof Review |
