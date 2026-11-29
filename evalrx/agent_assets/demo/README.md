# Packaged demo data

This is a deterministic 120-row teaching sample drawn from
`examples/m2_m3/deco_hallu_explore/reference_output/records.json`.

Each row is a real yes/no VLM evaluation result. The sample contains 40 rows
for each of the 2B, 4B, and 8B checkpoints: 20 adversarial failures, 10
adversarial passes, and 10 present-object passes. Sampling uses seed
`20261129`. FAIL/PASS labels and case-level attention signals are copied from
the source evaluation; EvalRX does not re-run or re-score the subject model.

The outcome balance is intentional and is not representative of the full
dataset. Use this sample to learn the workflow, not to reproduce benchmark
claims. Rows sharing `image_id` are kept on the same side of the demo's
held-out split.
