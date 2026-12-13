import evaluate
wer_metric = evaluate.load("/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--wer/e41eaa77ca7152430cd94704de20946c1b004b5b488ab5d20b26fb81c6c15506/wer.py")

# Exemple d'usage
reference = "bonjour le monde"
prediction = "bonjur le mond"

wer_score = wer_metric.compute(references=[reference], predictions=[prediction])
print(f"WER: {wer_score}")