# MS COCO 2017 Image Captioning Experiment Summary

## Overall Test Set Comparison (5,000 Images, 5 References / Image)

| Metric | Vanilla RNN (tanh) | LSTM |
| :--- | :---: | :---: |
| Parameters | 13,707,340 | 15,939,148 |
| Best Validation Epoch | 3 | 3 |
| Best Validation Loss | 2.5759 | 2.3485 |
| Best Validation Token Acc | 47.21% | 50.20% |
| Avg Train Time / Epoch | 132.96 s | 144.46 s |
| Inference Latency / Image | 11.241 ms | 11.770 ms |
| Corpus BLEU-1 | 67.42% | 69.95% |
| Corpus BLEU-2 | 49.53% | 52.26% |
| Corpus BLEU-3 | 35.05% | 37.61% |
| Corpus BLEU-4 | 24.60% | 26.89% |

## Length-Bucketed BLEU Comparison

| Length Bucket | Images | RNN BLEU-1 | LSTM BLEU-1 | RNN BLEU-4 | LSTM BLEU-4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Short (1-10 tokens) | 534 | 63.61% | 67.00% | 24.22% | 26.12% |
| Medium (11-20 tokens) | 4300 | 67.79% | 70.26% | 24.65% | 27.11% |
| Long (21-30 tokens) | 166 | 69.97% | 71.06% | 24.29% | 23.55% |
