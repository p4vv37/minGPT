# minGPT - Beyond the Basics

Starting with [Andrej Karpathy's original minGPT](https://github.com/karpathy/minGPT), this repository explores several techniques used in modern language models. Each technique is introduced through a small, runnable change to the same codebase.

## Step 00 - Baseline

[Karpathy's original model](mingpt/model.py) learns to predict the next character
in Tiny Shakespeare. This step adds a [benchmark](benchmarks/run.py) to measure
training and generation before changing the model.

**Prompt** · [Hamlet, Act 3, Scene 1](https://www.folger.edu/explore/shakespeares-works/hamlet/read/3/1/)

> HAMLET:<br>
> To be, or not to be, that is the question:<br>
> Whether 'tis nobler in the mind to suffer<br>
> The slings and arrows of outrageous fortune,

**Model continuation** · Sampling at temperature 0.8, seed 42, excerpt

```text
Which wasper them tempty of death; let her eyes,
Or I will acceptal pities.

KING RICHARD II:
Tut, I will, be such a little give me positon.

TYRREL:
What shall doth come; for then I would saw his woes.
```

## Run the benchmark

Install PyTorch and NumPy, then run these commands from the repository root.

```bash
curl -fL --create-dirs https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o projects/chargpt/input.txt
python -m benchmarks.run --train
python -m benchmarks.run --generate
```

Training saves `model.pt` and `train.json` in `benchmark-results/`. Generation
loads the checkpoint in a fresh process and writes `generate.json` and
`sample.txt`. The [settings at the top of the script](benchmarks/run.py#L12)
control the data path, output directory and number of runs. Change `OUT`
to keep a separate run.

## Benchmark

| Setting | Value |
| --- | --- |
| Dataset | [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), one token per character |
| Parameters | 11,483,904 |
| Architecture | 6 layers, 6 heads, embedding size 384 |
| Context | 2,048 characters |
| Training settings | FP32, seed 42, dropout 0 |
| Hardware and software | RTX 4090, PyTorch 2.9.1, CUDA 12.8 |

Peak memory is the maximum [tensor memory allocated by PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda#memory-management)
in each process. The six [causal masks](mingpt/model.py#L47) alone occupy 96 MiB
at this context length. Each layer stores a 2,048 × 2,048 matrix in FP32.

### Training

By default, `--train` runs 2,500 AdamW steps on the first 90% of the text at a
learning rate of 0.0003. Each batch contains 8 sequences of 2,048 characters, for a total of
40,960,000 training tokens. The table shows training loss on the first and last
batches and validation loss on one fixed batch from the remaining 10%.

| Step | Time (s) | Tokens/s | Peak MiB | Training loss | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 Baseline | 534.11 | 76,689 | 10,703.14 | 4.277 → 1.233 | 4.282 → 1.524 |

The table reports results through step 2,500 of a 5,000-step experiment used
to choose the default. Of the checkpoints saved every 500 steps, the one at
step 2,500 had the lowest loss on the full validation split (1.565).

### Greedy generation

The timed prompt is the first 1,536 characters of the validation split. The Hamlet
sample above runs separately. To generate 512 more characters, [GPT.generate](mingpt/model.py#L283)
makes 512 forward passes. The first reads 1,536 characters. The last reads 2,047
and predicts character 2,048.

| Step | TTFT (ms) | TPOT (ms) | Tokens/s | P95 (ms) | Peak MiB | KV cache MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 Baseline | 5.300 | 7.797 | 128.33 | 4,007.92 | 366.84 | 0 |

The baseline keeps no keys or values between passes. Each new token requires
processing a longer prefix, so later tokens can cost more than the first.

TTFT and full generation benchmarks use a batch size of 1 and 5 warm-up runs each.
The median duration of 20 full 512-token runs is saved as `median_ms` in `generate.json`.

- **Time to first token (TTFT)** is the median of 100 one-token runs. It includes
  processing the prompt already on the device and choosing the first token.
- **Time per output token (TPOT)** estimates the average time per token after
  the first using `(median_ms - TTFT) / 511`.
  A separate pass records all 512 step times in `generate.json`.
- **Tokens/s** includes the first token and equals `512 × 1000 / median_ms`.
- **P95** is the 95th percentile of the 20 full generation times.
- **KV cache** measures the memory occupied by keys and values retained between
  steps. The baseline retains none (0 MiB). Peak memory includes temporary tensors.

## Related projects

- [nanoGPT](https://github.com/karpathy/nanoGPT) - training and reproducing GPT models
- [nanoGPT-inference](https://github.com/czhou578/nanoGPT-inference) - standalone inference experiments
- [Building from Scratch](https://github.com/garg-aayush/building-from-scratch) - GPT-2 training, tokenization and inference optimizations
- [Inferno](https://github.com/yashkothari42/inferno) - building an inference engine in Rust
- [NanoServe](https://github.com/pjdurden/nanoserve) - serving, scheduling and Triton kernels
- [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) - implementing language models in PyTorch

## Credits

Andrej Karpathy wrote the [original minGPT](https://github.com/karpathy/minGPT/tree/37baab71b9abea1b76ab957409a1cc2fbfba8a26).
See his [original README](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/README.md)
and the [MIT license](LICENSE).
