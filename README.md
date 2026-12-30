# CLaS at SemEval 2027

This system can answer questions in 20 languages.
For example, it can answer an English question in Persian.

## Method

The system uses **Adaptive Activation Steering**.
For each question and language pair, it selects a layer of the model.
For each new token, it adjusts the activations in that layer.
It also changes the activity of selected neurons to control the language and reduce repetition.

The question and the model weights stay the same.

## Installation

Use Linux, Python 3.12 and one NVIDIA GPU with BF16 support.
The [CLaS organizers](https://clas-semeval2027.github.io/clas.semeval2027/submit/) use an A100 or H100.

Run these commands in the main directory of the repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Llama, get access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).
Then sign in with `hf auth login`.

## Prepare the questions

If you have the question files, go to [Generate answers](#generate-answers).
To get the public [CLaS-Bench questions](https://huggingface.co/datasets/DGurgurov/CLaS-Bench), run these commands.

```bash
python -m pip install -c requirements.txt datasets==3.6.0
python download_data.py --skip-train --out data
```

The script saves one UTF-8 text file for each source language in `data/validation/`.
For example, `en.txt` contains the English questions.
Each line contains one question.

## Generate answers

1. Set `--questions-dir` to the directory that contains the questions.
2. Use a new directory for `--out` each time.
3. Make sure that you can write to the parent directory.
4. Run one of the commands below.

**Tiny Aya on T2**

```bash
bash run.sh --model CohereLabs/tiny-aya-global \
  --track t2 --questions-dir data/validation --out outputs/aya-t2
```

**Llama on T3 with Japanese as the target language**

```bash
bash run.sh --model meta-llama/Llama-3.1-8B-Instruct \
  --track t3 --t3-target ja \
  --questions-dir data/validation --out outputs/llama-t3-ja
```

Both models support `--track t1`, `--track t2` and `--track t3`.
For T3 only, set `--t3-target` to `ja` (Japanese), `ru` (Russian) or `de` (German).

The first run downloads the model, multilingual E5 and fastText.
The system uses BF16 and greedy decoding.
It generates a maximum of 1,024 new tokens per answer.

## Output

The system saves one JSON file for each language pair.
It saves the original answers in the same order as the questions.
For English to Persian, the first example writes `outputs/aya-t2/en_to_fa.json`.

## Time on one GPU

We measured generation time on one NVIDIA V100S (32 GB) with FP16.
The estimates below use the average time per answer and 100 questions per source language.

| Track | JSON files | Llama | Tiny Aya |
| --- | ---: | ---: | ---: |
| T1 | 90 | 8.7 h | 5.0 h |
| T2 | 100 | 9.7 h | 5.5 h |
| T3 per target language | 19 | 1.8 h | 1.1 h |

These estimates exclude downloads, model loading and evaluation.
We did not measure BF16 times on an A100 or H100.

## Rebuild the components (optional)

The system uses the files in `components/` for both models.
To rebuild these files, use two new directories.
This procedure also uses Qwen3-8B for evaluation.

```bash
python -m pip install -r requirements-rebuild.txt
python -m steering.rebuild --work reports/rebuild --out reports/rebuilt-components
```
