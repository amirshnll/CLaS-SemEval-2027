# CLaS at SemEval 2027

This system can answer questions in 20 languages.
For example, it can answer an English question in Persian.

[Installation](#installation) · [Generate answers](#generate-answers) · [Results](#public-validation-results) · [Reproduce the results](#reproduce-the-development-results)

## Architecture

The system uses **Adaptive Activation Steering**.
The model gets the original question in its standard chat format.
The system changes the activity of selected layers and neurons during generation.
The model weights stay the same.

```mermaid
flowchart TD
    Q[Question] --> E[Multilingual E5]
    Q --> M[Llama or Tiny Aya]
    E --> S[Layer selection and quality prediction]
    P[Language pair] --> S
    A[Saved components] --> S
    S --> C[Token controller]
    A --> C
    C -->|Activation and neuron changes| M
    M -->|Recent tokens| F[Language and repetition checks]
    F -->|Feedback| C
    M -->|Final answer| J[JSON file]
```

| Step | What the system does | Code |
| --- | --- | --- |
| Select a layer | E5 converts the question to a vector. The system uses similar questions and the language pair to set the layer and initial strength. | [Selection](steering/portfolio.py), [transfer between languages](steering/sharing.py) |
| Predict quality | The predictor estimates relevance, fluency, target language use and repetition. | [Predictor](steering/answer_model.py) |
| Control each token | The controller adjusts the strength of the change. It can also increase the activity of selected neurons. | [Token control](steering/token_control.py), [neurons](steering/neurons.py) |
| Check the answer | The system checks for changes in language, repeated words and repeated ideas. It can undo a previous adjustment. | [Memory](steering/semantic_memory.py), [feedback](steering/regulation.py) |
| Check a correction | The system predicts the next tokens with and without a correction. It uses the comparison to decide whether to apply the correction. | [Prediction](steering/counterfactual.py), [decision](steering/guided_probe.py) |

The system subtracts the source activation vector from the target activation vector.
It scales the result to unit length to get the [steering direction](steering/directions.py).
The controller adds a multiple of this direction to the selected layer.
It can change this amount at each token.

The system checks groups of 24 tokens for repeated ideas.
It limits each forecast to the next check or the end of the answer.
It skips the forecast if fewer than eight tokens remain in the interval.

For Llama, the system also checks up to 128 tokens of a trial answer.
It can use a second trial to select a different setting.
It then generates the final answer from the original question.
For Swahili, Llama has an additional [repetition control](steering/echo_policy.py).

The [submission script](steering/submission.py) saves the final answer from the [generator](steering/parallel.py).
The judge runs separately during evaluation.

<details>
<summary>Files for each model</summary>

The system reads [components/llama](components/llama) or [components/aya](components/aya).

| File | Use |
| --- | --- |
| `directions.safetensors` | Language profiles and the [neurons](steering/channels.py) that respond most often to each language |
| `routes.safetensors` | Layer and strength options for each pair, with scores from calibration |
| `main.safetensors` | Quality predictor for new questions |
| `partitions.json` and `fold0.safetensors` to `fold3.safetensors` | Question groups and the predictor for each group |
| `*-echo.safetensors` | Additional repetition control for Swahili in Llama |

The system can use calibration data from another language pair.
It checks the proposed setting against the original setting on separate examples before it accepts the change.

</details>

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

## Public validation results

We ran both models on 29 and 30 December 2026.
Each model generated 15,400 answers for 220 language pairs.
We used FP16 on two Tesla V100S GPUs, one per model.
Qwen3-8B rated relevance and fluency.

The table gives the overall score for each track on the public questions.
The T3 columns show the target language.

| Model | T1 | T2 | T3 Japanese | T3 German | T3 Russian |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Llama 3.1 8B Instruct](results/llama/scores.json) | 95.40% | 89.53% | 92.82% | 98.20% | 97.96% |
| [Tiny Aya Global](results/aya/scores.json) | 97.82% | 97.15% | 96.10% | 98.97% | 98.09% |

Use the [track scores](results/tracks.csv) or [language pair scores](results/pairs.csv) to compare the three metrics.
Select `all70` in the track table for the full run.
The [calculation steps](results/notes.txt) explain how to check the scores from the [Llama ratings](results/llama/ratings.csv) and [Tiny Aya ratings](results/aya/ratings.csv).
Blank cells indicate missing ratings.

Both jobs ran at the same time and finished in about 24 hours and 35 minutes.
See the [completion counts](results/progress.csv), [run times](results/performance/runs.csv) and [hardware report](results/performance/runtime-memory.pdf).

![Generation and grading time for each model](results/performance/runtime.png)

The [neuron experiment](results/neurons) measures the effect of removing selected neurons on prediction loss.

## Reproduce the development results

| Purpose | Command | Precision | Judge |
| --- | --- | --- | --- |
| Generate answers for CLaS | [`bash run.sh`](run.sh) | BF16 | The organizers run their judge separately. |
| Reproduce the public experiment | [`python -m steering.validation`](steering/validation.py) | FP16 | Qwen3-8B |

The public scores are development estimates.
For a new run, complete steps 1 to 3.
If you have the saved batches and ratings, you can calculate the scores again without a GPU.

<details>
<summary>Prepare the reference code and questions</summary>

### 1. Prepare a separate copy

Start in the main directory of this repository.
Use a new directory for the reference commit shown below.

```bash
git worktree add --detach ../clas-replay f0f84a3b56e8c4b5449b67f70bf6f5fd57b6f39b
cd ../clas-replay
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-rebuild.txt
python -m pip check
```

The original run used Python 3.12.3 and one V100S (32 GB) per model.
[server.txt](server.txt) gives the software versions, model revisions and file checksums.
For a new run, sign in with `hf auth login`.
You need access to both models and `Qwen/Qwen3-8B`.

### 2. Get the same questions

The [data loader](steering/rebuild.py) uses CLaS-Bench revision `c510310cda1acea0d54b16583f3cb60f383209a7`.
This step downloads only the public validation questions.
It does not rebuild the steering components.

```bash
python - <<'PY'
from pathlib import Path
from steering.rebuild import Inputs

Inputs(Path("data/replay")).validation()
PY
```

Check the 20 input files on Linux.

```bash
(
  export LC_ALL=C
  cd data/replay/validation || exit 1
  sha256sum *.txt | sha256sum
)
```

The expected SHA-256 value is `cc0620f81bbbb8ba0e64171448c766ec1b32940396adbca32d552ed8dd2192f0`.
If the value is different, check the dataset revision and the file names before generation.

</details>

<details>
<summary>Generate and evaluate the answers for both models</summary>

### 3. Run the experiment

Complete steps 1 and 2 first.
Stay in the same terminal and directory.
Use the supplied `components/` files.
The commands run both models in sequence on one GPU.
The original run used a separate GPU for each model.
The batch sizes were 44 for Llama and 55 for Tiny Aya.

```bash
bash <<'BASH'
set -eu
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

validate_model() {
  local model="$1" batch="$2" out="$3"
  local args=(--model "$model" --batch "$batch" --out "$out"
              --questions-dir data/replay/validation)

  for stage in sample remaining fold0 fold1 fold2 fold3
  do
    python -m steering.validation "${args[@]}" --stage "$stage" --action generate
    python -m steering.validation "${args[@]}" --stage "$stage" --action grade
  done
  python -m steering.validation "${args[@]}" --stage summary --action grade
}

validate_model meta-llama/Llama-3.1-8B-Instruct 44 reports/replay/llama
validate_model CohereLabs/tiny-aya-global 55 reports/replay/aya
BASH
```

Each language has 70 questions.
The first 40 questions form four groups of ten.
The [calibration code](steering/fit_release.py) prepares a separate predictor for each group.
It excludes the questions in that group and their translations from the training data.
The same rule applies to the Swahili repetition control for Llama.

For questions 41 to 70, the predictor uses all 40 calibration questions.
For each language pair, `sample` uses one of these 30 questions.
`remaining` uses the other 29.

After an interruption, repeat the commands with the same settings to use the completed batches.
If you change the data, model, batch size or code, use new output directories.

</details>

### Check the results

Each model generates 15,400 answers for 220 different language pairs.
Some pairs occur in two tracks.
The summary uses the same answers for these pairs.

| File or directory under `reports/replay/llama/` or `reports/replay/aya/` | Contents |
| --- | --- |
| `summary/scores.json` | Scores for T1, T2 and each T3 target |
| `outputs/` | 247 JSON files with 70 answers each |
| `sample/`, `remaining/`, `fold0/` to `fold3/` | Answer batches in `.json` files and two ratings per answer in `.jsonl` files |
| `performance/` | System measurements and charts for each stage |

Check the value of `n` in each entry of `summary/scores.json`.
Expect 6,300 answers for T1, 7,000 for T2 and 1,330 for each T3 target.

The [language check](steering/language.py) uses fastText.
If the confidence is below 0.90, the system checks the script of the text.
The language score is the fraction of answers in the target language.

[Qwen3-8B](steering/judge.py) rates relevance and fluency from 0 to 2.
The [scoring code](steering/quality.py) divides each mean rating by two.
It skips missing ratings for each metric.
If a pair has no valid ratings for a metric, that metric gets zero.
The `missing` field gives the counts for relevance and fluency, in that order.

The system calculates the mean of each metric across the language pairs in a track.
Each pair has the same weight.
The `overall` score is the harmonic mean of `language`, `relevance` and `fluency`.
Multiply each score by 100 to get a percentage.
The hardware and the batch size can affect the answers and scores.

<details>
<summary>Calculate the scores again without a GPU</summary>

This procedure requires the original JSON answer batches and JSONL judge files from a previous run.
The public CSV tables omit the answer text and judge explanations.

1. On Linux, prepare the environment and questions in steps 1 and 2.
2. Copy the six stage directories for each model into `reports/replay/llama/` or `reports/replay/aya/`.
3. Keep each `batch*.json` file with its `batch*.jsonl` file in the same stage directory.
4. Run the command for each model that you have.

```bash
python -m steering.validation --model meta-llama/Llama-3.1-8B-Instruct \
  --questions-dir data/replay/validation --out reports/replay/llama \
  --stage summary --action grade
python -m steering.validation --model CohereLabs/tiny-aya-global \
  --questions-dir data/replay/validation --out reports/replay/aya \
  --stage summary --action grade
```

The commands write the summaries and the track files again.
The final answer files alone do not contain the ratings.

</details>

## Rebuild the components (optional)

The system uses the files in `components/` for both models.
The [rebuild procedure](steering/rebuild.py) uses FLORES-200, the public questions and [calibration examples](steering/calibration_inputs.json).
To rebuild these files, use two new directories.
This procedure requires a GPU and access to both models and Qwen3-8B.

```bash
python -m pip install -r requirements-rebuild.txt
python -m steering.rebuild --dry-run
python -m steering.rebuild --work reports/rebuild --out reports/rebuilt-components
```

The command with `--dry-run` shows the steps.
The last command writes the new files to `reports/rebuilt-components/`.
It leaves the original files in `components/` unchanged.

<details>
<summary>Check the effect of selected neurons</summary>

The [ablation test](steering/ablation.py) uses 24 aligned sentences per language from FLORES-200.
It measures the prediction loss for eight tokens in each sentence.
It first measures the loss with all neurons active.
It then sets the activations of the 64 selected neurons to zero.
It repeats the test with only the selected neurons in the layer with the highest total score.
Three random groups have the same number of neurons in each layer.

Use the FLORES-200 archive from the rebuild procedure.
The test reads the original files in `components/`.

```bash
python -m steering.ablation --model meta-llama/Llama-3.1-8B-Instruct \
  --archive reports/rebuild/data/flores.tar.gz --precision fp16 \
  --out reports/ablation/llama
python -m steering.ablation --model CohereLabs/tiny-aya-global \
  --archive reports/rebuild/data/flores.tar.gz --precision fp16 \
  --out reports/ablation/aya
```

For each language, compare `all` with `base` and the controls `r0`, `r1` and `r2`.
Compare `peak` with `base` and the controls `p0`, `p1` and `p2`.
An increase in loss indicates worse token prediction.
This test does not change the track scores.

</details>
