# Adaptive Activation Steering

A single inference method for the [CLaS shared task](https://clas-semeval2027.github.io/clas.semeval2027/) at SemEval 2027. It supports both official models on T1, T2 and T3. The optional refusal track is outside this submission.

The controller selects a residual direction, layer and strength from the source language, target language and question embedding. A probe estimates language adherence, relevance and fluency. During generation, the controller adjusts residual activations and selected MLP neurons. Llama also checks the opening of a response and uses a repetition signal calibrated for Swahili. All changes happen inside the model. The generator keeps its original weights.

## Run

Use Python 3.12, a CUDA GPU with native BF16 support and Hugging Face access to the selected checkpoint. The first run downloads the generator, multilingual E5 small and the fastText language identifier. The pinned revisions are recorded in `server.txt`.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login

bash run.sh --model meta-llama/Llama-3.1-8B-Instruct --track t1 \
    --questions-dir data/validation --out outputs/llama-t1
bash run.sh --model CohereLabs/tiny-aya-global --track t2 \
    --questions-dir data/validation --out outputs/aya-t2
bash run.sh --model meta-llama/Llama-3.1-8B-Instruct --track t3 --t3-target ja \
    --questions-dir data/validation --out outputs/llama-ja
```

Supply one UTF-8 file per source language, such as `de.txt`, with one question per line. Either model works on every track. Choose `ja`, `de` or `ru` for T3. Use a fresh output directory for each run. T1 writes 90 JSON files, T2 writes 100, and T3 writes 19 per target. Monitoring data goes in a separate sibling directory.

Each question is the only user message in the default chat template. The model runs in BF16 with greedy decoding and a limit of 1,024 new tokens. The script saves the raw answer in input order. To check the format and language predictions, run `python evaluate.py --gen-dir outputs/llama-t1 --out-dir reports/check --skip-judge`.

## Single GPU cost

Development measurements on one Tesla V100S 32 GB per model using `--precision fp16` are approximate. The first two mixed batches of 44 Llama prompts took about 3.7 seconds per answer. Four batches of 55 Tiny Aya prompts took about 2.1 seconds per answer. Peak PyTorch allocations were about 24.4 GB and 14.0 GB respectively. Allow additional memory for the CUDA runtime. The default batch size is 40 and the runner splits batches if GPU memory runs out.

| Projected generation time for 100 questions per source | Llama | Tiny Aya |
| --- | ---: | ---: |
| T1 | 9.3 h | 5.3 h |
| T2 | 10.3 h | 5.8 h |
| T3 per target | 2.0 h | 1.1 h |

These projections exclude downloads, startup and judging. Output length and batch composition affect runtime. A100 and H100 BF16 performance has yet to be measured. FP16 is a development option only.

## Reproduce the calibration

The files under `components/` include the active directions, neuron coordinates, routing data and fitted probes. Generation uses them directly. To rebuild both sets on one GPU, use fresh work and destination directories.

```bash
python -m pip install -r requirements-rebuild.txt
python -m steering.rebuild --dry-run
python -m steering.rebuild --work reports/rebuild --out reports/rebuilt-components --device 0
```

The recipe uses FLORES-200 dev, local calibration prompts and the pinned public [CLaS-Bench](https://huggingface.co/datasets/DGurgurov/CLaS-Bench) questions. It also requires access to Qwen3-8B for development ratings. Calibration uses FP16. The first 40 aligned public questions train the answer predictors. Each group of ten questions and its translations uses predictors fitted without that group. Unseen questions use the full fit. Public validation results are development estimates.

The language registry, data and baseline utilities, and evaluation scripts come from the [official CLaS repository](https://github.com/d-gurgurov/CLaS-SemEval-2027). The MIT license covers the code. Each model and dataset retains its own terms.

## Neuron ablation

The optional analysis uses the same 24 aligned FLORES-200 devtest sentences for both models and all 20 languages. It removes the selected 64 MLP channels, then repeats the experiment in the layer with the highest summed selectivity. Each mask has three random controls matched for the number of channels per layer. The output contains per-sentence negative log likelihoods over eight tokens. Compare each mask with its matched controls. This diagnostic is separate from the task score.

Use the FLORES archive from the rebuild directory and a fresh output directory per model. The selection step checks both tokenizers. The following command reproduces the development precision.

```bash
python -m steering.ablation --model CohereLabs/tiny-aya-global \
    --archive reports/rebuild/data/flores.tar.gz --out reports/ablation-aya --precision fp16
```
