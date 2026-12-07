<div align="center">

# Language Model Alignment · PPO and DPO

**A GPT-2 sentiment-steering example and handwritten notes on preference optimization.**

</div>

> **Problem.** How can a language model learn to produce more positive movie-review continuations from a score assigned after generation?
>
> **Answer.** The script samples continuations from GPT-2, scores each prompt and continuation with a pretrained IMDb sentiment classifier, and uses the positive-class logit to update the policy with PPO. A separate GPT-2 reference model anchors the KL penalty. [Training script](rlhf_ppo.py)

<div align="center">

[Training loop](#training-loop) · [PPO and DPO](#ppo-and-dpo) · [Run the example](#run-the-example) · [Read the notes](RLHF%2C%20PPO%20%26%20DPO%20Notes.pdf)

</div>

## Training loop

```mermaid
flowchart LR
    A["IMDb review prefixes"] --> B["GPT-2 policy + value head"]
    B --> C["Prompt + sampled continuation"]
    C --> D["DistilBERT sentiment classifier"]
    D -->|Positive-class logit| E["TRL PPO update"]
    F["Frozen GPT-2 reference"] -->|KL penalty| E
    E -->|Updated policy| B
    E --> G["Weights & Biases training logs"]
    classDef data fill:#e8f3ff,stroke:#3673a8,color:#142b45
    classDef policy fill:#f0e9fb,stroke:#7754a5,color:#36244d
    classDef reward fill:#e5f4ed,stroke:#318463,color:#153e33
    class A,C,G data
    class B,E,F policy
    class D reward
```

| Stage | What the script configures |
| --- | --- |
| Prompts | IMDb training reviews with more than 200 **characters**. It samples the prefix length in tokens. |
| Policy and reference | Both start from `lvwerra/gpt2-imdb`. The policy uses a value head, and TRL handles the PPO updates. |
| Reward | `lvwerra/distilbert-imdb` scores the prompt and continuation together. The script selects the positive-class raw logit before softmax. |
| Update and export | Learning rate `1.41e-5`. The script requests trainer logging through Weights & Biases and saves the policy and tokenizer to `gpt2-imdb-pos-v2/` after the loop. |

See the [script](rlhf_ppo.py), the [starting policy](https://huggingface.co/lvwerra/gpt2-imdb), and the [sentiment classifier](https://huggingface.co/lvwerra/distilbert-imdb).

## PPO and DPO

| Method | Where the training signal comes from | What this repository contains |
| --- | --- | --- |
| Proximal Policy Optimization (PPO) | The policy generates a continuation. A reward function scores it, and PPO uses that score to update the policy. | An example using a pretrained sentiment classifier as the reward function. |
| Direct Preference Optimization (DPO) | A prompt and a preferred/rejected response pair provide a direct training signal relative to a reference model. | Handwritten derivation and study notes. |

The [14-page notes](RLHF%2C%20PPO%20%26%20DPO%20Notes.pdf) cover policy gradients, value and advantage estimation, PPO clipping, and the Bradley–Terry preference model behind DPO. For the primary references, see [Schulman et al. on PPO](https://arxiv.org/abs/1707.06347) and [Rafailov et al. on DPO](https://arxiv.org/abs/2305.18290).

## Run the example

The script uses TRL’s older `PPOTrainer.step` and `log_stats` interfaces. Set up a compatible Python environment with PyTorch, Transformers, Datasets, TRL, `tqdm`, and `wandb`. The versioned [TRL v0.7.11 PPO guide](https://huggingface.co/docs/trl/v0.7.11/ppo_trainer) shows the required interface. This repository has no dependency lockfile.

```bash
python -m py_compile rlhf_ppo.py
python rlhf_ppo.py
```

The first command checks Python syntax. Training downloads the IMDb dataset and two model checkpoints and initializes W&B. The script uses CUDA when available and includes a CPU path for single-process execution.

## Evidence and scope

An offline check with substitute models and a substitute trainer exercised one batch through prompt preparation, the positive-logit reward calculation, the PPO update call, the logging call, and export. This checks how the components connect. The repository has no saved checkpoint, raw run export, or held-out sentiment evaluation. The pretrained classifier supplies a sentiment proxy. Improvements in human preference or general model alignment remain unevaluated here.

The sentiment-steering setup follows the [Hugging Face TRL sentiment-tuning example](https://huggingface.co/docs/trl/v0.7.11/sentiment_tuning).
