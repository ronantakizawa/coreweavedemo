"""Model presets for evaluations: the report's models on W&B Inference (CoreWeave Serverless Inference), and one
closed model for comparison, Claude Haiku 5.5 run by Claude Code. Edit model IDs here when the catalogue changes.

IDs checked against https://docs.coreweave.com/products/inference/serverless/models (Dec 2026).
Prices live in prices.json (from the Forge pricing page), so cost numbers are versioned with the code.

A preset is the keyword arguments of SqlAgent and agent.draft_answer: model_name, base_url, and optionally
api_key_env (the environment variable with the key; default WANDB_API_KEY) and extra_body (extra request fields).
run_eval.py --models, simulate_traffic.py --model and the console pick presets by name.
"""
import json
import os
from pathlib import Path

# W&B Inference: CoreWeave Serverless Inference behind an OpenAI-compatible API, billed per token
WANDB_INFERENCE = "https://api.inference.wandb.ai/v1"
WANDB_TRAINING = "https://forge.coreweave.com/api/training/v1"  # Serverless Training API: models, jobs, checkpoints
PRICES_FILE = Path(__file__).resolve().parents[2] / "prices.json"  # at the repo root
# Qwen3.8 with thinking off (chat_template_kwargs goes to the server's chat template, where Qwen's enable_thinking
# switch lives). W&B Inference runs it with thinking on unless told otherwise; the training data has no reasoning, and
# thinking on didn't help the untrained 27B (81.2% in one run vs 86.0%), so the evaluations run without it.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def load_prices() -> dict[str, list[float]]:
    """USD per 1M tokens [input, output] by model ID. PRICES_JSON in the environment overrides prices.json."""
    prices = json.loads(PRICES_FILE.read_text(encoding="utf-8")) if PRICES_FILE.exists() else {}
    prices |= json.loads(os.environ.get("PRICES_JSON") or "{}")
    return {k: v for k, v in prices.items() if not k.startswith("_")}  # keys starting with _ are notes, not models


def price_for(model_id: str, prices: dict[str, list[float]]) -> list[float] | None:
    """Price of a model ID. A trained LoRA (wandb-artifact:///...) is billed at Serverless Inference rates,
    so it is priced as its base model (TRAINED_BASE_MODEL, default the student, Qwen3.8-27B)."""
    if model_id.startswith("wandb-artifact:///"):
        model_id = os.environ.get("TRAINED_BASE_MODEL", "Qwen/Qwen3.8-27B")
    return prices.get(model_id)


def lora_artifact(model_id: str) -> str | None:
    """The W&B Artifact path (entity/project/name:version) of a trained LoRA's model ID, else None. Serverless
    Inference names a LoRA wandb-artifact:///entity/project/name:version; a W&B run config must not hold that string,
    since W&B reads config values starting with wandb-artifact:// as Artifact references and misparses this form."""
    return model_id.removeprefix("wandb-artifact:").lstrip("/") if model_id.startswith("wandb-artifact:") else None


def presets(local: bool = True) -> dict[str, dict]:
    """Model configurations by preset name. presets.local.json (unless local=False) and TRAINED_MODEL add more."""
    p = {
        # The large model: a mixture of experts, 117B parameters, 5.1B of them active per token
        "gpt-oss-120b": {"model_name": "openai/gpt-oss-120b", "base_url": WANDB_INFERENCE},
        # The student, dense (all 27B parameters work on every token), untrained
        "qwen3.8-27b": {"model_name": "Qwen/Qwen3.8-27B", "base_url": WANDB_INFERENCE, "extra_body": NO_THINKING},
        # Its LoRA from Serverless SFT (train_sft_serverless.py, Dec 10, 2026: 3,984 steps on sft-mix-v3.1), served by
        # Serverless Inference under its W&B Artifact name like any model. The alias step1 is the training job's step
        # count (ART's), the end of its one epoch, not a gradient step. The Artifact is in the author's project: with
        # another account, train your own and use the `trained` preset below.
        "sft-qwen38-27b": {"model_name": "wandb-artifact:///ronantakizawa-demo/ja-text2sql/ja-sql-qwen38-27b:step1",
                           "base_url": WANDB_INFERENCE, "extra_body": NO_THINKING},
        # the untrained 27B with thinking on: does reasoning do what the fine-tuning does?
        "qwen3.8-27b-think": {"model_name": "Qwen/Qwen3.8-27B", "base_url": WANDB_INFERENCE,
                              "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        # The closed-model comparison: Claude Haiku 5.5, each sample a headless Claude Code session with the same
        # prompt, tools and step limit (claude_code_agent.py). It signs in with the Claude Code login, not an API key.
        # As it ships: adaptive thinking at effort medium, Haiku 5.5's default, written out so each evaluation's W&B
        # config records it. base_url "claude-code" names the runner; it is not an endpoint.
        "claude-haiku-5-5": {"model_name": "claude-haiku-5-5", "base_url": "claude-code",
                             "extra_body": {"effort": "medium"}},
    }
    # Untracked extra presets for side experiments (e.g. another OpenAI-compatible provider), same fields.
    extra = Path(__file__).resolve().parents[2] / "presets.local.json"
    if local and extra.exists():
        p |= json.loads(extra.read_text(encoding="utf-8"))  # a local preset with a built-in's name replaces it
    # A trained checkpoint, e.g. wandb-artifact:///<entity>/<project>/ja-sql-qwen38-27b:step1 (ART's step counts
    # checkpoints: step1 is the end of the one-epoch run of 3,984 optimizer steps), served by Serverless Inference like
    # any model (docs.coreweave.com, "Serve LoRAs on Serverless Inference"); billed as inference
    if os.environ.get("TRAINED_MODEL"):
        p["trained"] = {"model_name": os.environ["TRAINED_MODEL"], "base_url": WANDB_INFERENCE,
                        "extra_body": NO_THINKING}  # as the report's LoRA
    return p
