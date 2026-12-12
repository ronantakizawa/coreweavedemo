"""Model presets for evaluations. Edit model IDs here when the Serverless Inference catalogue changes.

IDs checked against https://docs.coreweave.com/products/inference/serverless/models (Dec 2026).
Prices live in prices.json (from the Forge pricing page), so cost numbers are versioned with the code.

A preset is the keyword arguments of SqlAgent and agent.draft_answer: model_name, base_url, and optionally
api_key_env (the environment variable with the key; default WANDB_API_KEY) and extra_body (extra request fields).
run_eval.py --models, simulate_traffic.py, build_distill.py, bench_serving.py and the console pick presets by name.
"""
import json
import os
from pathlib import Path

# W&B Inference: CoreWeave Serverless Inference behind an OpenAI-compatible API, billed per token
WANDB_INFERENCE = "https://api.inference.wandb.ai/v1"
WANDB_TRAINING = "https://forge.coreweave.com/api/training/v1"  # Serverless Training API: models, jobs, checkpoints
OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")  # free local models (no Forge credits)
os.environ.setdefault("OLLAMA_API_KEY", "ollama")  # Ollama ignores the key, but the OpenAI client needs one
# Self-hosted vLLM (your own GPU): one server for the large model, one for the student and its LoRA adapter.
VLLM_LARGE = os.environ.get("VLLM_LARGE_URL", "http://localhost:8001/v1")
VLLM_SMALL = os.environ.get("VLLM_SMALL_URL", "http://localhost:8002/v1")
os.environ.setdefault("VLLM_API_KEY", "vllm")  # the same for a vLLM server started without --api-key
PRICES_FILE = Path(__file__).resolve().parents[2] / "prices.json"  # at the repo root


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


def presets() -> dict[str, dict]:
    """Model configurations by preset name. presets.local.json, CLOSED_MODEL and TRAINED_MODEL add more."""
    p = {
        # Cheap "student" models (3B active parameters), also available for Serverless SFT.
        "qwen3.6-35b-a3b": {"model_name": "Qwen/Qwen3.6-35B-A3B", "base_url": WANDB_INFERENCE},
        "nemotron-3.5-lightning": {"model_name": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
                                   "base_url": WANDB_INFERENCE},
        # Mid-size dense model, and the student: its LoRA from Serverless SFT (train_sft_serverless.py,
        # Dec 10, 2026: 3,984 steps on sft-mix-v3.1), served by Serverless Inference like any model. Serverless
        # Inference runs Qwen3.8 with thinking on unless told otherwise; these ask for it off, as our vLLM served them.
        "qwen3.8-27b": {"model_name": "Qwen/Qwen3.8-27B", "base_url": WANDB_INFERENCE,
                        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        # chat_template_kwargs goes to the server's chat template, where Qwen's enable_thinking switch lives. The
        # LoRA's alias step1 is the training job's step count (ART's), the end of its one epoch, not a gradient step.
        "sft-qwen38-27b": {"model_name": "wandb-artifact:///ronantakizawa-demo/ja-text2sql/ja-sql-qwen38-27b:step1",
                           "base_url": WANDB_INFERENCE,
                           "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        # the same base model with thinking on, as vllm-qwen3.8-27b-think: does reasoning beat the fine-tuning?
        "qwen3.8-27b-think": {"model_name": "Qwen/Qwen3.8-27B", "base_url": WANDB_INFERENCE,
                              "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        # Large open models for the open-vs-closed comparison.
        "deepseek-v4.1-flash": {"model_name": "deepseek-ai/DeepSeek-V4.1-Flash", "base_url": WANDB_INFERENCE},
        "gpt-oss-120b": {"model_name": "openai/gpt-oss-120b", "base_url": WANDB_INFERENCE},
        "glm-5.3": {"model_name": "zai-org/GLM-5.3", "base_url": WANDB_INFERENCE},
        # Free local models through Ollama (`ollama pull qwen2.5:7b`): a $0 way to run every script, for
        # pipeline checks without credits and as an "own hardware" reference point.
        "local-qwen2.5-7b": {"model_name": "qwen2.5:7b", "base_url": OLLAMA, "api_key_env": "OLLAMA_API_KEY"},
        "local-qwen2.5-3b": {"model_name": "qwen2.5:3b", "base_url": OLLAMA, "api_key_env": "OLLAMA_API_KEY"},
        # Self-hosted on your own GPU with vLLM (selfhosted/serve_vllm.sh): the same open large model as the W&B
        # catalogue, and the 4B student before and after LoRA SFT (selfhosted/train_sft_local.py), served as an adapter.
        "vllm-gpt-oss-120b": {"model_name": "openai/gpt-oss-120b", "base_url": VLLM_LARGE, "api_key_env": "VLLM_API_KEY"},
        "vllm-qwen3-4b": {"model_name": "Qwen/Qwen3-4B-Instruct-2507", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        "vllm-qwen3-4b-sft": {"model_name": "qwen3-4b-sft", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        # The best rank-8 adapter, for the rank 8 vs 32 comparison on the factory test set.
        "vllm-qwen3-4b-sft-r8": {"model_name": "qwen3-4b-sft-r8", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        # The same rank-8 LoRA trained on sft-gold-v2 (varied aliases + failed-query recoveries): the data fix.
        "vllm-qwen3-4b-sft-v2": {"model_name": "qwen3-4b-sft-v2", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        # Rank-8 LoRA trained on sft-mix-v3: Spider and BIRD in Japanese plus the fiscal-calendar examples, with the
        # glossary in the system prompt (run it with --glossary).
        "vllm-qwen3-4b-sft-v3": {"model_name": "qwen3-4b-sft-v3", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        # v3.1: the same, plus 42 logistics examples (x5) where the named measure, not the phrasing, decides the table
        "vllm-qwen3-4b-sft-v3-1": {"model_name": "qwen3-4b-sft-v3-1", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        # Qwen3.8-27B and its Serverless-SFT LoRA on our vLLM (selfhosted/serve_qwen38.sh): the LoRA is served under its
        # W&B artifact URI, the name Serverless Inference uses, so results and prices match across the two routes
        "vllm-qwen3.8-27b": {"model_name": "Qwen/Qwen3.8-27B", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
        # the same base model with thinking on (the server's default is off): does reasoning beat the fine-tuning?
        "vllm-qwen3.8-27b-think": {"model_name": "Qwen/Qwen3.8-27B", "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY",
                                   "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        "vllm-sft-qwen38-27b": {"model_name": "wandb-artifact:///ronantakizawa-demo/ja-text2sql/ja-sql-qwen38-27b:step1",
                                "base_url": VLLM_SMALL, "api_key_env": "VLLM_API_KEY"},
    }
    # Untracked extra presets for side experiments (e.g. another OpenAI-compatible provider), same fields.
    local = Path(__file__).resolve().parents[2] / "presets.local.json"
    if local.exists():
        p |= json.loads(local.read_text(encoding="utf-8"))  # a local preset with a built-in's name replaces it
    # A closed model, called directly. Set CLOSED_MODEL (for example an OpenAI model ID) and OPENAI_API_KEY.
    if os.environ.get("CLOSED_MODEL"):
        p["closed"] = {"model_name": os.environ["CLOSED_MODEL"], "base_url": "https://api.openai.com/v1",
                       "api_key_env": "OPENAI_API_KEY"}
    # A trained checkpoint, e.g. wandb-artifact:///<entity>/<project>/ja-sql-qwen38-27b:step1 (ART's step counts
    # checkpoints: step1 is the end of the one-epoch run of 3,984 optimizer steps), served by Serverless Inference like
    # any model (docs.coreweave.com, "Serve LoRAs on Serverless Inference"); billed as inference
    if os.environ.get("TRAINED_MODEL"):
        p["trained"] = {"model_name": os.environ["TRAINED_MODEL"], "base_url": WANDB_INFERENCE}
    return p
