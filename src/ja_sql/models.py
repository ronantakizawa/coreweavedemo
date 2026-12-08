"""Model presets for evaluations. Edit model IDs here when the Serverless Inference catalogue changes.

IDs checked against https://docs.coreweave.com/products/inference/serverless/models (Dec 2026).
"""
import os

WANDB_INFERENCE = "https://api.inference.wandb.ai/v1"
WANDB_TRAINING = "https://forge.coreweave.com/api/training/v1"  # serves ART/Serverless-trained LoRAs


def presets() -> dict[str, dict]:
    p = {
        # Cheap "student" models (3B active parameters), also available for Serverless SFT.
        "qwen3.6-35b-a3b": {"model_name": "Qwen/Qwen3.6-35B-A3B", "base_url": WANDB_INFERENCE},
        "nemotron-3.5-lightning": {"model_name": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
                                   "base_url": WANDB_INFERENCE},
        # Mid-size dense model.
        "qwen3.8-27b": {"model_name": "Qwen/Qwen3.8-27B", "base_url": WANDB_INFERENCE},
        # Large open models for the open-vs-closed comparison.
        "deepseek-v4.1-flash": {"model_name": "deepseek-ai/DeepSeek-V4.1-Flash", "base_url": WANDB_INFERENCE},
        "gpt-oss-120b": {"model_name": "openai/gpt-oss-120b", "base_url": WANDB_INFERENCE},
        "glm-5.3": {"model_name": "zai-org/GLM-5.3", "base_url": WANDB_INFERENCE},
    }
    # A closed model, called directly. Set CLOSED_MODEL (for example an OpenAI model ID) and OPENAI_API_KEY.
    if os.environ.get("CLOSED_MODEL"):
        p["closed"] = {"model_name": os.environ["CLOSED_MODEL"], "base_url": "https://api.openai.com/v1",
                       "api_key_env": "OPENAI_API_KEY"}
    # A trained checkpoint, e.g. wandb-artifact:///<entity>/<project>/ja-sql-sft-rl:step30
    if os.environ.get("TRAINED_MODEL"):
        p["trained"] = {"model_name": os.environ["TRAINED_MODEL"], "base_url": WANDB_TRAINING}
    return p
