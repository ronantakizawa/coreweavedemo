"""Link the report's fine-tuned model and its data into the organization's W&B Registry (Forge: Registry).

  Model registry    ja-sql-qwen38-27b:v1, the fine-tuned Qwen3.8-27B LoRA (served as ...:step1), alias "candidate":
                    a candidate, not production, because today's deployment is gpt-oss-120b, a catalogue model with
                    nothing to register
  Dataset registry  sft-mix-v3.1:v0 (the training data), text2sql-tests-ja:v0 (the three unseen-database tests),
                    factory-probe:v0 (the probe of new phrasings)

A link points at the project's own artifact version: the files, the version and the lineage stay where they are, and
the registry adds an org-wide place to find them, with access control and aliases. Promoting the LoRA later is
an alias change ("candidate" -> "production"), which a registry Automation can act on.

Linking needs no W&B run, so it adds nothing to the runs table. Re-running is safe: a version that's already linked
keeps its one link, and each collection's description is set again.

Usage: python scripts/link_registry.py [--dry-run]
"""
import argparse

from _common import ENTITY, PROJECT, require_entity

# (source version in this project, registry, collection, aliases, collection description)
LINKS = [
    ("ja-sql-qwen38-27b:v1", "model", "ja-sql-qwen38-27b", ["candidate"],
     "Qwen3.8-27B fine-tuned on Japanese text-to-SQL agent runs (sft-mix-v3.1) with Serverless SFT. A LoRA "
     "adapter (PEFT), served on W&B Inference by its artifact name. Candidate: today's deployment is gpt-oss-120b."),
    ("sft-mix-v3.1:v0", "dataset", "sft-mix-v3.1", [],
     "Training data of the ja-sql-qwen38-27b LoRA: 15,933 agent runs in Japanese (tool calls ending in the gold "
     "SQL) from Spider and BIRD, plus generated fiscal-calendar and measure questions."),
    ("text2sql-tests-ja:v0", "dataset", "text2sql-tests-ja", [],
     "Release tests on databases unseen in training: Spider dev (human Japanese), BIRD dev (our translation) and "
     "two BIRD manufacturing databases."),
    ("factory-probe:v0", "dataset", "factory-probe", [],
     "Release test: 27 factory questions in phrasings that appear neither in training nor in the factory test."),
]


def main() -> None:
    """Link each version (or, with --dry-run, print what would be linked)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the links without making them")
    args = ap.parse_args()
    require_entity()
    import wandb

    api = wandb.Api(timeout=60)
    for source, registry, collection, aliases, description in LINKS:
        art = api.artifact(f"{ENTITY}/{PROJECT}/{source}")  # fails here if the version doesn't exist
        target = f"wandb-registry-{registry}/{collection}"
        reg = api.registry(registry)  # the organization comes from this project's entity
        # The core registries take their own type (model, dataset) without listing it. Serverless SFT (ART) logs the
        # LoRA as type "lora", which the Model registry must be told to accept; a saved type can't be removed later.
        new_type = art.type != registry and not reg.allow_all_artifact_types and art.type not in reg.artifact_types
        print(f"{source} ({art.type}) -> {target}" + (f" aliases {aliases}" if aliases else "")
              + (f"; the {registry} registry will also accept type {art.type!r}" if new_type else ""))
        if args.dry_run:
            continue
        if new_type:
            reg.artifact_types.append(art.type)
            reg.save()
        linked = art.link(target, aliases=aliases)
        coll = linked.collection  # the registry collection, not the project's own one
        coll.description = description
        coll.save()
        print(f"  linked as {linked.qualified_name}, aliases {linked.aliases}")


if __name__ == "__main__":
    main()
