"""Execution accuracy on BIRD-SQL-Japanese dev, clean vs flagged questions, per model: lenient, one run with 3 samples,
as on the model card.

Flagged questions can be harder for reasons other than the translation (a question with more values to keep is more
often one of BIRD's "challenging" ones), so the clean accuracy is also shown at the flagged questions' difficulty mix,
and the p-value (Cochran-Mantel-Haenszel) compares flagged and clean within each difficulty level. The flagged
questions are then split by what the translation lost, from the dataset's lost_values (v1.1): a word the English
question contains (name, common word, code or date), only substring matches (values that aren't words in the English
question either), or another flag (missing_number, untranslated, loop).

Reads results/lenient/<preset>-glossary-n3-bird_dev_ja_t0.jsonl (clean) and ...-bird_dev_ja_flagged_t0.jsonl
(flagged, built by build_flagged_dev.py). Usage: python scripts/flagged_dev_report.py

The results come from run_eval.py, re-scored by rescore_lenient.py; what each flagged translation lost comes from the
published dataset's dev split (the v1.1 columns of annotate_bird_ja.py), downloaded from Hugging Face. Prints two
Markdown tables: accuracy clean vs flagged per model, then the flagged questions' accuracy by what was lost.
"""
import math

from _common import RESULTS, read_jsonl

# (results-file preset, table label): the self-hosted 4B before and after fine-tuning, and gpt-oss-120b
MODELS = [("vllm-qwen3-4b", "Qwen3-4B, not fine-tuned"), ("vllm-qwen3-4b-sft-v3-1", "fine-tuned (v3.1)"),
          ("vllm-gpt-oss-120b", "gpt-oss-120b")]
GROUPS = ("lost a word", "substring only", "other flags")
LEVELS = ("simple", "moderate", "challenging")  # BIRD's difficulty levels (the test items' category)


def flagged_groups() -> dict[str, str]:
    """Question id -> what its translation lost, for every flagged dev question in the published dataset."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    dev = pq.read_table(hf_hub_download("ronantakizawa/BIRD-SQL-Japanese", "data/dev-00000-of-00001.parquet",
                                        repo_type="dataset")).to_pylist()
    out = {}
    for r in dev:
        if not r["quality_flags"]:
            continue
        if "missing_value" not in r["quality_flags"]:
            group = "other flags"
        else:
            assert r["lost_values"], f"dev {r['question_id']}: missing_value but no lost_values"
            # A lost name, common word, code or date was a word in the English question: the Japanese lost real
            # information. not_a_word_in_english values were only substrings there ('CA' in California).
            lost_word = any(v["kind"] != "not_a_word_in_english" for v in r["lost_values"])
            group = "lost a word" if lost_word else "substring only"
        out[f"bird-dev-{r['question_id']}"] = group  # the id form of the test items
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k/n: the formula of ja_sql.stats.wilson, without its n = 0 guard and clamping."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def cmh_p(flagged: list[dict], clean: list[dict]) -> float:
    """Two-sided p-value that flagged and clean questions score the same within each difficulty level."""
    # Cochran-Mantel-Haenszel: one 2x2 table per level (flagged or clean, right or wrong). In each level, compare the
    # flagged questions' right answers with what they'd get if flagged and clean scored alike, and add up the
    # hypergeometric variances. Comparing only within a level takes the difficulty mix out of the comparison.
    dev, var = 0.0, 0.0
    for lv in LEVELS:
        f = [r["correct"] for r in flagged if r["category"] == lv]
        c = [r["correct"] for r in clean if r["category"] == lv]
        n, right = len(f) + len(c), sum(f) + sum(c)
        if not f or n < 2:  # no flagged question at this level: nothing to compare; n < 2: no variance
            continue
        dev += sum(f) - len(f) * right / n  # observed minus expected right answers among the flagged questions
        var += len(f) * len(c) * right * (n - right) / (n * n * (n - 1))
    stat = max(abs(dev) - 0.5, 0) ** 2 / var  # continuity-corrected, 1 degree of freedom
    # P(chi-square, 1 df, > stat) = P(|Z| > sqrt(stat)) = erfc(sqrt(stat / 2))
    return math.erfc(math.sqrt(stat / 2))


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    groups = flagged_groups()
    top, bottom = [], []
    for preset, name in MODELS:
        clean = read_jsonl(RESULTS / "lenient" / f"{preset}-glossary-n3-bird_dev_ja_t0.jsonl")
        flagged = read_jsonl(RESULTS / "lenient" / f"{preset}-glossary-n3-bird_dev_ja_flagged_t0.jsonl")
        # the two files must split the dev questions exactly as the published flags do
        assert all(r["id"] in groups for r in flagged) and not any(r["id"] in groups for r in clean)
        # direct standardization: the clean accuracy of each level, weighted by the flagged questions' level mix
        mix = {lv: sum(r["category"] == lv for r in flagged) / len(flagged) for lv in LEVELS}
        at_mix = sum(mix[lv] * sum(r["correct"] for r in clean if r["category"] == lv)
                     / sum(r["category"] == lv for r in clean) for lv in LEVELS)
        k, n = sum(r["correct"] for r in flagged), len(flagged)
        lo, hi = wilson(k, n)
        top.append(f"| {name} | {pct(sum(r['correct'] for r in clean) / len(clean))} | {pct(at_mix)} | "
                   f"{pct(k / n)} ({k}/{n}; {pct(lo)}–{pct(hi)}) | {cmh_p(flagged, clean):.2f} |")
        cells = []
        for g in GROUPS:  # right answers / questions, per kind of loss
            sub = [r["correct"] for r in flagged if groups[r["id"]] == g]
            cells.append(f"{sum(sub)}/{len(sub)}")
        bottom.append(f"| {name} | " + " | ".join(cells) + " |")
    # clean, mix and n are the last model's: every model answered the same questions, so they are the same for all
    share = {lv: (sum(r["category"] == lv for r in clean) / len(clean), mix[lv]) for lv in LEVELS}
    print("Difficulty mix, clean vs flagged: " + ", ".join(f"{lv} {pct(c)} vs {pct(f)}" for lv, (c, f) in share.items()))
    print(f"\n| Model | Clean ({len(clean):,}) | Clean at the flagged difficulty mix | Flagged ({n}; 95% CI) | "
          "p, same difficulty |\n|---|---|---|---|---|")
    print("\n".join(top))
    print("\n| Model | " + " | ".join(GROUPS) + " |\n|---|---|---|---|")
    print("\n".join(bottom))


if __name__ == "__main__":
    main()
