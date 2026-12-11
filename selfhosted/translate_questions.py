"""Translate English text-to-SQL questions into Japanese with an open translation model served by vLLM.

Why: our training and test questions are synthetic (26 phrasings). Real benchmarks add human-written questions over
many real schemas. Spider already has human Japanese (MultiSpider, Dou et al. 2023); BIRD has none, so its questions
are machine-translated here, by the model that won WMT26 English->Japanese among open models (Lumen, 90.6 in the human
evaluation, tied with Gemini 3.1 Pro), after a bake-off on Spider's dev questions against MultiSpider's human Japanese.

  prepare    build item files in results/translate/: spider_dev.jsonl (English source, MultiSpider's human Japanese as
             the reference) and bird_dev.jsonl / bird_train.jsonl (no reference). Each item lists the values to keep:
             SQL string literals that appear in the English question, and its numbers.
  translate  translate an item file through an OpenAI-compatible endpoint (vllm serve) with the model's own prompt
             format, greedy decoding, the rule checks of Lumen's WMT26 decoding pipeline (empty output, loops, length
             ratio, untranslated or low-Japanese output), its anti-loop retry (repetition_penalty 1.3,
             frequency_penalty 0.5; the better candidate is kept) and our check that every kept value appears
             unchanged. Values that the SQL compares against must survive, or the gold SQL no longer answers the
             translated question.

  sources    log the raw sources (MultiSpider, BIRD) as the W&B Artifact text2sql-sources (lineage root)
  upload     log the bake-off outputs and the translated BIRD questions (Artifacts translation-bakeoff, bird-ja)

Usage (the GPU part runs through selfhosted/pipeline_translate.sh):
  python selfhosted/translate_questions.py prepare --multispider DIR --bird-dev FILE --bird-train FILE
  python selfhosted/translate_questions.py sources --multispider DIR --bird-dev FILE --bird-train FILE
  python selfhosted/translate_questions.py translate --model lumen --base-url http://localhost:8003/v1 \
      --served-name lumen --input results/translate/spider_dev.jsonl --output results/translate/spider_dev.lumen.jsonl
  python selfhosted/translate_questions.py upload
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # the shared helpers (_common) stay in scripts/
OUT = ROOT / "results" / "translate"

GUIDE = ("This is a question a business user asks about a database. Translate it into natural Japanese, the way a "
         "Japanese office worker would ask it.")
KEEP = "Keep these values exactly as written, without translating or changing them: {values}."
NUMBERS = "Keep all numbers unchanged."
# each model's published prompt format (model cards); the instruction text is the same for all three
PROMPTS = {
    "lumen": "Please translate the following text into Japanese.\n#guidelines\n{guide}\n#src_text\n{text}",
    "qingqiu": ("Translate the following English text into Japanese. Strictly follow the instruction below. Output only "
                "the translation.\n\ninstruction:\n{guide}\n\ntext:\n{text}"),
    "gpt-oss": ("Translate the following English text into Japanese. Strictly follow the instruction below. Output only "
                "the translation.\n\ninstruction:\n{guide}\n\ntext:\n{text}"),
}
MAX_TOKENS = {"lumen": 256, "qingqiu": 256, "gpt-oss": 2048}  # gpt-oss reasons before answering
JA = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ]")
FULLWIDTH = str.maketrans("０１２３４５６７８９", "0123456789")
KANJI_NUM = dict(zip(map(str, range(1, 11)), "一二三四五六七八九十"))  # small numbers are often written in kanji
LITERAL = re.compile(r"'((?:[^']|'')+)'|\"((?:[^\"]|\"\")+)\"")
# a standalone number; a period after it ends the sentence unless a digit follows (fixed 2026-12-10: "…of 559852396."
# used to go unchecked); numbers touching a letter (1.80m) still aren't checked
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w|\.\d)")


def keep_values(question: str, sql: str) -> list[str]:
    """SQL string literals that appear in the question (as the question spells them), longest first."""
    found = []
    for m in LITERAL.finditer(sql):
        lit = (m.group(1) or m.group(2) or "").replace("''", "'").strip("% ")
        if len(lit) < 2:
            continue
        i = question.lower().find(lit.lower())
        if i >= 0:
            found.append(question[i:i + len(lit)])
    return sorted(set(found), key=len, reverse=True)


def guidelines(item: dict) -> str:
    parts = [GUIDE]
    if item["keep"]:
        parts.append(KEEP.format(values=", ".join(f'"{v}"' for v in item["keep"])))
    if NUMBER.search(item["question"]):
        parts.append(NUMBERS)
    return " ".join(parts)


def flags(item: dict, ja: str) -> list[str]:
    """Rule checks after Lumen's decoding pipeline, adapted to one-line questions, plus kept values and numbers."""
    out = []
    src, text = item["question"], ja.strip()
    if not text:
        return ["empty"]
    norm = text.translate(FULLWIDTH)  # full-width digits read the same
    rest = norm
    for v in item["keep"]:
        rest = re.sub(re.escape(v), "", rest, flags=re.I)
    letters = [c for c in rest if not c.isspace() and not c.isdigit()]
    if text == src or (letters and sum(c.isascii() and c.isalpha() for c in letters) / len(letters) > 0.5):
        out.append("untranslated")
    if letters and len(JA.findall(rest)) / len(letters) < 0.3:
        out.append("low_japanese")
    if re.search(r"(.)\1{7,}", text) or any(text.count(text[i:i + 3]) >= 4 for i in range(len(text) - 2)
                                             if not text[i:i + 3].isspace()):
        out.append("loop")
    if not 0.15 <= len(text) / max(len(src), 1) <= 2.5:
        out.append("length")
    if "\n" in text:
        out.append("multiline")
    if any(v.lower() not in norm.lower() for v in item["keep"]):  # case may follow the database value instead
        out.append("missing_value")
    plain = norm.replace(",", "").replace("，", "")  # 559,852,396 is the same number as 559852396
    if any(n not in norm and n not in plain and KANJI_NUM.get(n, "\0") not in text for n in NUMBER.findall(src)):
        out.append("missing_number")
    return out


# ---------- prepare ----------

def prepare(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ms = Path(args.multispider)
    en, ja = (json.loads((ms / f"dev_{lang}.json").read_text()) for lang in ("en", "ja"))
    assert len(en) == len(ja) and all(a["query"] == b["query"] for a, b in zip(en, ja)), "MultiSpider dev not aligned"
    rows = [{"id": f"spider-dev-{i}", "dataset": "spider", "split": "dev", "db_id": a["db_id"], "question": a["question"],
             "sql": a["query"], "keep": keep_values(a["question"], a["query"]), "ref": b["question"]}
            for i, (a, b) in enumerate(zip(en, ja))]
    write(OUT / "spider_dev.jsonl", rows)
    for split, path in (("dev", args.bird_dev), ("train", args.bird_train)):
        if not path:
            continue
        data = json.loads(Path(path).read_text())
        rows = [{"id": f"bird-{split}-{i}", "dataset": "bird", "split": split, "db_id": r["db_id"],
                 "question": r["question"], "sql": r["SQL"], "evidence": r.get("evidence", ""),
                 "keep": keep_values(r["question"], r["SQL"])} for i, r in enumerate(data)]
        write(OUT / f"bird_{split}.jsonl", rows)


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    kept = sum(bool(r["keep"]) for r in rows)
    print(f"wrote {path.relative_to(ROOT)}: {len(rows)} items, {kept} with values to keep")


# ---------- translate ----------

async def translate_one(client, sem, model: str, served: str, item: dict) -> dict:
    content = PROMPTS[model].format(guide=guidelines(item), text=item["question"])
    extra = {"reasoning_effort": "low"} if model == "gpt-oss" else {}

    async def ask(**kw) -> str:
        async with sem:
            r = await client.chat.completions.create(model=served, messages=[{"role": "user", "content": content}],
                                                     temperature=0.0, max_tokens=MAX_TOKENS[model], **extra, **kw)
        return (r.choices[0].message.content or "").strip()

    first = await ask()
    f1 = flags(item, first)
    best, fb, retried = first, f1, False
    if f1:  # Lumen's anti-loop retry; keep the candidate with fewer flags
        retried = True
        second = await ask(frequency_penalty=0.5, extra_body={"repetition_penalty": 1.3})
        f2 = flags(item, second)
        if len(f2) < len(f1):
            best, fb = second, f2
    return item | {"ja": best, "flags": fb, "retried": retried, "model": model}


async def translate(args) -> None:
    from openai import AsyncOpenAI
    items = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    if args.limit:
        items = items[:args.limit]
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
    sem = asyncio.Semaphore(args.concurrency)
    done = await asyncio.gather(*(translate_one(client, sem, args.model, args.served_name, it) for it in items))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done))
    flagged = [r for r in done if r["flags"]]
    kinds = {}
    for r in flagged:
        for f in r["flags"]:
            kinds[f] = kinds.get(f, 0) + 1
    print(f"{args.model}: {len(done)} translated, {sum(r['retried'] for r in done)} retried, {len(flagged)} still "
          f"flagged {kinds} -> {args.output}")


# ---------- W&B ----------

SOURCES = """# Sources of text2sql-sources

| File | Source | License |
|---|---|---|
| multispider/*_en.json, *_ja.json, tables_*.json | MultiSpider (Dou et al., AAAI 2023), human translation of Spider; Hugging Face dreamerdeo/multispider, dataset/multispider/with_english_value | Hugging Face card: "cc" (unspecified); a commit note says commercial use needs an explicit license. Spider itself is CC BY-SA 4.0 |
| bird/dev.json | BIRD-SQL dev, revision 2025-11-06 (corrected SQL and questions); Hugging Face birdsql/bird_sql_dev_20251106 | CC BY-SA 4.0 |
| bird/train.json | BIRD-SQL train; Hugging Face mirror premai-io/birdbench, train/train.json | BIRD terms (sources disagree: CC BY-SA 4.0 or CC BY-NC 4.0) |

Used for a non-commercial interview demo. Check the licenses before any commercial use.
"""


def log_sources(args) -> None:
    """Log the raw English and human-Japanese sources as one Artifact, the root of the translated data's lineage."""
    import sys
    import wandb
    sys.path.insert(0, str(ROOT / "scripts"))
    from _common import ENTITY, PROJECT
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-sources", name="text2sql-sources")
    art = wandb.Artifact("text2sql-sources", type="dataset", description="Spider (MultiSpider, English and human "
                         "Japanese) and BIRD (English) text-to-SQL questions, before translation")
    for f in sorted(Path(args.multispider).glob("*.json")):
        art.add_file(str(f), name=f"multispider/{f.name}")
    art.add_file(args.bird_dev, name="bird/dev.json")
    art.add_file(args.bird_train, name="bird/train.json")
    with art.new_file("SOURCES.md") as fh:
        fh.write(SOURCES)
    run.log_artifact(art)
    run.finish()


def upload(args) -> None:
    """Log the bake-off outputs and the translated BIRD questions, using text2sql-sources as input (lineage)."""
    import sys
    import wandb
    sys.path.insert(0, str(ROOT / "scripts"))
    from _common import ENTITY, PROJECT
    bake = json.loads((OUT / "bakeoff.json").read_text())
    win = bake["winner"]
    stats = {}
    for split in ("dev", "train"):
        rows = [json.loads(line) for line in (OUT / f"bird_{split}.{win}.jsonl").read_text().splitlines()]
        stats[split] = {"items": len(rows), "flagged": sum(bool(r["flags"]) for r in rows),
                        "retried": sum(r["retried"] for r in rows)}
    run = wandb.init(entity=ENTITY or None, project=PROJECT, job_type="data-translation", name="translate-bird-ja",
                     config={"model": win, "bakeoff": bake["systems"], "metric": bake["metric"]})
    run.use_artifact("text2sql-sources:latest")
    a = wandb.Artifact("translation-bakeoff", type="evaluation", metadata=bake,
                       description="Spider dev questions translated by each candidate model, scored against "
                                   "MultiSpider's human Japanese")
    for f in sorted(OUT.glob("spider_dev.*.jsonl")):
        a.add_file(str(f))
    a.add_file(str(OUT / "bakeoff.json"))
    run.log_artifact(a)
    b = wandb.Artifact("bird-ja", type="dataset", metadata={"model": win, **stats},
                       description=f"BIRD dev and train questions translated into Japanese by {win}; values the SQL "
                                   "compares against kept verbatim; items still flagged after the retry are marked")
    for split in ("dev", "train"):
        b.add_file(str(OUT / f"bird_{split}.{win}.jsonl"), name=f"bird_{split}.jsonl")
    run.log_artifact(b)
    sample = [json.loads(line) for line in (OUT / f"bird_dev.{win}.jsonl").read_text().splitlines()][:200]
    run.log({"bird_dev_sample": wandb.Table(columns=["db_id", "english", "japanese", "flags"],
                                            data=[[r["db_id"], r["question"], r["ja"], ",".join(r["flags"])]
                                                  for r in sample])})
    run.summary.update({f"bird_{s}/{k}": v for s, d in stats.items() for k, v in d.items()})
    run.finish()
    print(f"logged translation-bakeoff and bird-ja ({win}): {stats}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sources", help="log the raw sources as the Artifact text2sql-sources")
    s.add_argument("--multispider", required=True)
    s.add_argument("--bird-dev", required=True)
    s.add_argument("--bird-train", required=True)
    sub.add_parser("upload", help="log the bake-off and the translated BIRD questions")
    p = sub.add_parser("prepare")
    p.add_argument("--multispider", required=True, help="dir with MultiSpider dev_en.json and dev_ja.json")
    p.add_argument("--bird-dev")
    p.add_argument("--bird-train")
    t = sub.add_parser("translate")
    t.add_argument("--model", choices=sorted(PROMPTS), required=True)
    t.add_argument("--served-name", required=True, help="model name the vLLM server exposes")
    t.add_argument("--base-url", default="http://localhost:8003/v1")
    t.add_argument("--input", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--concurrency", type=int, default=64)
    t.add_argument("--limit", type=int, help="first N items (smoke test)")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "sources":
        log_sources(args)
    elif args.cmd == "upload":
        upload(args)
    else:
        asyncio.run(translate(args))


if __name__ == "__main__":
    main()
