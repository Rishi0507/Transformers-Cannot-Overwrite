"""Key-value update streams in the PI-LLM text format, PI-LLM loading, and answer scoring."""
import json
import random
import re

HEAD = ("As my secretary, I need you to carefully read a text stream where the values of multiple keys are "
        "being continuously updated.The {n} keys to track include {keys}. I will ask you to identify the value "
        "of each key later.\n\nThe text stream starts on the next line.\n")
QUESTION = ("\n\nWhat are the current value of each key ({keys}) you are tracking? "
            "End your response with: 'The current value of <key> is <value>.'")
ANSWER = "The current value of {k} is {v}."


def fetch_pillm(path):
    """Download the PI-LLM core split to path if it is missing."""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("Cog2ai/pi-llm-bench", "core.parquet", repo_type="dataset", local_dir=p.parent)
    return p


def load_pillm(path, max_tokens=None, experiment="exp_updates"):
    import pandas as pd
    path = fetch_pillm(path)
    df = pd.read_parquet(path)
    df = df[df.experiment == experiment]
    if max_tokens:
        df = df[df.n_tokens <= max_tokens]
    rows = []
    for r in df.itertuples():
        rows.append({"prompt": json.loads(r.prompt)[-1]["content"], "answer": json.loads(r.answer_formatted),
                     "n_updates": int(r.n_updates), "n_keys": int(r.n_keys), "n_tokens": int(r.n_tokens)})
    return rows


def pillm_words(path):
    """Every key and value in any PI-LLM stream, lowercased, to keep out of training data."""
    import pandas as pd
    words = set()
    for prompt in pd.read_parquet(fetch_pillm(path)).prompt:
        text = json.loads(prompt)[-1]["content"]
        for k, v in re.findall(r"([^;:\n]+): ([^;\n]+);", text):
            for w in (k.strip().lower(), v.strip().lower()):
                words |= {w} | set(w.split())
    return words


def vocab_from_tokenizer(tok, banned, n=4000, seed=0):
    """Lowercase alphabetic single-token words, minus banned ones."""
    words = set()
    for t in tok.get_vocab():
        w = tok.convert_tokens_to_string([t]).strip()
        if w.isalpha() and w.islower() and 4 <= len(w) <= 10 and w not in banned:
            words.add(w)
    words = sorted(words)
    random.Random(seed).shuffle(words)
    return words[:n]


def make_stream(rng, vocab, n_keys, n_updates, n_ask):
    """Randomized-order updates: every key gets n_updates values. Returns prompt, asked keys, answers."""
    words = rng.sample(vocab, 2 * n_keys)
    keys = [f"{words[2 * i]} {words[2 * i + 1]}" for i in range(n_keys)]
    ops = [k for k in keys for _ in range(n_updates)]
    rng.shuffle(ops)
    cur, parts = {}, []
    for k in ops:
        v = rng.choice(vocab)
        cur[k] = v
        parts.append(f"{k}: {v}")
    ask = rng.sample(keys, min(n_ask, n_keys))
    prompt = HEAD.format(n=n_keys, keys=", ".join(keys)) + " " + "; ".join(parts) + ";" + QUESTION.format(keys=", ".join(ask))
    return prompt, {k: cur[k] for k in ask}


def format_answer(answer):
    return " ".join(ANSWER.format(k=k, v=v) for k, v in answer.items())


def score(text, answer):
    """Fraction of keys whose last stated value matches the truth (case-insensitive)."""
    found = {}
    for k, v in re.findall(r"current value of (.+?) is (.+?)\.(?=\s|$|')", text):
        found[k.strip().lower()] = v.strip().lower()
    ok = [found.get(k.lower()) == str(v).lower() for k, v in answer.items()]
    return sum(ok) / max(1, len(ok))
