#!/usr/bin/env python3
"""Ask a VLM on Hugging Face the same questions about full / foveated / uniform images.

Three steps (run from the repo root, after make_vlm_set.py):

  1. python scripts/ask_vlm.py template results/vlm_set
       writes results/vlm_set/questions.csv with 4 empty rows per frame
       (2 about where the person looks, 2 about the periphery).
       Open each <frame>_full.png, fill in the question and the true answer.

  2. python scripts/ask_vlm.py ask results/vlm_set
       asks the VLM every question about every version of every frame,
       one fresh request each, and writes results/vlm_set/answers.csv
       (it skips rows already answered, so you can re-run after an error).

  3. Fill the "score" column of answers.csv: 1 right, 0.5 partly, 0 wrong.
     python scripts/ask_vlm.py summarize results/vlm_set
       prints the table for the slide.

Needs:  pip install -U huggingface_hub
"""
import base64
import csv
import io
import os
import sys
import time

# ----------------------------------------------------------------------------------------------
# YOUR SETTINGS
HF_TOKEN = ""            # paste your Hugging Face token here ("hf_..."), or set the HF_TOKEN variable
                         # DON'T commit this file to GitHub with the token in it
MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"     # any vision chat model served by Inference Providers
PROVIDER = "auto"        # "auto" = the first provider your account has for MODEL; or e.g. "fireworks-ai"
INSTRUCTION = "Answer in one short sentence. If you can't tell from the image, say so."
# ----------------------------------------------------------------------------------------------

VERSIONS = ("full", "foveated", "uniform")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def template(folder):
    frames = [r["frame"] for r in read_csv(os.path.join(folder, "tokens.csv"))]
    rows = [{"frame": fr, "kind": kind, "question": "", "true_answer": ""}
            for fr in frames for kind in ("gaze", "gaze", "periphery", "periphery")]
    out = os.path.join(folder, "questions.csv")
    if os.path.exists(out):
        sys.exit(f"{out} already exists; not overwriting it")
    write_csv(out, rows, ["frame", "kind", "question", "true_answer"])
    print(f"wrote {out}: fill in 'question' and 'true_answer' for {len(rows)} rows, looking only at *_full.png")


def image_data_url(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)          # same encoding for all three versions
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(folder):
    from huggingface_hub import InferenceClient
    token = HF_TOKEN or os.environ.get("HF_TOKEN", "")
    if not token:
        sys.exit("put your Hugging Face token in HF_TOKEN at the top of this file (or export HF_TOKEN=...)")
    client = InferenceClient(provider=PROVIDER, api_key=token)

    tokens = {r["frame"]: r for r in read_csv(os.path.join(folder, "tokens.csv"))}
    questions = [q for q in read_csv(os.path.join(folder, "questions.csv")) if q["question"].strip()]
    if not questions:
        sys.exit("questions.csv has no questions yet: fill it in first")

    out = os.path.join(folder, "answers.csv")
    fields = ["frame", "version", "tokens", "kind", "question", "true_answer", "model_answer", "score"]
    done = read_csv(out) if os.path.exists(out) else []
    have = {(r["frame"], r["version"], r["question"]) for r in done if r["model_answer"]}
    rows = [r for r in done if r["model_answer"]]

    total = len(questions) * len(VERSIONS)
    for q in questions:
        for v in VERSIONS:
            key = (q["frame"], v, q["question"])
            if key in have:
                continue
            img = os.path.join(folder, f"{q['frame']}_{v}.png")
            msg = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_data_url(img)}},
                {"type": "text", "text": f"{q['question']}\n{INSTRUCTION}"}]}]
            for attempt in range(3):
                try:
                    r = client.chat_completion(messages=msg, model=MODEL, max_tokens=80, temperature=0)
                    answer = r.choices[0].message.content.strip()
                    break
                except Exception as e:                      # rate limit, cold start, network
                    print(f"  retry {attempt + 1}: {e}")
                    time.sleep(5 * (attempt + 1))
            else:
                write_csv(out, rows, fields)
                sys.exit("too many errors; answers so far are saved, re-run to continue")
            tk = tokens[q["frame"]]["full_tokens" if v == "full" else f"{v}_tokens"]
            rows.append({"frame": q["frame"], "version": v, "tokens": tk, "kind": q["kind"],
                         "question": q["question"], "true_answer": q["true_answer"],
                         "model_answer": answer, "score": ""})
            write_csv(out, rows, fields)                    # save after every answer
            print(f"[{len(rows)}/{total}] {q['frame']} {v:8s} {q['question'][:40]!r} -> {answer[:70]}")
    print(f"wrote {out}: now fill in the 'score' column (1 / 0.5 / 0)")


def summarize(folder):
    rows = read_csv(os.path.join(folder, "answers.csv"))
    missing = [r for r in rows if r["score"].strip() == ""]
    if missing:
        print(f"note: {len(missing)} answers have no score yet; they are left out")
    print(f"\n{'version':10s} {'avg tokens':>11s} {'gaze':>10s} {'periphery':>10s} {'all':>10s}")
    for v in VERSIONS:
        rs = [r for r in rows if r["version"] == v and r["score"].strip() != ""]
        toks = sorted({(r["frame"], int(r["tokens"])) for r in rs})
        avg_t = sum(t for _, t in toks) / len(toks) if toks else 0

        def pct(kind):
            sel = [float(r["score"]) for r in rs if kind is None or r["kind"] == kind]
            return f"{100 * sum(sel) / len(sel):5.0f}% ({len(sel)})" if sel else "-"
        print(f"{v:10s} {avg_t:11.0f} {pct('gaze'):>10s} {pct('periphery'):>10s} {pct(None):>10s}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("template", "ask", "summarize"):
        sys.exit(__doc__)
    {"template": template, "ask": ask, "summarize": summarize}[sys.argv[1]](sys.argv[2])
