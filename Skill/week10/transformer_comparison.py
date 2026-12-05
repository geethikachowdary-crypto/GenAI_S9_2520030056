
import torch
import pandas as pd
import time

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# ------------------------------------------------
# STEP 1: Device configuration
# ------------------------------------------------

device = 0 if torch.cuda.is_available() else -1

print("Device:", "GPU" if device == 0 else "CPU")

# ------------------------------------------------
# STEP 2: Load BERT - Encoder
# ------------------------------------------------

print("\nLoading BERT...")

bert = pipeline(
    "fill-mask",
    model="bert-base-uncased",
    device=device
)

# ------------------------------------------------
# STEP 3: Load GPT-2 - Decoder
# ------------------------------------------------

print("\nLoading GPT-2...")

gpt2 = pipeline(
    "text-generation",
    model="gpt2",
    device=device
)

# ------------------------------------------------
# STEP 4: Load FLAN-T5 - Encoder-Decoder
# ------------------------------------------------

print("\nLoading FLAN-T5...")

t5_tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-base"
)

t5_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-base"
)

if device == 0:
    t5_model = t5_model.to("cuda")

t5_model.eval()

# ------------------------------------------------
# STEP 5: Define common test cases
# ------------------------------------------------

tasks = [
    {
        "task": "Factual completion",
        "bert": "The capital of France is [MASK].",
        "gpt": "The capital of France is",
        "t5": "Complete the sentence: The capital of France is"
    },

    {
        "task": "Question answering",
        "bert": "Python is a programming language. Python is a [MASK].",
        "gpt": "Python is a programming language. Python is a",
        "t5": "Answer the question: What is Python? "
              "Context: Python is a programming language."
    },

    {
        "task": "Text generation",
        "bert": "Artificial intelligence is [MASK].",
        "gpt": "Artificial intelligence is",
        "t5": "Continue the sentence: Artificial intelligence is"
    },

    {
        "task": "Sentiment understanding",
        "bert": "The movie was [MASK].",
        "gpt": "The movie was excellent and enjoyable. "
               "The sentiment of this review is",
        "t5": "Classify the sentiment as positive or negative: "
              "The movie was excellent and enjoyable."
    },

    {
        "task": "Summarisation",
        "bert": "Machine learning is a [MASK] of artificial intelligence.",
        "gpt": "Machine learning is a branch of artificial intelligence. "
               "It enables computers to learn from data. "
               "It is used in healthcare and education. "
               "Summary:",
        "t5": "Summarize this text: Machine learning is a branch "
              "of artificial intelligence. It enables computers "
              "to learn from data. It is used in healthcare and education."
    }
]

# ------------------------------------------------
# STEP 6: Function for FLAN-T5
# ------------------------------------------------

def run_t5(prompt):

    inputs = t5_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    if device == 0:
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        output = t5_model.generate(
            **inputs,
            max_new_tokens=80
        )

    return t5_tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

# ------------------------------------------------
# STEP 7: Execute all tasks
# ------------------------------------------------

results = []

for task in tasks:

    print("\n====================================")
    print("TASK:", task["task"])
    print("====================================")

    # BERT
    start = time.perf_counter()

    bert_output = bert(
        task["bert"],
        top_k=3
    )

    bert_time = time.perf_counter() - start

    bert_result = ", ".join(
        [x["token_str"].strip() for x in bert_output]
    )

    print("\nBERT Output:", bert_result)

    # GPT-2
    start = time.perf_counter()

    gpt_output = gpt2(
        task["gpt"],
        max_new_tokens=35,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )

    gpt_time = time.perf_counter() - start

    gpt_result = gpt_output[0]["generated_text"]

    print("\nGPT-2 Output:", gpt_result)

    # FLAN-T5
    start = time.perf_counter()

    t5_result = run_t5(task["t5"])

    t5_time = time.perf_counter() - start

    print("\nFLAN-T5 Output:", t5_result)

    # Store results
    results.append({
        "Task": task["task"],
        "BERT Output": bert_result,
        "GPT-2 Output": gpt_result,
        "FLAN-T5 Output": t5_result,
        "BERT Time (s)": round(bert_time, 4),
        "GPT-2 Time (s)": round(gpt_time, 4),
        "FLAN-T5 Time (s)": round(t5_time, 4)
    })

# ------------------------------------------------
# STEP 8: Display comparison table
# ------------------------------------------------

df = pd.DataFrame(results)

print("\n\nFINAL MODEL COMPARISON")
print(df.to_string(index=False))

# ------------------------------------------------
# STEP 9: Save results in CSV
# ------------------------------------------------

df.to_csv(
    "transformer_comparison_results.csv",
    index=False
)

print("\nResults saved successfully!")
