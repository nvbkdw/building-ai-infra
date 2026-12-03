"""Build your own W4A16 checkpoint of Qwen3-8B with GPTQ (LLM Compressor 0.15).

Run in a separate environment from vLLM:
  uv venv --python 3.12 --seed .venv-compress && . .venv-compress/bin/activate
  uv pip install "llmcompressor==0.15.0" datasets --torch-backend=auto
  python calibrate.py                    # writes models/w4a16-gptq

Then serve it like any other config:  python lab.py run w4a16-gptq
"""
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

SOURCE, OUTPUT = "models/bf16", "models/w4a16-gptq"
SAMPLES, MAX_TOKENS = 256, 2048          # 256 chats = 0.29M calibration token rows

tokenizer = AutoTokenizer.from_pretrained(SOURCE)
model = AutoModelForCausalLM.from_pretrained(SOURCE, dtype="auto")

# Chat transcripts formatted with the model's own template, so calibration
# activations look like serving activations.
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
ds = ds.shuffle(seed=42).select(range(SAMPLES))
ds = ds.map(lambda ex: tokenizer(
    tokenizer.apply_chat_template(ex["messages"], tokenize=False),
    max_length=MAX_TOKENS, truncation=True, add_special_tokens=False),
    remove_columns=ds.column_names)

# INT4 weights, one scale per group of 128 inputs; activations stay 16-bit.
# lm_head stays BF16, as in the official AWQ checkpoint.
recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
oneshot(model=model, dataset=ds, recipe=recipe,
        max_seq_length=MAX_TOKENS, num_calibration_samples=SAMPLES)

model.save_pretrained(OUTPUT, save_compressed=True)
tokenizer.save_pretrained(OUTPUT)
print("saved", OUTPUT)
