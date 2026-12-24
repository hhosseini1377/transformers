from pathlib import Path

import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

# print where transformers is installed
print(f"Transformers is installed in {transformers.__file__}")

# local download of Qwen/Qwen3.6-35B-A3B-FP8, resolved relative to this file so the script works from any cwd
model_path = Path(__file__).resolve().parent / "models_files" / "Qwen3.6-35B-A3B-FP8"

processor = AutoProcessor.from_pretrained(model_path)
model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    dtype="auto",        # use the checkpoint's dtypes (FP8 weights + bf16 for the rest)
    device_map="auto",   # put weights on GPU(s) automatically (needs `accelerate`)
)
print(type(model))

messages = [{"role": "user", "content": [{"type": "text", "text": "Hello, who are you?"}]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)

out = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
