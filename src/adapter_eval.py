"""Small MLX-only research probe, isolated from the CPU entry point."""

import json
import sys
from pathlib import Path

from mlx_lm import generate, load

model, tokenizer = load(
    ".local/qlora", adapter_path=sys.argv[1] if len(sys.argv) > 1 else None
)
results = []
for line in Path(".local/adapter_data/probe.jsonl").read_text().splitlines():
    prompt = tokenizer.apply_chat_template(
        json.loads(line)["messages"], add_generation_prompt=True
    )
    text = generate(model, tokenizer, prompt=prompt, max_tokens=8, verbose=False)
    results.append(text.strip())
print(json.dumps(results))
