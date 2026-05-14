from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base", trust_remote_code=True, dtype=torch.bfloat16).cuda()

input_text = "#write a quick sort algorithm"
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        pad_token_id=tokenizer.eos_token_id,
    )

# Decode only newly generated tokens (without echoing the prompt)
generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
decoded = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)

# Some tokenizer versions can surface raw BPE markers; normalize as fallback.
decoded = decoded.replace("Ċ", "\n").replace("Ġ", " ").strip()
print(decoded)
with open("output.cpp", "w") as f:
    f.write(decoded)
print("Saved to output.cpp")