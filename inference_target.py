from transformers import pipeline
import torch

model_id = "openai/gpt-oss-20b"

pipe = pipeline("text-generation", model=model_id, torch_dtype=torch.bfloat16, device_map="auto")

prompt = "#write a quick sort algorithm"
messages = [{"role": "user", "content": prompt}]

outputs = pipe(messages, max_new_tokens=1024)
print("prompt: ", outputs[0]['generated_text'][0]['content'])
print("response: ", outputs[0]['generated_text'][1]['content'])