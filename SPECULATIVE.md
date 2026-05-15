# Speculative decoding

For speculative decoding, we want to use a pair of target-drafter models that have heterogeneous architectures and tokenizers.

- Target model: gpt-oss-20b
- Drafter model: deepseek-coder-1.3b

The tokenizers for both gpt-oss-20b and gpt-oss-120b are the same, as expected, since both models are from the same family and differ only by the number of transformer layers and, consequently, by the total parameter count.

### Tokenizers comparison

| model    | modelname            | tokenizer class    | vocab size |
|----------|---------------------|--------------------|------------|
| target   | gpt-oss-20b         | TokenizersBackend  | 200019     |
| target   | gpt-oss-120b         | TokenizersBackend  | 200019     |
| drafter  | deepseek-coder-1.3b | LlamaTokenizer     | 32022      |


### Sample comparison (without special tokens)

```
Sample 1: '#write a quick sort algorithm'
  drafter token count: 6
  target  token count: 6
  same length: True
  exact id match: False
  drafter ids/tokens: 2:'#', 6449:'write', 10242:'aqu', 6388:'icks', 439:'ort', 18406:'algorithm'
  target  ids/tokens: 2:'#', 9566:'write', 261:'Ġa', 4853:'Ġquick', 4506:'Ġsort', 22184:'Ġalgorithm'

Sample 2: "def hello_world():\n    print('Hello')"
  drafter token count: 9
  target  token count: 9
  same length: True
  exact id match: False
  drafter ids/tokens: 1551:'def', 31702:'hello', 62:'_', 11145:'world', 10942:'():', 4128:'print', 1497:"('", 17535:'Hello', 2462:"')"
  target  ids/tokens: 1314:'def', 40617:'Ġhello', 76816:'_world', 8595:'():Ċ', 271:'ĠĠĠ', 2123:'Ġprint', 706:"('", 13225:'Hello', 1542:"')"

Sample 3: 'C++: vector<int> nums = {5, 4, 3};'
  drafter token count: 17
  target  token count: 17
  same length: True
  exact id match: False
  drafter ids/tokens: 34:'C', 3868:'++', 25:':', 10930:'vector', 27:'<', 569:'int', 29:'>', 6487:'num', 82:'s', 28:'=', 90:'{', 20:'5', ...
  target  ids/tokens: 34:'C', 1748:'++', 25:':', 9727:'Ġvector', 9093:'<int', 29:'>', 18117:'Ġnums', 314:'Ġ=', 354:'Ġ{', 20:'5', 11:',', 220:'Ġ', ...
```


### Model architectures comparison
#TODO


### Literature

1. On expansion of the embedding layers for the new words. https://www.cs.columbia.edu/~johnhew/vocab-expansion.html



### Finetune model

To finetune the DeepSeek Coder model using DeepSpeed, use one of the following commands:

#### 1. Finetune with the default (instruct) tokenizer

After the first 100 iterations, the base instruct version of the model typically achieves loss values as low as 0.5336.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 uv run deepspeed finetune/finetune_deepseekcoder.py \
  --model_name_or_path deepseek-ai/deepseek-coder-1.3b-instruct \
  --data_path data/evol_instruct_code_80k_train.jsonl \
  --output_dir outputs/deepseekcoder-1.3b-evol80k \
  --num_train_epochs 1 \
  --model_max_length 1024 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 3 \
  --learning_rate 2e-5 \
  --warmup_steps 20 \
  --logging_steps 10 \
  --lr_scheduler_type cosine \
  --gradient_checkpointing True \
  --report_to tensorboard \
  --deepspeed finetune/configs/ds_config_zero3.json \
  --bf16 True
```

#### 2. Finetune with tokenizer from the target model

This example uses the tokenizer from `openai/gpt-oss-20b`, allowing you to align the finetuning process with the target embedding space.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 uv run deepspeed finetune/finetune_deepseekcoder.py \
  --model_name_or_path deepseek-ai/deepseek-coder-1.3b-instruct \
  --tokenizer_name_or_path openai/gpt-oss-20b \
  --data_path data/evol_instruct_code_80k_train.jsonl \
  --output_dir outputs/deepseekcoder-1.3b-evol80k-gptoss-tokenizer \
  --num_train_epochs 1 \
  --model_max_length 1024 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 3 \
  --learning_rate 2e-5 \
  --warmup_steps 20 \
  --logging_steps 10 \
  --lr_scheduler_type cosine \
  --gradient_checkpointing True \
  --report_to tensorboard \
  --deepspeed finetune/configs/ds_config_zero3.json \
  --bf16 True
```