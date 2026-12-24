import json, gc, time
from pathlib import Path
import torch
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM, AutoTokenizer
from types import SimpleNamespace
from tools.validate_target_attention_gpu import backend, digest
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
from verl_speco.models.dspark import DSparkDraftModel
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
root=Path('/workspace/mla-validation-56462bd/results')
torch.set_num_threads(2)
torch.manual_seed(42)
start=time.monotonic()
model_path='/workspace/model/Qwen3-1.7B'
tokenizer=AutoTokenizer.from_pretrained(model_path, local_files_only=True)
row=pq.read_table('/workspace/dataset/aime-2024.parquet', columns=['prompt']).slice(0,1).to_pylist()[0]
text=tokenizer.apply_chat_template(row['prompt'], tokenize=False, add_generation_prompt=True)
ids=tokenizer(text,return_tensors='pt',truncation=True,max_length=32).input_ids.cuda()
teacher=AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval().requires_grad_(False)
with torch.no_grad(): out=teacher(ids,output_hidden_states=True,use_cache=False)
hidden,last=out.hidden_states[2].detach(),out.hidden_states[-1].detach()
head=teacher.lm_head.weight.detach().clone()
embed=teacher.model.embed_tokens.weight.detach().clone()
target=teacher.config.to_dict()
del out,teacher; gc.collect(); torch.cuda.empty_cache()
report=[]
for algorithm in ('dspark','dflash'):
 torch.cuda.reset_peak_memory_stats()
 cfg=backend(SimpleNamespace(**target), {'dspark_draft_attn':'mla','dspark_mla_q_lora_rank':256,'dspark_mla_kv_lora_rank':128})._build_fallback_config(SimpleNamespace(**target))
 if algorithm=='dflash':
  fields=cfg.to_dict(); fields['draft_attn']='mla'; cfg=DFlashConfig(**fields)
 cls=DSparkDraftModel if algorithm=='dspark' else DFlashDraftModel
 old=torch.get_default_dtype()
 try:
  torch.set_default_dtype(torch.bfloat16)
  with torch.device('cuda'): draft=cls(cfg)
 finally: torch.set_default_dtype(old)
 draft.embed_tokens.weight.data.copy_(embed); draft.freeze_embedding()
 wrapper=DSparkTrainingModel if algorithm=='dspark' else DFlashTrainingModel
 train=wrapper(draft,block_size=2,num_anchors=2,**(dict(distribution_loss_impl='eager',force_dense_attention=True) if algorithm=='dspark' else {}))
 opt=torch.optim.AdamW((p for p in train.parameters() if p.requires_grad),lr=1e-4,foreach=False)
 batch=dict(input_ids=ids,hidden_states_list=[hidden],target_last_hidden_states=last,loss_mask=torch.ones_like(ids,dtype=torch.float32),lm_head_weight=head)
 before=digest(train); losses=[]
 for _ in range(2):
  opt.zero_grad(set_to_none=True); loss=train(**batch)[0]; assert torch.isfinite(loss); loss.backward()
  for n,p in train.named_parameters():
   if p.requires_grad: assert p.grad is not None and torch.isfinite(p.grad).all(),n
  opt.step(); losses.append(float(loss.detach()))
 assert before!=digest(train)
 report.append(dict(algorithm=algorithm,attention=cfg.draft_attn,teacher=model_path,data='/workspace/dataset/aime-2024.parquet',tokens=ids.shape[1],steps=2,losses=losses,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,status='passed'))
 del train,draft,opt,batch;gc.collect();torch.cuda.empty_cache()
(root/'real-teacher.json').write_text(json.dumps(dict(cases=report,duration_seconds=time.monotonic()-start),indent=2))
print(json.dumps(report),flush=True)
