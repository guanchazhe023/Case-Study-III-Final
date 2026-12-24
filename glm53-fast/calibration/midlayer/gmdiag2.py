from collections import defaultdict
from src.kernel.predictors.sparse_attn import dsa_sparse_attention_roofline_work
from src.kernel.predictors.sparse_attn_indexer import sparse_indexer_roofline_work
def evaluate(plan,mid):
 # Standalone service sum over all ranks. Keep a separate denominator for covered DRAM.
 metrics=defaultdict(lambda:defaultdict(float))
 for x in plan.calls:
  k=x.kernel_spec;kind=k.kind.name
  if kind=='COMMUNICATION':
   m=metrics['comm'];m['us']+=mid[x.call_id].t_total_s*1e6
   continue
  p=mid[x.call_id];d=p.diagnostics;s=k.shape;v=k.attributes
  mod={'FUSED_MOE':'experts','GEMM':'linear','SPARSE_ATTN':'attention','SPARSE_ATTN_INDEXER':'indexer'}.get(kind,'other')
  m=metrics[mod];m['us']+=p.t_total_s*1e6;m['n']+=1
  if d:
   m['level_'+d.support_level]+=p.t_total_s*1e6
   mem=[(q.access_kind,n.bytes) for q in d.memory for n in q.nodes if n.resource_role=='dram' and n.bytes is not None]
   if mem:
    m['dram_sample_us']+=p.t_total_s*1e6
    for rw,y in mem:m['dram_'+rw]+=y
  if kind=='GEMM':
   b,rows,n,h=[s[n] for n in ('b','m','n','k')]
   fp8='fp8_tensor' in p.t_per_group or 'fp8' in str(v.get('mathematical_program','')) or 'fp8' in str(k.dtype)
   m['fp8' if fp8 else 'bf16']+=2*b*rows*n*h
  if kind=='FUSED_MOE':
   local=v['local_tokens_per_expert']
   m['fp8']+=6*sum(local)*s['hidden']*s['intermediate']
   m['expert_active']+=sum(y>0 for y in local)
   m['weight_bytes']+=sum(y>0 for y in local)*3*s['hidden']*s['intermediate']
  if kind=='SPARSE_ATTN':
   m['bf16']+=2*dsa_sparse_attention_roofline_work(k)['live_score_pairs']*(s['qk_head_dim']+s['v_head_dim'])
  if kind=='SPARSE_ATTN_INDEXER':
   q=v['q_lens'];lens=v['kv_lens']
   m['fp8']+=2*s['num_query_heads']*s['head_dim']*sum(j*L-j*(j-1)//2 for j,L in zip(q,lens))
 return {key:dict(x) for key,x in metrics.items()}
