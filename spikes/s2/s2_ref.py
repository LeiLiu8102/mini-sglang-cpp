import torch, sgl_kernel
from sgl_kernel.flash_attn import flash_attn_with_kvcache
print(torch.ops.sgl_kernel.fwd.default._schema)
torch.manual_seed(0)
B,H,HKV,D,S=2,8,2,128,200
dt=torch.bfloat16
q=torch.randn(B,1,H,D,device="cuda",dtype=dt)
kc=torch.randn(B,S,HKV,D,device="cuda",dtype=dt); vc=torch.randn_like(kc)
seq=torch.tensor([150,200],dtype=torch.int32,device="cuda")
for ver in (3,4):
    try:
        o=flash_attn_with_kvcache(q,kc,vc,cache_seqlens=seq,causal=True,ver=ver)
        ref=[]
        for b in range(B):
            L=int(seq[b]); k=kc[b,:L].repeat_interleave(H//HKV,dim=1).permute(1,0,2); v=vc[b,:L].repeat_interleave(H//HKV,dim=1).permute(1,0,2)
            ref.append(torch.nn.functional.scaled_dot_product_attention(q[b].permute(1,0,2),k,v).permute(1,0,2))
        ref=torch.stack(ref)
        print("ver",ver,"err",(o.float()-ref.float()).abs().max().item())
    except Exception as e: print("ver",ver,"FAIL",type(e).__name__,str(e)[:300])
