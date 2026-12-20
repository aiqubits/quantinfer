from pathlib import Path
import hashlib,json,math,random,struct,sys
import torch

torch.set_num_threads(1)
sys.path.insert(0,'/root/.codex/worktrees/x86-quantized-reduction-order/quantinfer/tests/conformance')
from awq_reference import quantize
def decoded(w):
    codes,scales=quantize(w,4,32,refined=True)
    return codes.float()*scales
def channel_scale(means,index):
    s=means.pow(index/40).clamp_min(1e-4)
    return (s/(s.min()*s.max()).sqrt()).float()
shapes=[(16,64),(64,128),(64,128),(128,64)]
root=Path('/tmp/quantinfer-qwen3-acceptance/awq-down-coupling-counterexample')
assert not root.exists()
result={'found':False,'seed_range':[0,31],'shapes':shapes,'bits':4,'group_size':32,'grid_points':40,'refine_group_scales':True,'criterion':'Full FFN error from linear-selected Down scaling exceeds no-scaling baseline by5% and full-block best by5%. Synthetic data only, no model/holdout access.'}
for seed in range(32):
    rng=random.Random(seed)
    data=[]
    for part,(rows,columns) in enumerate(shapes):
        values=[rng.gauss(0,1)*(2**(((i%columns)%11-5)/3) if part==0 else .125) for i in range(rows*columns)]
        data.append(torch.tensor(values,dtype=torch.float32).reshape(rows,columns))
    x,gate,up,down=data
    h=torch.nn.functional.silu(x@gate)*(x@up)
    target=h@down
    qgate=decoded(gate)
    means=h.double().abs().mean(0)
    linear=[];complete=[]
    for index in range(40):
        s=channel_scale(means,index)
        qdown=decoded(down*s[:,None])
        linear.append(float(((h@(qdown/s[:,None])).double()-target.double()).square().mean()))
        qup=decoded(up/s[None,:])
        actual=(torch.nn.functional.silu(x@qgate)*(x@qup))@qdown
        complete.append(float((actual.double()-target.double()).square().mean()))
    old=min(range(40),key=linear.__getitem__)
    best=min(range(40),key=complete.__getitem__)
    if complete[old]>complete[0]*1.05 and complete[old]>complete[best]*1.05:
        flat=[float(v) for t in data for v in t.flatten()]
        raw=struct.pack(f'<{len(flat)}f',*flat)
        root.mkdir();(root/'counterexample.f32').write_bytes(raw)
        result.update({'found':True,'seed':seed,'fixture_sha256':hashlib.sha256(raw).hexdigest(),'down_linear_selected_index':old,'full_ffn_selected_index':best,'linear_losses':linear,'full_ffn_losses':complete,'actual_linear_choice_loss':complete[old],'actual_best_loss':complete[best],'actual_no_scaling_loss':complete[0],'note':'Independent Torch F32 result; requires Rust/runtime reproduction before any production fix or equivalence claim.'})
        break
root.mkdir(exist_ok=True)
(root/'counterexample.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if not k.endswith('_losses')},indent=2))
