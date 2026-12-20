from pathlib import Path
import argparse,hashlib,json,math,struct,sys
import torch

parser=argparse.ArgumentParser()
parser.add_argument('--repository', type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument('--fixture', type=Path, default=Path(__file__).resolve().parents[1] / 'fixtures/awq-down-scale-context')
args=parser.parse_args()
torch.set_num_threads(1)
sys.path.insert(0,str(args.repository/'tests/conformance'))
from awq_reference import quantize
meta=json.loads((args.fixture/'counterexample.json').read_text())
raw=(args.fixture/'counterexample.f32').read_bytes()
assert hashlib.sha256(raw).hexdigest()==meta['fixture_sha256']
values=struct.unpack(f'<{len(raw)//4}f',raw)
parts=[];offset=0
for rows,cols in meta['shapes']:
    count=rows*cols
    parts.append(torch.tensor(values[offset:offset+count]).reshape(rows,cols))
    offset+=count
assert offset==len(values)
x,gate,up,down=parts
def decoded(w):
    codes,scales=quantize(w,4,32,refined=True)
    return codes.float()*scales
h=torch.nn.functional.silu(x@gate)*(x@up)
reference=h@down
qgate=decoded(gate)
means=h.double().abs().mean(0)
linear=[];actual=[]
for index in range(40):
    s=means.pow(index/40).clamp_min(1e-4)
    s=(s/(s.min()*s.max()).sqrt()).float()
    qdown=decoded(down*s[:,None])
    linear.append(float(((h@(qdown/s[:,None])).double()-reference.double()).square().mean()))
    qup=decoded(up/s[None,:])
    result=(torch.nn.functional.silu(x@qgate)*(x@qup))@qdown
    actual.append(float((result.double()-reference.double()).square().mean()))
for computed,expected in [(linear,meta['linear_losses']),(actual,meta['full_ffn_losses'])]:
    assert all(math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-7) for a,b in zip(computed,expected,strict=True))
old=min(range(40),key=linear.__getitem__)
best=min(range(40),key=actual.__getitem__)
assert old==meta['down_linear_selected_index']==9
assert best==meta['full_ffn_selected_index']==0
assert actual[old]>actual[best]*1.05 and actual[old]>actual[0]*1.05
print(json.dumps({'fixture_sha256':meta['fixture_sha256'],'linear_choice':old,
                  'actual_choice':best,'actual_old_loss':actual[old],'actual_best_loss':actual[best],
                  'all40_losses_checked':True,'synthetic_only':True,
                  'rust_runtime_checked_by_this_script':False}))
