"""Power-of-two quantization exporter for LeNet RTL (no inference)."""
import argparse, pathlib, json, math
import numpy as np
import torch
from torchvision import datasets, transforms

p=argparse.ArgumentParser()
p.add_argument('--project',required=True)
p.add_argument('--count',type=int,default=10)
p.add_argument('--qmax',type=int,choices=[15,31,63,127],default=63)
p.add_argument('--input-bits',type=int,choices=[6,7],default=6,help='Input fractional bits')
a=p.parse_args()
if not 1<=a.count<=10000: p.error('count must be 1..10000')
root=pathlib.Path(a.project)
out=pathlib.Path('data');out.mkdir(exist_ok=True)
state=torch.load(root/'01_model_training/models/lenet5_fp32.pth',map_location='cpu')
target=[.02747470,.06359162,.14708806,.18202405,.20636001]

def hexfile(name,arr,bits):
    with (out/name).open('w') as f:
        for x in np.asarray(arr).ravel():
            f.write(f'{int(x)&((1<<bits)-1):0{bits//4}x}\n')

ws=[];bs=[];ss=[];meta=[]
input_scale=2.0**(-a.input_bits)
scale=input_scale
for i,n in enumerate(['conv1','conv2','fc1','fc2','fc3']):
    w=state[n+'.weight'].detach().cpu().numpy().astype(np.float64)
    b=state[n+'.bias'].detach().cpu().numpy().astype(np.float64)
    peak=float(np.max(np.abs(w)))
    sw=2.0**math.ceil(math.log2(peak/a.qmax)) if peak else 1.0
    q=np.clip(np.rint(w/sw),-a.qmax,a.qmax).astype(np.int8)
    unit=scale*sw
    raw=np.rint(b/unit)
    qb=np.clip(raw,-32768,32767).astype(np.int16)
    sh=max(0,min(15,round(math.log2(target[i]/unit))))
    output_scale=unit*2**sh
    ws.extend(q.ravel());bs.extend(qb);ss.append(sh)
    meta.append(dict(layer=n,input_scale=scale,weight_scale=sw,acc_scale=unit,output_scale=output_scale,shift=sh,weight_min=int(q.min()),weight_max=int(q.max()),bias_clipped=int(np.sum(raw!=qb))))
    scale=output_scale
assert len(ws)==61470 and len(bs)==236
hexfile('weights.hex',ws,8);hexfile('biases.hex',bs,16);hexfile('shifts.hex',ss,8)
ds=datasets.MNIST(root/'01_model_training/datasets',train=False,download=False,transform=transforms.Compose([transforms.Pad(2),transforms.ToTensor()]))
imgs=[];labels=[]
for i in range(a.count):
    x,y=ds[i]
    imgs.append(np.clip(np.rint(x.numpy()/input_scale),0,127).astype(np.int8));labels.append(y)
hexfile('images.hex',imgs,8);hexfile('labels.hex',labels,8)
(out/'metadata.json').write_text(json.dumps(dict(count=a.count,qmax=a.qmax,input_scale=input_scale,layers=meta),indent=2))
print(json.dumps(meta,indent=2))
print('Export complete:',out.resolve())
