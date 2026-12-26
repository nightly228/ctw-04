from pathlib import Path
import argparse
import json
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small

torch.set_num_threads(4)
device = "cuda" if torch.cuda.is_available() else "cpu"


def read(path):
    x = cv2.imread(str(path), -1)
    if x is None or x.ndim != 2:
        raise ValueError(path)
    return np.clip(x.astype(np.float32) / .065, 0, 1)


def draft(x):
    mask = (x > .048/.065).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, 4] >= 100
    keep[0] = False
    return keep[labels].astype(np.uint8)*255


def edit(path, x, y):
    title = "Left paint | Right erase | +/- size | S approve | Esc skip"
    radius = 4

    def brush(event, i, j, flags, param):
        if flags & 3:
            cv2.circle(y, (i,j), radius, 255 if flags & 1 else 0, -1)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, brush)
    while True:
        frame = cv2.cvtColor((255*x).astype('uint8'), cv2.COLOR_GRAY2BGR)
        frame[y>0] = frame[y>0]*.55 + np.array([0,0,110])
        cv2.imshow(title, frame)
        key = cv2.waitKey(20)
        if key == 27:
            break
        if key in (ord('+'),ord('='),ord('-')):
            radius = max(1,radius + (1 if key!=45 else -1))
        if key == ord('s'):
            save(path,y)
            break
    cv2.destroyAllWindows()


def save(path, arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),arr):
        raise IOError(path)


class Segmenter(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        net = mobilenet_v3_small(weights=None)
        if pretrained:
            net.load_state_dict(torch.load('weights/mobilenet_v3_small-047dcff4.pth',
                                           map_location='cpu',weights_only=True))
        self.encoder = net.features[:9].requires_grad_(False).eval()
        self.head = nn.Sequential(nn.Conv2d(16+16+24+48+1,32,3,padding=1),
                                  nn.GroupNorm(4,32), nn.SiLU(),
                                  nn.Conv2d(32,1,1))

    def forward(self,x):
        z = (x.repeat(1,3,1,1)-x.new_tensor([.485,.456,.406])[None,:,None,None])/.225
        features = [F.avg_pool2d(x,2)]
        for i,layer in enumerate(self.encoder):
            z = layer(z)
            if i in (0,1,3,8):
                features.append(F.interpolate(z,features[0].shape[-2:],mode='bilinear'))
        return F.interpolate(self.head(torch.cat(features,1)), x.shape[-2:],mode='bilinear')


def metrics(a,b):
    def ratio(num,den):
        return float(num/den) if den else 1.
    inter = (a & b).sum()
    k = np.ones((3,3),np.uint8)
    def edge(m):
        return m.astype('uint8') - cv2.erode(m.astype('uint8'),k)
    u,v = edge(a),edge(b)
    def hit(s,t):
        return ratio((s & cv2.dilate(t,k,iterations=2)).sum(),s.sum())
    p,r = hit(u,v),hit(v,u)
    return [ratio(2*inter,a.sum()+b.sum()),ratio(inter,(a|b).sum()),
            2*p*r/(p+r) if p+r else 0.]


@torch.no_grad()
def evaluate(model,rows,out=None):
    scores=[]
    for path,x,y in rows:
        a = model(x)[0,0].cpu().numpy()>0
        if out:
            save(out/path.parent.name/path.with_suffix('.png').name,a.astype('uint8')*255)
        if y is not None:
            scores.append(metrics(a,y[0,0].cpu().numpy()>0))
    if scores:
        return dict(zip(['Dice','IoU','BoundaryF1_2px'],np.mean(scores,axis=0).tolist()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['draft','edit','train','predict'])
    parser.add_argument('--labels',choices=['draft','manual'],default='manual')
    parser.add_argument('--shots',type=int,default=5)
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--random',action='store_true')
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    groups={s:[] for s in ('train','val','test')}
    owners={}
    for path in sorted(Path('data').glob('*/*/*.tiff')):
        split,name=path.parts[1:3]
        if split == "demo":
            continue
        if owners.setdefault(name,split)!=split:
            raise ValueError(f"Split leakage: {name}")
        x=read(path)
        auto=path.with_suffix('.draft.png')
        manual=path.with_suffix('.manual.png')
        if args.action=='draft':
            save(auto,draft(x))
            continue
        if args.action=='edit':
            if not manual.exists():
                edit(manual,x,draft(x))
            continue
        label=auto if args.labels=='draft' else manual
        y=None
        if args.action=='train':
            if not label.exists():
                continue
            m=cv2.imread(str(label),0)
            if m.shape!=x.shape or not np.isin(m,[0,255]).all():
                raise ValueError(label)
            y=torch.tensor(m>0,dtype=torch.float32,device=device)[None,None]
        groups[split].append((path,torch.from_numpy(x)[None,None].to(device),y))
    if args.action in ('draft','edit'):
        return
    if args.action=='predict':
        if not args.run:
            parser.error('Specify --run')
        model=Segmenter().to(device)
        model.load_state_dict(torch.load(args.run/'best.pt',map_location=device,weights_only=True))
        evaluate(model,sum(groups.values(),[]),args.run/'predictions')
        return
    if not all(groups.values()) or not 1<=args.shots<=len(groups['train']) or args.epochs<1:
        parser.error('Check masks, splits, shots and epochs')
    train=groups['train']
    train.sort(key=lambda row: abs(int(row[0].stem.split('_')[-1])-250))
    train=train[:args.shots]
    run=args.run or Path('runs',f"{args.labels}_{args.shots}_{'random' if args.random else 'imagenet'}")
    run.mkdir(parents=True,exist_ok=True)
    model=Segmenter(not args.random).to(device)
    opt=torch.optim.AdamW(model.head.parameters(),lr=.002)
    best=-1
    for epoch in range(args.epochs):
        for idx in rng.permutation(len(train)):
            _,x,y=train[idx]
            xy=torch.rot90(torch.cat([x,y],1),int(rng.integers(4)),(2,3))
            if rng.random()<.5:
                xy=xy.flip(3)
            x,y=xy.chunk(2,1)
            logits=model(x)
            prob=logits.sigmoid()
            edge=F.max_pool2d(y,5,1,2)+F.max_pool2d(-y,5,1,2)
            loss=F.binary_cross_entropy_with_logits(logits,y,weight=1+3*edge)
            loss=loss+1-(2*(prob*y).sum()+1)/(prob.sum()+y.sum()+1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val=evaluate(model,groups['val'])
        print(epoch+1,val,flush=True)
        if val['Dice']>best:
            best=val['Dice']
            report=dict(epoch=epoch+1,val=val,labels=args.labels,random=args.random,
                        train=[str(row[0]) for row in train])
            torch.save(model.state_dict(),run/'best.pt')
    model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True))
    report['test']=evaluate(model,groups['test'],run/'test')
    print(report)
    (run/'metrics.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()

