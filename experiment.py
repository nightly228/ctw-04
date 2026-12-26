"""2.5D experiments. Run from the project root after volumes.py."""
from ctw import Path, torch, nn, F, cv2, np, json, draft, read, metrics, device, mobilenet_v3_small
from volumes import centers
import copy


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU())


class UNet(nn.Module):
    def __init__(self, transfer):
        super().__init__()
        net=mobilenet_v3_small(weights=None)
        if transfer:
            net.load_state_dict(torch.load('weights/mobilenet_v3_small-047dcff4.pth',
                                           weights_only=True,map_location='cpu'))
        self.encoder=net.features[:9].requires_grad_(not transfer)
        self.decoder=nn.ModuleList([block(48+24,32),block(32+16,16),
                                    block(16+16,12),block(12+3,8)])
        self.out=nn.Conv2d(8,1,1)

    def forward(self,x):
        z=(x-.45)/.225
        skips=[x]
        for i,layer in enumerate(self.encoder):
            z=layer(z)
            if i in (0,1,3):
                skips.append(z)
        for layer,skip in zip(self.decoder,reversed(skips)):
            z=F.interpolate(z,skip.shape[-2:],mode='bilinear')
            z=layer(torch.cat([z,skip],1))
        return self.out(z)


def samples(i,indices):
    images,labels=[],[]
    for k in indices:
        triplet=[read(Path(f'volume/Walnut{i}/full_AGD_50_{j:06}.tiff')) for j in range(k-1,k+2)]
        labels.append(draft(triplet[1])>0)
        images.append([cv2.resize(a,(160,160),interpolation=cv2.INTER_AREA) for a in triplet])
    return torch.tensor(np.array(images),device=device),np.array(labels)


@torch.no_grad()
def score(model,data):
    x,y=data
    model.eval()
    masks=F.interpolate(model(x),y.shape[-2:],mode='bilinear')[:,0].cpu().numpy()>0
    return dict(zip(['Dice','IoU','BoundaryF1'],np.mean([metrics(a,b) for a,b in zip(masks,y)],0).tolist()))


def fit(n,transfer,train,val,test):
    torch.manual_seed(42)
    model=UNet(transfer).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    x,y=train
    target=F.interpolate(torch.tensor(y[:n,None],device=device,dtype=torch.float32),x.shape[-2:],mode='area')
    best=-1
    rng=np.random.default_rng(42)
    for step in range(1,81):
        model.train()
        if transfer:
            model.encoder.eval()
        ids=rng.choice(n,4,replace=n<4)
        batch=torch.cat([x[ids],target[ids]],1)
        batch=torch.rot90(batch,int(rng.integers(4)),(2,3))
        if rng.random()<.5:
            batch=batch.flip(3)
        t=batch[:,3:]
        logits=model(batch[:,:3])
        p=logits.sigmoid()
        loss=F.binary_cross_entropy_with_logits(logits,t)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%20==0:
            quality=score(model,val)['Dice']
            if quality>best:
                best=quality
                state=copy.deepcopy(model.state_dict())
                selected=step
    model.load_state_dict(state)
    key='transfer' if transfer else 'scratch'
    torch.save(state,f'runs/{key}_{n}.pt')
    return dict(model=key,n=n,step=selected,val=best,**score(model,test))


if __name__=='__main__':
    train=samples(1,centers())
    val,test=[samples(i,[190,250,310]) for i in (2,3)]
    rows=[]
    Path('runs').mkdir(exist_ok=True)
    for n in (1,3,5,10,20):
        for transfer in (False,True):
            rows.append(fit(n,transfer,train,val,test))
            print(rows[-1],flush=True)
            Path('scores.json').write_text(json.dumps(rows,indent=2))
