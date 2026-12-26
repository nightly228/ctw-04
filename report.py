import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def curves():
    rows=json.loads(Path("scores.json").read_text())
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for ax,key in zip(axes,["Dice","IoU","BoundaryF1"]):
        for name,label in [("scratch","С нуля"),("transfer","ImageNet")]:
            subset=[r for r in rows if r["model"]==name]
            ax.plot([r["n"] for r in subset],[r[key] for r in subset],"o-",label=label)
        ax.set(title=key,xlabel="Маски для обучения",xticks=[1,3,5,10,20],ylim=(0,1))
        ax.grid(alpha=.25)
    axes[0].legend()
    fig.suptitle("Walnut3 · согласие с автоматической разметкой")
    fig.savefig("curves.png",dpi=125)


def volume():
    from ctw import torch, Segmenter, read, cv2
    model=Segmenter().eval()
    model.load_state_dict(torch.load("runs/ready/best.pt",map_location="cpu",weights_only=True))
    points=[]
    with torch.no_grad():
        for k in range(80,421,10):
            x=read(Path(f"volume/Walnut4/full_AGD_50_{k:06}.tiff"))
            mask=model(torch.from_numpy(x)[None,None])[0,0].numpy()>0
            y,x=np.where(cv2.resize(mask.astype('float32'),(100,100),interpolation=cv2.INTER_AREA)>.5)
            points.extend(zip(x*5,y*5,np.full(len(x),k)))
    pts=np.array(points)
    np.save("results_cloud.npy",pts)
    fig=plt.figure(figsize=(10,5),layout="constrained")
    for j,title in enumerate(["Скорлупа","Срез по середине"]):
        ax=fig.add_subplot(1,2,j+1,projection="3d")
        sample=pts if not j else pts[pts[:,1]>=250]
        ax.scatter(*sample.T,c=sample[:,2],cmap="viridis",s=3,alpha=.6)
        ax.set(title=title,xlim=(0,500),ylim=(0,500),zlim=(0,500))
        ax.set_box_aspect((1,1,1))
        ax.set_axis_off()
    fig.savefig("volume.png",dpi=135)


if __name__=="__main__":
    volume()
    curves()
