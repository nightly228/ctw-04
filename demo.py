from pathlib import Path
from ctw import Segmenter, device, read, torch, cv2, np
from html import escape
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


def files(folder):
    return sorted(p for p in folder.rglob('*') if p.suffix.lower() in {'.tiff','.tif'})


@torch.inference_mode()
def run():
    paths = files(Path('input')) or files(Path('data/demo'))
    if not paths:
        raise ValueError("Add TIFF slices to input")
    model = Segmenter()
    model.load_state_dict(torch.load('runs/ready/best.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    output = Path('results')
    output.mkdir(exist_ok=True)
    html = """<!DOCTYPE html><meta charset=utf-8><title>CTW-04</title>
    <style>body{background:#10151c;color:#eee;font:16px Segoe UI;margin:4% auto;width:94%;max-width:1250px}
    span{color:#58e4bf}img{width:100%;display:block}main{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
    h3{margin:32px 0 10px}p{color:#acbaca}</style>
    <h1>CTW-04 · <span>Скорлупа ореха</span></h1>
    <p>MobileNetV3 · Предсказания модели, обученной на автоматических масках. Зелёным выделена предполагаемая скорлупа.</p>"""
    for i,path in enumerate(paths):
        x=read(path)
        prob=model(torch.from_numpy(x)[None,None].to(device))[0,0].sigmoid().cpu().numpy()
        mask=(prob>.5).astype('uint8')
        _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        keep=stats[:,4]>=100
        keep[0]=False
        mask=keep[labels]
        raw=cv2.cvtColor((x*255).astype('uint8'),cv2.COLOR_GRAY2BGR)
        overlay=raw.copy()
        overlay[mask]=raw[mask]*.32+np.array([150,245,25])*.68
        html+=f'<h3>{escape(str(path))}</h3><main>'
        for name,img in [('КТ',raw),('Наложение',overlay),('Маска',mask.astype('uint8')*255)]:
            dest=output/f'{i:04}_{path.stem}_{name}.png'
            imgbytes=cv2.imencode('.png',img)[1]
            dest.write_bytes(imgbytes.tobytes())
            html+=f'<div>{name}<img loading="lazy" src="{escape(dest.resolve().as_uri().split("/")[-1])}"></div>'
        html+='</main>'
        print(i+1,'/',len(paths),path)
    (output/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    run()
