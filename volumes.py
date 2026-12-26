from pathlib import Path
import sys
import zipfile
import json
from fetch import Remote

def centers():
    return [250,175,325,210,290,145,355,230,270,195,305,160,340,120,380,135,365,220,280,240]

def targets():
    for i,indices in enumerate([centers(),[190,250,310],[190,250,310],list(range(80,421,10))],1):
        yield i,sorted({k+d for k in indices for d in (-1,0,1)} if i<4 else indices)

if __name__=='__main__':
    items=json.loads(Path('record.json').read_bytes())['files']
    for i,indices in targets():
        name=f'Walnut{i}'
        folder=Path('volume',name)
        folder.mkdir(parents=True,exist_ok=True)
        source=Remote(next(x for x in items if x['key']==name+'.zip'))
        with zipfile.ZipFile(source) as z:
            for k in indices:
                path=folder/f'full_AGD_50_{k:06}.tiff'
                if path.exists(): continue
                local=next(Path('data').glob(f'*/{name}/{path.name}'),None)
                raw=local.read_bytes() if local else z.read(f'{name}/Reconstructions/{path.name}')
                path.write_bytes(raw)
                print(path,flush=True)
