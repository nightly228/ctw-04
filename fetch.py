import io, json, subprocess, zipfile
from pathlib import Path

class Remote(io.RawIOBase):
    def __init__(self, item):
        self.size = item["size"]
        self.url = item["links"]["self"]
        self.pos = 0
        self.start = self.size
        self.cache = b""

    def seek(self, offset, whence=0):
        self.pos = [0,self.pos,self.size][whence]+offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        end = self.size if n<0 else min(self.size,self.pos+n)
        if not self.start <= self.pos <= end <= self.start+len(self.cache):
            self.start = max(0,self.size-1000000) if self.pos>self.size-1000000 else self.pos
            stop = min(self.size,max(end,self.start+1100000))
            self.cache = subprocess.check_output(["curl","-fsSL","--retry","2","--max-time","60","--range",f"{self.start}-{stop-1}","--max-filesize",str(stop-self.start),self.url])
            if len(self.cache)!=stop-self.start:
                raise IOError("Wrong range length")
        data=self.cache[self.pos-self.start:end-self.start]
        self.pos=end
        return data

if __name__=='__main__':
    items=json.loads(Path("record.json").read_bytes())["files"]
    import sys
    demo = "--demo" in sys.argv
    for i,split in ([(4,"demo")] if demo else enumerate(["train","val","test"],1)):
        name=f"Walnut{i}"
        folder=Path("data",split,name)
        folder.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(Remote(next(x for x in items if x["key"]==name+".zip"))) as z:
            for k in [80,130,200,250,300,370,420] if demo else ([250,175,325,210,290] if i==1 else [250,190,310]):
                path=folder/f"full_AGD_50_{k:06}.tiff"
                if not path.exists():
                    path.write_bytes(z.read(f"{name}/Reconstructions/{path.name}"))
                print(path,flush=True)

