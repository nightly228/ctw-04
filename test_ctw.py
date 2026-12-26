import unittest
from ctw import torch, np, draft, metrics, Segmenter, Path
from experiment import UNet
from volumes import centers


class Checks(unittest.TestCase):
    def test_scores(self):
        a=np.zeros((40,40),bool)
        a[5:12,5:12]=True
        self.assertEqual(metrics(a,a),[1,1,1])
        self.assertEqual(metrics(a,~np.ones_like(a)),[0,0,0])

    def test_mask(self):
        x=np.zeros((40,40),np.float32)
        x[5:20,5:20]=1
        x[30,30]=1
        self.assertEqual(np.count_nonzero(draft(x)),225)

    def test_inference(self):
        net=Segmenter().eval()
        net.load_state_dict(torch.load('runs/ready/best.pt',weights_only=True,map_location='cpu'))
        with torch.no_grad():
            x=torch.zeros(1,1,501,501)
            self.assertEqual(net(x).shape,x.shape)
            self.assertEqual(UNet(False).eval()(x.repeat(1,3,1,1)).shape,x.shape)

    def test_split(self):
        self.assertEqual(len(set(centers())),20)
        ids=[p.name for p in Path('data').glob('*/*') if p.is_dir()]
        self.assertEqual(len(ids),len(set(ids)))
