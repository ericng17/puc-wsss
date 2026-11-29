"""Optional test against the actual prepared SSHR source, no real images or weights."""
import argparse, sys, tempfile
from pathlib import Path
import torch
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--sshr-root',required=True,type=Path);p.add_argument('--actual-net',action='store_true');args=p.parse_args()
    sys.path.insert(0,str(args.sshr_root.resolve()))
    from puc_engine.prepare_sshr import check_tree, generate
    from puc_engine.dataset import ManifestDataset
    from puc_engine.contract import load_contract
    from puc_engine.objective import classification_loss, ClasswiseNNPU, RiskMeter
    check_tree(args.sshr_root)
    generated=generate((args.sshr_root/'train_sshr.py').read_text(encoding='utf-8'))
    assert 'test_score = test_phase' not in generated
    compile(generated,'train_puc.py','exec')
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'train';root.mkdir();m=Path(temp)/'s.csv'
        ids=['a-[1 1 1 1].png','b-[1 1 1 1].png']
        for i in ids:Image.new('RGB',(32,32),color=(120,140,100)).save(root/i)
        m.write_text('image_id,TE,NEC,LYM,TAS\n'+ids[0]+',0,0,0,0\n'+ids[1]+',1,0,1,0\n')
        keys,y,info=load_contract(root,m,'luad')
        dataset=ManifestDataset(root,keys,y,dataset='luad',img_size=32)
        _,x,s=next(iter(torch.utils.data.DataLoader(dataset,batch_size=2)))
        assert s.tolist()==[[0,0,0,0],[1,0,1,0]] and x.shape==(2,3,32,32)
        print('Actual SSHR transforms + manifest-only labels PASS')
        if args.actual_net:
            from network.resnet38_cls import Net
            torch.set_num_threads(2);torch.manual_seed(11)
            model=Net(n_class=4); model.train()
            heads=model(x)[:4]
            # Synthetic global q (not q of this two-patch batch).
            meter=RiskMeter();loss=classification_loss(heads,s,(.1,.15,.25,.5),ClasswiseNNPU([.5]*4,[.25]*4),meter)
            loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            print('Actual SSHR CPU forward/backward PASS, loss=',loss.item())
if __name__=='__main__':main()
