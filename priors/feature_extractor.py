"""Extract frozen original UNI features once, using only manifest image IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
from .io import read_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--train-root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--revision', default='main', help='HF commit SHA recommended')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='cuda', choices=['cuda','cpu'])
    args = p.parse_args()
    if args.output.suffix != '.npz': raise ValueError('Use .npz output')
    if args.output.exists() or args.output.with_suffix('.json').exists(): raise FileExistsError(args.output)
    if args.batch_size < 1 or args.workers < 0: raise ValueError('Invalid loader settings')
    import torch
    import timm
    import torchvision
    import huggingface_hub
    from PIL import Image
    from timm.data import resolve_data_config, create_transform
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader, Dataset
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; select --device cpu explicitly')
    ids = sorted(read_manifest(args.manifest, ids_only=True))
    root = args.train_root.resolve(strict=True)
    paths = [(root/i).resolve(strict=True) for i in ids]
    if any(not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in ('.png','.jpg','.jpeg') for path in paths):
        raise ValueError('Every ID must resolve to a training image under train-root')
    repo = 'MahmoodLab/UNI'
    revision = HfApi().model_info(repo, revision=args.revision).sha
    model = timm.create_model(f'hf-hub:{repo}@{revision}', pretrained=True, init_values=1e-5, dynamic_img_size=True)
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    model.requires_grad_(False).eval().to(args.device)
    dataset = ImageDataset(paths, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=args.device=='cuda')
    parts = []
    with torch.inference_mode():
        for batch in loader:
            out = model(batch.to(args.device, non_blocking=True))
            if out.ndim != 2 or out.shape[1] != 1024 or out.shape[0] != len(batch):
                raise RuntimeError(f'Unexpected UNI output {out.shape}')
            part = out.float().cpu().numpy()
            if not np.isfinite(part).all(): raise RuntimeError('Nonfinite embeddings')
            parts.append(part)
            if len(parts) == 1 or len(parts) % 100 == 0: print(f'Processed {min(len(parts)*args.batch_size, len(ids))}/{len(ids)}')
    features = np.concatenate(parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, image_ids=np.asarray(ids, dtype=str), features=features)
    args.output.with_suffix('.json').write_text(json.dumps(dict(model=repo, revision=revision,
                                                                shape=list(features.shape), dtype=str(features.dtype), transform=repr(transform), device=args.device,
                                                                torch=str(torch.__version__), torchvision=torchvision.__version__, timm=timm.__version__,
                                                                huggingface_hub=huggingface_hub.__version__), indent=2)+'\n', encoding='utf-8')
    print('Saved', args.output, features.shape)


class ImageDataset:
    # Top-level class is picklable for Windows DataLoader spawn.
    def __init__(self, paths, transform): self.paths, self.transform = paths, transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im: return self.transform(im.convert('RGB'))

if __name__ == '__main__': main()
