"""Use the exact released SSHR image transforms but never its filename parser."""
from pathlib import Path
import torch
from tool.GenDataset import Stage1_TrainDataset

class ManifestDataset(Stage1_TrainDataset):
    def __init__(self, root, ids, labels, *, dataset, img_size, transform=None):
        # Intentionally bypass superclass __init__, which parses clean filename labels.
        self.data_path, self.dataset, self.img_size = str(root), dataset, img_size
        self.ids = list(ids)
        self.object = [(str(Path(root)/i), torch.tensor(s, dtype=torch.float32))
                       for i,s in zip(ids, labels)]
    def __getitem__(self, index):
        _, image, label = super().__getitem__(index)
        # IDs only for lookup/audit; never used by model.
        return self.ids[index], image, label.clone()
    def path_label(self):
        raise RuntimeError('Filename label parsing is forbidden in manifest mode')
