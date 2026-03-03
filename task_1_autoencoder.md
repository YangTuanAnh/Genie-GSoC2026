# Common Task 1. Auto-encoder of the quark/gluon events

**Statement:** Please train an auto-encoder to learn the representation based on three image channels (ECAL, HCAL and Tracks) for the dataset. Please show a side-by-side comparison of original and reconstructed events. 

An important note on querying hdf5 files: index-based and range-based take the same amount of overhead, and random sampling is not efficient. We implement a dataloader based on weak shuffling laid out in the article [Reading .h5 Files Faster with PyTorch Datasets](https://medium.com/data-science/reading-h5-files-faster-with-pytorch-datasets-3ff86938cc).

For preprocessing, each image channel is normalized to have zero mean and unit variance across the dataset, and padded from 125x125 to 128x128 for CNN compatibility.

<details>
<summary>Click to expand for dataset and dataloader implementation</summary>

```py
class JetImageDataset(Dataset):
    def __init__(self, h5_path):
        self.h5_path = h5_path
        self.file = h5py.File(h5_path, "r")

        # get length without keeping file open
        with h5py.File(h5_path, "r") as f:
            self.length = f["X_jets"].shape[0]

    def __len__(self):
        return self.length

    def _get_slice(self, l, r):
        X = self.file["X_jets"][l:r]
        m0 = self.file["m0"][l:r]
        pt = self.file["pt"][l:r]
        y  = self.file["y"][l:r]

        # ---- preprocess whole chunk at once (vectorized = fast) ---- 
        if X.ndim == 4 and X.shape[-1] == 3: 
            X = np.transpose(X, (0, 3, 1, 2)) 
            
        mean = X.mean(axis=(1,2,3), keepdims=True) 
        std = X.std(axis=(1,2,3), keepdims=True) 
        
        X = (X - mean) / (std + 1e-8) 
        
        # pad to 128 
        pad_h = 128 - X.shape[2] 
        pad_w = 128 - X.shape[3] 
        
        X = np.pad(X, ((0,0),(0,0),(0,pad_h),(0,pad_w)))

        return (
            torch.from_numpy(X),
            torch.tensor(m0, dtype=torch.float32),
            torch.tensor(pt, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

    def __getitem__(self, idx):
        X = self.file["X_jets"][idx]
        m0 = self.file["m0"][idx]
        pt = self.file["pt"][idx]
        y  = self.file["y"][idx]

        # channel-first
        if X.ndim == 3 and X.shape[-1] == 3:
            X = np.transpose(X, (2, 0, 1))

        X = X.astype("float32")

        # per-image normalization
        X = (X - X.mean()) / (X.std() + 1e-8)

        # pad to 128x128
        pad_h = 128 - X.shape[1]
        pad_w = 128 - X.shape[2]
        X = np.pad(X, ((0,0),(0,pad_h),(0,pad_w)))

        return (
            torch.from_numpy(X),
            torch.tensor(m0, dtype=torch.float32),
            torch.tensor(pt, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

class WeakShuffleSliceSampler(Sampler):
    def __init__(self, dataset_len, batch_size, shuffle_blocks=True):
        self.N = dataset_len
        self.B = batch_size
        self.n_blocks = math.ceil(self.N / self.B)
        self.shuffle_blocks = shuffle_blocks

    def __iter__(self):
        block_ids = np.arange(self.n_blocks)

        if self.shuffle_blocks:
            np.random.shuffle(block_ids)

        for bid in block_ids:
            l = bid * self.B
            r = min((bid + 1) * self.B, self.N)
            yield (l, r)

    def __len__(self):
        return self.n_blocks

class SliceDataLoader:
    def __init__(self, dataset, sampler):
        self.dataset = dataset
        self.sampler = sampler

    def __iter__(self):
        for (l, r) in self.sampler:
            yield self.dataset._get_slice(l, r)

    def __len__(self):
        return len(self.sampler)

dataset = JetImageDataset(h5_path)

N = len(dataset)
n_train = int(0.9 * N)
n_val = int(0.05 * N)
n_test = N - n_train - n_val

train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])

batch_size = 2048
train_sampler = WeakShuffleSliceSampler(len(train_ds), batch_size)
val_sampler   = WeakShuffleSliceSampler(len(val_ds), batch_size, shuffle_blocks=False)
test_sampler  = WeakShuffleSliceSampler(len(test_ds), batch_size, shuffle_blocks=False)

train_loader = SliceDataLoader(train_ds.dataset, train_sampler)
val_loader   = SliceDataLoader(val_ds.dataset, val_sampler)
test_loader  = SliceDataLoader(test_ds.dataset, test_sampler)
```
</details>


We implement a CNN autoencoder for this task. The architecture is based on a ResNet18 encoder and mirrored decoder layers. We experimented between MSELoss and L1Loss, and learning rates of 0.1, 1e-2, 1e-3, 1e-4, 1e-5, and we find that L1Loss with a learning rate of 1e-3 performs the best. The total parameters of the model are 16,201,443. Training is performed with a batch size of 2048 for 5 epochs. The optimizer used is AdamW, with weight decay of 1e-5.

Model Configuration | Value
--------------------|-------------------------------------
Architecture        | ResNet18 encoder + mirrored decoder
Total Parameters    | 16,201,443
Loss Function       | L1Loss
Learning Rate       | 1e-3
Batch Size          | 2048
Epochs              | 5
Optimizer           | AdamW
Weight Decay        | 1e-5

Training and Validation Loss:

Epochs | Train Loss | Val Loss
-------|------------|---------
1      | 0.2067     | 0.0044
2      | 0.0657     | 0.0032
3      | 0.0561     | 0.0030
4      | 0.0534     | 0.0029
5      | 0.0522     | 0.0029

![Autoencoder Training](./assets/task_1_loss.png)

These are 5 samples of reconstructed images from the autoencoder:

![Reconstructed Images](./assets/task_1_reconstructed.png)