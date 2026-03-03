# Google Summer of Code 2026 - ML4SCI Genie GSoC 2026

## Overview

This repository contains the implementation of the tasks for the Google Summer of Code 2026 project "ML4SCI Genie GSoC 2026".

For per-task documentation:

- [Common Task 1: Auto-encoder of the quark/gluon events](task_1_autoencoder.md)
- [Common Task 2: Graph classification of the quark/gluon events](task_2_graph_classification.md)
- [Specific Task 1: Contrastive learning for the quark/gluon events](task_3_contrastive_learning.md)

<details>
<summary>Click to expand for Common Task 1</summary>

## Common Task 1. Auto-encoder of the quark/gluon events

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

</details>

<details>
<summary>Click to expand for Common Task 2</summary>

## Common Task 2. Jets as graphs 

**Statement:** Please choose a graph-based GNN model of your choice to classify (quark/gluon) jets. Proceed as follows:
- Convert the images into a point cloud dataset by only considering the non-zero pixels for every event.
- Cast the point cloud data into a graph representation by coming up with suitable representations for nodes and edges.
- Train your model on the obtained graph representations of the jet events.
- Discuss the resulting performance of the chosen architecture. 

We base our graph construction and model architecture choice on the following paper: [Graph Generative Models for Fast Detector Simulations in High Energy Physics
](https://arxiv.org/abs/2104.01725)

> We use the k-nearest neighbour algorithm to connect each node representing a reconstructed hit in a detector cell to k neighbouring cells closest in Euclidean distance given by $\sqrt{(x - x_i)^2 + (y - y_i)^2}$. Therefore, the reconstructed detector hits are mapped into nodes that contain 3 features: x and y locations and the reconstructed energy of the hit.

<details>
<summary>Click to expand for graph construction code</summary>

```python
def image_to_graph(img, label, threshold=0.0, k=8):
    """
    img: torch.Tensor of shape (C, H, W), values >= 0
    label: int or scalar tensor (0/1)
    threshold: minimum total intensity across channels to keep a pixel
    k: number of nearest neighbours for graph edges
    """
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img)
    img = img.float()

    C, H, W = img.shape

    # Flatten spatial dims
    img_flat = img.view(C, -1)  # (C, H*W)

    # Coordinates grid
    ys, xs = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)  # (H*W, 2)

    # Node selection by intensity
    intensities = img_flat.sum(dim=0)               # (H*W,)
    mask = intensities > threshold
    if mask.sum() == 0:
        mask = torch.ones_like(intensities, dtype=torch.bool)

    coords = coords[mask]                           # (N_nodes, 2)
    x = img_flat[:, mask].T                         # (N_nodes, C)
    # add coords normed to (0, 1)
    x = torch.cat([x, coords / torch.tensor([W, H], dtype=torch.float32)], dim=1)

    edge_index = knn_graph(coords, k=k, loop=False)

    y = torch.tensor(int(label), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y, pos=coords)

    return data
```
</details>

We decide to use SAGEConv based on the architectural choice of the original paper as a baseline. Our model is a 3-layer SAGEConv model with 128 hidden units, and a global pooling layer to aggregate the node features into a graph-level representation for a classification head.

Details on training configuration:

Model Configuration | Value
--------------------|-------------------------------------
Model Architecture  | SAGEConv (3 layers, 128 hidden units)
Total Parameters    | 68,226
Loss Function       | Binary Cross Entropy
Optimizer           | AdamW
Learning Rate       | 1e-2
Batch Size          | 2048
Epochs              | 5
Weight Decay        | 1e-5

Training, Validation Loss and Accuracy:

Epoch | Train Loss | Val Loss | Train Accuracy | Val Accuracy
------|------------|----------|----------------|-------------
1     | 0.5823     | 0.5765   | 0.7032         | 0.7075
2     | 0.5650     | 0.5734   | 0.7171         | 0.7078
3     | 0.5617     | 0.5746   | 0.7199         | 0.7107
4     | 0.5609     | 0.5687   | 0.7190         | 0.7108
5     | 0.5595     | 0.5677   | 0.7210         | 0.7140

![Classification Training and Validation Loss](./assets/task_2_loss.png)
![Classification Training and Validation Accuracy](./assets/task_2_acc.png)

Test set classification report and ROC-AUC:

```
Classification report (test set):
              precision    recall  f1-score   support

       quark     0.7198    0.7072    0.7134      3487
       gluon     0.7116    0.7241    0.7178      3479

    accuracy                         0.7156      6966
   macro avg     0.7157    0.7156    0.7156      6966
weighted avg     0.7157    0.7156    0.7156      6966

ROC-AUC (test set): 0.7839
```

![](./assets/task_2_cm.png)

![](./assets/task_2_roc.png)

The model has achieved a test accuracy of 71.56% and a ROC-AUC of 0.7839, which shows some confidence in learning physical patterns from the data.

TSNE visualization of graph embeddings:

![](./assets/task_2_embeddings.png)

</details>

<details>
<summary>Click to expand for Specific Task 1</summary>

## Specific Task 1 "Deep Graph Anomaly Detection with Contrastive Learning":

**Statement:** Classify the quark/gluon data with a model that learns data representation with a contrastive loss. Evaluate the classification performance on a test dataset.

The training strategy and loss function implementation is based on the paper and github repo of [Deep graph level anomaly detection with contrastive learning](https://www.nature.com/articles/s41598-022-22086-3)

We will use the same model architecture as in Task 2 as an encoder for self-supervised pretraining, then reused for classification later. The trained model for pretraining will also have a SimCLR-like projection head for contrastive learning.

In the original paper, the author uses a three-part loss function using node-level, graph-level and structural-level contrastive learning. We will only use the structural-level loss function for now, using the exact implementation from the paper. 

<details>
<summary>Click here to see the loss function implementation</summary>

```py
def contrastive_loss(z1, z2, T=0.2, eps=1e-8):

    if z1.dim() == 1:
        z1 = z1.unsqueeze(0)
    if z2.dim() == 1:
        z2 = z2.unsqueeze(0)

    B = z1.size(0)

    # Normalize embeddings
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    # Compute cosine similarity matrix (B x B)
    sim_matrix = torch.matmul(z1, z2.T)

    # Temperature scaling
    sim_matrix = sim_matrix / T

    # For numerical stability
    sim_matrix = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0]

    exp_sim = torch.exp(sim_matrix)

    # Positive similarities (diagonal)
    pos_sim = exp_sim.diag()

    # Denominator (sum over row minus positive)
    denom = exp_sim.sum(dim=1) - pos_sim + eps

    loss = -torch.log(pos_sim / denom + eps)
    return loss.mean()
```

</details>

For self-supervised pretraining, we will use the contrastive loss to learn representations of the graphs. During training, we create perturbed versions of the graphs and use the contrastive loss to learn representations that are invariant to the perturbations.

```py
view1 = graph_augment(data, feat_mask_p=0.15, edge_add_p=0.05)
view2 = graph_augment(data, feat_mask_p=0.3, edge_add_p=0.1)

z1 = model(view1.x, view1.edge_index, view1.batch)
z2 = model(view2.x, view2.edge_index, view2.batch)

loss = criterion(z1, z2)
```

The perturbations include:
- Feature masking: Randomly zero out a fraction of node features
- Edge addition: Randomly add edges between nodes
- Node shuffling: Randomly shuffle the order of nodes within each graph

<details>
<summary>Click here to see the graph augmentation implementation</summary>

```py
from torch_geometric.data import Data
from torch_geometric.utils.augmentation import add_random_edge, mask_feature, shuffle_node

def graph_augment(
    data,
    feat_mask_p=0.2,
    edge_add_p=0.1,
    shuffle=True,
    training=True,
):
    x = data.x
    edge_index = data.edge_index
    batch = data.batch if hasattr(data, "batch") else None

    # ---- 1) Feature masking ----
    x, _ = mask_feature(
        x,
        p=feat_mask_p,
        mode="col",        # safer for physics features
        training=training
    )

    # ---- 2) Node shuffling (within each graph) ----
    if shuffle:
        x, perm = shuffle_node(x, batch=batch, training=training)

        # IMPORTANT: reindex edge_index after shuffle
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=perm.device)
        edge_index = inv_perm[edge_index]

    # ---- 3) Random edge addition ----
    edge_index, _ = add_random_edge(
        edge_index,
        p=edge_add_p,
        force_undirected=True,
        num_nodes=x.size(0),
        training=training,
    )

    return Data(
        x=x,
        edge_index=edge_index,
        batch=batch
    )
```

</details>

Details on training configuration:

Model Configuration | Value
--------------------|-------------------------------------
Model Architecture  | SAGEConv + SimCLR projection
Total Parameters    | 100,992
Loss Function       | Attention-based contrastive loss
Optimizer           | AdamW
Learning Rate       | 1e-3
Batch Size          | 2048
Epochs              | 5
Weight Decay        | 1e-5

Pretraining losses:

| Epoch | Train Loss | Val Loss |
|-------|------------|----------|
| 1     | 5.7872     | 6.3019   |
| 2     | 5.0535     | 7.0496   |
| 3     | 4.9303     | 6.2765   |
| 4     | 4.6605     | 7.0679   |
| 5     | 4.5285     | 7.2522   |

![Pretraining Loss](./assets/specific_task_1_pretrain_loss.png)

The model does not converge well, but it's a good start.

Details on classification fine-tuning model configuration:

Model Configuration | Value
--------------------|-------------------------------------
Model Architecture  | SAGEConv
Total Parameters    | 68,226
Loss Function       | Cross-entropy loss
Optimizer           | AdamW
Learning Rate       | 1e-4
Batch Size          | 2048
Epochs              | 5
Weight Decay        | 1e-5

Classification losses:

| Epoch | Train Loss | Val Loss | Train Accuracy | Val Accuracy |
|-------|------------|----------|----------------|--------------|
| 1     | 0.6402     | 0.6132   | 0.6608         | 0.6771       |
| 2     | 0.5896     | 0.5885   | 0.7017         | 0.6956       |
| 3     | 0.5760     | 0.5814   | 0.7081         | 0.7028       |
| 4     | 0.5706     | 0.5777   | 0.7122         | 0.7075       |
| 5     | 0.5676     | 0.5754   | 0.7148         | 0.7111       |

![Finetuned Training and Validation Loss](./assets/specific_task_1_finetune_loss.png)
![Finetuned Training and Validation Accuracy](./assets/specific_task_1_acc.png)

Test set classification report and ROC-AUC:

```
Classification report (test set):
              precision    recall  f1-score   support

       quark     0.7333    0.6648    0.6974      3487
       gluon     0.6928    0.7577    0.7238      3479

    accuracy                         0.7112      6966
   macro avg     0.7130    0.7112    0.7106      6966
weighted avg     0.7131    0.7112    0.7106      6966

ROC-AUC (test set): 0.7769
```

![](./assets/specific_task_1_cm.png)

![](./assets/specific_task_1_roc.png)

The new model achieves a test accuracy of 71.12% and a ROC-AUC of 0.7769, which is marginal compared to the baseline model. No significant improvement is observed, but the model is still underfitting.

Comparison between baseline and new model:

| Metric        | Baseline | New Model |
|---------------|----------|-----------|
| Test Accuracy | 71.56%   | 71.12%    |
| ROC-AUC       | 0.7839   | 0.7769    |
| F1-Score      | 0.7156   | 0.7106    |

TSNE visualization of graph embeddings:

![](./assets/specific_task_1_embeddings.png)

</details>
