# Common Task 2. Jets as graphs 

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