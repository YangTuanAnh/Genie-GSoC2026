# Specific Task 1 "Deep Graph Anomaly Detection with Contrastive Learning":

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

