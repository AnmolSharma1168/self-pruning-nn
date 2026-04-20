# Self-Pruning Neural Network

## 📌 Problem
Traditional neural networks are large and inefficient, containing many unnecessary weights. The goal of this project is to build a neural network that can **prune itself during training**.

## 🚀 Approach
We implemented a custom layer called `PrunableLinear`, where each weight is associated with a learnable gate parameter.

Final weight:
weight × sigmoid(gate_score)

To encourage pruning, we added a sparsity term to the loss:

Total Loss = CrossEntropyLoss + λ × SparsityLoss

SparsityLoss is computed as the normalized sum of gate values across all layers.

## 📊 Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 0.1    | XX%     | XX%      |
| 0.5    | XX%     | XX%      |
| 1.0    | XX%     | XX%      |

## 📈 Observations
- Increasing λ increases sparsity
- Higher sparsity reduces accuracy
- Demonstrates trade-off between efficiency and performance

## 📉 Visualizations
- Accuracy vs Sparsity graph
- Gate value distribution histogram

## 🛠 Tech Stack
- Python
- PyTorch
- Matplotlib

## 📂 Dataset
CIFAR-10 (via torchvision)
CIFAR-10 is automatically downloaded using torchvision.