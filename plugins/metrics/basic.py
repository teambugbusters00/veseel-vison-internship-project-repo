import torch


def binary_accuracy(logits, labels):
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    return (predictions == labels.view_as(predictions)).float().mean().item()
