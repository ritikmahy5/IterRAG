import pytest
import torch
from src.models.fusion import FusionMLP


def test_fusion_mlp_shape_batch():
    model = FusionMLP(hidden_dim=32)
    scores = torch.tensor([[0.8, 0.3], [0.1, 0.9]])
    fused = model(scores)
    assert fused.shape == (2, 1)
    assert (0 < fused).all() and (fused < 1).all()


def test_fusion_mlp_single_input():
    model = FusionMLP(hidden_dim=32)
    scores = torch.tensor([[0.5, 0.5]])
    fused = model(scores)
    assert fused.shape == (1, 1)


def test_fusion_mlp_boundary_scores():
    model = FusionMLP(hidden_dim=32)
    scores = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    fused = model(scores)
    assert fused.shape == (4, 1)
    assert (0 < fused).all() and (fused < 1).all()


def test_rrf_fusion():
    scores = rrf_fuse([0, 2, 4], [1, 3, 5], k=60)
    assert len(scores) == 6
    assert all(0 <= s <= 1 for s in scores.values())


def test_rrf_fusion_empty_lists():
    scores = rrf_fuse([], [], k=60)
    assert len(scores) == 0


def test_rrf_fusion_k_variant():
    scores10 = rrf_fuse([0], [0], k=10)
    scores60 = rrf_fuse([0], [0], k=60)
    assert scores10["d_0"] > scores60["d_0"]


def rrf_fuse(dense_ranks, sparse_ranks, k=60):
    scores = {}
    for r in dense_ranks:
        scores[f"d_{r}"] = 1.0 / (k + r + 1)
    for r in sparse_ranks:
        scores[f"s_{r}"] = 1.0 / (k + r + 1)
    return scores
