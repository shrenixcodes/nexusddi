import numpy as np
import torch

from models.baseline import make_pair_features, train_baseline
from models.graph_model import GCNLinkPredictor


def test_gcn_link_predictor_output_shape():
    n_nodes, in_dim = 5, 8
    model = GCNLinkPredictor(in_dim=in_dim, hidden_dim=16, embed_dim=4, dropout=0.0)
    x = torch.randn(n_nodes, in_dim)
    adj = torch.eye(n_nodes)
    idx_a = torch.tensor([0, 1, 2])
    idx_b = torch.tensor([1, 2, 3])
    logits = model(x, adj, idx_a, idx_b)
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_gcn_embeddings_differ_for_distinct_nodes():
    model = GCNLinkPredictor(in_dim=4, hidden_dim=8, embed_dim=3, dropout=0.0)
    x = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    adj = torch.eye(3)
    h = model.encode(x, adj)
    assert h.shape == (3, 3)
    assert not torch.allclose(h[0], h[1])


def test_make_pair_features_shape():
    features = np.random.rand(5, 10).astype(np.float32)
    idx_a = np.array([0, 1])
    idx_b = np.array([2, 3])
    pair_features = make_pair_features(features, idx_a, idx_b)
    assert pair_features.shape == (2, 20)


def test_train_baseline_fits_and_predicts():
    rng = np.random.RandomState(0)
    X = rng.rand(40, 6)
    y = (X[:, 0] > 0.5).astype(int)
    clf = train_baseline(X, y, max_iter=500, seed=0)
    preds = clf.predict_proba(X)[:, 1]
    assert preds.shape == (40,)
    assert ((preds >= 0) & (preds <= 1)).all()
