# -*- coding: utf-8 -*-
"""
Unified Graph Classification Experiment Runner.
Runs both PGNNCert and SECert on the same data with identical protocol.

Usage:
  python run_graph_experiment.py --dataset AIDS --method both --variant E --gnn GCN --T 50
"""

import argparse
import torch
import numpy as np
import os
import time
import json

from datasets.dataset_loader import load_graph_data
from utils import evaluate


def run_pgnncert_e_graph(dataset, gnn, T, train_args):
    """Run PGNNCert-E graph classification."""
    from edge_hash import HashAgent, RobustGraphClassifier

    graphs, num_x, num_labels, mask_split, labels = load_graph_data(dataset)
    train_mask, val_mask, test_mask = mask_split

    hasher = HashAgent(h="md5", T=T)
    r_model = RobustGraphClassifier(hasher, graphs, labels,
                                    train_mask, val_mask, test_mask,
                                    num_x, num_labels, GNN=gnn)

    path = f"./checkpoints/robust_e/{gnn}/{dataset}/{T}/best_model"
    if os.path.exists(path + "_0"):
        r_model.load_model(path)
    else:
        r_model.train(train_args)
        r_model.load_model(path)

    labels_t = torch.tensor(labels)
    out_test, M = r_model.vote(test_mask)
    test_labels = labels_t[test_mask]
    test_acc = evaluate(out_test, test_labels)

    test_preds = out_test.argmax(dim=1)
    cert_results = compute_certified_accuracy(test_preds, test_labels, M)

    return test_acc, cert_results, M


def run_pgnncert_n_graph(dataset, gnn, T, train_args):
    """Run PGNNCert-N graph classification."""
    from node_hash import HashAgent, RobustGraphClassifier

    graphs, num_x, num_labels, mask_split, labels = load_graph_data(dataset)
    train_mask, val_mask, test_mask = mask_split

    hasher = HashAgent(h="md5", T=T)
    r_model = RobustGraphClassifier(hasher, graphs, labels,
                                    train_mask, val_mask, test_mask,
                                    num_x, num_labels, GNN=gnn)

    path = f"./checkpoints/robust_n/{gnn}/{dataset}/{T}/best_model"
    if os.path.exists(path + "_0"):
        r_model.load_model(path)
    else:
        r_model.train(train_args)
        r_model.load_model(path)

    labels_t = torch.tensor(labels)
    out_test, M = r_model.vote(test_mask)
    test_labels = labels_t[test_mask]
    test_acc = evaluate(out_test, test_labels)

    test_preds = out_test.argmax(dim=1)
    cert_results = compute_certified_accuracy(test_preds, test_labels, M)

    return test_acc, cert_results, M


def run_secert_e_graph(dataset, gnn, T, train_args):
    """Run SECert-E graph classification."""
    from secert_edge_hash import HashAgent, SECertGraphClassifier

    graphs, num_x, num_labels, mask_split, labels = load_graph_data(dataset)
    train_mask, val_mask, test_mask = mask_split

    hasher = HashAgent(h="md5", T=T)
    r_model = SECertGraphClassifier(hasher, graphs, labels,
                                    train_mask, val_mask, test_mask,
                                    num_x, num_labels, GNN=gnn)

    path = f"./checkpoints/secert_e/{gnn}/{dataset}/{T}/best_model"
    if os.path.exists(path):
        r_model.load_model(path)
    else:
        r_model.train_model(train_args)
        r_model.load_model(path)

    labels_t = torch.tensor(labels)
    out_test, M = r_model.vote(test_mask)
    test_labels = labels_t[test_mask]
    test_acc = evaluate(out_test, test_labels)

    test_preds = out_test.argmax(dim=1)
    cert_results = compute_certified_accuracy(test_preds, test_labels, M)

    return test_acc, cert_results, M


def run_secert_n_graph(dataset, gnn, T, train_args):
    """Run SECert-N graph classification."""
    from secert_node_hash import HashAgent, SECertGraphClassifier

    graphs, num_x, num_labels, mask_split, labels = load_graph_data(dataset)
    train_mask, val_mask, test_mask = mask_split

    hasher = HashAgent(h="md5", T=T)
    r_model = SECertGraphClassifier(hasher, graphs, labels,
                                    train_mask, val_mask, test_mask,
                                    num_x, num_labels, GNN=gnn)

    path = f"./checkpoints/secert_n/{gnn}/{dataset}/{T}/best_model"
    if os.path.exists(path):
        r_model.load_model(path)
    else:
        r_model.train_model(train_args)
        r_model.load_model(path)

    labels_t = torch.tensor(labels)
    out_test, M = r_model.vote(test_mask)
    test_labels = labels_t[test_mask]
    test_acc = evaluate(out_test, test_labels)

    test_preds = out_test.argmax(dim=1)
    cert_results = compute_certified_accuracy(test_preds, test_labels, M)

    return test_acc, cert_results, M


def compute_certified_accuracy(preds, labels, M):
    """Compute certified accuracy at various perturbation sizes."""
    correct = (preds == labels)
    total = len(M)
    results = {}
    for p in [0, 1, 2, 3, 5, 10, 15, 20, 25, 30]:
        certified = (M >= p) & correct
        results[p] = certified.sum().item() / total if total > 0 else 0.0
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="AIDS",
                        choices=["AIDS", "Mutagenicity", "PROTEINS", "DD"])
    parser.add_argument("--method", type=str, default="both",
                        choices=["pgnncert", "secert", "both"])
    parser.add_argument("--variant", type=str, default="E", choices=["E", "N", "both"])
    parser.add_argument("--gnn", type=str, default="GCN", choices=["GCN", "GSAGE", "GAT"])
    parser.add_argument("--T", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.002)
    args = parser.parse_args()

    train_args = {
        "dataset": args.dataset,
        "paper": args.gnn,
        "lr": args.lr,
        "epochs": args.epochs,
        "clip_max": 2.0,
        "batch_size": 64,
        "early_stopping": 100,
        "seed": 42,
        "eval_enabled": True
    }

    print(f"\n{'='*60}")
    print(f"Graph Classification: {args.dataset} | GNN: {args.gnn} | T={args.T}")
    print(f"{'='*60}")

    results = {}

    variants = ["E", "N"] if args.variant == "both" else [args.variant]
    methods = ["pgnncert", "secert"] if args.method == "both" else [args.method]

    for variant in variants:
        for method in methods:
            t_start = time.time()
            if method == "pgnncert" and variant == "E":
                acc, cert, M = run_pgnncert_e_graph(args.dataset, args.gnn, args.T, train_args)
                key = "PGNNCert-E"
            elif method == "pgnncert" and variant == "N":
                acc, cert, M = run_pgnncert_n_graph(args.dataset, args.gnn, args.T, train_args)
                key = "PGNNCert-N"
            elif method == "secert" and variant == "E":
                acc, cert, M = run_secert_e_graph(args.dataset, args.gnn, args.T, train_args)
                key = "SECert-E"
            elif method == "secert" and variant == "N":
                acc, cert, M = run_secert_n_graph(args.dataset, args.gnn, args.T, train_args)
                key = "SECert-N"

            elapsed = time.time() - t_start
            results[key] = {"accuracy": acc, "certified": cert, "time": elapsed}

            print(f"\n{key}:")
            print(f"  Test Accuracy: {acc:.4f}")
            print(f"  Time: {elapsed:.1f}s")
            print(f"  Certified accuracy at p=0: {cert[0]:.4f}")
            for p in [5, 10, 15]:
                if p in cert:
                    print(f"  Certified accuracy at p={p}: {cert[p]:.4f}")

    os.makedirs("results", exist_ok=True)
    result_path = f"results/graph_{args.dataset}_{args.gnn}_T{args.T}.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {result_path}")
