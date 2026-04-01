#!/usr/bin/env python3
"""
Create synthetic datasets for offline testing.
These mimic the structure of real datasets for code verification.
"""
import torch
import numpy as np
import os
import scipy.sparse as sp


def create_synthetic_node_dataset(name, num_nodes=500, num_features=100,
                                  num_classes=7, avg_degree=5):
    """Create a synthetic node classification dataset."""
    print(f"Creating synthetic node dataset: {name}")

    # Generate features
    x = np.random.randn(num_nodes, num_features).astype(np.float32)

    # Generate labels
    y = np.random.randint(0, num_classes, num_nodes)

    # Generate random edges (undirected)
    num_edges = num_nodes * avg_degree
    src = np.random.randint(0, num_nodes, num_edges)
    dst = np.random.randint(0, num_nodes, num_edges)
    # Remove self-loops
    mask = src != dst
    src, dst = src[mask], dst[mask]
    # Make undirected
    edge_index = np.array([
        np.concatenate([src, dst]),
        np.concatenate([dst, src])
    ])

    # Save as npz (mimicking Cora-ML format)
    adj = sp.csr_matrix(
        (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
        shape=(num_nodes, num_nodes)
    )
    attr = sp.csr_matrix(x)

    save_dir = './datasets'
    os.makedirs(save_dir, exist_ok=True)

    if name == "Cora-ML":
        np.savez(
            os.path.join(save_dir, 'cora_ml.npz'),
            adj_data=adj.data,
            adj_indices=adj.indices,
            adj_indptr=adj.indptr,
            adj_shape=adj.shape,
            attr_data=attr.data,
            attr_indices=attr.indices,
            attr_indptr=attr.indptr,
            attr_shape=attr.shape,
            labels=y
        )
        print(f"  Saved to {save_dir}/cora_ml.npz")
    else:
        # Save as PyG-compatible format
        save_path = os.path.join(save_dir, f'{name}_synthetic.npz')
        np.savez(save_path, x=x, y=y, edge_index=edge_index)
        print(f"  Saved to {save_path}")

    return x, y, edge_index


def create_synthetic_graph_dataset(name, num_graphs=200, min_nodes=10,
                                   max_nodes=50, num_features=7,
                                   num_classes=2, avg_degree=3):
    """Create a synthetic graph classification dataset as TUDataset format."""
    print(f"Creating synthetic graph dataset: {name}")

    from torch_geometric.data import Data, InMemoryDataset

    graphs = []
    for i in range(num_graphs):
        n = np.random.randint(min_nodes, max_nodes + 1)
        x = torch.randn(n, num_features)
        y = torch.tensor([np.random.randint(0, num_classes)])

        num_edges = n * avg_degree
        src = np.random.randint(0, n, num_edges)
        dst = np.random.randint(0, n, num_edges)
        mask = src != dst
        src, dst = src[mask], dst[mask]
        edge_index = torch.tensor(np.array([
            np.concatenate([src, dst]),
            np.concatenate([dst, src])
        ]), dtype=torch.long)

        data = Data(x=x, edge_index=edge_index, y=y)
        graphs.append(data)

    # Save
    save_dir = f'./datasets/{name}'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'synthetic_graphs.pt')
    torch.save(graphs, save_path)
    print(f"  Saved {num_graphs} graphs to {save_path}")

    return graphs


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    # Node classification datasets
    create_synthetic_node_dataset("Cora-ML", num_nodes=500, num_features=100,
                                  num_classes=7, avg_degree=5)

    # Graph classification datasets
    for name, nf, nc in [("AIDS", 4, 2), ("Mutagenicity", 7, 2),
                          ("PROTEINS", 3, 2), ("DD", 89, 2)]:
        create_synthetic_graph_dataset(name, num_graphs=100, num_features=nf,
                                       num_classes=nc, avg_degree=3)

    print("\nAll synthetic datasets created successfully!")
