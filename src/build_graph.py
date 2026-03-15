import pandas as pd
import torch
from torch_geometric.data import HeteroData
import os
import numpy as np

def build_hetero_graph(data_dir, output_path):
    print("Loading nodes...")
    compounds = pd.read_csv(os.path.join(data_dir, 'nodes_compound.csv'))
    diseases = pd.read_csv(os.path.join(data_dir, 'nodes_disease.csv'))
    genes = pd.read_csv(os.path.join(data_dir, 'nodes_gene.csv'))
    
    # Mappings (ensuring keys are strings for safety)
    compound_map = {str(id): i for i, id in enumerate(compounds['node_id'])}
    disease_map = {str(id): i for i, id in enumerate(diseases['node_id'])}
    gene_map = {str(id): i for i, id in enumerate(genes['node_id'])}
    
    data = HeteroData()
    
    # Node features (Initially just placeholders or fingerprints if available)
    # Compound features
    fp_path = os.path.join(data_dir, 'features_compound_morgan.npy')
    if os.path.exists(fp_path):
        fps = np.load(fp_path)
        data['compound'].x = torch.from_numpy(fps).float()
    else:
        data['compound'].x = torch.randn(len(compounds), 128)
        print("Warning: Morgan fingerprints not found, using random features for compounds.")
        
    # Replace OOM-prone one-hot encoding with 128-dim features
    data['disease'].x = torch.randn(len(diseases), 128)
    data['gene'].x = torch.randn(len(genes), 128)
    
    print(f"Node features: compound: {data['compound'].x.shape}, disease: {data['disease'].x.shape}, gene: {data['gene'].x.shape}")
    
    print("Loading edges...")
    # Helper to parse ID from "Type:ID" or "Type:Sub:ID"
    def parse_id(prefixed_id):
        return prefixed_id.split(':', 1)[1]

    # (Compound, treats, Disease) -> CtD
    edges_treats = pd.read_csv(os.path.join(data_dir, 'edges_treats.csv'))
    source_indices = [compound_map[parse_id(id)] for id in edges_treats['source_id']]
    target_indices = [disease_map[parse_id(id)] for id in edges_treats['target_id']]
    data['compound', 'treats', 'disease'].edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
    
    # (Compound, binds, Gene) -> CbG
    edges_binds = pd.read_csv(os.path.join(data_dir, 'edges_binds.csv'))
    source_indices = [compound_map[parse_id(id)] for id in edges_binds['source_id']]
    target_indices = [gene_map[parse_id(id)] for id in edges_binds['target_id']]
    data['compound', 'binds', 'gene'].edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
    
    # (Disease, associates, Gene) -> actual direction in hetionet CSV is Disease -> Gene
    edges_assoc = pd.read_csv(os.path.join(data_dir, 'edges_associates.csv'))
    source_indices = [disease_map[parse_id(id)] for id in edges_assoc['source_id']]
    target_indices = [gene_map[parse_id(id)] for id in edges_assoc['target_id']]
    data['disease', 'associates', 'gene'].edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
    
    # (Gene, interacts, Gene) -> GiG
    edges_inter = pd.read_csv(os.path.join(data_dir, 'edges_interacts.csv'))
    source_indices = [gene_map[parse_id(id)] for id in edges_inter['source_id']]
    target_indices = [gene_map[parse_id(id)] for id in edges_inter['target_id']]
    data['gene', 'interacts', 'gene'].edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
    
    import torch_geometric.transforms as T
    data = T.ToUndirected()(data)
    
    # Save the HeteroData object
    torch.save(data, output_path)
    print(f"Saved HeteroData object to {output_path}")
    print(data)

if __name__ == "__main__":
    data_dir = 'data/processed'
    output_path = 'data/processed/hetero_data.pt'
    build_hetero_graph(data_dir, output_path)
