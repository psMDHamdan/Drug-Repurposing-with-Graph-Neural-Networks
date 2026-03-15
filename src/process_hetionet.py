import json
import csv
import os

def process_hetionet(json_path, output_dir):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract Nodes
    nodes_by_kind = {}
    for node in data['nodes']:
        kind = node['kind']
        if kind not in nodes_by_kind:
            nodes_by_kind[kind] = []
        
        # Extract properties
        node_id = node['identifier']
        name = node['name']
        
        # Check for SMILES in properties (Compound kind)
        props = node.get('data', {})
        smiles = props.get('smiles', '')
        
        nodes_by_kind[kind].append({
            'node_id': node_id,
            'name': name,
            'smiles': smiles
        })
    
    # Save Nodes to CSV
    for kind, nodes in nodes_by_kind.items():
        if kind in ['Compound', 'Disease', 'Gene']:
            file_path = os.path.join(output_dir, f'nodes_{kind.lower()}.csv')
            with open(file_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['node_id', 'name', 'smiles'])
                writer.writeheader()
                writer.writerows(nodes)
            print(f"Saved {len(nodes)} {kind} nodes to {file_path}")

    # Extract Edges
    # We focus on:
    # (Compound, treats, Disease)
    # (Compound, binds, Gene)
    # (Gene, associates, Disease)
    # (Gene, interacts, Gene)
    
    edges_by_type = {}
    for edge in data['edges']:
        source_id = edge['source_id']
        target_id = edge['target_id']
        kind = edge['kind']
        direction = edge['direction']
        
        if kind not in edges_by_type:
            edges_by_type[kind] = []
        
        edges_by_type[kind].append({
            'source_id': f"{source_id[0]}:{source_id[1]}",
            'target_id': f"{target_id[0]}:{target_id[1]}",
            'direction': direction
        })
        
    # Save specific Edges to CSV
    # Compound-treats-Disease, Compound-binds-Gene, Gene-associates-Disease, Gene-interacts-Gene
    print(f"Total edge types found: {list(edges_by_type.keys())}")
    target_edge_kinds = ['treats', 'binds', 'associates', 'interacts'] 
    for kind in target_edge_kinds:
        if kind in edges_by_type:
            file_path = os.path.join(output_dir, f'edges_{kind.lower()}.csv')
            with open(file_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['source_id', 'target_id', 'direction'])
                writer.writeheader()
                writer.writerows(edges_by_type[kind])
            print(f"Saved {len(edges_by_type[kind])} {kind} edges to {file_path}")
        else:
            print(f"Warning: Edge kind '{kind}' not found in data.")

if __name__ == "__main__":
    process_hetionet('data/hetionet-v1.0.json', 'data/processed')
