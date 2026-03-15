import torch
import pandas as pd
import numpy as np
import sys
import os
from tqdm import tqdm

# Add src to path for absolute imports
sys.path.insert(0, os.path.dirname(__file__))
from model import HeteroGNN, LinkPredictor

def generate_candidates(data_path, model_path, output_path, top_k=20):
    print(f"Loading data and model...")
    data = torch.load(data_path, weights_only=False)
    checkpoint = torch.load(model_path, weights_only=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HeteroGNN(hidden_channels=64, out_channels=64, num_layers=2, metadata=data.metadata()).to(device)
    predictor = LinkPredictor(64).to(device)
    
    model.load_state_dict(checkpoint['model'])
    predictor.load_state_dict(checkpoint['predictor'])
    
    model.eval()
    predictor.eval()
    
    # Get all possible compound-disease pairs
    num_compounds = data['compound'].x.size(0)
    num_diseases = data['disease'].x.size(0)
    
    # Existing links to filter out
    existing_links = set()
    edge_index = data['compound', 'treats', 'disease'].edge_index
    for i in range(edge_index.size(1)):
        existing_links.add((edge_index[0, i].item(), edge_index[1, i].item()))
    
    print(f"Generating predictions for {num_compounds * num_diseases} pairs...")
    
    results = []
    with torch.no_grad():
        h_dict = model(data.to(device).x_dict, data.to(device).edge_index_dict)
        
        # We process in batches of compounds to avoid memory issues
        for c_idx in tqdm(range(num_compounds)):
            # All diseases for this compound
            c_tensor = torch.full((num_diseases,), c_idx, dtype=torch.long, device=device)
            d_tensor = torch.arange(num_diseases, dtype=torch.long, device=device)
            
            edge_label_index = torch.stack([c_tensor, d_tensor], dim=0)
            preds = predictor(h_dict['compound'], h_dict['disease'], edge_label_index)
            scores = preds.sigmoid().cpu().numpy()
            
            for d_idx, score in enumerate(scores):
                if (c_idx, d_idx) not in existing_links:
                    results.append({
                        'compound_idx': c_idx,
                        'disease_idx': d_idx,
                        'score': score
                    })
    
    # Sort by score
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='score', ascending=False).head(top_k)
    
    # Map back to IDs and Names
    compounds = pd.read_csv('data/processed/nodes_compound.csv')
    diseases = pd.read_csv('data/processed/nodes_disease.csv')
    
    results_df['Compound_ID'] = results_df['compound_idx'].apply(lambda x: compounds.iloc[x]['node_id'])
    results_df['Compound_Name'] = results_df['compound_idx'].apply(lambda x: compounds.iloc[x]['name'])
    results_df['Disease_ID'] = results_df['disease_idx'].apply(lambda x: diseases.iloc[x]['node_id'])
    results_df['Disease_Name'] = results_df['disease_idx'].apply(lambda x: diseases.iloc[x]['name'])
    
    output_df = results_df[['Compound_ID', 'Compound_Name', 'Disease_ID', 'Disease_Name', 'score']]
    output_df.to_csv(output_path, index=False)
    print(f"Top candidates saved to {output_path}")
    print(output_df)

if __name__ == "__main__":
    data_path = 'data/processed/hetero_data.pt'
    model_path = 'results/best_model.pt'
    output_path = 'results/repurposing_candidates.csv'
    
    if os.path.exists(data_path) and os.path.exists(model_path):
        generate_candidates(data_path, model_path, output_path)
    else:
        print("Required files not found. Ensure training is complete.")
