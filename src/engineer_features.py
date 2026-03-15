import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import os
from tqdm import tqdm

from rdkit import DataStructs

def generate_fingerprints(nodes_path, output_path):
    print(f"Loading nodes from {nodes_path}...")
    df = pd.read_csv(nodes_path)
    
    fingerprints = []
    ids = []
    
    print("Generating Morgan Fingerprints...")
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        smiles = row['smiles']
        node_id = row['node_id']
        
        if pd.isna(smiles) or smiles == '':
            fp_arr = np.zeros((2048,), dtype=np.int8)
        else:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                fp_arr = np.zeros((2048,), dtype=np.int8)
                DataStructs.ConvertToNumpyArray(fp, fp_arr)
            else:
                fp_arr = np.zeros((2048,), dtype=np.int8)
        
        fingerprints.append(fp_arr)
        ids.append(node_id)
    
    fp_matrix = np.stack(fingerprints)
    
    # Save as numpy array
    np.save(output_path, fp_matrix)
    
    # Save mapping for consistency
    pd.DataFrame({'node_id': ids}).to_csv(output_path.replace('.npy', '_ids.csv'), index=False)
    
    print(f"Saved fingerprints matrix of shape {fp_matrix.shape} to {output_path}")

if __name__ == "__main__":
    from rdkit import DataStructs # Import here to avoid issues if not needed elsewhere
    nodes_compound_path = 'data/processed/nodes_compound.csv'
    output_fp_path = 'data/processed/features_compound_morgan.npy'
    
    if os.path.exists(nodes_compound_path):
        generate_fingerprints(nodes_compound_path, output_fp_path)
    else:
        print(f"Error: {nodes_compound_path} not found.")
