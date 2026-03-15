import torch
import torch.nn.functional as F
from torch_geometric.transforms import RandomLinkSplit
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from model import HeteroGNN, LinkPredictor, train
import os
from sklearn.metrics import roc_auc_score, average_precision_score

def evaluate(model, predictor, data, edge_label_index, edge_label):
    model.eval()
    predictor.eval()
    with torch.no_grad():
        h_dict = model(data.x_dict, data.edge_index_dict)
        preds = predictor(h_dict['compound'], h_dict['disease'], edge_label_index)
        preds = preds.sigmoid().cpu().numpy()
        labels = edge_label.cpu().numpy()
        
        auroc = roc_auc_score(labels, preds)
        auprc = average_precision_score(labels, preds)
        return auroc, auprc

def run_training(data_path, num_epochs=100):
    print(f"Loading data from {data_path}...")
    data = torch.load(data_path, weights_only=False)
    
    # Define the split for the target edge type
    transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        disjoint_train_ratio=0.3,
        neg_sampling_ratio=1.0,
        add_negative_train_samples=True,
        edge_types=[('compound', 'treats', 'disease')],
        rev_edge_types=[('disease', 'rev_treats', 'compound')]
    )
    
    # Add reverse edges if not present (required for some GNNs)
    # For now, let's assume we use the edges as provided in the build_graph script
    # and use rev_treats if needed.
    
    train_data, val_data, test_data = transform(data)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = HeteroGNN(hidden_channels=64, out_channels=64, num_layers=2, metadata=data.metadata()).to(device)
    predictor = LinkPredictor(64).to(device)
    
    optimizer = torch.optim.Adam(list(model.parameters()) + list(predictor.parameters()), lr=0.01)
    
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    
    best_val_auroc = 0
    for epoch in range(1, num_epochs + 1):
        loss = train(model, predictor, train_data, optimizer, 
                     train_data['compound', 'treats', 'disease'].edge_label_index,
                     train_data['compound', 'treats', 'disease'].edge_label)
        
        if epoch % 10 == 0:
            val_auroc, val_auprc = evaluate(model, predictor, val_data,
                                            val_data['compound', 'treats', 'disease'].edge_label_index,
                                            val_data['compound', 'treats', 'disease'].edge_label)
            print(f"Epoch: {epoch:03d}, Loss: {loss:.4f}, Val AUROC: {val_auroc:.4f}, Val AUPRC: {val_auprc:.4f}")
            
            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                torch.save({'model': model.state_dict(), 'predictor': predictor.state_dict()}, 'results/best_model.pt')
                print("Saved new best model.")

    # Final evaluation
    test_auroc, test_auprc = evaluate(model, predictor, test_data,
                                      test_data['compound', 'treats', 'disease'].edge_label_index,
                                      test_data['compound', 'treats', 'disease'].edge_label)
    print(f"Final Test AUROC: {test_auroc:.4f}, Test AUPRC: {test_auprc:.4f}")

if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    data_path = 'data/processed/hetero_data.pt'
    if os.path.exists(data_path):
        run_training(data_path)
    else:
        print(f"Error: {data_path} not found. Please run build_graph.py first.")
