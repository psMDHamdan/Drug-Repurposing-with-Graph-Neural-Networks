import torch
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, Linear

class HeteroGNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, num_layers, metadata):
        super().__init__()
        
        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                edge_type: SAGEConv((-1, -1), hidden_channels)
                for edge_type in metadata[1]
            })
            self.convs.append(conv)
            
        self.lin = Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        return x_dict

class LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.lin = torch.nn.Linear(2 * in_channels, 1)

    def forward(self, x_compound, x_disease, edge_label_index):
        # Concatenate features of source and target nodes
        x_source = x_compound[edge_label_index[0]]
        x_target = x_disease[edge_label_index[1]]
        x = torch.cat([x_source, x_target], dim=-1)
        return self.lin(x).view(-1)

def train(model, predictor, data, optimizer, edge_label_index, edge_label):
    model.train()
    predictor.train()
    optimizer.zero_grad()
    
    h_dict = model(data.x_dict, data.edge_index_dict)
    
    # Predict for the target edge type (compound, treats, disease)
    preds = predictor(h_dict['compound'], h_dict['disease'], edge_label_index)
    loss = F.binary_cross_entropy_with_logits(preds, edge_label)
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

# Example instantiation (will be used in training script)
# model = HeteroGNN(hidden_channels=64, out_channels=64, num_layers=2, metadata=data.metadata())
# predictor = LinkPredictor(64)
