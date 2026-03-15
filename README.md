# Drug Repurposing with Graph Neural Networks

This project implements a **Heterogeneous Graph Neural Network (GNN)** pipeline to predict novel drug-disease associations (drug repurposing). The system integrates data from **Hetionet**, utilizes **RDKit** for molecular feature engineering, and leverages **PyTorch Geometric** for deep learning on graphs.

## 🚀 Key Features
- **Heterogeneous Graph Construction**: Combines compounds, genes, and diseases with multiple relationship types (`treats`, `binds`, `associates`, `interacts`).
- **Feature Engineering**: Uses **2048-bit Morgan Fingerprints** to represent pharmaceutical compounds.
- **Deep Learning Model**: Implements a `HeteroGNN` using GraphSAGE layers and a dedicated `LinkPredictor` head.
- **Robust Evaluation**: Performance measured using AUROC and AUPRC (currently achieving **0.85 AUROC**).
- **Candidate Generation**: Automated script to prioritize high-probability novel indications for existing drugs.

## 📁 Project Structure
- `data/`: Raw and processed datasets (Hetionet JSON, CSV nodes/edges).
- `src/`:
  - `process_hetionet.py`: Extracts structured data from Hetionet.
  - `engineer_features.py`: Generates molecular fingerprints using RDKit.
  - `build_graph.py`: Constructs the `HeteroData` object with reverse edges.
  - `model.py`: Defines the `HeteroGNN` and `LinkPredictor` architectures.
  - `train.py`: Handles model training, validation, and checkpointing.
  - `predict.py`: Generates repurposing candidates from the trained model.
- `results/`: Contains the best model checkpoints and the list of prioritized candidates.
- `run_pipeline.py`: Orchestration script to run the entire project from end-to-end.

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/psMDHamdan/Drug-Repurposing-with-Graph-Neural-Networks.git
   cd Drug-Repurposing-with-Graph-Neural-Networks
   ```

2. **Set up the environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the pipeline**:
   ```bash
   python3 run_pipeline.py
   ```

## 📊 Results Summary
The model was trained on a graph containing:
- **1,552** Compounds
- **137** Diseases
- **20,945** Genes
- **300k+** Total Edges

**Validation Metrics**:
- **AUROC**: 0.85
- **AUPRC**: 0.84

Top candidates identified include novel potential uses for **Olsalazine** and **Thiotepa** in conditions like Hepatitis B, Asthma, and various oncology contexts.

## 🧪 Dependencies
- PyTorch
- PyTorch Geometric
- RDKit
- Pandas / NumPy
- Scikit-learn
- TQDM

## 📜 License
This project is licensed under the MIT License.
