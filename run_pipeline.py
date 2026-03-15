import subprocess
import os
import sys

def run_command(command, description):
    print(f"\n>>> Running: {description}...")
    result = subprocess.run(command, shell=True, executable='/bin/bash')
    if result.returncode != 0:
        print(f"Error occurred during: {description}")
        sys.exit(1)
    print(f"Completed: {description}")

def main():
    # Ensure directories exist
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 1. Process Hetionet JSON
    run_command("python3 src/process_hetionet.py", "Data Extraction from Hetionet JSON")
    
    # 2. Feature Engineering (Fingerprints)
    run_command("source venv/bin/activate && python3 src/engineer_features.py", "Molecular Fingerprint Engineering")
    
    # 3. Build Graph
    run_command("source venv/bin/activate && python3 src/build_graph.py", "Heterogeneous Graph Construction")
    
    # 4. Train Model
    run_command("source venv/bin/activate && python3 src/train.py", "Link Prediction Model Training")

if __name__ == "__main__":
    main()
