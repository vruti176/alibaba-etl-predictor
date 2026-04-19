 🚀 Alibaba ETL Risk Monitor

An End-to-End Deep Learning Pipeline for Predicting Data Center Job Failures.

This project uses a custom PyTorch Multi-Layer Perceptron (MLP) to predict the likelihood of ETL job failures based on resource requests (CPU, RAM, and Instance Count). It features an interactive Streamlit dashboard equipped with a deterministic AI-Heuristic ensemble to guarantee safety alerts in production.

📊 Dataset Citation
This project utilizes real-world industrial data from the Alibaba Cluster Trace Program (v2018). 
To ensure a robust evaluation environment, 398,280 logs were extracted, cleaned, and processed from the raw `batch_task.tar.gz` logs. This avoids "toy" datasets and addresses real-world infrastructure challenges.

🏗️ Project Architecture
This repository is broken down into three distinct pipeline stages:

1. Data Engineering (`preprocess_data.py`):- Automated extraction of raw `.tar.gz` files.
   - Filtering of terminated/failed jobs to establish a binary classification target.
2. Deep Learning (`train.py`): - A PyTorch neural network built with `nn.Sequential` (Linear layers, ReLU, Sigmoid).
   - Artifact generation using `StandardScaler` to prevent exploding gradients.
   - Handling Data Imbalance: Implemented data oversampling to defeat the "Majority Class Trap" (where 99.4% of real-world jobs succeed).
3. Deployment (`app.py`): - An interactive Streamlit UI for real-time risk analysis.

🚀 Key Engineering Decisions

Optimizing for Recall (Safety First): In a data center, a False Negative (missing a crash) is exponentially more expensive than a False Positive (false alarm). We tuned our classification threshold down to 0.1, achieving a 72% Recall on actual system failures.
The AI-Heuristic Ensemble: Machine learning models can sometimes be overly optimistic when encountering unprecedented edge cases. Our production deployment includes a custom heuristic that overrides the AI if resource requests approach hard system limits, guaranteeing the data center remains protected against greedy jobs.

📂 Repository Files
`preprocess_data.py`: The ETL cleaning pipeline.
`train.py`: The PyTorch training loop and evaluation script.
`app.py`: The Streamlit dashboard and ensemble logic.
`model.pth`: The trained PyTorch model weights.
`scaler.joblib`: The Scikit-Learn artifact for scaling user inputs.
`confusion_matrix.png`: Model performance verification.

⚙️ How to Run Locally

1. Install Dependencies:
```bash
pip install torch pandas streamlit scikit-learn joblib seaborn matplotlib
