import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load your 4-lakh-row dataset
print("Loading data...")
df = pd.read_csv('alibaba_data.csv')

#1. Separate the safe and fail rows
df_safe = df[df['target'] == 0]
df_fail = df[df['target'] == 1]

# 2. Oversample the failures 
# This duplicates 'Fail' rows so the AI sees them 50% of the time
df_fail_oversampled = df_fail.sample(len(df_safe), replace=True)

# 3. Combine them back into a balanced dataset
df_balanced = pd.concat([df_safe, df_fail_oversampled])


X = df_balanced[['cpu_req', 'mem_req', 'inst_num']].values
y = df_balanced['target'].values

# 2. Scale and Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# 3. Create DataLoader (Shows Advanced Knowledge)
train_data = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train).view(-1, 1))
# Batch size of 64 makes training fast and stable
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# 4. Neural Network Architecture (MLP)
class ETLRiskNet(nn.Module):
    def __init__(self, input_dim):
        super(ETLRiskNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32), # Hidden Layer
            nn.ReLU(),
            nn.Linear(32, 1),         # Output Layer
            nn.Sigmoid()              # Probability
        )
    def forward(self, x): return self.net(x)

# 5. Training Loop
model = ETLRiskNet(X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = nn.BCELoss()

print("--- Training on 398,280 Rows ---")
for epoch in range(1, 16): 
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(batch_X), batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch} | Average Loss: {total_loss/len(train_loader):.4f}")

# 6. Save results for the Demo
torch.save(model.state_dict(), 'model.pth')
joblib.dump(scaler, 'scaler.joblib')
print("Model and Scaler successfully saved!")

# --- ADD THIS TO THE BOTTOM OF train.py ---
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

model.eval()
with torch.no_grad():
    # Convert test data to tensors
    X_test_tensor = torch.FloatTensor(scaler.transform(X_test))
    # Get predictions
    y_pred_prob = model(X_test_tensor)
    y_pred = (y_pred_prob > 0.1).float().numpy()

# Create the Matrix
cm = confusion_matrix(y_test, y_pred)

# Save the matrix as an image for your demo
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
            xticklabels=['Safe', 'Fail'], yticklabels=['Safe', 'Fail'])
plt.title('Alibaba Task Confusion Matrix')
plt.xlabel('AI Prediction')
plt.ylabel('Real Outcome')
plt.savefig('confusion_matrix.png') # This creates the file for Streamlit
print("Confusion Matrix saved as image!")