import torch
from torch_geometric.loader import DataLoader
from data_loader import load_tox_dataset
from dataset import MoleculeDataset
from model import GCN
from trainer import train_epoch, eval_epoch, predict

# ===========================
# 0️⃣ Device
# ===========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===========================
# 1️⃣ Load data
# ===========================
train_df, valid_df, test_df = load_tox_dataset("hERG")

train_dataset = MoleculeDataset(train_df)
valid_dataset = MoleculeDataset(valid_df)
test_dataset  = MoleculeDataset(test_df)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

print("DataLoader آماده است ✅")

# ===========================
# 2️⃣ Model
# ===========================
model = GCN(in_dim=5).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.BCEWithLogitsLoss()

# ===========================
# 3️⃣ Training
# ===========================
for epoch in range(1, 31):
    loss = train_epoch(model, train_loader, optimizer, criterion, device)
    val_auc = eval_epoch(model, valid_loader, device)
    print(f"Epoch {epoch:02d} | Loss: {loss:.4f} | Val ROC-AUC: {val_auc:.4f}")

# ===========================
# 4️⃣ Prediction
# ===========================
test_probs = predict(model, test_loader, device)
test_df["risk_prob"] = test_probs
print(test_df.head())
