import torch
from sklearn.metrics import roc_auc_score

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    ys, preds = [], []
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        ys.append(data.y.view(-1).cpu())
        preds.append(out.cpu())
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(preds).numpy()
    return roc_auc_score(y_true, y_pred)

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_probs = []
    for data in loader:
        data = data.to(device)
        logits = model(data.x, data.edge_index, data.batch)
        probs = torch.sigmoid(logits)
        all_probs.extend(probs.cpu().numpy())
    return all_probs
