import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def make_dataset(n=8192, dim=784, classes=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, dim, generator=g)
    y = torch.randint(0, classes, (n,), generator=g)
    return TensorDataset(X, y)

class MLP(nn.Module):
    def __init__(self, dim=784, hid=256, classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hid), nn.ReLU(), nn.Linear(hid, classes))
    def forward(self, x): return self.net(x)

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, "| torch", torch.__version__, "| cuda", torch.version.cuda)
    ds = make_dataset()
    dl = DataLoader(ds, batch_size=128, shuffle=True, num_workers=2, pin_memory=(dev.type=="cuda"))
    model = MLP().to(dev)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss = nn.CrossEntropyLoss()
    model.train()
    epochs = 3
    for ep in range(1, epochs+1):
        s = 0.0
        for X,y in dl:
            X, y = X.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(); out = model(X); l = loss(out, y); l.backward(); opt.step(); s += l.item()
        print(f"Epoch {ep}/{epochs}  Loss: {s/len(dl):.4f}")
    print("Done.")
if __name__ == "__main__": main()
