import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(28*28, 256), nn.Linear(256, 10)
    def forward(self, x):
        x = x.view(-1, 28*28)
        return self.fc2(torch.relu(self.fc1(x)))

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, "| torch", torch.__version__, "| cuda", torch.version.cuda)
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST("./data", train=True, download=True, transform=tfm)
    dl = DataLoader(train, batch_size=128, shuffle=True, num_workers=2, pin_memory=(dev.type=="cuda"))
    model = Net().to(dev)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss = nn.CrossEntropyLoss()
    model.train()
    for ep in range(1, 3+1):
        s=0.0
        for X,y in dl:
            X, y = X.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(); out = model(X); l = loss(out, y); l.backward(); opt.step(); s += l.item()
        print(f"Epoch {ep}/3  Loss: {s/len(dl):.4f}")
    print("Done.")
if __name__ == "__main__": main()
