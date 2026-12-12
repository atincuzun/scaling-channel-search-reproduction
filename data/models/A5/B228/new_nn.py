import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum', 'weight_decay', 'erasure_ratio'}

class AirInitBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)

class AirUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if stride!= 1 or in_channels!= out_channels else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.downsample(x)
        x = self.layers(x)
        return self.relu(x + residual)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.lr = prm['lr']
        self.momentum = prm['momentum']
        self.weight_decay = prm['weight_decay']
        self.erasure_ratio = prm['erasure_ratio']

        channels = [64, 192, 384, 256]
        init_block_channels = 64

        self.features = nn.Sequential(
            AirInitBlock(self.in_channels, init_block_channels),
            AirUnit(init_block_channels, channels[0], stride=1),
            AirUnit(channels[0], channels[1], stride=2),
            AirUnit(channels[1], channels[2], stride=2),
            AirUnit(channels[2], channels[3], stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay)

    def learn(self, data):
        self.train()
        for inputs, labels in data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            self.optimizer.zero_grad()
            loss.backward()
            with torch.no_grad():
                for n, p in self.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        norm = torch.norm(p.data)
                        if norm > self.erasure_ratio:
                            p.data = p.data - p.grad.data / norm * self.erasure_ratio
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
