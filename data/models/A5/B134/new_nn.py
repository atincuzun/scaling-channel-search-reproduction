import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum', 'weight_decay'}

class AirInitBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True) )

    def forward(self, x):
        return self.layers(x)

class AirUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels) )
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels) )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.downsample(x)
        x = self.layers(x)
        return self.relu(x + residual)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.device = device
        self.channels = [64, 1024, 4096, 256, 256]
        self.features = nn.Sequential(
            AirInitBlock(in_shape[1], self.channels[0]),
            AirUnit(self.channels[0], self.channels[1], stride=1),
            AirUnit(self.channels[1], self.channels[2], stride=2),
            AirUnit(self.channels[2], self.channels[3], stride=2),
            AirUnit(self.channels[3], self.channels[4], stride=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.channels[4], 4096)
        self.classifier_2 = nn.Linear(4096, 4096)
        self.classifier_3 = nn.Linear(4096, out_shape[0])

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'], weight_decay=prm.get('weight_decay', 0.0))

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.classifier_2(x)
        x = self.classifier_3(x)
        return x

    def learn(self, data):
        self.train()
        for (inputs, labels) in data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
