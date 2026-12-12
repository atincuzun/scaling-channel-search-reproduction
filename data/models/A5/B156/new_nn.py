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
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)

class AirUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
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
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.weight_decay = prm['weight_decay']

        channels = [64, 128, 256, 512]

        self.features = nn.Sequential(
            AirInitBlock(self.in_channels, channels[0]),
            AirUnit(channels[0], channels[1], stride=1),
            AirUnit(channels[1], channels[2], stride=2),
            AirUnit(channels[2], channels[3], stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[-1], self.num_classes)

        self.train_setup(prm)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum, weight_decay=self.weight_decay)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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


    def validation_step(self, val_data):
        self.eval()
        with torch.no_grad():
            outputs = self(val_data[0].to(self.device))
            targets = val_data[1].to(self.device)
            loss = self.criterion(outputs, targets)
            return loss.item()

    def get_parameters_for_finetuning(self):
        return self.parameters()

    def get_trainable_parameters(self):
        return filter(lambda p: p.requires_grad, self.parameters())

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.state_dict().update(torch.load(path))
        self.to(self.device)
