import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum', 'exp_ratio'}

class ChannelConfig:
    exp_ratio = 1
    kernel_sizes = [3, 3, 3, 3]
    strides = [1, 2, 2, 1]

    channels = [64, 512, 1024, 512]

def get_expanded_channels(exp_ratio):
    return [64 * exp_ratio, 512 * exp_ratio, 1024 * exp_ratio, 512 * exp_ratio]

class AirInitBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class AirUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels!= out_channels or stride!= 1 else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        x = self.layers(x)
        return self.relu(x + residual)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        exp_ratio = prm['exp_ratio']
        channels = get_expanded_channels(exp_ratio)

        self.features = nn.Sequential(
            AirInitBlock(in_shape[1], channels[0]),
            AirUnit(channels[0], channels[1], stride=1),
            AirUnit(channels[1], channels[2], stride=2),
            AirUnit(channels[2], channels[3], stride=2),
            AirUnit(channels[3], channels[3], stride=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[-1], out_shape[0])

        self.train_setup(prm)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def learn(self, data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
