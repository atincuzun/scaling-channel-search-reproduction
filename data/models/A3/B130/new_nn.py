import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum'}

class AirInitBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super(AirInitBlock, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)

class AirUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super(AirUnit, self).__init__()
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
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        x = self.layers(x)
        return self.relu(x + identity)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.in_channels = in_shape[1]

        class ChannelConfig:
            exp_ratio = 4
            kernel_sizes = [3, 3, 3, 3]
            strides = [1, 2, 2, 1]


        def compute_out_channels(in_c, stride):
            if stride == 1:
                return in_c * ChannelConfig.exp_ratio
            else:
                return in_c * ChannelConfig.exp_ratio


        channels = []
        current_c = self.in_channels
        for i in range(len(ChannelConfig.strides)):
            stride = ChannelConfig.strides[i]
            if i == 0:
                out_c = compute_out_channels(current_c, stride)
            else:
                out_c = compute_out_channels(current_c, stride)
            channels.append(out_c)
            current_c = out_c


        if len(channels) < 1:
            channels.insert(0, 64)
        else:
            channels[0] = 64


        self.features = nn.Sequential(
            AirInitBlock(self.in_channels, channels[0]),
            AirUnit(channels[0], channels[1], stride=1 if ChannelConfig.strides[1] == 1 else ChannelConfig.strides[1]),
            AirUnit(channels[1], channels[2], ChannelConfig.strides[2]),
            AirUnit(channels[2], channels[3], ChannelConfig.strides[3])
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
