import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum'}

class InitBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ResidualUnit(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride),
            nn.BatchNorm2d(out_c)
        ) if stride!= 1 or in_c!= out_c else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        x = self.network(x)
        return self.relu(x + identity)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.device = device
        self.in_c = in_shape[1]

        class ChannelConfig:
            EXP_RATIO = 1.1732276842118698
            KERNEL_SIZES = [(6, 6), (3, 3), (3, 3), (3, 3)]
            STRIDES = [(2, 2), (2, 2), (2, 2), (1, 1)]

        c0 = int(ChannelConfig.EXP_RATIO * self.in_c)
        c1 = int(ChannelConfig.EXP_RATIO * c0)
        c2 = int(ChannelConfig.EXP_RATIO * c1)
        c3 = int(ChannelConfig.EXP_RATIO * c2)

        self.features = nn.Sequential(
            InitBlock(self.in_c, c0),
            ResidualUnit(c0, c1, stride=(2, 2)),
            ResidualUnit(c1, c2, stride=(2, 2)),
            ResidualUnit(c2, c3, stride=(2, 2)),
            ResidualUnit(c3, c3, stride=(1, 1))
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(c3, out_shape[0])

        self.train_setup(prm)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum, nesterov=True)

    def learn(self, data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
