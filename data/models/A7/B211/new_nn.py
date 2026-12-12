import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum', 'weight_decay'}

class AirInitBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int) -> None:
        super(AirInitBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = nn.functional.relu(self.bn1(self.conv1(x)))
        return out

class AirUnit(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super(AirUnit, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = nn.Sequential() if in_planes == planes and stride == 1 else nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = nn.functional.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        identity = self.downsample(identity)
        x += identity
        return nn.functional.relu(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.in_planes = in_shape[1]

        self.initial_block = AirInitBlock(self.in_planes, 64)
        self.layer1 = AirUnit(64, 192, stride=1)
        self.layer2 = AirUnit(192, 384, stride=2)
        self.layer3 = AirUnit(384, 256, stride=1)
        self.layer4 = AirUnit(256, 256, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, out_shape[0])

        self.train_setup(prm)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum, weight_decay=prm.get('weight_decay', 0.0))

    def learn(self, data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, targets in data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial_block(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
