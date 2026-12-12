import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr','momentum', 'weight_decay'}

class ConvBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, drop_block: bool = False) -> None:
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_planes, planes, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(planes)
        self.drop = nn.Dropout2d(p=0.2) if drop_block else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.drop(x)
        return x

class ResidualUnit(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1, drop_block: bool = False) -> None:
        super(ResidualUnit, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.drop = nn.Dropout2d(p=0.2) if drop_block else nn.Identity()

        self.shortcut = nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride) if stride!= 1 or in_planes!= planes else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.drop(out)

        identity = self.shortcut(identity)
        out += identity
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.features = []
        self.in_planes = 64


        self.features.append(ConvBlock(in_planes=in_shape[1], planes=64))


        self.features.append(ResidualUnit(64, 192, stride=2, drop_block=True))
        self.features.append(ResidualUnit(192, 192, drop_block=True))


        self.features = nn.Sequential(*self.features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(192, out_shape[0])

        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'], weight_decay=prm['weight_decay'])

    def learn(self, data):
        self.train()
        for inputs, targets in data:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
