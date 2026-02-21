import torch 
import torch.nn as nn 
import torchvision.transforms as transforms
import torchvision.datasets as datasets 
import torch.utils as utils 
import torch.optim as optim 


transform_train = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224), 
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406),
                                (0.229, 0.224, 0.225)) 

])

# transform_test = transforms.Compose([
#     transforms.Resize(224),
#     transforms.ToTensor(),
#     transforms.Normalize((0.485, 0.456, 0.406),
#                         (0.229, 0.224, 0.225)) 

# ])
#data preprocessing and download 
full_dataset = datasets.Caltech101(root="./data_50",download = True ,transform=transform_train  )

train_size = int( 0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size    

train_set , test_set = utils.data.random_split(full_dataset, [train_size, test_size])

trainloader = utils.data.DataLoader(train_set, batch_size= 32, shuffle= True , num_workers=0)
testloader = utils.data.DataLoader(test_set, batch_size= 16, shuffle= True , num_workers=0)




#basic block design 
class BasicBlock(nn.Module): 
    def __init__(self,in_channels , out_channels , stride = 1): 
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels = in_channels , out_channels =out_channels,kernel_size = 1 , stride = stride  ,  bias= False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu= nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels , kernel_size=3 , stride=1 , padding=1, bias= False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels *4  , kernel_size=1 , stride=1 , bias= False)
        self.bn3 = nn.BatchNorm2d(out_channels*4)

        self.shortcut = nn.Sequential()
        
             
             
        if (stride != 1 or in_channels != out_channels * 4 ) : 
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels= in_channels , out_channels=out_channels *4, kernel_size= 1, bias=False , stride=stride ),
                                            nn.BatchNorm2d(out_channels*4))
            
    def forward(self, x): 
            out = self.conv1(x)
            out = self.bn1(out) 
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu(out)
            out = self.conv3(out)
            out = self.bn3(out)
            out = out + self.shortcut(x)
            out = self.relu(out)

            return out 


#Resnet 50 class the resnet architecture design
class Resnet50(nn.Module): 
    def __init__(self, num_classes = 101): 
        super(Resnet50, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(in_channels= 3, out_channels=64 , kernel_size=7 , stride=2 , padding= 3,bias= False )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=3 , stride=2,padding = 1)

        self.layer1 = self._make_layers(BasicBlock ,64  ,3 ,1)
        self.layer2 = self._make_layers(BasicBlock ,128 ,4 ,2)
        self.layer3 = self._make_layers(BasicBlock ,256 ,6 ,2)
        self.layer4 = self._make_layers(BasicBlock ,512 ,3 ,2)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(2048 , num_classes)


    def _make_layers(self , block,output_channels, num_blocks , stride): 
            strides = [1] * ( num_blocks -1 )
           
            layers = []
            layers.append(block(self.in_channels,output_channels, stride)  )
            self.in_channels = output_channels * 4 

            for stride in strides: 
                 layers.append(block(self.in_channels , output_channels, stride) )

            return nn.Sequential(*layers)
    def forward(self, x): 
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out) 

        out = self.avgpool(out)
        out = out.view(out.size(0), -1 )
        out = self.fc(out)

        return out 


#model selection 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Resnet50().to(device)
print(model)


#train section 
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01 , momentum = 0.9 ,weight_decay = 5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-6)


num_epochs = 40
train_losses, train_acc_list, test_acc_list = [], [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    for batch_idx,(inputs, labels) in enumerate(trainloader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if batch_idx % 50 == 0:
            print(f'Epoch {epoch+1}, Batch {batch_idx}/{len(trainloader)}, Loss: {loss.item():.4f}')
        
    
    train_loss = running_loss / len(trainloader.dataset)
    train_acc = 100. * correct / total
    train_losses.append(train_loss)
    train_acc_list.append(train_acc)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    test_acc = 100. * correct / total
    test_acc_list.append(test_acc)
    
    scheduler.step()
    print(f'Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%')
#test_section or validation 

torch.save(model.state_dict(), "resnet50_simple_cosine.pth")
