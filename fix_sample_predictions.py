import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Define CNN architecture (MUST MATCH the one used for training!)
class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomCNN, self).__init__()
        
        # Convolutional Block 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        
        # Convolutional Block 2
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)
        
        # Convolutional Block 3
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.25)
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dropout5 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, num_classes)
        
        # Activation
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Block 1
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Block 3
        x = self.relu(self.bn5(self.conv5(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = self.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout4(x)
        x = self.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout5(x)
        x = self.fc3(x)
        
        return x

# Load test data
print("Loading test dataset...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

testset = torchvision.datasets.CIFAR10(root='./cifar10_data', train=False, download=False, transform=transform)
testloader = DataLoader(testset, batch_size=20, shuffle=True, num_workers=0)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# Load trained model
print("Loading best model...")
model = CustomCNN(num_classes=10).to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model.eval()
print("Model loaded successfully!")

# Get a batch of images
print("Getting test images...")
dataiter = iter(testloader)
images, labels = next(dataiter)
images = images.to(device)

# Make predictions
print("Making predictions...")
with torch.no_grad():
    outputs = model(images)
    _, predictions = outputs.max(1)

# Function to unnormalize images
def imshow(img):
    img = img / 2 + 0.5  # Unnormalize
    npimg = img.cpu().numpy()
    return np.transpose(npimg, (1, 2, 0))

# Create visualization
print("Creating visualization...")
fig, axes = plt.subplots(4, 5, figsize=(15, 12))

correct_count = 0
for i in range(20):
    row = i // 5
    col = i % 5
    ax = axes[row, col]
    
    # Display image
    img = imshow(images[i])
    img = np.clip(img, 0, 1)
    ax.imshow(img)
    
    # Get labels
    pred_label = classes[predictions[i].cpu().item()]
    true_label = classes[labels[i].item()]
    
    # Check if correct
    is_correct = predictions[i].cpu().item() == labels[i].item()
    if is_correct:
        correct_count += 1
    
    # Set color
    color = 'green' if is_correct else 'red'
    
    # Add title
    ax.set_title(f'Pred: {pred_label}\nTrue: {true_label}', 
                 color=color, fontsize=10, fontweight='bold', pad=8)
    ax.axis('off')

# Add main title
plt.suptitle(f'Sample Predictions on CIFAR-10 Test Set\nAccuracy: {correct_count}/20 ({100*correct_count/20:.1f}%)', 
             fontsize=14, fontweight='bold', y=0.98)

plt.tight_layout()

# Save with high quality
print("Saving image...")
plt.savefig('sample_predictions.png', dpi=300, bbox_inches='tight', format='png')
plt.close()

print("\n" + "="*60)
print("✓ SUCCESS! Sample predictions saved as 'sample_predictions.png'")
print(f"✓ Batch accuracy: {correct_count}/20 ({100*correct_count/20:.1f}%)")
print("="*60)
print("\nYou can now open 'sample_predictions.png' with any image viewer!")