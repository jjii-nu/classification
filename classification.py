import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import time
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. 설정 및 데이터 로드
# ==========================================
# 데이터 경로 (아까 확인한 경로 그대로)
DATA_DIR = './NEU-DET/train/images'
BATCH_SIZE = 32
IMG_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10  # 학습 횟수 (오래 걸리면 5로 줄이세요)

# 장치 설정 (GPU 있으면 쓰고, 없으면 CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 현재 사용 중인 장치: {device}")

# 이미지 전처리 (Tensor 변환 + 정규화)
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=1), # 산업용은 흑백이 국룰
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 데이터셋 불러오기 (ImageFolder가 알아서 폴더명을 라벨로 인식함)
try:
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
except Exception as e:
    print(f"❌ 에러: 데이터를 못 찾았습니다. 경로를 확인하세요: {DATA_DIR}")
    exit()

class_names = full_dataset.classes
print(f"📂 감지된 결함 클래스({len(class_names)}개): {class_names}")

# 학습용(80%) / 테스트용(20%) 나누기
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ 데이터 준비 완료! (학습: {len(train_dataset)}, 테스트: {len(test_dataset)})")

# ==========================================
# 2. CNN 모델 설계 (딥러닝의 핵심)
# ==========================================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        # 특징 추출기 (Convolution Layers)
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Layer 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        # 분류기 (Classifier)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 128),
            nn.ReLU(),
            nn.Dropout(0.5), # 과적합 방지
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(num_classes=len(class_names)).to(device)

# 손실 함수와 최적화 함수
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 3. 모델 학습 (Training)
# ==========================================
print(f"\n🔄 [딥러닝 학습 시작] 총 {EPOCHS}번 반복 학습합니다 (잠시만 기다리세요)...")
start_time = time.time()

loss_history = []

for epoch in range(EPOCHS):
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"   Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f}")

end_time = time.time()
print(f"✅ 학습 완료! (소요시간: {end_time - start_time:.2f}초)")

# ==========================================
# 4. 결과 평가 및 시각화
# ==========================================
print("\n🔄 정확도 검증 중...")
model.eval()
all_preds = []
all_labels = []
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = 100 * correct / total
print(f"\n📊 ----------------------------")
print(f"📊 최종 딥러닝 정확도: {accuracy:.2f}%")
print(f"📊 ----------------------------")

# 그래프 그리기 (Loss & Confusion Matrix)
plt.figure(figsize=(12, 5))

# 1. 학습 진행 상황 (Loss)
plt.subplot(1, 2, 1)
plt.plot(loss_history, label='Training Loss')
plt.title('Training Loss (Lower is Better)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# 2. 혼동 행렬
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
ax = plt.subplot(1, 2, 2)
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
plt.title(f'Confusion Matrix (Acc: {accuracy:.1f}%)')

plt.tight_layout()
plt.show()

# 예시 이미지 5장
plt.figure(figsize=(15, 4))
dataset_indices = list(range(len(test_dataset)))
np.random.shuffle(dataset_indices)
indices = dataset_indices[:5]

model.eval()
for i, idx in enumerate(indices):
    img_tensor, label = test_dataset[idx]
    img_input = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_input)
        _, pred = torch.max(output, 1)
    
    pred_label = class_names[pred.item()]
    true_label = class_names[label]
    
    # 이미지 복원 (시각화용)
    img_show = img_tensor.squeeze().numpy()
    
    plt.subplot(1, 5, i+1)
    plt.imshow(img_show, cmap='gray')
    color = 'green' if pred_label == true_label else 'red'
    plt.title(f"Pred: {pred_label}\nReal: {true_label}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.show()