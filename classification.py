import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import time

# -----------------------------------------------------------
# 1. 데이터 로드 및 전처리
# -----------------------------------------------------------
# ★ 수정된 부분: 경로가 images 폴더를 가리키게 설정
TRAIN_DIR = './NEU-DET/train/images' 
IMG_SIZE = 64 

print("🔄 [1/4] 데이터 로딩 및 전처리 시작...")

def load_data_from_folders(base_dir):
    images = []
    labels = []
    class_names = []
    
    # 1. images 폴더 안에 있는 폴더들(crazing, inclusion...)을 찾음
    if not os.path.exists(base_dir):
        print(f"❌ 에러: '{base_dir}' 폴더가 없습니다. 경로를 확인해주세요.")
        return [], [], []
        
    # 폴더 이름순으로 정렬 (crazing, inclusion ...)
    class_names = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    
    print(f"📂 감지된 결함 클래스({len(class_names)}개): {class_names}")

    # 2. 각 폴더 안으로 들어가서 이미지 읽기
    total_count = 0
    for label_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(base_dir, class_name)
        
        # 폴더 내 파일 리스트
        files = os.listdir(class_dir)
        
        for f in files:
            # 이미지 파일인 경우에만 읽기
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                try:
                    img_path = os.path.join(class_dir, f)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # 흑백
                    
                    if img is not None:
                        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        images.append(img.flatten())
                        labels.append(label_idx)
                        total_count += 1
                except Exception:
                    pass
        print(f"   - {class_name}: 로딩 완료")

    print(f"✅ 총 {total_count}장의 이미지를 읽었습니다.")
    return np.array(images), np.array(labels), class_names

X, y, classes = load_data_from_folders(TRAIN_DIR)

if len(X) == 0:
    print("❌ 이미지를 하나도 못 읽었습니다. 폴더 구조를 다시 확인해주세요.")
    exit()

# 정규화
X = X / 255.0

# 학습/테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✅ 데이터 준비 완료! (학습: {len(X_train)}, 테스트: {len(X_test)})")

# -----------------------------------------------------------
# 2. 모델 학습 (Random Forest)
# -----------------------------------------------------------
print("\n🔄 [2/4] AI 모델 학습 시작 (Random Forest)...")
start = time.time()

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

end = time.time()
print(f"✅ 학습 완료! (소요시간: {end - start:.2f}초)")

# -----------------------------------------------------------
# 3. 결과 평가
# -----------------------------------------------------------
print("\n🔄 [3/4] 정확도 검증 중...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n📊 ----------------------------")
print(f"📊 최종 모델 정확도: {acc*100:.2f}%")
print(f"📊 ----------------------------")

# -----------------------------------------------------------
# 4. 시각화 (PPT용)
# -----------------------------------------------------------
print("\n🔄 [4/4] 결과 그래프 생성 중...")

# 혼동 행렬
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

plt.figure(figsize=(10, 8))
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title(f"Steel Defect Classification (Acc: {acc*100:.1f}%)")

# 예시 이미지 5장 보여주기
plt.figure(figsize=(15, 4))
indices = np.random.choice(len(X_test), 5, replace=False)

for i, idx in enumerate(indices):
    plt.subplot(1, 5, i+1)
    img_show = X_test[idx].reshape(IMG_SIZE, IMG_SIZE)
    pred_label = classes[y_pred[idx]]
    true_label = classes[y_test[idx]]
    
    plt.imshow(img_show, cmap='gray')
    color = 'green' if pred_label == true_label else 'red'
    plt.title(f"Pred: {pred_label}\nReal: {true_label}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.show()