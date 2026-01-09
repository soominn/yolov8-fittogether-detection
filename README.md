# 📌 YOLOv8 기반 FitTogether 객체 탐지 과제

> **Object Detection Practice with YOLOv8**  
> FitTogether Dataset 활용

---

## 1️⃣ 과제 개요

본 과제는 **FitTogether 데이터셋**을 활용하여  
**YOLOv8(Object Detection)** 모델을 직접 학습하고,  
학습된 모델을 통해 **운동 영상에서 선수(players), 공(ball), 기타 객체(others)를 탐지**하는 것을 목표로 합니다.

- 객체 탐지(Object Detection) 데이터셋 구조 이해
- YOLOv8 학습 및 추론(predict) 실습
- Google Colab 환경에서 실습 후 GitHub로 정리

---

## 2️⃣ 과제 목표

- YOLO 형식의 객체 탐지 데이터셋 구조 이해
- YOLOv8을 활용한 Object Detection 모델 학습
- 학습된 모델을 이용한 이미지 객체 탐지 수행
- Colab 환경 실습 내용을 GitHub로 정리 및 공유

---

## 3️⃣ 개발 환경

- **Platform**: Google Colab
- **Language**: Python
- **Model**: YOLOv8 (Ultralytics)
- **GPU**: Colab GPU (A100)
- **Dataset**: FitTogether

---

## 4️⃣ 데이터셋 준비

### 📥 FitTogether 데이터셋

데이터셋은 JSON 형식의 어노테이션 파일과 이미지 파일로 구성되어 있습니다.

### 📁 YOLO 학습용 데이터 구조

```text
fittogether/
 ├── train/
 │   ├── images/
 │   └── labels/
 ├── valid/
 │   ├── images/
 │   └── labels/
 ├── test/
 │   ├── images/
 │   └── labels/
 └── fittogether.yaml
```

### 데이터 분리 및 변환 과정

1. **Train/Val/Test 분리** (비율: 80:10:10)

   - 랜덤 셔플 후 분리
   - JSON 어노테이션 파일을 기준으로 이미지와 함께 분리

2. **JSON → YOLO 형식 변환**
   - JSON 어노테이션의 bounding box 정보를 YOLO 형식 `.txt` 파일로 변환
   - 좌표 정규화: `(x_center, y_center, width, height)` 형식으로 변환 (0~1 범위)
   - 클래스 매핑:
     - `players` → 0
     - `ball` → 1
     - `others` → 2

---

## 5️⃣ fittogether.yaml 예시

```yaml
names:
  - players
  - ball
  - others
nc: 3
test: "/content/drive/MyDrive/.../fittogether/test"
train: "/content/drive/MyDrive/.../fittogether/train"
val: "/content/drive/MyDrive/.../fittogether/valid"
```

- **클래스 수 (nc)**: 3개
- **클래스 이름 (names)**: players, ball, others
- **데이터셋 경로**: train, val, test 경로 지정

---

## 6️⃣ YOLOv8 모델 학습

### 모델 비교 실험

두 가지 모델을 비교하여 최적의 성능을 가진 모델을 선택했습니다.

#### YOLOv8s

- 사전 학습 모델: `yolov8s.pt`
- 이미지 크기: `416`
- Epochs: `40`
- Batch size: `-1` (자동)
- Workers: `12`
- AMP: `False`

#### YOLOv8n

- 사전 학습 모델: `yolov8n.pt`
- 이미지 크기: `320`
- Epochs: `30`
- Batch size: `128`
- Workers: `8`
- AMP: `True`

### 학습 코드 예시

```python
from ultralytics import YOLO

# YOLOv8s 모델 학습
model_s = YOLO('yolov8s.pt')

result_s = model_s.train(
    data='fittogether.yaml',
    epochs=40,
    batch=-1,
    imgsz=416,
    device=0,
    workers=12,
    amp=False,
    patience=5,
    name='fittogether_s'
)

# YOLOv8n 모델 학습
model_n = YOLO('yolov8n.pt')

result_n = model_n.train(
    data='fittogether.yaml',
    epochs=30,
    batch=128,
    imgsz=320,
    device=0,
    workers=8,
    amp=True,
    patience=10,
    name='fittogether_n'
)
```

---

## 7️⃣ 모델 검증 (Validation)

```python
# 학습된 모델 로드
model_s = YOLO('runs/detect/fittogether_s3/weights/best.pt')
model_n = YOLO('runs/detect/fittogether_n/weights/best.pt')

# 검증 수행
metrics_s = model_s.val(split='val')
metrics_n = model_n.val(split='val')

# 성능 비교
map50_s = metrics_s.box.map50
map_s = metrics_s.box.map
map50_n = metrics_n.box.map50
map_n = metrics_n.box.map
```

### 검증 결과

- **전체 성능**: mAP50: **0.6034**, mAP50-95: **0.3620** (YOLOv8s 선택)
- **클래스별 성능** (검증 데이터: 1115개 이미지, 20543개 인스턴스):
  - players: mAP50 0.908, mAP50-95 0.573
  - ball: mAP50 0.0556, mAP50-95 0.0176
  - others: mAP50 0.846, mAP50-95 0.496
- 학습 과정에서 loss 감소 및 mAP 지표 확인
- 선수(players)와 기타 객체(others)는 안정적으로 탐지됨
- 공(ball)의 낮은 성능은 이미지 사이즈를 416으로 줄이면서 작은 객체인 공의 정보가 손실되어 탐지가 어려웠을 가능성이 있음

---

## 8️⃣ 객체 탐지 테스트 (Predict)

```python
# 학습된 모델 로드
model = YOLO("runs/detect/fittogether_s3/weights/best.pt")

# 객체 탐지 수행
results = model.predict(
    source="/content/test/images",
    imgsz=416,
    conf=0.25,
    device=0,
    save=True,
    save_txt=True,
    save_conf=True
)
```

- 탐지 결과 이미지 및 YOLO 형식 `.txt` 파일 저장
- 테스트 이미지 6개에 대해 탐지 수행 완료

---

## 9️⃣ 탐지 결과 예시

### ✅ FitTogether 객체 탐지 결과

![detection_results](./results/image1.png)

- 경기장 피치 위의 선수들(players)을 정확히 탐지
- 경기장 주변의 기타 인원(others) 탐지 성공
- 다양한 각도와 시점에서 안정적으로 작동

---

## 🔍 결과 분석 및 느낀 점

### 성능 요약

- **전체 mAP50**: 0.6034 (보통 성능)
- **선수(players)**: 가장 높은 성능 (mAP50: 0.908) - 탐지 결과에서도 우수하게 작동
- **기타 객체(others)**: 안정적인 탐지 (mAP50: 0.846) - 경기장 주변 인원 탐지에 성공
- **공(ball)**: 낮은 성능 (mAP50: 0.0556) - 실제 탐지 결과에서도 공이 탐지되지 않음
  - 이미지 사이즈를 416으로 줄이면서 작은 객체인 공의 정보가 손실되어 탐지가 어려웠을 것으로 추정됨

### 주요 인사이트

- YOLOv8s가 YOLOv8n보다 더 높은 성능을 보임
- 선수 탐지가 가장 안정적이며 높은 정확도를 보임 - 실제 결과에서도 다양한 각도와 거리에서 선수들을 잘 탐지
- 공은 작은 크기와 빠른 움직임으로 인해 탐지가 어려움 - 실제 이미지에서도 공이 탐지되지 않음
- **공 탐지 실패의 주요 원인**: 이미지 사이즈를 416으로 줄이면서 작은 객체인 공의 픽셀 정보가 크게 손실되어 탐지가 어려웠을 것으로 판단됨
- 기타 객체(others)는 경기장 주변의 코치, 스태프 등을 잘 탐지함
- 다양한 경기장 시점(전경, 측면, 상단)에서도 안정적으로 작동
- 데이터셋의 클래스 불균형이 성능에 영향을 미칠 수 있음

### 📈 향후 개선 방향

- **Epoch 증가 및 하이퍼파라미터 튜닝**: 학습 시간을 늘려 성능 향상
- **공(ball) 탐지 개선**:
  - 이미지 크기 증가 (imgsz=640 이상으로 확대) - 현재 416으로 줄인 이미지 사이즈로 인해 작은 객체인 공의 정보가 손실됨
  - 데이터 증강(Data Augmentation) 강화
  - 공 탐지 전용 학습 데이터 추가
  - 작은 객체 탐지를 위한 FPN(Feature Pyramid Network) 구조 개선
- **Class imbalance 개선**: 언더샘플링/오버샘플링 적용
- **더 큰 모델 실험**: `yolov8m`, `yolov8l` 모델 시도
- **Ensemble 방법**: 여러 모델의 결과 결합
- **다양한 조명 조건 및 각도에 대한 강건성 향상**

---

## 📌 정리

✔ YOLOv8 기반 객체 탐지 전체 파이프라인 실습 완료  
✔ 데이터 준비 → 학습 → 검증 → 예측 과정 이해  
✔ Colab 실습 내용을 GitHub 프로젝트로 정리

---
