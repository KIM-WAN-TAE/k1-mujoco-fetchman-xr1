# XR-1 · K1 양손 파지와 배치

K1 장면에서 파지를 시작하는 한 프레임을 넣고, 향후 30개 시점에 대한 양팔 관절 10개의 목표값을 JSON으로 받습니다. 입력 예시는 [머리 카메라](head.png)와 [23개 관절 위치](joints.json)입니다. 출력은 기록된 관측에 대한 오프라인 예측입니다.

## 1. 별도 환경 설정

`examples/k1_fetchman_xr1` 폴더에서 시작합니다. Ubuntu, Python 3.12와 CUDA 환경 기준입니다. FetchMan 환경을 사용 중이면 먼저 `deactivate`를 실행하세요.

```bash
python3.12 -m venv .venv-xr1
source .venv-xr1/bin/activate
bash get_weights.sh xr1
bash xr1/setup.sh
source xr1/env.sh
python -m pip install -U pip setuptools wheel
python -m pip install -r xr1/requirements.txt
python xr1/download_base.py
python xr1/verify.py --base external/base/model_states.pt
```

[공식 XR-1 코드](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1)는 setup.sh가 지정한 커밋에 고정합니다. [K1 패치](k1.patch)는 입력과 출력 크기를 설정할 수 있게 하고 PyTorch SDPA를 사용합니다. [공식 5B 체크포인트](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B)는 config.json에 기록된 리비전에서 약 10GB를 받습니다. 처음 실행할 때 Qwen3-VL-4B-Instruct의 구성과 토크나이저도 필요합니다. 베이스 모델 접근 권한이 필요한 계정은 해당 페이지에서 이용 조건을 확인하고 `hf auth login`을 실행하세요.

새 터미널을 열면 같은 예제 폴더에서 다음 두 줄로 환경을 복원합니다.

```bash
source .venv-xr1/bin/activate
source xr1/env.sh
```

## 2. 동작 예측

```bash
python xr1/infer.py --base external/base/model_states.pt --skill grasp > grasp.json
python xr1/infer.py --base external/base/model_states.pt --skill place \
  --image table.png --joints table_joints.json > place.json
```

CPU에서 함께 제공한 파지 샘플을 확인하려면 다음 명령을 실행하세요. 이 저장소에서 CPU로 30×10개의 유한한 예측값을 확인했습니다. 동작 생성에는 무작위 노이즈가 들어가므로 실행마다 값이 달라질 수 있습니다.

```bash
python xr1/infer.py --device cpu --base external/base/model_states.pt > grasp_cpu.json
```

첫 명령은 0번 에피소드의 파지 시작 이미지를 사용합니다. 두 번째는 사용자가 준비한 테이블 앞 RGB와 동일 시점의 관절 JSON을 받습니다. 관절 이름과 순서는 [normalization.json](../weights/xr1/normalization.json)의 joint_order를 기준으로 읽습니다. GPU 메모리가 부족하면 `--device cpu`로 실행할 수 있습니다. 5B 모델을 올릴 시스템 RAM과 BF16 연산이 필요합니다.

[배포 어댑터](../weights/xr1/snapshot.json)는 **A형 80,000스텝**입니다. 원본 5B 모델에 32개 텐서를 적용하며 비전·언어 모델은 동결합니다. 23개 관절을 정규화해 폭 60의 상태에 넣고, 양팔 10개 위치에만 마스크를 적용합니다. 각 출력 행은 JSON의 joints 순서입니다. 제어기에서는 이 값에 그립과 자세 보정이 추가됩니다.

## 3. 학습 데이터를 확인하고 재학습하기

```bash
bash download.sh xr1
python xr1/verify.py
python xr1/train_near_table_xr1.py --dataset xr1_data \
  --base external/base/model_states.pt --out outputs/xr1-A \
  --variant A --steps 100000 --batch 4 --workers 0 --fit-only
```

에피소드 100개 모두 파지 교사가 있으며, 이 중 67개에 배치 교사도 있습니다. 부분 시연은 실제 기록된 단계만 사용합니다. 24,139개의 학습 구간이 만들어지고 학습 전 처음과 마지막 샘플을 함께 검증합니다. fit-only 조건이므로 100개 모두 훈련에 사용합니다. FetchMan의 85/5/10 분할은 별도입니다.

원 실험은 총 100,000스텝을 설정했고 통합 평가에는 80,000스텝 스냅샷을 사용했습니다. 동일한 스케줄로 해당 시점을 남기려면 로그가 80,000스텝에 도달했을 때 저장 완료된 model.safetensors와 snapshot.json을 함께 복사하세요. 이후 스냅샷에서 두 파일이 갱신됩니다. 최종 학습 결과는 다음처럼 불러옵니다.

```bash
python xr1/infer.py --base external/base/model_states.pt --adapter outputs/xr1-A
```

중단 후 같은 인자와 `--resume`으로 재개할 수 있습니다. 재개에는 optimizer와 난수 상태가 있는 학습 출력 폴더가 필요합니다. 배포한 80,000스텝 파일은 추론용입니다.
