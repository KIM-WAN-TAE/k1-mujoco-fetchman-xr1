**한국어** · [English](README.en.md)　·　[원본 커밋과 라이선스](SOURCES.md) · [자동 검증](.github/workflows/offline.yml)

# K1 · FetchMan 보행과 XR-1 양팔 제어

## 언제 사용하나요?

K1 휴머노이드가 선반까지 걸어간 뒤 상자를 양손으로 들어 테이블까지 옮기는 MuJoCo 실험입니다. 보행에서 파지로 제어를 넘길 때 로봇 자세가 바뀌지 않도록 두 모델의 관절 표현을 맞춥니다.

> **예시** · 보행 모델에서 두 번째 값은 왼쪽 고관절의 좌우 기울기입니다. 팔 제어 모델은 같은 자리에 오른쪽 고관절의 앞뒤 각도를 기대합니다. 배열을 그대로 넘기면 숫자는 정상이어도 다른 관절이 움직입니다.

## 핵심 기능과 동작 원리

| 기능별 코드 | 처리 방식과 결과 |
| --- | --- |
| [선반 접근](simulation/navigation/capture_handoff.py#L3-L13) | FetchMan이 영상으로 이동 목표를 예측하고 SONIC이 보행을 제어합니다. 파지 직전의 위치와 속도 등 시뮬레이터 상태를 저장합니다. |
| [관절 변환](robot_state.py#L20-L27) | `xr1_joints()`가 23개 관절 이름을 대조합니다. 이름이 빠지거나 중복되면 변환을 중단합니다. |
| [운반 평가](check_results.py#L10-L28) | XR-1이 양팔을 제어합니다. 상자를 들었는지, 운반 중 놓치지 않았는지, 내려놓은 뒤 안정적인지 나눠 기록합니다. |

**주요 기여** · 보행과 양팔 제어를 연동하고 관절 변환을 검증했습니다. 고정 상자 10회 중 9회 들어 올렸고 5회 운반했으며 3회 안정적으로 내려놓았습니다.

[아키텍처](#시스템-아키텍처) · [빠른 실행](#빠른-실행)

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.en.md#system-architecture)

보행과 파지 제어기는 같은 관절을 서로 다른 순서로 읽습니다. **관절 이름으로 23개 각도를 재정렬**하고 MuJoCo 상태를 복원하면, 매번 선반까지 다시 걷지 않고 같은 자세에서 집기를 반복할 수 있습니다.

[![K1 · MuJoCo · 보행과 파지 사이의 상태 전달](docs/architecture/system.ko.svg)](docs/architecture/system.ko.svg)

<details>
<summary>단계별 동작 설명</summary>

1. **선반까지 이동** · FetchMan이 연속 영상과 로봇 상태에서 이동 목표를 갱신하고 SONIC이 걸음을 제어합니다. 몸체 속도와 발 접촉이 전환 조건을 만족할 때까지 접근을 계속합니다.
2. **물리 상태 보존** · 위치·속도·시뮬레이션 시각과 물리 계산 설정을 함께 저장합니다. 이를 복원하면 매번 처음부터 걸어오지 않아도 같은 조건에서 집기를 다시 시험할 수 있습니다.
3. **관절 순서 변환** · 28개 입력 중 앞의 23개가 관절각입니다. `xr1_joints()`가 보행 모델의 관절 이름과 값을 짝짓고 XR-1의 순서로 다시 정렬합니다. 이름이 빠지거나 중복되면 중단합니다.
4. **양팔 제어와 평가** · XR-1이 상자를 들어 올리고 보행 중에는 양손 접촉을 검사합니다. 테이블에 놓은 뒤 0.5초간 안정적인지 기록합니다. 빠른 실행으로는 관절 변환과 기존 기록을 확인할 수 있습니다.

</details>

<details>
<summary>세부 처리 흐름 보기 · Mermaid</summary>

```mermaid
flowchart TB
    A(["Head camera · Previous and current RGB frames"])
    B(["Robot state · 23 joint angles, 3 angular rates, 2 contacts"])
    C["FrozenDINO + mask · Locate the box in both frames"]
    D["Body state · 28 measurements"]
    E["FetchMan · Predict waypoints, alignment and task phase"]
    F{"SONIC approach · 10 of 10 · Check body speed and foot contact"}
    G[("MuJoCo snapshot · Save positions, velocities and solver state")]
    H["xr1_joints() · Match 23 joints by name"]
    I["XR-1 grasp · Check both hands remain in contact during lift"]
    J["Carry with FetchMan and SONIC · Monitor the grip as the robot walks"]
    K(["XR-1 placement · 3 of 10 · Box stays stable for 0.5 s after release"])
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A,B,G source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class C,D,E,H,I,J operation
    classDef decision fill:#bdd3ea,stroke:#3c7bbe,color:#162d46,stroke-width:2px
    class F decision
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class K result
    A -->|"RGB × 2"| C
    B -->|"state"| D
    C -->|"features · masks"| E
    D -->|"state vector"| E
    E -->|"local targets"| F
    F -->|"snapshot"| G
    F -->|"joint angles"| H
    G -->|"restore"| I
    H -->|"arm state"| I
    I -->|"9 of 10 lifted the box"| J
    J -->|"5 of 10 completed the carry"| K
```

</details>

<details>
<summary>관련 소스와 인터페이스</summary>

[`robot_state.py`](robot_state.py) · [`capture_handoff.py`](simulation/navigation/capture_handoff.py) · [`grasp_live.py`](simulation/manipulation/grasp_live.py) · [`check_results.py`](check_results.py)

</details>

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/k1-mujoco-fetchman-xr1.git
cd k1-mujoco-fetchman-xr1
```

</details>

**Python 3.12** · 저장소 루트에서 실행합니다.

```bash
python3 robot_state.py state.json --output outputs/joints.json
python3 -m unittest -v test_offline
```

변환한 23개 관절이 `outputs/joints.json`에 기록되고 세 테스트가 통과합니다. 모델 가중치는 필요 없습니다.

### 실제 구동 조건과 순서

Python 3.12 가상환경에서 `python -m pip install -r requirements.txt`를 실행한 뒤 접근 권한이 있는 계정에서 `bash get_weights.sh fetchman`으로 모델을 준비합니다. `python demo.py`로 저장된 관측의 이동 목표를 계산합니다. 전체 운반에는 별도의 보행·팔 제어 환경이 필요합니다.

## 실험 기록

[![Case 02 · MuJoCo에서 선반 접근부터 양손 배치까지 2배속 재생](videos/k1-case02.gif)](videos/k1-case02.mp4)

**Case 02** · [원속도 영상](videos/k1-case02.mp4) · 36.9초 파지 시작 → 43.3초 운반 → 58.0초 내려놓기 → 약 64초 배치 완료

## 어느 단계에서 실패했나

| 고정된 상자 10개 시나리오 | 접근 | 양손 파지 | 운반 | 안정적 배치 |
|---|---:|---:|---:|---:|
| 누적 통과 | 10 | 9 | 5 | 3 |

가장 큰 손실은 파지에서 운반으로 넘어갈 때 발생했습니다. 6번은 허용된 운반 경로를 벗어났고, 9·10번은 보행 중 양손 접촉을 잃었습니다. 2·3·5번은 양손을 놓은 뒤 상자가 테이블에서 0.5초 이상 안정적으로 유지됐습니다. [시나리오 설정](results/scenario_manifest.json) · [사례별 실패 원인](results/cases.csv)

## 실행 범위

[보행 목표 예측](fetchman/) · [관절 변환](robot_state.py) · [양팔 동작 예측](xr1/) · [시뮬레이션 구성](simulation/README.md)

공개 저장소에서 Python 표준 라이브러리만으로 상태 변환과 기록 검증을 실행할 수 있습니다. 전체 시뮬레이션에는 별도 장면과 SONIC 런타임이 필요합니다.

## 공개 샘플로 관절 순서와 평가 결과 확인

여기까지는 Python 표준 라이브러리만 사용합니다. 화면에 관절 수 23개, 몸체 각속도, 발 접촉 상태가 나오고 XR-1용 관절값이 `outputs/joints.json`에 저장됩니다. 아래에서 [각 숫자의 의미](#statejson에-넣는-28개-값)를 확인할 수 있습니다.

## 접근 권한이 있는 경우에만 모델 실행하기

이후 모델 추론과 재학습에는 별도의 가중치와 데이터 접근 권한이 필요합니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

접근 권한이 있는 계정으로 GitHub CLI에 로그인하세요. `get_weights.sh`는 지정한 모델 파일만 받고 SHA-256을 확인합니다.

```bash
gh auth login
bash get_weights.sh fetchman
python demo.py
bash get_weights.sh xr1
python xr1/verify.py
```

`demo.py`는 저장소의 샘플 특징과 FetchMan 정책을 CPU에서 읽습니다. 정상 출력은 `step 3400`, `phase approach`이며 첫 번째 이동점은 약 **(0.178, 0.024)m**입니다. 출력 좌표는 로봇 몸체 기준입니다. `xr1/verify.py`는 XR-1 어댑터의 해시와 32개 학습 텐서, 관절 순서를 확인합니다.

| 원하는 작업 | 시작 명령 | 필요한 추가 자료 |
|---|---|---|
| 실제 RGB 두 장으로 접근 목표 계산 | `bash get_encoder.sh` 후 `python predict_rgb.py` | 인코더 약 327 MiB |
| FetchMan 100개 시연 재학습 | `bash download.sh fetchman` | 약 3.7 GiB, CUDA GPU |
| XR-1 데이터 검사 | `bash download.sh xr1` 후 `python xr1/verify.py` | 약 1.9 GiB |
| XR-1 양팔 동작 예측과 재학습 | [XR-1 환경 설정](xr1/README.md) | 별도 공식 5B 모델과 전용 환경 |

## RGB 입력을 바꿔 보기

```bash
bash get_encoder.sh
python predict_rgb.py --current now.png --previous previous.png --state state.json
```

샘플은 중앙·오른쪽 데이터의 7번 에피소드에서 가져온 200번과 192번 프레임입니다. 25Hz로 기록한 320×240 RGB 두 장과 200번 프레임의 로봇 상태를 함께 사용합니다. 직접 기록한 데이터로 바꿀 때는 현재 시각과 0.32초 전의 영상을 같은 주행에서 고르세요.

## state.json에 넣는 28개 값

FetchMan은 현재 몸의 자세와 회전, 발의 접촉 상태를 한 시점의 `float32[28]` 배열로 받습니다. 파일에는 숫자 28개를 JSON 배열로 저장합니다. 두 RGB 프레임 중 **현재 프레임과 같은 시각**의 상태를 사용하세요. 관절각은 rad, 각속도는 rad/s입니다. 인덱스는 0부터 시작합니다.

| 인덱스 | 의미 | 배열에 넣는 순서 |
|---|---|---|
| 0–5 | 왼쪽 다리 | 고관절 pitch, roll, yaw → 무릎 → 발목 pitch, roll |
| 6–11 | 오른쪽 다리 | 왼쪽 다리와 같은 순서 |
| 12 | 허리 | waist yaw |
| 13–17 | 왼팔 | 어깨 pitch, roll, yaw → 팔꿈치 → 손목 roll |
| 18–22 | 오른팔 | 왼팔과 같은 순서 |
| 23–25 | 몸체 각속도 | MuJoCo `qvel[3:6]`의 x, y, z 성분 |
| 26–27 | 발바닥과 바닥의 접촉 | 왼발, 오른발 순서. 접촉 1, 떨어짐 0 |

[예제 state.json](state.json)의 마지막 두 값은 `[0, 1]`입니다. 이 순간 오른발만 바닥에 닿아 있습니다. 모델은 학습 데이터에서 구한 평균과 표준편차로 28개 값을 표준화하고 각 값을 −7에서 7 사이로 제한합니다. 파일에는 표준화 전의 측정값을 넣으세요. [시뮬레이터의 관측 생성 코드](simulation/navigation/evaluate_rgb_capture_runtime.py)

### 같은 관절을 XR-1에 전달할 때

XR-1은 관절 이름과 각도를 쌍으로 받습니다. 예를 들어 FetchMan의 1번 원소는 왼쪽 고관절 roll이고, XR-1의 1번 원소는 오른쪽 고관절 pitch입니다. 첫 실행에서 사용한 [robot_state.py](robot_state.py)는 아래처럼 이름별 각도를 계산한 뒤 XR-1의 입력 순서로 저장합니다. 실제 파지에는 파지 시작 시점의 RGB와 관절값을 함께 사용하세요.

```python
import json
from pathlib import Path

state = json.loads(Path("state.json").read_text())
order = json.loads(Path("weights/carry/protocol.json").read_text())["navigation_joint_order"]
assert len(state) == 28 and len(order) == 23
joints = dict(zip(order, state[:23], strict=True))
xr1_order = json.loads(Path("weights/xr1/normalization.json").read_text())["joint_order"]
xr1_state = [joints[name] for name in xr1_order]  # 정규화 전 관절각 23개
```

`xr1/infer.py`는 23개 값을 XR-1 순서로 재배열하고 관절별 1·99 백분위수로 정규화합니다. 길이 60인 입력의 첫 23칸에 관절값을 채우고 나머지는 0으로 둡니다. A형은 양팔의 10개 관절에 대해 30시점의 목표값을 출력합니다. [XR-1 입력 예시](xr1/joints.json) · [관절 순서와 정규화 통계](weights/xr1/normalization.json) · [추론 코드](xr1/infer.py)

## FetchMan이 이동 목표를 계산하는 과정

이 실험의 상위 정책은 `FreshRolling`입니다. 같은 상자라도 로봇이 다가가거나 몸을 돌리면 화면 안에서 위치와 크기가 바뀝니다. 현재와 0.32초 전의 영상 두 장을 **현재 → 과거** 순서로 처리하고, 현재 몸체를 기준으로 앞으로 따라갈 경로와 선반 앞 정렬 목표를 함께 예측합니다.

| 입력 | 처리 | 결합할 특징 수 |
|---|---|---:|
| 머리 RGB 2장 | 320×240 영상을 112×84로 줄인 뒤 DINOv3에서 전역 토큰 1개와 3×4 영역 토큰 12개를 뽑습니다. 토큰마다 768차원을 48차원으로 줄입니다. | 2 × 13 × 48 = 1,248 |
| 상자 마스크 2장 | 분할기가 160×120 이진 마스크를 만듭니다. 각 마스크를 16×12로 평균 풀링한 뒤 80개 값으로 변환합니다. | 2 × 80 = 160 |
| 현재 로봇 상태 | 관절각, 각속도, 발 접촉을 표준화합니다. | 28 |

총 1,436개 값을 연결한 뒤 256차원과 192차원 은닉층을 거쳐 세 가지 출력을 계산합니다. 분할 임곗값은 배포 체크포인트에서 0.35입니다. 상자로 분류된 픽셀이 4개 미만이거나 8,000개 이상인 프레임에서는 마스크를 0으로 채웁니다. [영상 전처리](predict_rgb.py) · [DINO 특징 추출](fetchman/dino_walk_policy.py) · [모델 구조](fetchman/mask_rolling_model.py)

| 출력 | 크기 | 읽는 방법 |
|---|---|---|
| 이동점 `path` | 3 × 4 | 각 행은 `[x, y, cos(yaw), sin(yaw)]`입니다. 세 점의 최대 거리는 각각 0.18, 0.36, 0.54m입니다. |
| 선반 정렬 목표 `shelf` | 5 | 상대 위치 2개, 방향의 cos·sin, 정렬 진입 점수 1개입니다. 점수에 sigmoid를 적용하면 정렬 진입 확률을 얻습니다. |
| 동작 단계 `phase` | 7 | 각 작업 단계에 대한 분류 점수입니다. |

`state`는 센서로 측정한 **입력**이고, `phase`는 모델이 추정한 **출력**입니다. [단계 이름](fetchman/train_near_table_fetchman.py)은 아래 순서로 정의됩니다.

| 번호 | `phase` | 로봇의 동작 |
|---:|---|---|
| 0 | `approach` | 선반으로 접근 |
| 1 | `shelf_align` | 상자 앞에서 위치와 방향 정렬 |
| 2 | `grasp_lift` | 양손으로 상자를 잡아 들기 |
| 3 | `loaded_walk` | 상자를 든 채 테이블로 이동 |
| 4 | `table_align` | 테이블 앞에서 위치와 방향 정렬 |
| 5 | `place` | 상자를 내려놓고 양손 해제 |
| 6 | `done` | 작업 완료 |

예제에서 첫 이동점 `[0.178, 0.024]`는 몸체 기준으로 전방 약 17.8cm, 왼쪽 약 2.4cm입니다. 세 점 모두 현재 위치를 원점으로 하므로 서로 더하지 않습니다. `demo.py`는 세 점의 XY, 정렬 목표 XY, 점수가 가장 높은 단계를 보여줍니다. 전체 방향각이 필요하면 모델의 cos·sin 쌍에 `atan2(sin, cos)`를 적용합니다.

시뮬레이션에서는 20ms 제어 주기 네 번마다 경로를 갱신합니다. 접근 중에는 새 예측을 따라가고, 감속이 시작되면 정렬 목표와 방향을 고정합니다. 위치·방향 오차, 몸체 속도, 양발 접촉이 안정적인지 확인한 뒤 정밀 정렬을 거쳐 XR-1에 파지를 맡깁니다. `phase`는 보조 예측이며 실제 전환에는 제어기의 안정성 판정도 쓰입니다. [목표 고정 코드](simulation/navigation/evaluate_rgb_guarded_heading.py) · [보행과 인계 조건](simulation/navigation/evaluate_rgb_capture_runtime.py)

### 학습 정답과 모델 선택

기록된 교사 경로를 현재 몸체 좌표로 변환하고 경로를 따라 18·36·54cm 지점에서 정답을 만듭니다. 교사가 지정한 경로와 yaw는 학습 정답으로만 사용합니다. 위치 오차에는 Smooth L1, 방향에는 cos·sin 기반 손실, 정렬 진입에는 이진 교차 엔트로피, 단계 분류에는 가중 교차 엔트로피를 사용합니다. 검증 비용은 기존 구역 50%, 중앙 25%, 오른쪽 25%로 합산합니다. [경로 표본화](fetchman/train_k1_rolling_waypoints.py) · [라벨 생성](fetchman/supervision.py) · [손실 함수](fetchman/train_fresh_mask_policy.py) · [검증 비용](fetchman/train_merged.py)

## FetchMan 재학습

NVIDIA CUDA와 BF16을 지원하는 환경에서 실행하세요. 압축 조각과 추출본을 함께 보관하므로 여유 공간을 8GiB 이상 확보하세요. 다운로드 도중 끊기면 같은 명령을 다시 실행하세요. 스크립트가 SHA-256이 일치하는 파일을 건너뜁니다.

```bash
bash download.sh fetchman
bash train.sh outputs/preflight --preflight-only
bash train.sh outputs/run01
python demo.py outputs/run01/policy/model.pt
```

- 사전 검사에서는 에피소드 구분, 센서 시각, 영상 오프셋, 라벨과 원본 파일의 해시를 확인합니다. GPU에서 2스텝만 시험하려면 `bash train.sh outputs/smoke --steps 2`를 실행하세요.
- 기존 시연 50개에 중앙 25개와 오른쪽 25개를 추가했습니다. 에피소드 단위로 학습 85개, 검증 5개, 테스트 10개를 나눴습니다. 추가 50개는 RGB와 명령이 함께 기록된 파지 구간까지 사용했습니다.
- DINO와 상자 분할기를 고정하고 상위 정책을 새로 초기화합니다. 기존 정책은 같은 테스트 프레임에 대한 비교용입니다. 기본값은 seed 831, 배치 128, AdamW, OneCycleLR, 3,600스텝입니다.
- 검증 비용이 가장 낮은 체크포인트가 `outputs/run01/policy/model.pt`에 저장됩니다. 결과 폴더를 다시 쓰려면 새 이름을 지정하세요. `metrics.json`에서 테스트 오차를 확인할 수 있습니다.

| FetchMan 100 | 선택 스텝 | 테스트 목표 위치 평균 오차 |
|---|---:|---:|
| [영상에 사용한 체크포인트](weights/fetchman/metrics.json) | 3,400 | 2.52 cm |
| [이 저장소로 재학습한 체크포인트](results/retrain-100/metrics.json) | 3,400 | 2.54 cm |

두 모델 모두 학습 19,559행, 검증 1,256행, 테스트 2,983행을 사용했습니다. 위치 오차는 정렬 목표 라벨과 예측 좌표 사이의 거리입니다. Case 02 영상은 첫 번째 체크포인트로 기록했습니다.

## 실행 확인 기록

Python 3.12.13, PyTorch 2.11.0+cu130, Transformers 4.57.1, RTX 5090에서 FetchMan 3,600스텝을 실행했습니다. 분할 파일을 별도 경로에서 풀어 사전 검사를 통과했고, 샘플 RGB 추론과 캐시 추론의 이동점이 0.00001m 허용 오차 안에서 일치했습니다. XR-1은 A형 데이터 로더의 24,139개 구간과 정규화 통계를 원본과 대조했고 공식 모델에 어댑터를 적용해 CPU에서 30×10 동작 예측을 확인했습니다. XR-1 전체 재학습과 새 MuJoCo 통합 주행은 이번 점검에서 실행하지 않았습니다.

## 코드 위치와 재현 범위

- [FetchMan](fetchman/)에는 데이터 준비, 마스크 분할, 경로 예측, 통합 학습 코드가 있습니다. [학습 진입점](train.sh)이 경로를 저장소 루트 기준으로 설정합니다.
- [XR-1](xr1/)에는 100개 시연용 학습기와 단일 이미지 추론 예제가 있습니다. [모델 설정](weights/xr1/)에는 A형 80,000스텝의 체크포인트 정보와 정규화 통계가 있습니다. 어댑터는 `bash get_weights.sh xr1`으로 받습니다.
- [운반 정책](weights/carry/)과 [단계별 제어 코드](simulation/)는 양손 파지 이후의 이동과 배치 과정을 설명합니다. MuJoCo 전체 시뮬레이션에는 별도 K1 장면, SONIC 런타임과 보정 자료가 필요합니다.
- `gh`에서 404가 뜨면 `gh auth status`로 초대받은 계정인지 확인하세요. `CUDA out of memory`가 뜨면 GPU 여유 메모리를 확인하세요. 배치를 바꾸면 학습 조건과 결과가 달라집니다.
