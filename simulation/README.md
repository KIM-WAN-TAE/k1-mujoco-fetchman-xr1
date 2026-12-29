# K1 MuJoCo 통합 평가 기록

[Case 02 원속도 영상](../videos/k1-case02.mp4)에서 선반 접근부터 테이블 배치까지 확인할 수 있습니다. [시나리오](../results/scenario_manifest.json)의 2번 항목에는 상자 초기 위치와 평가용 목표 좌표가 있습니다.

| 단계 | 확인할 파일 | 역할 |
|---|---|---|
| 접근 | [RGB와 마스크](navigation/evaluate_rgb_guarded_heading.py) | 목표 좌표와 자세를 추정하고 감속·정렬 시점을 결정 |
| 인계 | [자세 저장](navigation/capture_handoff.py) | 접근 직후 시뮬레이터 상태 기록 |
| 파지 | [양팔 파지](manipulation/grasp_live.py) | XR-1 예측과 접촉 상태 확인 |
| 운반 | [이동 정책](control/train_rolling_loaded_fetchman.py) | 상자를 든 상태의 짧은 경로와 몸체 회전 예측 |
| 배치 | [테이블 배치](manipulation/table_xr1.py) | 테이블 위치 조정, 양손 해제, 안정성 판정 |
| 평가 | [사례 실행](validation/run_campaign_local.py) | 접근 결과를 파지·운반·배치 평가와 연결 |

이 폴더는 실험 당시의 제어 및 평가 소스입니다. 원래 작업공간의 runs 하위 폴더, 동작 교정 파일, K1 MuJoCo 장면 및 메시, IKEA 시뮬레이터 모듈, SONIC ONNX 모델과 Docker GPU 환경을 참조합니다. 기존 셸 스크립트는 해당 환경에서 사용한 실행 기록입니다. 단독 설치와 검증이 가능한 진입점은 [예제 README](../README.md)의 오프라인 예제와 학습 명령입니다.

실험은 시뮬레이션에서 수행했습니다. 예측한 이동점과 XR-1의 10개 관절 출력에는 실기 제어기의 전신 균형, 접촉 검사, 속도 제한이 필요합니다.
