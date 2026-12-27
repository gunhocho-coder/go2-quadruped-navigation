# Go2 Quadruped Navigation

MuJoCo에서 Unitree Go2 사족보행 로봇을 제어하고, 최종적으로 랜덤 3D 지형에서 경로를 판단하는 AI를 학습시키기 위한 프로젝트입니다.

## 목표
- 랜덤 지형·장애물에서 사전 정보 없이 경로를 탐색하는 강화학습 정책 만들기
- 바퀴형, 이족, 사족 이동방식의 성능 비교

## 현재 진행 상황
- [x] MuJoCo 환경 구축 (Windows, Python 3.10)
- [x] Go2 모델 불러오기
- [x] PD 제어로 서 있는 자세 유지
- [ ] 랜덤 지형 환경 만들기
- [ ] 강화학습(PPO) 적용

## 실행 방법
1. `pip install mujoco numpy`
2. [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)에서 `unitree_go2` 폴더를 받아 이 파일과 같은 위치에 둠
3. `python go2_view.py`

## 배운 점
- Go2 모델의 모터는 각도 지정이 아니라 토크 지정 방식이어서, 처음에는 로봇이 주저앉았음
- PD 제어로 토크를 계산해 해결 (토크 = KP × 각도 오차 − KD × 속도)
- KP를 [ ]에서 [ ]로 올렸더니 처짐이 [ ] (직접 관찰한 결과 기록)