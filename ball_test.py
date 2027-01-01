import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
from make_env import build_xml, GOAL

GOAL_RADIUS = 0.2   # 초록 원판 반지름과 같게. 공 중심이 이 안에 들어오면 도달
MAX_STEPS = 2000    # 한 번의 시도(에피소드) 최대 길이 (2000 x 0.005초 = 10초)


def make_model(seed):
    model = mujoco.MjModel.from_xml_string(build_xml(num_obstacles=6, seed=seed))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)   # 시작 시점의 월드 좌표를 계산해 둠
    return model, data


def ball_pos(data):
    return data.body("ball").xpos[:2].copy()   # 월드 좌표에서의 공 (x, y)


def hit_wall(model, data):
    """공이 벽과 닿아 있으면 True"""
    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == ball_id:
            other = c.geom2
        elif c.geom2 == ball_id:
            other = c.geom1
        else:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other)
        if name and name.startswith("wall"):
            return True
    return False


def naive_policy(data):
    """목표 방향으로 무조건 직진하는 가장 단순한 정책"""
    direction = GOAL - ball_pos(data)
    return direction / (np.linalg.norm(direction) + 1e-8)


def run_episode(model, data, viewer=None):
    wall_steps = 0
    for step in range(MAX_STEPS):
        data.ctrl[:] = naive_policy(data)
        mujoco.mj_step(model, data)

        if hit_wall(model, data):
            wall_steps += 1
        if viewer is not None:
            viewer.sync()
            time.sleep(model.opt.timestep)
            if not viewer.is_running():
                break
        if np.linalg.norm(ball_pos(data) - GOAL) < GOAL_RADIUS:
            return True, step, wall_steps
    return False, MAX_STEPS, wall_steps


def view_mode(seed):
    model, data = make_model(seed)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        ok, steps, wall = run_episode(model, data, viewer)
        print(f"seed={seed} 성공={ok} 걸린 스텝={steps} 벽 접촉 스텝={wall}")
        print("창을 직접 닫으면 종료됩니다.")
        while viewer.is_running():    # 에피소드가 끝나도 창을 유지
            time.sleep(0.1)


def batch_mode(n):
    successes = 0
    for seed in range(n):
        model, data = make_model(seed)
        ok, steps, wall = run_episode(model, data)
        successes += ok
    print(f"{n}개 환경 중 성공 {successes}개 (성공률 {successes / n:.0%})")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "view"
    if mode == "view":
        view_mode(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif mode == "batch":
        batch_mode(int(sys.argv[2]) if len(sys.argv) > 2 else 100)