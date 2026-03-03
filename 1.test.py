import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from collections import deque
from scipy.stats import qmc
from RAFT import *
import csv
import time
import matplotlib.pyplot as plt
from datetime import datetime
import logging
import sys
from io import StringIO


# -----------------------------------------------------------------------------
# 1. 강화학습 모듈 (The Reinforcement Learning Module)
# -----------------------------------------------------------------------------

class ReplayBuffer:
    """경험 리플레이 버퍼: (상태, 행동, 보상, 다음 상태)를 저장하고 무작위로 샘플링합니다."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class Actor(nn.Module):
    """액터 신경망: 상태를 입력받아 행동(설계 수정)을 결정합니다."""

    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.layer_1 = nn.Linear(state_dim, 256)
        self.layer_2 = nn.Linear(256, 256)
        self.layer_3 = nn.Linear(256, action_dim)
        self.max_action = max_action
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, state):
        x = self.relu(self.layer_1(state))
        x = self.relu(self.layer_2(x))
        # Tanh 활성화 함수를 사용해 출력을 -1과 1 사이로 조정
        action = self.max_action * self.tanh(self.layer_3(x))
        return action


class Critic(nn.Module):
    """크리틱 신경망: (상태, 행동) 쌍을 입력받아 Q-value(미래 가치)를 예측합니다."""

    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.layer_1 = nn.Linear(state_dim + action_dim, 256)
        self.layer_2 = nn.Linear(256, 256)
        self.layer_3 = nn.Linear(256, 1)  # 단일 Q-value 출력
        self.relu = nn.ReLU()

    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = self.relu(self.layer_1(x))
        x = self.relu(self.layer_2(x))
        q_value = self.layer_3(x)
        return q_value


class MODDPG_Agent:
    """
    의사 코드를 기반으로 한 다중 목표 DDPG 에이전트 클래스.
    이것이 바로 '강화학습 모듈'의 본체입니다.
    """

    def __init__(self, state_dim, action_dim, max_action, state_bounds, discount=0.99, tau=0.005):
        # Line 1: 온라인 Actor와 Critic 신경망 초기화
        self.actor = Actor(state_dim, action_dim, max_action)
        self.critic = Critic(state_dim, action_dim)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        # Line 2: 타겟 Actor와 Critic 신경망 초기화 및 가중치 복사
        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.critic_target = Critic(state_dim, action_dim)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.action_dim = action_dim  # 노이즈 생성을 위해 action_dim 저장

        # 상태 정규화를 위한 경계값 저장
        self.state_lower_bounds = np.array([b[0] for b in state_bounds])
        self.state_upper_bounds = np.array([b[1] for b in state_bounds])

        # Line 11 (일부): 경험 리플레이 버퍼 생성
        self.replay_buffer = ReplayBuffer(int(1e6))

    def _normalize_state(self, state):
        """상태 벡터를 [0, 1] 범위로 정규화합니다."""
        # 분모가 0이 되는 것을 방지
        range_ = self.state_upper_bounds - self.state_lower_bounds
        range_[range_ == 0] = 1
        return (state - self.state_lower_bounds) / range_

    def select_action(self, state, exploration_noise=0.1): ## 0.1 to 0.05
        """Line 6: 현재 상태를 기반으로 행동을 선택합니다."""
        normalized_state = self._normalize_state(state)
        state_tensor = torch.FloatTensor(normalized_state.reshape(1, -1))

        action = self.actor(state_tensor).cpu().data.numpy().flatten()

        # Line 4: 탐색을 위한 노이즈 추가
        noise = np.random.normal(0, self.max_action * exploration_noise, size=self.action_dim)
        action = (action + noise).clip(-self.max_action, self.max_action)

        return action

    def update(self, batch_size):
        """Line 12-16: 리플레이 버퍼에서 샘플링하여 신경망을 업데이트(학습)합니다."""
        if len(self.replay_buffer) < batch_size:
            return

        transitions = self.replay_buffer.sample(batch_size)
        state, action, reward, next_state, done = zip(*transitions)

        state = np.array(state)
        action = np.array(action)
        reward = np.array(reward)
        next_state = np.array(next_state)
        done = np.array(done)

        norm_state = self._normalize_state(state)
        norm_next_state = self._normalize_state(next_state)

        state = torch.FloatTensor(norm_state)
        action = torch.FloatTensor(action)
        reward = torch.FloatTensor(reward).unsqueeze(1)
        next_state = torch.FloatTensor(norm_next_state)
        done = torch.FloatTensor(done).unsqueeze(1)

        next_action = self.actor_target(next_state)
        target_Q = self.critic_target(next_state, next_action)
        target_Q = reward + (1 - done) * self.discount * target_Q

        current_Q = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_Q, target_Q.detach())

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(state, self.actor(state)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save_weights(self, filename_prefix):
        """Actor와 Critic의 가중치를 저장합니다."""
        torch.save(self.actor.state_dict(), f'{filename_prefix}_actor.pth')
        torch.save(self.critic.state_dict(), f'{filename_prefix}_critic.pth')
        logging.info(f"'{filename_prefix}' 이름으로 모델 가중치 저장 완료.")

    def load_weights(self, filename_prefix):
        """저장된 Actor와 Critic의 가중치를 불러옵니다."""
        try:
            self.actor.load_state_dict(torch.load(f'{filename_prefix}_actor.pth'))
            self.critic.load_state_dict(torch.load(f'{filename_prefix}_critic.pth'))
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())
            logging.info(f"'{filename_prefix}' 이름의 모델 가중치 불러오기 완료.")
            return True
        except FileNotFoundError:
            logging.info(f"'{filename_prefix}' 이름의 가중치 파일을 찾을 수 없습니다. 새로운 모델로 학습을 시작합니다.")
            return False


# -----------------------------------------------------------------------------
# 2. RAFT 모듈 및 제약조건 함수 (The RAFT Module & Constraint Function)
# -----------------------------------------------------------------------------

def run_raft_module(design_variables):
    """
    RAFT 시뮬레이터를 모방하는 함수입니다.
    입력: 설계 변수 7개
    출력: 목적 함수 값 및 기타 성능 지표가 포함된 딕셔너리
    """
    logging.info(f" [RAFT 모듈] 입력된 설계 변수로 해석 수행: {np.round(design_variables, 2)}")
    original_stdout = sys.stdout #####
    sys.stdout = captured_output = StringIO() #####

    try:
        D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons, R_MainOffset = design_variables
        FOWT_Eval_env = Eval_FOWT_raft()
        design = FOWT_Eval_env.gen_Design(D_MainCol, D_OffsetCol, D_Pontoons, H_Freeboard, H_Draft, H_Pontoons,
                                          R_MainOffset)
        objectiveVar, constraintsVar = FOWT_Eval_env.run_RAFT(design, plot_flag=False)

        sys.stdout = original_stdout
        raft_log_output = captured_output.getvalue()

        # 로챈 출력에서 'Statistics' 부분만 추출하여 로깅
        stats_start_str = "--------------------- Running Case 1 ----------------------"
        stats_end_str = "-----------------------------------------------------------"
        start_index = raft_log_output.find(stats_start_str)
        if start_index != -1:
            end_index = raft_log_output.find(stats_end_str, start_index)
            if end_index != -1:
                stats_block = raft_log_output[start_index : end_index + len(stats_end_str)]
                logging.info(f"\n--- RAFT Statistics ---\n{stats_block}")


        def get_scalar_float(value):
            val = value
            if hasattr(val, "__iter__"): val = val[0]
            if isinstance(val, complex): val = val.real
            return float(val)

        mass = get_scalar_float(objectiveVar[0])
        pitch_max = get_scalar_float(constraintsVar[0])
        nacelle_accel = get_scalar_float(constraintsVar[1])
        heave_natural_frequency = get_scalar_float(constraintsVar[2])
        pitch_natural_frequency = get_scalar_float(constraintsVar[3])
        heave_peak_frequency = get_scalar_float(constraintsVar[4][0])
        heave_peak = get_scalar_float(constraintsVar[4][1])
        pitch_peak_frequency = get_scalar_float(constraintsVar[5][0])
        pitch_peak = get_scalar_float(constraintsVar[5][1])
        wave_peak_frequency = get_scalar_float(constraintsVar[6][0])
        wave_peak = get_scalar_float(constraintsVar[6][1])
        C_55 = get_scalar_float(constraintsVar[7])
        logging.info(f"  [RAFT 모듈] 해석 결과 출력: 질량={mass}, 가속도={nacelle_accel}")
        return {"mass": mass, "nacelle_accel": nacelle_accel, "simulation_success": True, "pitch_max": pitch_max,
                "heave_natural_frequency": heave_natural_frequency, "pitch_natural_frequency": pitch_natural_frequency,
                "heave_peak_frequency": heave_peak_frequency, "heave_peak": heave_peak,
                "pitch_peak_frequency": pitch_peak_frequency, "pitch_peak": pitch_peak,
                "wave_peak_frequency": wave_peak_frequency, "wave_peak": wave_peak,
                "C_55": C_55}
    except Exception as e:
        logging.info(f"  [RAFT 모듈] 시뮬레이션 오류 발생: {e}")
        return {"mass": 1e9, "nacelle_accel": 1e9, "simulation_success": False, "pitch_max": 1e9,
                "heave_natural_frequency": 1e9, "pitch_natural_frequency": 1e9, "heave_peak_frequency": 1e9,
                "heave_peak": 1e9, "pitch_peak_frequency": 1e9, "pitch_peak": 1e9,
                "wave_peak_frequency": 1e9, "wave_peak": 1e9, "C_55":1e9}


def check_and_clip_constraints(design_variables, var_bounds):
    """설계 변수가 경계를 벗어나면 가장 가까운 경계값으로 조정(clipping)합니다."""
    clipped_design = []
    for i, var in enumerate(design_variables):
        lower_bound, upper_bound = var_bounds[i]
        clipped_var = np.clip(var, lower_bound, upper_bound)
        clipped_design.append(clipped_var)
    return np.array(clipped_design)


# -----------------------------------------------------------------------------
# 3. 파레토 전선 필터링 함수 (Pareto Front Filtering Function)
# -----------------------------------------------------------------------------

def get_pareto_front(solutions):
    """
    전체 해 집합에서 비지배적인 해(파레토 전선)만을 필터링합니다.
    입력: 전체 해(설계 변수 + 결과값)가 포함된 NumPy 배열
    출력: 파레토 전선에 해당하는 해들의 NumPy 배열
    """
    if solutions.shape[0] == 0:
        return np.array([])
    objectives = solutions[:, 7:9]
    pareto_indices = []
    for i in range(len(objectives)):
        is_dominated = False
        for j in range(len(objectives)):
            if i == j: continue
            if np.all(objectives[j] <= objectives[i]) and np.any(objectives[j] < objectives[i]):
                is_dominated = True
                break
        if not is_dominated:
            pareto_indices.append(i)
    pareto_front = solutions[pareto_indices]
    if pareto_front.size == 0:
        return pareto_front
    return pareto_front[pareto_front[:, 7].argsort()]


# -----------------------------------------------------------------------------
# 4. 메인 실행 루프 (The Main Execution Loop)
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    # --- 로깅 설정 ---
    output_folder = "results"
    os.makedirs(output_folder, exist_ok=True)
    log_filename = f"{output_folder}/log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )

    # --- 환경 설정 ---
    NUM_DESIGN_VARIABLES = 7
    NUM_RAFT_RESULTS = 12
    ACTION_MAX = 1.0
    STATE_DIM = NUM_DESIGN_VARIABLES + NUM_RAFT_RESULTS
    ACTION_DIM = NUM_DESIGN_VARIABLES

    T = 100
    M = 1000

    # 시나리오 실패 시 최적화를 계속할지, 아니면 즉시 중단할지 결정하는 플래그
    CONTINUE_ON_FAILURE = False

    # --- 시작점 및 스케일 변수 설정 ---

    # [
    # [Main Column Diameter], [Offset Column Diameter], [Pontoon Diameter], [Freeboard Height],
    # [Draft Depth], [Pontoon Height], [Offset Radius]
    # ]

    var_bounds = [
        [10.0, 16.8], [7.5, 17.5], [6.0, 14.0], [9.0, 21.0],
        [15.0, 35.0], [4.8, 11.2], [39.0, 91.0]
    ]

    raft_results_bounds = [
        # --- 주요 목적 함수 ---
        [2e6, 8e6],  # 1. Mass (kg): 플랫폼 질량. 대략 2000~8000톤 사이일 것으로 예상.
        [0, 4.0],  # 2. Nacelle_Accel (m/s^2): 나셀 가속도. 실패 기준이 2.0이므로, 예상 최대치를 4.0으로 넉넉하게 설정.
        [0, 10.0],  # 3. Pitch_Max (deg): 최대 피치 각도. 실패 기준이 6.0이므로, 예상 최대치를 10.0으로 설정.

        # --- 고유 주파수 (rad/s) ---
        [0.1, 1.0],  # 4. Heave_Natural_Frequency: 상하 흔들림(Heave)의 고유 주파수.
        [0.1, 1.0],  # 5. Pitch_Natural_Frequency: 앞뒤 흔들림(Pitch)의 고유 주파수.

        # --- 스펙트럼 피크 값 및 주파수 ---
        [0.1, 1.0],  # 6. Heave_Peak_Frequency: Heave 응답 스펙트럼의 피크 주파수.
        [0, 200],  # 7. Heave_Peak (m^2/Hz): Heave 응답 스펙트럼의 피크 값. 실패 기준이 120.07이므로 200으로 설정.
        [0.1, 1.0],  # 8. Pitch_Peak_Frequency: Pitch 응답 스펙트럼의 피크 주파수.
        [0, 10],  # 9. Pitch_Peak (deg^2/Hz): Pitch 응답 스펙트럼의 피크 값. 실패 기준이 3.65이므로 10으로 설정.
        [0.1, 1.0],  # 10. Wave_Peak_Frequency: 파도 스펙트럼의 피크 주파수.
        [0, 200],  # 11. Wave_Peak (m^2/s): 파도 스펙트럼의 피크 값.

        # --- 안정성 지표 ---
        [0, 1e12]  # 12. C_55: Pitch 감쇠 계수. 매우 큰 값을 가질 수 있어 범위를 넓게 설정.
    ]

    state_bounds = var_bounds + raft_results_bounds

    # --- 강화학습 모듈 생성 ---
    rl_agent = MODDPG_Agent(STATE_DIM, ACTION_DIM, ACTION_MAX, state_bounds)

    LOAD_WEIGHTS = True
    WEIGHTS_FILENAME = "saved_model_weights"
    if LOAD_WEIGHTS:
        rl_agent.load_weights(WEIGHTS_FILENAME)

    all_trajectories = []
    final_solutions = []
    failed_start_points = []

    lower_bounds = [b[0] for b in var_bounds]
    upper_bounds = [b[1] for b in var_bounds]

    sampler = qmc.LatinHypercube(d=len(var_bounds))
    unit_samples = sampler.random(n=M)
    all_start_points = qmc.scale(unit_samples, lower_bounds, upper_bounds)

    logging.info(f"LHS로 생성된 {M}개의 시작점:")
    logging.info(np.round(all_start_points, 2))

    change_scale = np.array([b[1] - b[0] for b in var_bounds]) * 0.05 ## 0.05 to 0.02
    patience = 5
    tolerance = 1e-4

    # --- 2단계 최적화 루프 ---
    optimization_phases = [
        {"name": "1단계 (넓은 탐색)", "points": all_start_points},
        {"name": "2단계 (실패 지점 재도전)", "points": failed_start_points}
    ]
    total_run_counter = 0
    total_start_time = time.time()

    for phase_info in optimization_phases:
        phase_name = phase_info["name"]
        start_points_for_phase = phase_info["points"]

        if len(start_points_for_phase) == 0:
            continue

        logging.info(f"\n{'#' * 25} {phase_name} 시작 {'#' * 25}")

        for m, start_point in enumerate(start_points_for_phase):
            total_run_counter += 1
            logging.info(f"\n{'=' * 20} 최적화 시도 [{total_run_counter}] 시작 ({phase_name}) {'=' * 20}")
            m_start_time = time.time()

            objective_history = deque(maxlen=patience)
            current_trajectory = []
            run_failed_at_least_once = False

            results = run_raft_module(start_point)
            if not results["simulation_success"]:
                logging.info("  [메인 루프] 초기 시작점에서 시뮬레이션 실패.")
                if phase_name == "1단계 (넓은 탐색)":
                    failed_start_points.append(start_point)
                all_trajectories.append(current_trajectory)
                continue

            result_values = [
                results['mass'], results['nacelle_accel'], results['pitch_max'],
                results['heave_natural_frequency'], results['pitch_natural_frequency'],
                results['heave_peak_frequency'], results['heave_peak'],
                results['pitch_peak_frequency'], results['pitch_peak'],
                results['wave_peak_frequency'], results['wave_peak'],
                results['C_55']
            ]

            current_state = np.concatenate([start_point, result_values])
            current_trajectory.append(current_state)

            for t in range(T):
                t_start_time = time.time()

                prev_mass = current_state[7] # results['mass']
                prev_pitch_peak = current_state[15] # results['pitch_peak']
                prev_heave_peak = current_state[13] # results['heave_peak']
                prev_heave_nat_freq = current_state[10] # results['heave_natural_frequency']
                prev_pitch_nat_freq = current_state[11] # results['pitch_natural_frequency']
                prev_wave_peak_freq = current_state[16] # results['wave_peak_frequency']
                prev_C55 = current_state[18] # results['C_55']

                action = rl_agent.select_action(current_state)
                current_design = current_state[:NUM_DESIGN_VARIABLES]

                objective_history.append(current_state[7])
                if len(objective_history) == patience and np.std(objective_history) < tolerance:
                    logging.info(f"  [재탐색 시작] t={t+1}에서 수렴 감지.")
                    if len(current_trajectory) > 1:
                        descent_direction = -(current_trajectory[-1][:NUM_DESIGN_VARIABLES] - current_trajectory[-2][
                                                                                              :NUM_DESIGN_VARIABLES])
                        if np.linalg.norm(descent_direction) > 0:
                            descent_direction /= np.linalg.norm(descent_direction)
                    else:
                        descent_direction = np.zeros(ACTION_DIM)

                    w1 = 0.8
                    w2 = 0.2
                    random_direction = np.random.randn(ACTION_DIM)
                    if np.linalg.norm(random_direction) > 0:
                        random_direction /= np.linalg.norm(random_direction)

                    re_exploration_action = (w1 * descent_direction + w2 * random_direction)
                    next_design_raw = current_design + re_exploration_action * change_scale * 5
                    objective_history.clear()
                else:
                    next_design_raw = current_design + action * change_scale

                next_design = check_and_clip_constraints(next_design_raw, var_bounds)
                results = run_raft_module(next_design)

                done_for_learning = False
                scalar_reward = 0

                # C_55 제약조건 계산
                h_draft_val = next_design[4]
                h_freeboard_val = next_design[3]
                c55_limit = 3000000 * (170 - ((h_draft_val + h_freeboard_val) * 0.1714 - h_draft_val) / (6 * 180 / np.pi))

                if next_design[1] <= next_design[2]:
                    logging.info(
                        f"  [시나리오 실패] 기하학적 제약 위반: D_OffsetCol({next_design[1]:.2f}) <= D_Pontoons({next_design[2]:.2f})")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif next_design[2] / 2 >= next_design[5]:
                    logging.info(
                        f"  [시나리오 실패] 기하학적 제약 위반: H_Pontoons({next_design[5]:.2f}) <= D_Pontoons/2({next_design[2] / 2:.2f})")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif next_design[4] <= (0.5 * next_design[2] + next_design[5]):
                    logging.info(
                        f"  [시나리오 실패] 기하학적 제약 위반: H_Draft({next_design[4]:.2f}) <= D_Pontoons/2 + H_Pontoons({0.5 * next_design[2] + next_design[5]:.2f})")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif results['C_55'] <= c55_limit:
                    logging.info(f"  [시나리오 실패] C_55 제약 위반: C_55({results['C_55']:.2f}) <= Limit({c55_limit:.2f})")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif results['nacelle_accel'] > 2.0:
                    logging.info(f"  [시나리오 실패] Nacelle Acceleration ({results['nacelle_accel']:.2f})이 2.0을 초과했습니다.")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif abs(results['pitch_max']) > 6.0:
                    logging.info(f"  [시나리오 실패] Max Pitch angle ({results['pitch_max']:.2f})이 6.0도를 초과했습니다.")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif results['pitch_peak'] > 3.6579:
                    logging.info(f"  [시나리오 실패] Pitch peak ({results['pitch_peak']:.4f})이 3.6579를 초과했습니다.")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                elif results['heave_peak'] > 120.0768:
                    logging.info(f"  [시나리오 실패] Heave peak ({results['heave_peak']:.4f})이 120.0768을 초과했습니다.")
                    scalar_reward = -100;
                    done_for_learning = True;
                    run_failed_at_least_once = True
                else:
                    wave_freq = results['wave_peak_frequency']
                    if wave_freq > 0:
                        if (0.8 * wave_freq) <= results['pitch_natural_frequency'] <= (1.2 * wave_freq):
                            logging.info(
                                f"  [시나리오 실패] Pitch 공진 위험: f_pitch({results['pitch_natural_frequency']:.2f})가 f_wave({wave_freq:.2f})의 ±20% 범위 내에 있습니다.")
                            scalar_reward = -100;
                            done_for_learning = True;
                            run_failed_at_least_once = True
                        elif (0.8 * wave_freq) <= results['heave_natural_frequency'] <= (1.2 * wave_freq):
                            logging.info(
                                f"  [시나리오 실패] Heave 공진 위험: f_heave({results['heave_natural_frequency']:.2f})가 f_wave({wave_freq:.2f})의 ±20% 범위 내에 있습니다.")
                            scalar_reward = -100;
                            done_for_learning = True;
                            run_failed_at_least_once = True


                if not done_for_learning:
                    reward_mass = (prev_mass - results['mass']) / 1000.0
                    current_dist_pitch = abs(results['pitch_natural_frequency'] - results['wave_peak_frequency'])
                    current_dist_heave = abs(results['heave_natural_frequency'] - results['wave_peak_frequency'])
                    prev_dist_pitch = abs(prev_pitch_nat_freq - prev_wave_peak_freq)
                    prev_dist_heave = abs(prev_heave_nat_freq - prev_wave_peak_freq)
                    reward_res_pitch = current_dist_pitch - prev_dist_pitch
                    reward_res_heave = current_dist_heave - prev_dist_heave
                    reward_resonance = reward_res_pitch + reward_res_heave
                    reward_pitch_peak = (prev_pitch_peak - results['pitch_peak']) * 10
                    reward_heave_peak = (prev_heave_peak - results['heave_peak']) * 10
                    w_mass = 1.3;
                    w_resonance = 0.3;
                    w_pitch_peak = 0.5;
                    w_heave_peak = 0.2
                    scalar_reward = (w_mass * reward_mass + w_resonance * reward_resonance +
                                     w_pitch_peak * reward_pitch_peak + w_heave_peak * reward_heave_peak)

                if not results["simulation_success"]:
                    scalar_reward = -100; done_for_learning = True; run_failed_at_least_once = True
                    logging.info(f"  [시나리오 실패] RAFT 해석 실패 : 시뮬레이션의 RAFT 활용 응답 해석에 실패했습니다.")


                next_result_values = [
                    results['mass'], results['nacelle_accel'], results['pitch_max'],
                    results['heave_natural_frequency'], results['pitch_natural_frequency'],
                    results['heave_peak_frequency'], results['heave_peak'],
                    results['pitch_peak_frequency'], results['pitch_peak'],
                    results['wave_peak_frequency'], results['wave_peak'],
                    results['C_55']
                ]

                next_state = np.concatenate([next_design, next_result_values])

                is_terminal_for_learning = done_for_learning or (t == T - 1)

                rl_agent.replay_buffer.store_transition(current_state, action, scalar_reward, next_state,
                                                        is_terminal_for_learning)
                rl_agent.update(batch_size=100)
                current_state = next_state
                current_trajectory.append(current_state)

                t_end_time = time.time()
                logging.info(
                    f"  [메인 루프] m={total_run_counter} //  t={t + 1}: 보상={scalar_reward:.2f}, 질량={current_state[7]:.2f}, 가속도={current_state[8]:.2f} (소요 시간: {t_end_time - t_start_time:.2f}s)")

                if done_for_learning and not CONTINUE_ON_FAILURE:
                    logging.info("  [조기 종료] 시나리오 실패로 인해 최적화 시도를 중단합니다.")
                    break

            m_end_time = time.time()
            logging.info(f"최적화 시도 [{total_run_counter}] 종료. (소요 시간: {m_end_time - m_start_time:.2f}s)")

            if run_failed_at_least_once and phase_name == "1단계 (넓은 탐색)":
                is_already_failed = any(np.array_equal(start_point, fp) for fp in failed_start_points)
                if not is_already_failed:
                    failed_start_points.append(start_point)

            # [수정] t루프를 끝까지 돌았거나, 중간에 실패하지 않았을 때만 최종 해로 간주
            if not run_failed_at_least_once:
                final_solutions.append(current_state)

            all_trajectories.append(current_trajectory)

            # ... (개별 CSV 저장 로직은 동일) ...
            logging.info(f"\n--- 최적화 시도 [{total_run_counter}]의 과정을 CSV 파일로 저장합니다. ---")
            today_date = datetime.now().strftime("%Y%m%d")
            # [수정] CSV 저장 폴더 생성
            output_folder = "results"
            os.makedirs(output_folder, exist_ok=True)
            filename = f"{output_folder}/{today_date}_run_{total_run_counter}.csv"
            header = ['T'] + ['D_MainCol', 'D_OffsetCol', 'D_Pontoons', 'H_Freeboard', 'H_Draft', 'H_Pontoons',
                              'R_MainOffset',
                              'Mass', 'Nacelle_Accel', 'Pitch_Max', 'Heave_Natural_Freq', 'Pitch_Natural_Freq',
                              'Heave_Peak_Freq', 'Heave_Peak', 'Pitch_Peak_Freq', 'Pitch_Peak',
                              'Wave_Peak_Freq', 'Wave_Peak', 'C_55']
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                for t_idx, state in enumerate(current_trajectory):
                    row = [t_idx + 1] + list(np.round(state, 4))
                    writer.writerow(row)
            logging.info(f"'{filename}' 저장이 완료되었습니다.")

    total_end_time = time.time()
    logging.info(f"\n{'=' * 20} 전체 최적화 종료 ({total_run_counter}번의 시도) {'=' * 20}")
    logging.info(f"총 소요 시간: {total_end_time - total_start_time:.2f}s")

    rl_agent.save_weights(WEIGHTS_FILENAME)

    if final_solutions:
        logging.info("\n--- 최종 파레토 전선 그래프를 생성하고 'pareto_front_with_trajectories.png' 파일로 저장합니다. ---")

        final_solutions_np = np.array(final_solutions)

        plt.figure(figsize=(12, 8))

        for i, trajectory in enumerate(all_trajectories):
            if len(trajectory) > 1:
                traj_np = np.array(trajectory)

                valid_trajectory = traj_np[traj_np[:, 7] < 1e9]

                if len(valid_trajectory) > 1:
                    objectives = valid_trajectory[:, 7:9]
                    plt.plot(objectives[:, 0], objectives[:, 1], 'o-', markersize=3, alpha=0.4,
                             label=f'Run {i + 1}' if len(all_trajectories) <= 15 else None)

        valid_final_solutions = final_solutions_np[final_solutions_np[:, 7] < 1e9]

        if valid_final_solutions.size > 0:
            pareto_front_solutions = get_pareto_front(valid_final_solutions)

            start_masses = []
            start_accels = []
            for sp in all_start_points:
                res = run_raft_module(sp)
                if res['simulation_success']:
                    start_masses.append(res['mass'])
                    start_accels.append(res['nacelle_accel'])

            plt.scatter(start_masses, start_accels, c='green', s=100, marker='X', label='Start Points', zorder=5)

            if pareto_front_solutions.size > 0:
                pareto_objectives = pareto_front_solutions[:, 7:9]
                plt.plot(pareto_objectives[:, 0], pareto_objectives[:, 1], 'o-', c='black', linewidth=3, markersize=8,
                         label='Pareto Front', zorder=10)

        plt.title('Optimization Trajectories and Pareto Front')
        plt.xlabel('Platform Mass (kg)')
        plt.ylabel('Max Nacelle Acceleration (m/s^2)')
        plt.grid(True)
        if len(all_trajectories) <= 15:
            plt.legend()
        plt.savefig('pareto_front_with_trajectories.png')
        # plt.show()

        logging.info("그래프 생성이 완료되었습니다.")
    else:
        logging.info("\n--- 유효한 최종 해가 없어 파레토 전선 그래프를 생성할 수 없습니다. ---")

