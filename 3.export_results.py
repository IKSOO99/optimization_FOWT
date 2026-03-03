import os
import glob
import pandas as pd
import numpy as np

# -----------------------------------------------------------------------------
# 사용자 설정 변수 (User Configuration)
# -----------------------------------------------------------------------------
# 1. 분석할 최적화 결과 CSV 파일들이 저장된 폴더 경로를 지정합니다.
CSV_FOLDER_PATH = 'results'  # 현재 폴더를 의미. 예: 'results/20250911'

# 2. 최적해를 찾기 위한 조건을 설정합니다.
TARGET_ACCEL_MIN = 1.8
TARGET_ACCEL_MAX = 2.0
PITCH_MAX_LIMIT = 6.0
PITCH_PEAK_LIMIT = 3.6579
HEAVE_PEAK_LIMIT = 120.0768


# -----------------------------------------------------------------------------
# [오류 수정] 복소수 문자열을 실수로 변환하는 함수
# -----------------------------------------------------------------------------
def complex_str_to_float(value):
    """'(12.3+0j)'와 같은 문자열을 float형 숫자로 변환합니다."""
    if isinstance(value, str):
        try:
            # 괄호와 허수 부분을 제거하고 실수로 변환
            return float(value.strip('()').split('+')[0])
        except (ValueError, IndexError):
            # 변환에 실패하면 NaN(결측치)으로 처리
            return np.nan
    return value


# -----------------------------------------------------------------------------
# 메인 분석 로직 (Main Analysis Logic)
# -----------------------------------------------------------------------------

def find_best_design(folder_path, accel_min, accel_max, pitch_max_limit, pitch_peak_limit, heave_peak_limit):
    """
    지정된 폴더의 모든 CSV 파일에서 주어진 조건을 만족하는
    가장 가벼운(Mass가 가장 작은) 설계안을 찾습니다.
    """

    # 폴더 내의 모든 CSV 파일 경로를 찾습니다.
    csv_files = glob.glob(os.path.join(folder_path, '*.csv'))

    if not csv_files:
        print(f"오류: '{folder_path}' 폴더에서 CSV 파일을 찾을 수 없습니다.")
        return

    print(f"총 {len(csv_files)}개의 최적화 결과 파일을 분석합니다...")
    print("--- 검색 조건 ---")
    print(f"  - Mass: 최소화")
    print(f"  - Nacelle_Accel: [{accel_min}, {accel_max}] 범위")
    print(f"  - Pitch_Max: {pitch_max_limit} 이하")
    print(f"  - Pitch_Peak: {pitch_peak_limit} 이하")
    print(f"  - Heave_Peak: {heave_peak_limit} 이하")
    print(f"  - 기하학적 제약 및 공진 회피 조건 충족")
    print("-" * 50)

    candidate_solutions = []

    # 각 CSV 파일을 순회하며 조건에 맞는 해를 찾습니다.
    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            run_number = os.path.basename(file_path).split('_')[-1].split('.')[0]

            # [오류 수정] 데이터 타입 통일
            for col in df.columns:
                if col != 'T':
                    df[col] = df[col].apply(complex_str_to_float)
            df.dropna(inplace=True)

            # 각 행(타임스텝)을 순회합니다.
            for index, row in df.iterrows():
                # 실패 지점 건너뛰기
                if row['Mass'] >= 1e9:
                    continue

                # --- [수정] 모든 제약조건을 확인 ---
                # Performance constraints
                is_accel_ok = accel_min <= row['Nacelle_Accel'] <= accel_max
                is_pitch_max_ok = abs(row['Pitch_Max']) <= pitch_max_limit
                is_pitch_peak_ok = row['Pitch_Peak'] <= pitch_peak_limit
                is_heave_peak_ok = row['Heave_Peak'] <= heave_peak_limit

                # Geometric constraints
                is_geo1_ok = row['D_OffsetCol'] > row['D_Pontoons']
                is_geo2_ok = row['H_Pontoons'] > row['D_Pontoons'] / 2
                is_geo3_ok = row['H_Draft'] > (0.5 * row['D_Pontoons'] + row['H_Pontoons'])

                # Resonance constraints
                wave_freq = row['Wave_Peak_Freq']
                is_pitch_resonance_ok = True
                is_heave_resonance_ok = True
                if wave_freq > 0:
                    is_pitch_resonance_ok = not ((0.8 * wave_freq) <= row['Pitch_Natural_Freq'] <= (1.2 * wave_freq))
                    is_heave_resonance_ok = not ((0.8 * wave_freq) <= row['Heave_Natural_Freq'] <= (1.2 * wave_freq))

                # 모든 조건을 만족하는지 확인
                if all([is_accel_ok, is_pitch_max_ok, is_pitch_peak_ok, is_heave_peak_ok,
                        is_geo1_ok, is_geo2_ok, is_geo3_ok,
                        is_pitch_resonance_ok, is_heave_resonance_ok]):
                    solution_info = [
                                        os.path.basename(file_path),
                                        int(run_number),
                                        int(row['T'])
                                    ] + row.tolist()
                    candidate_solutions.append(solution_info)

        except Exception as e:
            print(f"'{os.path.basename(file_path)}' 파일 처리 중 오류 발생: {e}")

    # --- 최종 결과 분석 ---
    if not candidate_solutions:
        print("\n분석 결과: 주어진 조건을 만족하는 설계안을 찾지 못했습니다.")
        return

    # 후보군들을 pandas DataFrame으로 변환하여 쉽게 처리합니다.
    header = ['Source_File', 'Run', 'T'] + list(pd.read_csv(csv_files[0]).columns)
    candidates_df = pd.DataFrame(candidate_solutions, columns=header)
    candidates_df.to_csv('candidates_solutions.csv', index=True)

    # 'Mass'를 기준으로 오름차순 정렬하여 가장 가벼운 해를 찾습니다.
    best_solution = candidates_df.sort_values(by='Mass', ascending=True).iloc[0]

    print(f"\n분석 완료: 총 {len(candidates_df)}개의 후보 중 최적의 설계안을 찾았습니다.")
    print("=" * 50)
    print("                          < 최적 설계안 정보 >")
    print("-" * 50)
    print(f"발견된 위치: 파일 '{best_solution['Source_File']}', 시도(Run) #{best_solution['Run']}, 시간(T)={best_solution['T']}")
    print("-" * 50)
    print(">>> 목적 함수 값:")
    print(f"    - Platform Mass (kg)         : {best_solution['Mass']:.2f}")
    print(f"    - Max Nacelle Accel (m/s^2)  : {best_solution['Nacelle_Accel']:.4f}")
    print("-" * 50)
    print(">>> 7개 설계 변수:")
    print(f"    - D_MainCol (m)              : {best_solution['D_MainCol']:.4f}")
    print(f"    - D_OffsetCol (m)            : {best_solution['D_OffsetCol']:.4f}")
    print(f"    - D_Pontoons (m)             : {best_solution['D_Pontoons']:.4f}")
    print(f"    - H_Freeboard (m)            : {best_solution['H_Freeboard']:.4f}")
    print(f"    - H_Draft (m)                : {best_solution['H_Draft']:.4f}")
    print(f"    - H_Pontoons (m)             : {best_solution['H_Pontoons']:.4f}")
    print(f"    - R_MainOffset (m)           : {best_solution['R_MainOffset']:.4f}")
    print("-" * 50)
    print(">>> 기타 성능 지표:")
    print(f"    - Max Pitch (deg)            : {best_solution['Pitch_Max']:.4f}")
    print(f"    - Pitch Natural Freq (rad/s) : {best_solution['Pitch_Natural_Freq']:.4f}")
    print(f"    - Pitch Peak (deg^2/Hz)      : {best_solution['Pitch_Peak']:.4f}")
    print(f"    - Heave Natural Freq (rad/s) : {best_solution['Heave_Natural_Freq']:.4f}")
    print(f"    - Heave Peak (m^2/Hz)        : {best_solution['Heave_Peak']:.4f}")
    print(f"    - Wave Peak Freq (rad/s)     : {best_solution['Wave_Peak_Freq']:.4f}")
    print("=" * 50)



if __name__ == "__main__":
    find_best_design(CSV_FOLDER_PATH, TARGET_ACCEL_MIN, TARGET_ACCEL_MAX, PITCH_MAX_LIMIT, PITCH_PEAK_LIMIT,
                     HEAVE_PEAK_LIMIT)

