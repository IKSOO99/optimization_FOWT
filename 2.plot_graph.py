import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------------------------------------------------
# 사용자 설정 변수 (User Configuration)
# -----------------------------------------------------------------------------
# 1.3: 최적화 결과 CSV 파일들이 저장된 폴더 경로를 지정합니다.
CSV_FOLDER_PATH = '250922_1800'  # 현재 폴더를 의미. 예: 'results/20250911'

# 1.1: 그래프의 X축과 Y축으로 사용할 변수 이름을 CSV 헤더와 정확히 일치하게 입력합니다.
# 사용 가능한 변수: 'T', 'D_MainCol', 'D_OffsetCol', 'D_Pontoons', 'H_Freeboard',
# 'H_Draft', 'H_Pontoons', 'R_MainOffset', 'Mass', 'Nacelle_Accel', 'Pitch_Max',
# 'Heave_Natural_Freq', 'Pitch_Natural_Freq', 'Heave_Peak_Freq', 'Heave_Peak',
# 'Pitch_Peak_Freq', 'Pitch_Peak', 'Wave_Peak_Freq', 'Wave_Peak'
X_AXIS_VARIABLE = 'Mass'
Y_AXIS_VARIABLE = 'Nacelle_Accel'

# [수정된 기능] 각 마커 위에 표시할 데이터 라벨 변수를 지정합니다.
# 라벨을 표시하지 않으려면 None 으로 설정하세요.
L_VARIABLE = 'Pitch_Max'  # 예: 'Mass', 'T', None

# 저장될 그래프 이미지 파일의 이름을 지정합니다.
if L_VARIABLE:
    OUTPUT_FILENAME = f'optimization_analysis_plot_X={X_AXIS_VARIABLE}_Y={Y_AXIS_VARIABLE}_L={L_VARIABLE}.png'
else:
    OUTPUT_FILENAME = f'optimization_analysis_plot_X={X_AXIS_VARIABLE}_Y={Y_AXIS_VARIABLE}.png'


# -----------------------------------------------------------------------------
# [오류 수정] 복소수 문자열을 실수로 변환하는 함수
# -----------------------------------------------------------------------------
def complex_str_to_float(value):
    """'(12.3+0j)'와 같은 문자열을 float형 숫자로 변환합니다."""
    if isinstance(value, str):
        try:
            # 괄호와 허수 부분을 제거하고 실수로 변환
            return float(value.strip('()').split('+')[0])
        except ValueError:
            # 변환에 실패하면 NaN(결측치)으로 처리
            return np.nan
    return value


# -----------------------------------------------------------------------------
# 메인 시각화 로직 (Main Visualization Logic)
# -----------------------------------------------------------------------------

def visualize_trajectories(folder_path, x_var, y_var, label_var, output_file):
    """지정된 폴더의 모든 최적화 결과 CSV를 읽어 하나의 그래프로 시각화합니다."""

    # 1.3: 폴더 내의 모든 CSV 파일 경로를 찾습니다.
    csv_files = glob.glob(os.path.join(folder_path, '*.csv'))

    if not csv_files:
        print(f"오류: '{folder_path}' 폴더에서 CSV 파일을 찾을 수 없습니다.")
        return

    plt.figure(figsize=(14, 9))

    print(f"총 {len(csv_files)}개의 최적화 시도 결과를 시각화합니다.")

    # 각 CSV 파일을 순회하며 그래프에 경로를 그립니다.
    for i, file_path in enumerate(csv_files):
        try:
            # CSV 파일을 pandas DataFrame으로 읽어옵니다.
            df = pd.read_csv(file_path)

            # [오류 수정] 모든 열에 대해 복소수 문자열 변환 함수를 적용합니다.
            for col in df.columns:
                if col != 'T':  # 'T'열은 정수이므로 제외
                    df[col] = df[col].apply(complex_str_to_float)

            # 결측치가 된 행들을 제거합니다.
            df.dropna(inplace=True)

            # 1.4: 'Mass' 값이 1e9 이상인 실패 지점을 찾습니다.
            failure_indices = df[df['Mass'] >= 1e9].index
            if not failure_indices.empty:
                # 첫 번째 실패 지점까지만 데이터를 사용합니다.
                first_failure_idx = failure_indices[0]
                df = df.iloc[:first_failure_idx]

            # 유효한 데이터가 남아있는 경우에만 그래프를 그립니다.
            if not df.empty:
                # X축, Y축 데이터를 추출합니다.
                x_data = df[x_var]
                y_data = df[y_var]

                # 경로를 선으로 그립니다. (마커 크기 수정)
                plt.plot(x_data, y_data, 'o-', markersize=2, alpha=0.5,
                         label=f'Run {i + 1}' if len(csv_files) <= 15 else None)

                # 1.2: 시작점 (첫 번째 행)에 초록색 X 마크를 그립니다.
                plt.scatter(x_data.iloc[0], y_data.iloc[0], c='green', s=10, marker='X', zorder=5)

                # [수정] label_var가 지정된 경우에만 라벨을 표시합니다.
                if label_var:
                    label_data = df[label_var]
                    # 각 마커 위에 라벨 변수의 값을 텍스트로 표시합니다.
                    for j in range(len(df)):
                        plt.text(x_data.iloc[j], y_data.iloc[j], f"{label_data.iloc[j]:.1f}", fontsize=7, ha='center',
                                 va='bottom')

        except Exception as e:
            print(f"'{os.path.basename(file_path)}' 파일 처리 중 오류 발생: {e}")

    # 최종 그래프 설정
    # [수정] 라벨 변수 유무에 따라 그래프 제목을 동적으로 변경합니다.
    if label_var:
        plt.title(f'Optimization Trajectories ({y_var} vs. {x_var} with {label_var} Labels)', fontsize=16)
    else:
        plt.title(f'Optimization Trajectories ({y_var} vs. {x_var})', fontsize=16)

    plt.xlabel(x_var, fontsize=12)
    plt.ylabel(y_var, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.ylim(1.8, 2.0)
    # plt.xlim(0, 121)

    # 시작점 마커에 대한 별도 범례 추가
    plt.scatter([], [], c='green', s=120, marker='X', label='Start Points')
    plt.legend(loc='best')

    # 그래프를 이미지 파일로 저장하고 화면에 표시합니다.
    plt.savefig(output_file, dpi=300)
    # plt.show()

    print(f"\n그래프가 '{output_file}' 파일로 저장되었습니다.")


if __name__ == "__main__":
    visualize_trajectories(CSV_FOLDER_PATH, X_AXIS_VARIABLE, Y_AXIS_VARIABLE, L_VARIABLE, OUTPUT_FILENAME)

