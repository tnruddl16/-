"""이번 달 난방비 — 기능 1~3: 월간 요금 예측, 설정 온도 비교 및 예산 맞춤 계획."""
from pathlib import Path
import math
import joblib
import pandas as pd
from train_v2 import add_features

DATA = Path(__file__).resolve().parent / 'data'
REGIONS = dict(zip([11,21,22,23,24,25,26,29,31,32,33,34,35,36,37,38,39], '서울 부산 대구 인천 광주 대전 울산 세종 경기 강원 충북 충남 전북 전남 경북 경남 제주'.split()))
HOUSING = dict(enumerate(['일반단독주택','다가구단독주택','영업겸용단독주택','연립주택','다세대주택','아파트','비거주용건물내주택','오피스텔','고시원및고시텔','기타'],1))
WINDOW = {1:'이중창문',2:'단창'}


def number(prompt, low, high, integer=False):
    while True:
        try:
            n = float(input(prompt + ': '))
            if math.isfinite(n) and low <= n <= high and (not integer or n.is_integer()):
                return int(n) if integer else n
        except ValueError:
            pass
        print(f'{low}~{high} 사이의 유효한 숫자를 입력하세요.')


def choice(prompt, options):
    print(prompt + ' — ' + ' / '.join(f'{k}: {v}' for k,v in options.items()))
    while True:
        try:
            k = int(input('번호: '))
            if k in options:
                return k
        except ValueError:
            pass
        print('목록에 있는 번호를 입력하세요.')


def collect(bundle):
    print('\n도시가스 주난방 가구 대상입니다. 지난 두 달 사용량은 고지서 기준입니다.')
    months = bundle['supported_months']
    return dict(month=choice('예측 대상 월', {m:f'{m}월' for m in months}),
                region=choice('거주 지역', REGIONS), housing_type=choice('주택 유형', HOUSING),
                built_year=number('준공 연도', 1800, 2023, True),
                area=number('전용면적(㎡)', 1, 1000), people=number('가구원 수', 1, 30, True),
                heated_rooms=number('난방하는 방 수', 0, 30, True), window_type=choice('창문 종류', WINDOW),
                home_temp=number('재실 시 설정 온도(℃)', 0, 40), away_temp=number('외출 시 설정 온도(℃)', 0, 40),
                lag1=number('지난달 도시가스 사용량(㎥)', 0, 100000), lag2=number('지지난달 도시가스 사용량(㎥)', 0, 100000))


def predict(bundle, values):
    frame = add_features(pd.DataFrame([values]))
    return max(0.0, float(bundle['model'].predict(frame[bundle['features']])[0]))


def compare_temperatures(bundle, values, rate, fixed):
    # 다른 입력은 고정하고 재실 시 설정 온도만 변경한다.
    baseline = predict(bundle, values) * rate + fixed
    print('\n=== 난방 설정 온도별 예상 요금 비교 ===')
    print('설정 온도 | 예상 사용량(㎥) | 예상 요금(원) | 현재 대비 차이(원)')
    for delta in (0, -1, -2, -3, 1):
        temp = values['home_temp'] + delta
        if not 18 <= temp <= 28 and delta != 0:
            continue
        scenario = dict(values, home_temp=temp)
        usage = predict(bundle, scenario)
        cost = usage * rate + fixed
        print(f'{temp:5.1f}℃ | {usage:14.2f} | {cost:12,.0f} | {cost-baseline:+,.0f}')
    print('다른 조건을 고정한 모델 예측값의 비교이며, 실제 절약 효과를 보장하지 않습니다.')
    print('과거 사용량과 외출 시 설정 온도는 동일하게 유지했습니다.')


def budget_plan(bundle, values, rate, fixed):
    # 사용자가 정한 온도 범위에서 1도 간격으로 예상 요금을 계산한다.
    budget = number('이번 달 도시가스 요금 예산(원)', 0, 10000000)
    low = number('희망 최저 실내 온도(℃)', 18, 28, True)
    high = number('희망 최고 실내 온도(℃)', low, 28, True)
    results = []
    for temp in range(low, high + 1):
        usage = predict(bundle, dict(values, home_temp=temp))
        cost = usage * rate + fixed
        results.append((temp, usage, cost))
    print('\n=== 예산 맞춤형 난방 계획 ===')
    print(f'예산: {budget:,.0f}원')
    print('설정 온도 | 예상 사용량(㎥) | 예상 요금(원) | 예산 잔액(원)')
    for temp, usage, cost in results:
        print(f'{temp:5d}℃ | {usage:14.2f} | {cost:12,.0f} | {budget-cost:+,.0f}')
    feasible = [r for r in results if r[2] <= budget]
    if feasible:
        # 예산을 충족하는 후보 중 현재 설정 온도에 가장 가까운 조건을 선택한다.
        temp, usage, cost = min(feasible, key=lambda r: (abs(r[0]-values['home_temp']), r[2]))
        print(f'예산 내 추천 후보: {temp}℃ / 예상 요금 {cost:,.0f}원')
        print(f'예상 예산 잔액: {budget-cost:,.0f}원')
    else:
        temp, usage, cost = min(results, key=lambda r: r[2])
        print('희망 온도 범위에서 예산을 충족하는 조건이 없습니다.')
        print(f'최저 예상 요금 후보: {temp}℃ / {cost:,.0f}원')
        print(f'예상 초과 금액: {cost-budget:,.0f}원')
    print('추천은 모델의 추정치이며 실제 요금이나 절약 효과를 보장하지 않습니다.')
    print('과거 사용량 및 외출 온도는 고정했습니다. 취사·온수 사용량도 포함될 수 있습니다.')


def main():
    path = DATA / 'model_v2.joblib'
    if not path.exists():
        path = DATA / 'model.joblib'
    if not path.exists():
        print('모델 파일이 없습니다. python train.py를 먼저 실행하세요.')
        return
    base_bundle = joblib.load(path)
    advanced_path = DATA / 'model_v3.joblib'
    advanced = joblib.load(advanced_path) if advanced_path.exists() else None
    while True:
        print('\n=== 이번 달 난방비 ===\n1. 월간 도시가스 요금 예측\n2. 난방 설정 온도별 예상 요금 비교\n3. 예산 맞춤형 난방 계획\n0. 종료')
        menu = input('기능 선택: ').strip()
        if menu == '0':
            break
        if menu not in ('1', '2', '3'):
            print('1, 2, 3 또는 0을 입력하세요.')
            continue
        bundle = base_bundle
        values = collect(bundle)
        if advanced is not None and values['month'] > 3:
            print('추가 과거 사용량을 입력하면 확장 모델을 사용할 수 있습니다.')
            if input('올해 1월부터 지난달까지 고지서가 모두 있습니까? (y/n): ').strip().lower() == 'y':
                for lag in range(3, 12):
                    month = values['month'] - lag
                    values[f'lag{lag}'] = number(f'{month}월 도시가스 사용량(㎥)', 0, 100000) if month >= 1 else float('nan')
                bundle = advanced
        print('사용 모델:', bundle['name'])
        rate = number('고지서 기준 환산 사용요금 단가(원/㎥, 세금 포함)', 0, 100000)
        fixed = number('월 기본요금 등 고정비(원, 세금 포함)', 0, 1000000)
        if menu == '3':
            budget_plan(bundle, values, rate, fixed)
            continue
        if menu == '2':
            compare_temperatures(bundle, values, rate, fixed)
            continue
        usage = predict(bundle, values)
        print(f'예상 도시가스 사용량: {usage:.2f}㎥')
        print(f'예상 도시가스 요금: {usage * rate + fixed:,.0f}원')
        print('2023년 조사 기반 추정치입니다. 취사·온수 사용량도 포함될 수 있으며 실제 청구액과 다를 수 있습니다.')
        print('학습 범위 밖의 주택이나 소비 패턴에서는 오차가 커질 수 있습니다.')


if __name__ == '__main__':
    main()
