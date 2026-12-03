from pathlib import Path
import pandas as pd

# 이 코드가 있는 폴더를 기준으로 원본 데이터 위치를 찾는다.
BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'

def find_file(pattern):
    files = sorted(p for p in DATA.rglob(pattern) if not p.name.startswith('~$'))
    if len(files) != 1:
        raise ValueError(f'{pattern}: 파일이 정확히 하나 필요합니다. 발견: {len(files)}개')
    return files[0]

# 코드북에서 확인한 변수명과 이해하기 쉬운 새 이름
columns = {
    'id_hh': 'household_id',
    'm_r_s14_106_10': 'area',
    'r4_s14_101': 'housing_type',
    's14_city': 'region',
    'm_r2_s14_105': 'built_year',
    's14_203_10': 'home_temp',
    's14_203_20': 'away_temp',
    'g_r6_s14_201_301': 'heating_fuel',
    's14_801': 'people',
    's14_107_10': 'heated_rooms',
    'r_s14_110_20': 'window_type',
}
months = [f's14_cgas_23{m:02d}' for m in range(1, 13)]

# 1. 엑셀 파일에서 필요한 열만 읽는다.
hhd = pd.read_excel(find_file('s14_micro_hhd*.xlsx'), usecols=list(columns))
energy = pd.read_excel(find_file('s14_micro_energy*.xlsx'), usecols=['id_hh'] + months)
print('전체 가구 수:', len(hhd))

# 2. 코드북상 주난방연료 4 = 도시가스
hhd = hhd[hhd['g_r6_s14_201_301'] == 4].copy()
print('도시가스 주난방 가구 수:', len(hhd))

# 3. 가구 식별번호로 결합한다.
df = hhd.merge(energy, on='id_hh', validate='one_to_one').rename(columns=columns)
df = df.drop(columns='heating_fuel')

# 4. 1가구 1행에서 1가구 1개월 1행으로 변환한다.
long = df.melt(id_vars=[c for c in df.columns if c not in months],
               value_vars=months, var_name='month', value_name='gas_usage')
long['month'] = long['month'].str[-2:].astype(int)

# 5. 음수 응답코드는 결측값으로 처리한다. 0 사용량은 유지한다.
for col in long.columns:
    if col != 'household_id':
        long[col] = pd.to_numeric(long[col], errors='coerce')
        long.loc[long[col] < 0, col] = float('nan')
print('\n변수별 결측값 수:')
print(long.isna().sum().to_string())
long = long.dropna(subset=['gas_usage', 'area'])
long = long[long['area'] > 0].copy()

# 6. 이전 달 사용량 생성: 같은 가구의 연속된 달만 사용한다.
long = long.sort_values(['household_id', 'month'])
group = long.groupby('household_id')
for lag in (1, 2):
    previous = group['gas_usage'].shift(lag)
    previous_month = group['month'].shift(lag)
    long[f'lag{lag}'] = previous.where(long['month'] - previous_month == lag)

# 7. 결과는 공개하지 않는 data 폴더 내부에 저장한다.
output = DATA / 'processed.csv'
long.to_csv(output, index=False, encoding='utf-8-sig')
print('\n전처리 완료!')
print('최종 가구 수:', long['household_id'].nunique())
print('최종 월별 관측 수:', len(long))
print('저장 위치:', output)
