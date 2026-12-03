"""기존 가구 분할을 유지하며 당해 연도 과거 사용량을 추가로 활용한다."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from train import FEATURES
from train_v2 import add_features

DATA = Path(__file__).resolve().parent / 'data'
EXTRA = ['recent_mean', 'recent_change', 'usage_per_area', 'temp_difference', 'month_number']
HISTORY = [f'lag{i}' for i in range(3, 12)]


def main():
    df = pd.read_csv(DATA / 'processed.csv').sort_values(['household_id', 'month'])
    group = df.groupby('household_id')
    # 예측 대상 월보다 앞선 실제 사용량만 활용한다. 미래 정보는 넣지 않는다.
    for i in range(3, 12):
        df[f'lag{i}'] = group.gas_usage.shift(i).where(df.month - group.month.shift(i) == i)
    df = add_features(df.dropna(subset=['household_id', 'gas_usage', 'lag1', 'lag2']))
    features = FEATURES + EXTRA + HISTORY
    X, y, g = df[features], df.gas_usage, df.household_id
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(X,y,g))
    # 2023년 초에는 이전 사용량이 없으므로 NaN을 유지한다. HGB는 NaN을 처리할 수 있다.
    model = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=31,
        l2_regularization=5, learning_rate=.07, random_state=42)
    print('추가 과거 사용량 모델 교차검증 중...', flush=True)
    cv = cross_val_score(model, X.iloc[tr], y.iloc[tr], groups=g.iloc[tr],
                         cv=GroupKFold(3), scoring='r2')
    model.fit(X.iloc[tr], y.iloc[tr])
    pred = model.predict(X.iloc[te]).clip(min=0)
    final = {'r2': float(r2_score(y.iloc[te],pred)),
             'mae': float(mean_absolute_error(y.iloc[te],pred)),
             'rmse': float(mean_squared_error(y.iloc[te],pred)**.5)}
    bundle = {'model':model,'features':features,'name':'HistGradientBoosting-history',
              'metrics':final,'supported_months':sorted(df.month.unique().tolist())}
    joblib.dump(bundle, DATA/'model_v3.joblib')
    (DATA/'metrics_v3.json').write_text(json.dumps({'cv_r2':float(cv.mean()),'test_metrics':final},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'교차검증 R²: {cv.mean():.4f}')
    print(f'평가 R²: {final["r2"]:.4f} | MAE: {final["mae"]:.2f} | RMSE: {final["rmse"]:.2f}')
    print('R² 0.8 목표 달성' if final['r2'] >= .8 else 'R² 0.8 목표 미달')
    print('저장: data/model_v3.joblib (기존 모델 유지)')

if __name__ == '__main__':
    main()
