"""이번 달 난방비: 가구별 월간 도시가스 사용량 회귀 모델 학습."""
from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
NUM = ['area', 'home_temp', 'away_temp', 'people', 'heated_rooms', 'lag1', 'lag2']
CAT = ['region', 'housing_type', 'built_year', 'window_type', 'month']
FEATURES = NUM + CAT


def make_pipeline(model):
    # 결측값 처리는 학습 데이터에서만 기준을 구한다.
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')),
                        ('scale', StandardScaler())])
    category = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                         ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    prep = ColumnTransformer([('num', numeric, NUM), ('cat', category, CAT)])
    return Pipeline([('prep', prep), ('model', model)])


def metrics(model, x, y):
    pred = model.predict(x).clip(min=0)
    return {'r2': float(r2_score(y, pred)),
            'mae': float(mean_absolute_error(y, pred)),
            'rmse': float(mean_squared_error(y, pred) ** 0.5)}


def main():
    path = DATA / 'processed.csv'
    if not path.exists():
        raise FileNotFoundError('data/processed.csv가 없습니다. python preprocess.py를 먼저 실행하세요.')
    df = pd.read_csv(path)
    # 지난 두 달 사용량이 실제로 존재하는 관측치만 사용한다.
    # 2023년 자료만 있으므로 주로 3~12월에 해당한다.
    df = df.dropna(subset=['household_id', 'gas_usage', 'lag1', 'lag2']).copy()
    X, y, groups = df[FEATURES], df['gas_usage'], df['household_id']
    # 같은 가구가 학습용/평가용 데이터에 섞이지 않도록 분리한다.
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
    xtr, xte = X.iloc[tr], X.iloc[te]
    ytr, yte = y.iloc[tr], y.iloc[te]
    gtr = groups.iloc[tr]
    print(f'학습: {len(tr):,}건 ({gtr.nunique():,}가구)', flush=True)
    print(f'최종 평가: {len(te):,}건 ({groups.iloc[te].nunique():,}가구)', flush=True)
    # 학습 데이터 내부의 가구 단위 교차검증으로 모델과 설정을 고른다.
    cv = GroupKFold(n_splits=3)
    candidates = [
        ('Ridge', Ridge(), {'model__alpha': [0.1, 1, 10, 100]}),
        ('RandomForest', RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=1),
         {'model__max_depth': [10, 18, None], 'model__min_samples_leaf': [2, 5, 12], 'model__max_features': [0.7, 1.0]}),
        ('HistGradientBoosting', HistGradientBoostingRegressor(random_state=42),
         {'model__max_iter': [100, 200], 'model__learning_rate': [0.05, 0.1], 'model__max_leaf_nodes': [15, 31, 63], 'model__min_samples_leaf': [20, 40]})
    ]
    results = []
    best = None
    best_score = -float('inf')
    for name, model, params in candidates:
        print(f'\n{name} 학습 및 튜닝 중...', flush=True)
        search = RandomizedSearchCV(make_pipeline(model), params, n_iter=4,
                                    scoring='r2', cv=cv, random_state=42, n_jobs=1,
                                    error_score='raise')
        search.fit(xtr, ytr, groups=gtr)
        score = float(search.best_score_)
        results.append({'model': name, 'cv_r2': score, 'params': search.best_params_})
        print(f'교차검증 R²: {score:.4f} | 최적 설정: {search.best_params_}', flush=True)
        if score > best_score:
            best, best_score, best_name = search.best_estimator_, score, name
    # 최종 평가 데이터는 모델 선택에 사용하지 않는다.
    final = metrics(best, xte, yte)
    print(f'\n최종 선택 모델: {best_name}')
    print(f'최종 평가 R²: {final["r2"]:.4f}')
    print(f'MAE: {final["mae"]:.2f} | RMSE: {final["rmse"]:.2f}')
    print('R² 0.8 목표 달성' if final['r2'] >= 0.8 else 'R² 0.8 목표 미달: 추가 개선 필요')
    # 승인받은 자료의 파생 모델은 공개 가능 여부 확인 전 data 폴더에 저장한다.
    joblib.dump({'model': best, 'features': FEATURES, 'name': best_name,
                 'metrics': final, 'supported_months': sorted(df.month.unique().tolist())}, DATA / 'model.joblib')
    (DATA / 'metrics.json').write_text(json.dumps({'cv_results': results, 'selected_model': best_name,
                                                  'test_metrics': final}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('저장 완료: data/model.joblib, data/metrics.json')


if __name__ == '__main__':
    main()
