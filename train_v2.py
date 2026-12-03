"""이번 달 난방비: 기존 모델과 파생변수 모델의 가구 단위 교차검증 비교."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from train import FEATURES, NUM, CAT

DATA = Path(__file__).resolve().parent / 'data'


def add_features(df):
    df = df.copy()
    df['recent_mean'] = (df.lag1 + df.lag2) / 2
    df['recent_change'] = df.lag1 - df.lag2
    df['usage_per_area'] = df.lag1 / df.area.where(df.area > 0)
    df['temp_difference'] = df.home_temp - df.away_temp
    df['month_number'] = df.month
    return df


def main():
    df = pd.read_csv(DATA / 'processed.csv').dropna(subset=['household_id','gas_usage','lag1','lag2']).copy()
    df = add_features(df)
    extra = ['recent_mean','recent_change','usage_per_area','temp_difference','month_number']
    features = FEATURES + extra
    X, y, g = df[features], df.gas_usage, df.household_id
    tr, te = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,g))
    prep = ColumnTransformer([
        ('num', Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]), NUM+extra),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]), CAT)])
    candidates = [
        ('ExtraTrees',ExtraTreesRegressor(n_estimators=100,random_state=42,n_jobs=2),{'model__min_samples_leaf':[3,8,15],'model__max_features':[.7,1.0]}),
        ('HistGradientBoosting',HistGradientBoostingRegressor(random_state=42),{'model__max_iter':[200,350],'model__max_leaf_nodes':[15,31],'model__learning_rate':[.05,.1],'model__l2_regularization':[1,5]})]
    baseline = json.loads((DATA/'metrics_v1.json').read_text(encoding='utf-8'))
    best_score = max(r['cv_r2'] for r in baseline['cv_results'])
    best = None
    results = []
    for name, model, params in candidates:
        print(name+' 학습 중...',flush=True)
        search = RandomizedSearchCV(Pipeline([('prep',prep),('model',model)]),params,n_iter=3,cv=GroupKFold(3),scoring='r2',random_state=42,n_jobs=1,error_score='raise')
        search.fit(X.iloc[tr],y.iloc[tr],groups=g.iloc[tr])
        score=float(search.best_score_)
        results.append({'model':name,'cv_r2':score,'params':search.best_params_})
        print(f'교차검증 R²: {score:.4f}',flush=True)
        if score>best_score:
            best,best_score,best_name=search.best_estimator_,score,name
    if best is None:
        print('교차검증 기준 기존 모델 유지:',baseline['selected_model'])
        final=baseline['test_metrics']
    else:
        pred=best.predict(X.iloc[te]).clip(min=0)
        final={'r2':float(r2_score(y.iloc[te],pred)),'mae':float(mean_absolute_error(y.iloc[te],pred)),'rmse':float(mean_squared_error(y.iloc[te],pred)**.5)}
        joblib.dump({'model':best,'features':features,'name':best_name,'metrics':final,'supported_months':sorted(df.month.unique().tolist())},DATA/'model_v2.joblib')
        print('새 모델 저장: data/model_v2.joblib')
    (DATA/'metrics_v2.json').write_text(json.dumps({'cv_results':results,'selected_model':best_name if best is not None else baseline['selected_model'],'test_metrics':final},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'평가 R²: {final["r2"]:.4f} | MAE: {final["mae"]:.2f} | RMSE: {final["rmse"]:.2f}')
    print('기존 model.joblib은 변경하지 않았습니다.')

if __name__=='__main__':
    main()
