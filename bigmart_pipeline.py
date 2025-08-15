import argparse, warnings, numpy as np, pandas as pd
from math import sqrt
from dataclasses import dataclass
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder, KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 24
np.random.seed(SEED)

# ---------- optional model imports ----------
def _catboost():
    try:
        from catboost import CatBoostRegressor
        return CatBoostRegressor
    except Exception:
        return None

def _lgbm():
    try:
        import lightgbm as lgb
        return lgb
    except Exception:
        return None

def _xgb():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor
    except Exception:
        return None

# ---------- helper: create OneHotEncoder compatible with any sklearn ----------
def _ohe():
    try:
        # new sklearn uses sparse_output
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        # old sklearn uses sparse
        return OneHotEncoder(handle_unknown='ignore', sparse=False)

# ---------- preprocessing / feature engineering ----------
@dataclass
class BigMartPrep(BaseEstimator, TransformerMixin):
    reference_year: int = 2013
    mrp_bins: int = 4

    def fit(self, X, y=None):
        X = X.copy()

        # item-level medians for imputations
        if {'Item_Identifier','Item_Visibility'}.issubset(X.columns):
            vis = X['Item_Visibility'].astype(float)
            vis = vis.mask(vis == 0, np.nan)
            self.item_vis_med_ = vis.groupby(X['Item_Identifier']).median()
            self.global_vis_med_ = vis.median()
        else:
            self.item_vis_med_ = pd.Series(dtype=float); self.global_vis_med_ = np.nan

        if {'Item_Identifier','Item_Weight'}.issubset(X.columns):
            w = X['Item_Weight'].astype(float)
            self.item_w_med_ = w.groupby(X['Item_Identifier']).median()
            self.global_w_med_ = w.median()
        else:
            self.item_w_med_ = pd.Series(dtype=float); self.global_w_med_ = np.nan

        # Outlet_Size mode by Outlet_Type
        if {'Outlet_Size','Outlet_Type'}.issubset(X.columns):
            grp = X.groupby('Outlet_Type')['Outlet_Size'].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
            self.size_by_type_ = grp
            self.size_global_ = X['Outlet_Size'].mode().iloc[0] if not X['Outlet_Size'].mode().empty else 'Medium'
        else:
            self.size_by_type_ = pd.Series(dtype=object); self.size_global_ = 'Medium'

        # MRP quantile bins
        self.kbins_ = None
        if 'Item_MRP' in X.columns:
            kb = KBinsDiscretizer(n_bins=self.mrp_bins, encode='ordinal', strategy='quantile')
            kb.fit(X[['Item_MRP']].astype(float))
            self.kbins_ = kb
        return self

    def transform(self, X):
        X = X.copy()

        # normalize fat labels
        if 'Item_Fat_Content' in X.columns:
            s = (X['Item_Fat_Content'].astype(str)
                 .str.replace('[^A-Za-z]+','', regex=True).str.lower()
                 .replace({'lowfat':'Low Fat','lf':'Low Fat','reg':'Regular','regular':'Regular'}))
            s = s.replace({'low fat':'Low Fat'})
            X['Item_Fat_Content'] = s

        # category from identifier
        if 'Item_Identifier' in X.columns:
            X['Item_Category'] = X['Item_Identifier'].astype(str).str[:2].map({'FD':'Food','DR':'Drinks','NC':'Non-Consumable'})
        else:
            X['Item_Category'] = 'Unknown'

        # non-consumables → Non-Edible
        if 'Item_Fat_Content' in X.columns:
            X.loc[X['Item_Category']=='Non-Consumable','Item_Fat_Content'] = 'Non-Edible'

        # visibility imputations + mean-ratio
        if 'Item_Visibility' in X.columns:
            X['Item_Visibility'] = X['Item_Visibility'].astype(float)
            X.loc[X['Item_Visibility']==0,'Item_Visibility'] = np.nan
            if 'Item_Identifier' in X.columns:
                X['Item_Visibility'] = X['Item_Visibility'].fillna(X['Item_Identifier'].map(self.item_vis_med_))
            X['Item_Visibility'] = X['Item_Visibility'].fillna(self.global_vis_med_)
            item_mean_vis = X.groupby('Item_Identifier')['Item_Visibility'].transform('mean')
            X['Visibility_MeanRatio'] = (X['Item_Visibility'] / item_mean_vis.replace(0,np.nan)).replace([np.inf,-np.inf], np.nan).fillna(1.0)

        # weight imputations
        if 'Item_Weight' in X.columns:
            X['Item_Weight'] = X['Item_Weight'].astype(float)
            if 'Item_Identifier' in X.columns:
                X['Item_Weight'] = X['Item_Weight'].fillna(X['Item_Identifier'].map(self.item_w_med_))
            X['Item_Weight'] = X['Item_Weight'].fillna(self.global_w_med_)

        # outlet size imputations
        if 'Outlet_Size' in X.columns:
            X['Outlet_Size'] = X['Outlet_Size'].where(~X['Outlet_Size'].isna(), X['Outlet_Type'].map(self.size_by_type_))
            X['Outlet_Size'] = X['Outlet_Size'].fillna(self.size_global_)

        # outlet age
        if 'Outlet_Establishment_Year' in X.columns:
            X['Outlet_Years'] = self.reference_year - X['Outlet_Establishment_Year'].astype(int)

        # simple logs for skew
        if 'Item_MRP' in X.columns: X['Log_MRP'] = np.log1p(X['Item_MRP'].astype(float))
        if 'Item_Visibility' in X.columns: X['Log_Visibility'] = np.log1p(X['Item_Visibility'].astype(float))
        if 'Item_Weight' in X.columns: X['Log_Weight'] = np.log1p(X['Item_Weight'].astype(float))

        # mrp bins
        X['MRP_Bin'] = self.kbins_.transform(X[['Item_MRP']]).astype(int).ravel() if self.kbins_ is not None and 'Item_MRP' in X.columns else 0
        return X

class DynamicEncoder(BaseEstimator, TransformerMixin):
    """OHE for categoricals; passthrough numerics. Small-cardinality ints treated as categorical."""
    def fit(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(include=['object']).columns.tolist()
        small_ints = [c for c in X.columns if str(X[c].dtype).startswith(('int','uint')) and X[c].nunique()<=20]
        for c in small_ints:
            if c not in self.cat_cols_: self.cat_cols_.append(c)
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_ and c not in ['Item_Identifier','Outlet_Identifier']]
        self.ct_ = ColumnTransformer([
            ('num', 'passthrough', self.num_cols_),
            ('cat', _ohe(), self.cat_cols_)
        ], remainder='drop', verbose_feature_names_out=False)
        self.ct_.fit(X, y); return self
    def transform(self, X): return self.ct_.transform(X)
    def feature_names(self):
        return self.num_cols_ + self.ct_.named_transformers_['cat'].get_feature_names_out(self.cat_cols_).tolist()

# ---------- model builder ----------
def build_model(choice='auto'):
    CatBoostRegressor = _catboost()
    lgb = _lgbm()
    XGBRegressor = _xgb()

    if choice=='auto':
        if CatBoostRegressor is not None:
            return CatBoostRegressor(iterations=2000, learning_rate=0.05, depth=8, loss_function='RMSE', random_seed=SEED, verbose=0), 'catboost'
        if lgb is not None:
            return lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, random_state=SEED), 'lgbm'
        if XGBRegressor is not None:
            return XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, objective='reg:squarederror', random_state=SEED, n_jobs=-1), 'xgb'
        return HistGradientBoostingRegressor(learning_rate=0.06, max_depth=8, max_bins=255, min_samples_leaf=20, l2_regularization=0.1, random_state=SEED), 'hgb'
    if choice=='catboost':
        if CatBoostRegressor is None: raise ImportError("catboost not installed")
        return CatBoostRegressor(iterations=2000, learning_rate=0.05, depth=8, loss_function='RMSE', random_seed=SEED, verbose=0), 'catboost'
    if choice=='lgbm':
        if lgb is None: raise ImportError("lightgbm not installed")
        return lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, random_state=SEED), 'lgbm'
    if choice=='xgb':
        if XGBRegressor is None: raise ImportError("xgboost not installed")
        return XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, objective='reg:squarederror', random_state=SEED, n_jobs=-1), 'xgb'
    if choice=='hgb':
        return HistGradientBoostingRegressor(learning_rate=0.06, max_depth=8, max_bins=255, min_samples_leaf=20, l2_regularization=0.1, random_state=SEED), 'hgb'
    raise ValueError("Unknown model")

# ---------- CV (manual RMSE: avoids 'squared' kw arg issue) ----------
def kfold_cv(pipe, X, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scores = []
    for fold, (tr, va) in enumerate(kf.split(X, y), 1):
        p = clone(pipe)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.fit(X.iloc[tr], y.iloc[tr])
            pred = p.predict(X.iloc[va])
        rmse = sqrt(mean_squared_error(y.iloc[va], pred))
        print(f"[Fold {fold}] RMSE={rmse:.4f}")
        scores.append(rmse)
    return np.array(scores)

# ---------- run ----------
def run(train_path, test_path, out_path, model_choice='auto'):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if 'Item_Outlet_Sales' not in train.columns:
        raise KeyError("Target 'Item_Outlet_Sales' missing in train.")

    y = train['Item_Outlet_Sales'].astype(float)
    X = train.drop(columns=['Item_Outlet_Sales'])
    X_test = test.copy()

    prep = BigMartPrep()
    enc = DynamicEncoder()
    model, name = build_model(model_choice)
    pipe = Pipeline([('prep', prep), ('enc', enc), ('model', model)])

    print(f"Model: {name} | Metric: RMSE | CV: 5-fold")
    scores = kfold_cv(pipe, X, y, n_splits=5)
    print(f"CV RMSE mean={scores.mean():.4f}  std={scores.std():.4f}")
    with open('cv_metrics.txt','w') as f:
        f.write(f"Model: {name}\nCV RMSE mean={scores.mean():.6f} std={scores.std():.6f}\nFolds: {scores.tolist()}\n")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)

    # optional: save expanded feature names
    try:
        feats = pipe.named_steps['enc'].feature_names()
        with open('feature_names.txt','w') as f:
            f.write('\n'.join(feats))
    except Exception:
        pass

    preds = pipe.predict(X_test)
    preds = np.maximum(preds, 0)  # sales can’t be negative

    sub = pd.DataFrame({
        'Item_Identifier': X_test['Item_Identifier'],
        'Outlet_Identifier': X_test['Outlet_Identifier'],
        'Item_Outlet_Sales': preds
    })
    sub.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return scores.mean()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--model', default='auto', choices=['auto','catboost','lgbm','xgb','hgb'])
    args = ap.parse_args()
    run(args.train, args.test, args.out, model_choice=args.model)

if __name__ == "__main__":
    main()
