from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
def preprocess():
    numeric=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                      ('scale',StandardScaler())])
    cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False,max_categories=32)
    return Pipeline([('preprocess',ColumnTransformer([('num',numeric,list(range(14))),('cat',cat,[14,15,16])])),
                     ('nonconstant',VarianceThreshold())])
