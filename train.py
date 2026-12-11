import os
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler



DATA_URL = 'https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv'


# params
alpha = 1.0
n_splits = 5

os.makedirs('models', exist_ok=True)
output_file = f'models/model_alpha={alpha}.bin'

# download data
# df = pd.read_csv(DATA_URL)

df = pd.read_csv('data/Telco-Customer-Churn.csv')

df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_')
df.totalcharges = pd.to_numeric(df.totalcharges, errors='coerce')
df.totalcharges = df.totalcharges.fillna(0)

categorical_all = df.select_dtypes(include=['object', 'str']).columns.tolist()

for c in categorical_all:
    df[c] = df[c].str.lower().str.replace(' ', '_')

df.churn = (df.churn == 'yes').astype(int)


def split_60_20_20(df):

    # train test split
    data  = df.drop(columns='customerid')

    train_val, test = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=df['churn']
    )

    train, val = train_test_split(
        train_val,
        test_size=0.25,
        random_state=42,
        stratify=train_val['churn']
    )


    X_train = train.drop(columns=['churn'])
    y_train = train['churn']

    X_val = val.drop(columns=['churn'])
    y_val = val['churn']

    X_test = test.drop(columns=['churn'])
    y_test = test['churn']

    # Combined training + validation
    X_train_val = train_val.drop(columns=['churn'])
    y_train_val = train_val['churn']


    return X_train, y_train, X_val, y_val, X_test, y_test, X_train_val, y_train_val



def train(X_train, y_train, alpha=alpha):
    
    numerical = X_train.select_dtypes(include='number').columns.tolist()
    categorical = X_train.select_dtypes(include=['object', 'str']).columns.tolist()
    # there are no missing values so will only do scaling for numericals
    numeric_preprocessor=Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_preprocessor = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('numerical', numeric_preprocessor, numerical),
        ('categorical', categorical_preprocessor, categorical)
    ])


    model = make_pipeline(preprocessor, LogisticRegression(max_iter=1000, alpha=alpha))

    model.fit(X_train, y_train)

    return model

def predict(data, model):
    y_pred = model.predict(data)
    return y_pred


# train the model with cross validation

def train_with_cv(X_train_val, y_train_val, n_splits, alpha=alpha):
    kfold = StratifiedKFold(n_splits = n_splits, shuffle=True, random_state=42)

    scores = []

    fold = 0

    for train_idx, val_idx in kfold.split(X_train_val, y_train_val):
        
        fold += 1

        X_fold_train = X_train_val.iloc[train_idx]
        y_fold_train = y_train_val.iloc[train_idx]

        X_fold_val = X_train_val.iloc[val_idx]
        y_fold_val = y_train_val.iloc[val_idx]    

        # Train model
        model = train(X_fold_train, y_fold_train)

        # Predict probabilities
        y_pred = model.predict_proba(X_fold_val)[:, 1]

        # Calculate ROC-AUC
        auc = roc_auc_score(y_fold_val, y_pred)

        scores.append(auc)

        print(f'Fold {fold}: AUC = {auc:.4f}')
    
    print('validation results:')
    print('Alpha=%s %.3f +- %.3f' % (alpha, np.mean(scores), np.std(scores)))
    return scores


X_train, y_train, X_val, y_val, X_test, y_test, X_train_val, y_train_val = split_60_20_20(df)

scores = train_with_cv(X_train_val, y_train_val, n_splits)

final_model = train(X_train_val, y_train_val)
y_pred = final_model.predict_proba(X_test)[:, 1]

test_auc = roc_auc_score(y_test, y_pred)

print(f'Test AUC: {test_auc:.4f}')

# Save the model
with open(output_file, 'wb') as f_out:
    pickle.dump(final_model, f_out)

print(f'the model is saved to {output_file}')
