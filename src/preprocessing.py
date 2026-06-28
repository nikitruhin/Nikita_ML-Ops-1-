import pandas as pd
import numpy as np
import logging
from geopy.distance import great_circle
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

def add_time_features(df):
    """Извлекает циклические признаки из временной метки."""
    df['transaction_time'] = pd.to_datetime(df['transaction_time'].str.strip(), errors='coerce')
    dt = df['transaction_time'].dt
    df['hour'] = dt.hour
    df['year'] = dt.year
    df['month'] = dt.month
    df['day_of_month'] = dt.day
    df['day_of_week'] = dt.dayofweek
    df.drop(columns='transaction_time', inplace=True)
    return df

def add_distance_features(df):
    logger.debug('Calculating distances...')
    df['distance'] = df.apply(
        lambda x: great_circle(
            (x['lat'], x['lon']),
            (x['merchant_lat'], x['merchant_lon'])
        ).km if pd.notna(x['lat']) and pd.notna(x['lon']) 
               and pd.notna(x['merchant_lat']) and pd.notna(x['merchant_lon'])
        else np.nan,
        axis=1
    )
    return df.drop(columns=['lat', 'lon', 'merchant_lat', 'merchant_lon'])

def load_train_data():
    logger.info('Loading training data...')
    target_col = 'target'
    categorical_cols = ['gender', 'merch', 'cat_id', 'one_city', 'us_state', 'jobs']
    n_cats = 50

    train = pd.read_csv('./train_data/train.csv').drop(columns=['name_1', 'name_2', 'street', 'post_code'])
    train = add_time_features(train)

    for col in categorical_cols:
        new_col = col + '_cat'
        temp_df = train.groupby(col, dropna=False)[[target_col]]\
                       .count().sort_values(target_col, ascending=False)\
                       .reset_index().set_axis([col, 'count'], axis=1).reset_index()
        temp_df['index'] = temp_df.apply(lambda x: np.nan if pd.isna(x[col]) else x['index'], axis=1)
        temp_df[new_col] = ['cat_NAN' if pd.isna(x) else 'cat_' + str(x) if x < n_cats else f'cat_{n_cats}+' 
                            for x in temp_df['index']]
        train = train.merge(temp_df[[col, new_col]], how='left', on=col)

    train = add_distance_features(train)
    logger.info('Train data processed. Shape: %s', train.shape)
    return train

def run_preproc(train, input_df):
    categorical_cols = ['gender', 'merch', 'cat_id', 'one_city', 'us_state', 'jobs']
    continuous_cols = ['amount', 'population_city']

    # 1. Частотное кодирование 
    for col in categorical_cols:
        new_col = col + '_cat'
        mapping = train[[col, new_col]].drop_duplicates()
        input_df = input_df.merge(mapping, how='left', on=col).drop(columns=col)

    # 2. Временные признаки
    input_df = add_time_features(input_df)

    # 3. Mean‑encoding 
    cat_cols = [c + '_cat' for c in categorical_cols] + ['hour', 'year', 'month', 'day_of_month', 'day_of_week']
    for col in cat_cols:
        input_df[col] = input_df[col].astype(str).fillna('cat_NAN')
        train[col] = train[col].astype(str)   # приводим к одному типу для merge
        means = train.groupby(col)['target'].mean().reset_index().rename(columns={'target': f'{col}_mean_enc'})
        input_df = input_df.merge(means, how='left', on=col)

    # 4. Расстояние
    input_df = add_distance_features(input_df)

    # 5. Импутация и логарифмирование непрерывных признаков
    continuous_cols.append('distance')
    imputer = SimpleImputer(strategy='mean')
    imputer.fit(train[continuous_cols])
    output = pd.concat([
        input_df.drop(columns=continuous_cols),
        pd.DataFrame(imputer.transform(input_df[continuous_cols]), columns=continuous_cols)
    ], axis=1)

    for col in continuous_cols:
        output[col + '_log'] = np.log(output[col] + 1)
        output.drop(columns=col, inplace=True)

    return output