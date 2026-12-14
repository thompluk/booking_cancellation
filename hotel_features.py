"""Feature engineering dan preprocessing untuk proyek Hotel Booking Demand.

Dipakai oleh 03_ml_modeling.ipynb dan oleh aplikasi deployment (mis. Streamlit).
Letakkan file ini di folder yang sama dengan notebook / aplikasi, supaya model
.joblib yang berisi `engineer_features` bisa dimuat dengan joblib.load().
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   RobustScaler, TargetEncoder)

TARGET = 'is_canceled'

# Kolom yang tidak boleh dipakai model (data leakage / baru diketahui setelah hasil akhir)
LEAKAGE_COLS = ['reservation_status', 'reservation_status_date', 'assigned_room_type']

# ---------------------------------------------------------------------------
# Kelompok fitur SETELAH feature engineering
# Setiap fitur berada di tepat satu kelompok. Fitur gabungan dan komponennya
# dipisah ke kelompok sendiri supaya bisa dipilih untuk ablation (lihat `components`).
# ---------------------------------------------------------------------------
NUMERICAL = ['lead_time', 'adr', 'booking_changes', 'previous_cancellations',
             'previous_bookings_not_canceled', 'days_in_waiting_list',
             'total_of_special_requests', 'required_car_parking_spaces',
             'arrival_date_week_number']
BINARY = ['is_repeated_guest', 'has_agent', 'has_company', 'has_previous_cancel']
NOMINAL = ['hotel', 'meal', 'market_segment', 'distribution_channel', 'deposit_type',
           'customer_type', 'reserved_room_type', 'arrival_date_month']
HIGH_CARD = ['country', 'agent']   # Target Encoding (cross-fitted di dalam pipeline)

# Fitur gabungan (hasil engineer_features)
NUMERICAL_COMBINED = ['total_nights', 'total_guests', 'adr_per_guest']
BINARY_COMBINED = ['has_children', 'is_weekend_only']

# Komponen mentah dari fitur gabungan di atas
NUMERICAL_COMPONENTS = ['stays_in_weekend_nights', 'stays_in_week_nights',
                        'adults', 'children', 'babies']

# Pilihan parameter `components`: kelompok mana yang ditambahkan ke NUMERICAL dan BINARY
COMPONENT_OPTIONS = {
    'derived': dict(numerical=NUMERICAL_COMBINED, binary=BINARY_COMBINED),                  # gabungan saja (default)
    'both':    dict(numerical=NUMERICAL_COMBINED + NUMERICAL_COMPONENTS, binary=BINARY_COMBINED),  # gabungan + komponen
    'raw':     dict(numerical=NUMERICAL_COMPONENTS, binary=[]),                             # komponen saja
}


def engineer_features(X):
    """Feature engineering deterministik (tidak belajar dari data), aman di dalam Pipeline."""
    X = X.copy()
    X['total_nights'] = X['stays_in_weekend_nights'] + X['stays_in_week_nights']
    X['children'] = X['children'].fillna(0)
    X['total_guests'] = X['adults'] + X['children'] + X['babies']
    X['has_children'] = ((X['children'] + X['babies']) > 0).astype(int)
    X['has_agent'] = X['agent'].notna().astype(int)
    X['has_company'] = X['company'].notna().astype(int)
    X['agent'] = X['agent'].fillna(0).astype(int).astype(str)      # 0 = tanpa agen
    X['country'] = X['country'].fillna('Unknown').astype(str)
    X['adr_per_guest'] = X['adr'] / X['total_guests'].clip(lower=1)
    X['is_weekend_only'] = ((X['stays_in_week_nights'] == 0) & (X['stays_in_weekend_nights'] > 0)).astype(int)
    X['has_previous_cancel'] = (X['previous_cancellations'] > 0).astype(int)
    return X


def make_preprocessing(random_state=42, exclude=(), week_as_category=True, components='derived'):
    """Bangun pipeline preprocessing.

    exclude           : daftar nama fitur (hasil feature engineering) yang dibuang, untuk ablation
    week_as_category  : jika True, arrival_date_week_number diperlakukan sebagai kategori (One-Hot)
    components        : cara memakai fitur gabungan vs komponennya (untuk ablation, lihat EDA 2.5/2.15)
                        'derived' (default) : hanya fitur gabungan (total_nights, total_guests, dst.)
                        'both'              : fitur gabungan + komponen mentah
                        'raw'               : hanya komponen mentah, fitur gabungan dibuang
                        (isi tiap pilihan ada di COMPONENT_OPTIONS)
    """
    if components not in COMPONENT_OPTIONS:
        raise ValueError(f"components harus salah satu dari {list(COMPONENT_OPTIONS)}")
    exclude = set(exclude)
    opt = COMPONENT_OPTIONS[components]
    numerical = [c for c in NUMERICAL + opt['numerical'] if c not in exclude]
    binary = [c for c in BINARY + opt['binary'] if c not in exclude]
    nominal = [c for c in NOMINAL if c not in exclude]
    high_card = [c for c in HIGH_CARD if c not in exclude]
    if week_as_category and 'arrival_date_week_number' in numerical:
        numerical.remove('arrival_date_week_number')
        nominal.append('arrival_date_week_number')

    column_transform = ColumnTransformer(transformers=[
        ('numerical', Pipeline([('imputer', SimpleImputer(strategy='median')),
                                ('scaler', RobustScaler())]), numerical),
        ('binary', 'passthrough', binary),
        ('nominal', OneHotEncoder(handle_unknown='ignore', sparse_output=False), nominal),
        ('high_card', TargetEncoder(target_type='binary', random_state=random_state), high_card),
    ], remainder='drop', verbose_feature_names_out=False)
    column_transform.set_output(transform='pandas')

    return Pipeline(steps=[
        ('feature_engineering', FunctionTransformer(engineer_features)),
        ('column_transform', column_transform),
    ])
