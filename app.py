"""Streamlit dashboard for HW1_ML. Run: streamlit run app.py."""
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
TRAIN_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
NUM_COLS = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
UNIT_COLS = ['mileage', 'engine', 'max_power']


@st.cache_resource
def load_model():
    # Only load the trusted artifact shipped with this repository.
    with (ROOT / 'model.pickle').open('rb') as f:
        return pickle.load(f)


def clean_numeric(frame):
    frame = frame.copy()
    for col in UNIT_COLS:
        frame[col] = pd.to_numeric(
            frame[col].replace(r'[a-zA-Z/\s]+', '', regex=True), errors='coerce'
        ).astype(float)
    for col in ['year', 'km_driven', 'seats']:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    return frame.replace([np.inf, -np.inf], np.nan)


def prepare_features(data, artifact):
    required = list(artifact['input_columns'])
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    if data.empty:
        raise ValueError('Нет строк для прогнозирования.')
    frame = clean_numeric(data.loc[:, required])
    frame = frame.fillna(artifact['medians'])
    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError('Некорректные или пропущенные значения: ' + ', '.join(bad))
    # Same integer conversion as in the training notebook.
    frame[['engine', 'seats']] = frame[['engine', 'seats']].astype(int)
    cats = list(artifact['cat_cols'])
    encoder = artifact['encoder']
    unknown = {}
    for col, categories in zip(cats, encoder.categories_):
        unseen = frame.loc[~frame[col].isin(categories), col].unique().tolist()
        if unseen:
            unknown[col] = unseen
    encoded = pd.DataFrame(
        encoder.transform(frame[cats]),
        columns=encoder.get_feature_names_out(cats), index=frame.index
    )
    features = pd.concat([frame.drop(columns=cats), encoded], axis=1)
    return features.loc[:, artifact['feature_columns']], unknown


def predict(data, artifact):
    features, unknown = prepare_features(data, artifact)
    return artifact['model'].predict(features), unknown


@st.cache_data(show_spinner=False)
def load_eda():
    local = ROOT / 'cars_train.csv'
    data = pd.read_csv(local if local.exists() else TRAIN_URL)
    features = data.columns.drop('selling_price')
    data = data.drop_duplicates(subset=features, keep='first').reset_index(drop=True)
    return clean_numeric(data)


def show_plot(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def eda_page():
    st.header('Разведочный анализ данных (EDA)')
    st.caption('Тренировочная выборка: после удаления повторений по признакам, до заполнения пропусков. Источник — исходный cars_train.csv.')
    try:
        data = load_eda()
    except Exception as exc:
        st.error(f'Не удалось загрузить данные EDA: {exc}')
        st.info('Можно положить исходный cars_train.csv рядом с app.py.')
        return
    a, b, c = st.columns(3)
    a.metric('Автомобилей', f'{len(data):,}')
    b.metric('Медианная цена', f"{data['selling_price'].median():,.0f}")
    c.metric('Медианный год выпуска', f"{data['year'].median():.0f}")
    column = st.selectbox('Числовой признак', ['selling_price'] + NUM_COLS)
    bins = st.slider('Количество интервалов', 10, 80, 35, key='bins')
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(data[column].dropna(), bins=bins, color='#377eb8', edgecolor='white')
    ax.set(xlabel=column, ylabel='Количество автомобилей', title='Распределение признака')
    show_plot(fig)
    st.subheader('Связь характеристик с ценой')
    x = st.selectbox('Признак по оси X', NUM_COLS, index=4)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(data[x], data['selling_price'], s=10, alpha=.3, color='#377eb8')
    ax.set(xlabel=x, ylabel='selling_price')
    show_plot(fig)
    st.subheader('Цена по категориальному признаку')
    cat = st.selectbox('Категория', ['transmission', 'fuel', 'seller_type', 'owner', 'seats'])
    groups = list(data.groupby(cat, observed=True)['selling_price'])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([v.dropna().to_numpy() for _, v in groups])
    ax.set_xticks(range(1, len(groups)+1), [str(k) for k, _ in groups], rotation=25, ha='right')
    ax.set_ylabel('selling_price')
    show_plot(fig)
    st.subheader('Корреляции Пирсона')
    corr = data[['selling_price'] + NUM_COLS].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', color='white' if abs(v) > .65 else 'black', fontsize=9)
    fig.colorbar(im, ax=ax)
    show_plot(fig)
    st.caption('Корреляция описывает линейную связь, но не доказывает причинность.')


def prediction_page(artifact):
    st.header('Прогноз стоимости автомобиля')
    st.caption('Ridge + OneHot Encoding. Цены показаны в исходных денежных единицах датасета.')
    mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV-файл'], horizontal=True)
    options = dict(zip(artifact['cat_cols'], artifact['encoder'].categories_))
    if mode == 'Один автомобиль':
        with st.form('car'):
            left, right = st.columns(2)
            with left:
                year = st.number_input('Год выпуска', 1900, 2100, 2015)
                km = st.number_input('Пробег, км', min_value=0, value=60000, step=1000)
                mileage = st.number_input('Экономичность (kmpl или km/kg)', min_value=0., value=19.0, step=.1)
                engine = st.number_input('Объём двигателя, CC', min_value=1, value=1248)
                power = st.number_input('Мощность, bhp', min_value=0., value=82., step=1.)
            with right:
                fuel = st.selectbox('Топливо', options['fuel'])
                seller = st.selectbox('Тип продавца', options['seller_type'])
                transmission = st.selectbox('Коробка передач', options['transmission'])
                owner = st.selectbox('Категория владельца', options['owner'])
                seats_list = list(options['seats'])
                seats = st.selectbox('Количество мест', seats_list, index=seats_list.index(5) if 5 in seats_list else 0)
            submitted = st.form_submit_button('Рассчитать стоимость')
        if not submitted:
            return
        data = pd.DataFrame([dict(year=year, km_driven=km, mileage=mileage, engine=engine,
                                  max_power=power, fuel=fuel, seller_type=seller,
                                  transmission=transmission, owner=owner, seats=seats)])
    else:
        st.write('Обязательные столбцы: ' + ', '.join(artifact['input_columns']))
        st.caption('Дополнительные столбцы игнорируются. Для mileage, engine и max_power допустимы исходные единицы измерения.')
        example = dict(year=2015, km_driven=60000, mileage=19., engine=1248, max_power=82., **{c: v[0] for c, v in options.items()})
        template = pd.DataFrame([example]).loc[:, artifact['input_columns']]
        st.download_button('Скачать пример CSV', template.to_csv(index=False).encode('utf-8'), 'example.csv', 'text/csv')
        upload = st.file_uploader('Загрузите CSV', type=['csv'])
        if upload is None:
            return
        try:
            data = pd.read_csv(upload)
        except Exception as exc:
            st.error(f'Ошибка чтения CSV: {exc}')
            return
    try:
        prediction, unknown = predict(data, artifact)
    except Exception as exc:
        st.error(f'Не удалось получить прогноз: {exc}')
        return
    if unknown:
        st.warning('Неизвестные категории кодируются нулями: ' + '; '.join(f'{c}: {v[:8]}' for c, v in unknown.items()))
    if np.any(prediction < 0):
        st.warning('Линейная модель может давать отрицательные цены. Такие прогнозы ненадёжны.')
    if mode == 'Один автомобиль':
        st.metric('Прогноз стоимости', f'{prediction[0]:,.0f}')
    else:
        output = data.copy()
        output['predicted_price'] = prediction
        st.dataframe(output)
        st.download_button('Скачать прогнозы', output.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
    st.caption('Оценка модели на тесте: R² = 0,6029; бизнес-метрика ±10% = 26,9%. Прогноз не является гарантией рыночной стоимости.')


def weights_page(artifact):
    st.header('Коэффициенты обученной Ridge')
    model = artifact['model'].named_steps['ridge']
    coef = pd.Series(np.asarray(model.coef_).ravel(), index=artifact['feature_columns'], name='Коэффициент')
    count = st.slider('Количество отображаемых признаков', 1, len(coef), len(coef))
    chosen = coef.loc[coef.abs().nlargest(count).index].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, .36*len(chosen))))
    ax.barh(chosen.index, chosen.values, color=['#2878b5' if v >= 0 else '#d47a45' for v in chosen])
    ax.axvline(0, color='gray', linewidth=.8)
    ax.set_xlabel('Коэффициент на стандартизированной шкале')
    show_plot(fig)
    st.write(f'Параметр регуляризации alpha: {model.alpha:g}')
    st.caption('Положительный коэффициент увеличивает прогноз, отрицательный уменьшает его при прочих равных. Это условная оценка влияния, не причинность. Для OHE переход между категориями отличается от изменения на одно стандартное отклонение.')
    st.dataframe(coef.loc[coef.abs().sort_values(ascending=False).index].to_frame())


def main():
    st.set_page_config(page_title='HW1 ML | Car Price', layout='wide')
    st.title('Предсказание стоимости автомобилей')
    page = st.sidebar.radio('Раздел', ['Анализ данных', 'Прогноз цены', 'Коэффициенты модели'])
    if page == 'Анализ данных':
        eda_page()
        return
    try:
        artifact = load_model()
    except Exception as exc:
        st.error(f'Не удалось загрузить model.pickle: {exc}')
        st.info('Проверьте наличие файла и совместимость версий библиотек с окружением обучения.')
        return
    if page == 'Прогноз цены':
        prediction_page(artifact)
    else:
        weights_page(artifact)


if __name__ == '__main__':
    main()
