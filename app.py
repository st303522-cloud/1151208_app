import streamlit as st
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title='Titanic 生存預測', layout='wide')
NUM = ['pclass', 'age', 'sibsp', 'parch', 'fare']
CAT = ['sex', 'embarked']
FEATURES = NUM + CAT

@st.cache_data
def load_data():
    df = sns.load_dataset('titanic')
    return df[FEATURES + ['survived']].copy()

@st.cache_resource
def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df['survived'], test_size=0.2,
        random_state=42, stratify=df['survived'])
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUM),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), CAT)
    ])
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, accuracy_score(y_test, pred), confusion_matrix(y_test, pred, labels=[0, 1])

st.title('Titanic 生存預測系統')
try:
    df = load_data()
except Exception as exc:
    st.error(f'資料集載入失敗，請確認網路可連線至 seaborn-data：{exc}')
    st.stop()
model, accuracy, cm = train_model(df)
# EDA 使用訓練集學得的填補規則，保留原始類別名稱以便閱讀。
eda = df.copy()
prep = model.named_steps['preprocessor']
eda[NUM] = prep.named_transformers_['num'].transform(df[NUM])
eda[CAT] = prep.named_transformers_['cat'].named_steps['imputer'].transform(df[CAT])
cols = st.columns(4)
cols[0].metric('乘客總數', len(df))
cols[1].metric('生存人數', int(df['survived'].sum()))
cols[2].metric('整體生存率', f"{df['survived'].mean():.1%}")
cols[3].metric('測試集準確率', f'{accuracy:.1%}')
st.header('探索式資料分析（EDA）')
left, right = st.columns(2)
for col, feature, label in [(left, 'sex', '性別'), (right, 'pclass', '船艙等級')]:
    with col:
        st.subheader(f'{label}與生存率')
        rates = eda.groupby(feature)['survived'].mean().mul(100)
        st.bar_chart(rates, y_label='Survival rate (%)')
left, right = st.columns(2)
with left:
    st.subheader('年齡與生存狀態')
    fig, ax = plt.subplots()
    sns.histplot(data=eda, x='age', hue='survived', bins=20, multiple='stack', ax=ax)
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.subheader('票價與生存狀態')
    fig, ax = plt.subplots()
    sns.boxplot(data=eda, x='survived', y='fare', ax=ax)
    st.pyplot(fig)
    plt.close(fig)
with st.expander('資料清理結果與模型評估'):
    st.dataframe(eda.head(20))
    st.dataframe(pd.DataFrame({'原始缺失值': df.isna().sum(), '填補後缺失值': eda.isna().sum()}))
    st.dataframe(pd.DataFrame(cm, index=['實際死亡', '實際生存'], columns=['預測死亡', '預測生存']))
st.divider()
st.header('乘客生存預測')
with st.form('prediction'):
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox('船艙等級', [1, 2, 3])
        sex = st.selectbox('性別', ['female', 'male'], format_func=lambda x: {'female':'女性','male':'男性'}[x])
        age = st.number_input('年齡', 0.0, 100.0, 28.0)
        fare = st.number_input('票價', min_value=0.0, value=80.0)
    with right:
        sibsp = st.number_input('兄弟姊妹及配偶數', 0, 20, 0)
        parch = st.number_input('父母及子女數', 0, 20, 0)
        embarked = st.selectbox('登船港口', ['S','C','Q'], format_func=lambda x: {'S':'Southampton','C':'Cherbourg','Q':'Queenstown'}[x])
    submitted = st.form_submit_button('開始預測', type='primary')
if submitted:
    passenger = pd.DataFrame([dict(pclass=pclass, sex=sex, age=age, fare=fare, sibsp=sibsp, parch=parch, embarked=embarked)])
    prediction = model.predict(passenger)[0]
    probability = float(model.predict_proba(passenger)[0, list(model.classes_).index(1)])
    if prediction == 1:
        st.success('預測結果：生存')
    else:
        st.warning('預測結果：未生存')
    st.metric('模型估計生存機率', f'{probability:.1%}')
    st.progress(probability)
    st.caption('此為歷史資料的教學模型估計值，未經機率校準，不代表真實個人生存機率。')
