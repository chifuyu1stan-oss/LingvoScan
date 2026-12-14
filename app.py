
import streamlit as st
from transformers import pipeline

# Кэшируем модель, чтобы она не загружалась заново при каждом клике
@st.cache_resource
def load_model():
    classifier = pipeline("text-classification", model="lingvoscan/lingvoscan-model")
    return classifier

classifier = load_model()

st.title("🕵️ LingvoScan: Детектор манипуляций")
st.write("Вставьте рекламный текст, и нейросеть проверит его на наличие лингвистических маркеров.")

text_input = st.text_area("Введите рекламный текст:", height=150)

if st.button("🔍 Проверить"):
    if text_input.strip():
        with st.spinner("Анализ..."):
            result = classifier(text_input)[0]
            labels_ru = {
                "LABEL_0": "Искусственный дефицит",
                "LABEL_1": "Сенсорная лексика",
                "LABEL_2": "Императив (приказ)",
                "LABEL_3": "Социальное доказательство",
                "LABEL_4": "Пресуппозиция",
                "LABEL_5": "Эвфемизм",
                "LABEL_6": "Подстройка по ценностям",
                "LABEL_7": "Ложная логика"
            }
            label = labels_ru.get(result['label'], result['label'])
            score = round(result['score'] * 100, 2)
            
            st.success(f"**Найден маркер:** {label}")
            st.info(f"**Уверенность модели:** {score}%")
    else:
        st.warning("Пожалуйста, введите текст.")
