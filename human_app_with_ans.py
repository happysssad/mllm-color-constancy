import streamlit as st
import pandas as pd
import random
import os
import json
from datetime import datetime

BENCH_ROOT = "benchmarks/bench_v14" 
BENCH_CSV = os.path.join(BENCH_ROOT, "benchmark.csv")

RUN_DIR = "human_runs/run_002"
os.makedirs(RUN_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RUN_DIR, "human_answers_2.csv")

@st.cache_data
def load_benchmark():
    return pd.read_csv(BENCH_CSV)

df_bench = load_benchmark()

# Инициализация состояния
if 'step' not in st.session_state:
    st.session_state.step = 0
if 'user_id' not in st.session_state:
    st.session_state.user_id = f"user_{random.randint(1000, 9999)}"
if 'batch' not in st.session_state:
    st.session_state.batch = None # 10 уникальных заданий
if 'score' not in st.session_state:
    st.session_state.score = 0    # Счетчик правильных ответов
if 'show_feedback' not in st.session_state:
    st.session_state.show_feedback = False
if 'last_choice' not in st.session_state:
    st.session_state.last_choice = None

def save_answer(label, pos):
    current_row = st.session_state.batch.iloc[st.session_state.step - 1]
    
    correct_idx = current_row["correct_index"]
    is_correct = 1 if pos == correct_idx else 0
    st.session_state.score += is_correct
    
    new_row = pd.DataFrame([{
        "scene_id": current_row["scene_id"],
        "sample_dir": current_row["sample_dir"],
        "correct_index": correct_idx,
        "predicted_label": label,
        "predicted_pos": pos,
        "is_correct": is_correct,
        "raw_output": label,
        "user_id": st.session_state.user_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])
    
    if not os.path.exists(RESULTS_FILE):
        new_row.to_csv(RESULTS_FILE, index=False)
    else:
        new_row.to_csv(RESULTS_FILE, mode='a', header=False, index=False)
    
    st.session_state.last_choice = pos
    st.session_state.show_feedback = True

# ================= ИНТЕРФЕЙС =================

st.set_page_config(layout="wide", page_title="Human Color Benchmark")

# ЭКРАН 1: Приветствие
if st.session_state.step == 0:
    st.title("Эксперимент: Цветовая константность 🎨")
    st.write("Рады приветствовать! Спасибо, что помогаете с исследованием. Это займет не более 5 минут.")

    st.write("---")
    st.write("### Инструкция:")
    st.write("**Задача: Определить правильный цветной прямоугольный патч при смене освещения.**")
    st.write("1. Посмотрите на исходное изображение (референс) ниже. Обратите внимание на окрашенный патч (цветной прямоугольник) в сцене.")
    st.write("2. Затем вам будут показаны 4 тестовых изображения той же самой сцены при другом освещении.")
    st.write("3. На каждом тестовом изображении сцена остается той же, но цвет патча отличается в каждом из вариантов.")
    st.write("4. **Выберите тот вариант, где патч соответствует тому же самому физическому материалу**, что и на исходном изображении, но при новом освещении.")
    st.write("---")
    
    if st.button("Начать тест (10 заданий)", type="primary"):
        st.session_state.batch = df_bench.sample(10)
        st.session_state.score = 0
        st.session_state.step = 1
        st.rerun()

# ЭКРАН 2: Завершение раунда
elif st.session_state.step > 10:
    st.balloons()
    st.title("Спасибо огромное! 🎉")
    st.subheader(f"Ваш результат: {st.session_state.score} из 10 правильных ответов!")

    st.write("---")
    if st.button("Пройти еще 10 заданий (Картинки будут другие)"):
        st.session_state.batch = df_bench.sample(10)
        st.session_state.score = 0
        st.session_state.step = 1
        st.rerun()

# ЭКРАН 3: Само задание
else:
    col_title, col_help = st.columns([1, 1])
    with col_title:
        st.subheader(f"Задание {st.session_state.step} из 10")
    with col_help:
        with st.expander("💡 Напомнить инструкцию"):
            st.write("**Задача: Определить правильный цветной прямоугольный патч при смене освещения.**")
            st.write("1. Посмотрите на исходное изображение (референс) ниже. Обратите внимание на окрашенный патч (цветной прямоугольник) в сцене.")
            st.write("2. Затем вам будут показаны 4 тестовых изображения той же самой сцены при другом освещении.")
            st.write("3. На каждом тестовом изображении сцена остается той же, но цвет патча отличается в каждом из вариантов.")
            st.write("4. **Выберите тот вариант, где патч соответствует тому же самому физическому материалу**, что и на исходном изображении, но при новом освещении.")

    current_row = st.session_state.batch.iloc[st.session_state.step - 1]
    
    sample_dir = current_row["sample_dir"]
    base_img_dir = os.path.join(BENCH_ROOT, sample_dir)
    
    correct_idx = int(current_row["correct_index"]) 

    if "option_meanings_bench" in current_row:
        meanings = json.loads(current_row["option_meanings_bench"])
    elif "option_meanings" in current_row:
        meanings = json.loads(current_row["option_meanings"])
    else:
        meanings = ["", "", "", ""]
        
    # Перевод на понятный язык для человека:
    human_meanings = []
    for m in meanings:
        if m.startswith("correct"): 
            illum = m.replace("correct_illum_", "")
            human_meanings.append(f"Истинный цвет ({illum})")
        elif m.startswith("source"): 
            illum = m.replace("source_illum_", "")
            human_meanings.append(f"Исходный цвет ({illum})")
        elif m.startswith("distractor"): 
            illum = m.replace("distractor_", "")
            human_meanings.append(f"Дистрактор ({illum})")
        else: 
            human_meanings.append(m)

    ref_img = os.path.join(base_img_dir, "source.png")

    opt_A = os.path.join(base_img_dir, "0.png")
    opt_B = os.path.join(base_img_dir, "1.png")
    opt_C = os.path.join(base_img_dir, "2.png")
    opt_D = os.path.join(base_img_dir, "3.png")
    
    st.write("---")
    ref_col1, ref_col2, ref_col3 = st.columns([2, 4, 3]) 
    with ref_col1:
        st.write("### Исходная сцена (Референс):")
        st.image(ref_img, width=512)
    
    st.write("### Тестовые изображения:")
    
    pad_l, col1, col2, col3, col4, pad_r = st.columns([0.5, 2, 2, 2, 2, 0.5])
    
    if not st.session_state.show_feedback:
        with col1:
            st.image(opt_A, width=512)
            if st.button("Выбрать A", key=f"btn_0_{st.session_state.step}"):
                save_answer("A", 0)
                st.rerun()
                
        with col2:
            st.image(opt_B, width=512)
            if st.button("Выбрать B", key=f"btn_1_{st.session_state.step}"):
                save_answer("B", 1)
                st.rerun()
                
        with col3:
            st.image(opt_C, width=512)
            if st.button("Выбрать C", key=f"btn_2_{st.session_state.step}"):
                save_answer("C", 2)
                st.rerun()
                
        with col4:
            st.image(opt_D, width=512)
            if st.button("Выбрать D", key=f"btn_3_{st.session_state.step}"):
                save_answer("D", 3)
                st.rerun()

    else:
        with col1:
            if correct_idx == 0: st.success("✅ ПРАВИЛЬНЫЙ")
            elif st.session_state.last_choice == 0: st.error("❌ ВАШ ВЫБОР")
            st.image(opt_A, width=512)
            st.caption(f"Тип: **{human_meanings[0]}**")
                
        with col2:
            if correct_idx == 1: st.success("✅ ПРАВИЛЬНЫЙ")
            elif st.session_state.last_choice == 1: st.error("❌ ВАШ ВЫБОР")
            st.image(opt_B, width=512)
            st.caption(f"Тип: **{human_meanings[1]}**")
                
        with col3:
            if correct_idx == 2: st.success("✅ ПРАВИЛЬНЫЙ")
            elif st.session_state.last_choice == 2: st.error("❌ ВАШ ВЫБОР")
            st.image(opt_C, width=512)
            st.caption(f"Тип: **{human_meanings[2]}**")
                
        with col4:
            if correct_idx == 3: st.success("✅ ПРАВИЛЬНЫЙ")
            elif st.session_state.last_choice == 3: st.error("❌ ВАШ ВЫБОР")
            st.image(opt_D, width=512)
            st.caption(f"Тип: **{human_meanings[3]}**")

        st.write("---")
        col_res, col_next = st.columns([1, 1])
        with col_res:
            if st.session_state.last_choice == correct_idx:
                st.success("Верно! Вы выбрали правильный материал.")
            else:
                chosen_type = human_meanings[st.session_state.last_choice]
                st.error(f"Вы ошиблись. Вы выбрали: **{chosen_type}**.")
                
        with col_next:
            if st.button("Следующее задание ➡️", type="primary"):
                st.session_state.show_feedback = False
                st.session_state.step += 1
                st.rerun()