import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

# --- Page Config ---
st.set_page_config(page_title="AI News Classifier", layout="wide")
st.title("📰 AI News Article Classifier using Self-Attention")

# --- Load Models & Assets ---
@st.cache_resource
def load_assets():
    if not os.path.exists("model.h5") or not os.path.exists("tokenizer.pkl") or not os.path.exists("label_encoder.pkl"):
        return None, None, None
        
    model = tf.keras.models.load_model('model.h5')
    
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
        
    with open('label_encoder.pkl', 'rb') as f:
        label_mapping = pickle.load(f)
        
    return model, tokenizer, label_mapping

model, tokenizer, label_mapping = load_assets()

if model is None:
    st.warning("⚠️ **Model files not found!** Please run the Jupyter Notebook first to train the model and generate `model.h5`, `tokenizer.pkl`, and `label_encoder.pkl`.")
    st.stop()

# Reverse label mapping (int -> string)
inv_label_mapping = {v: k.capitalize() for k, v in label_mapping.items()}

# --- Preprocessing Function ---
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Build Extractor Model for Attention ---
@st.cache_resource
def build_extractor(_model):
    inputs = _model.input
    embedded = _model.layers[1](inputs)
    attention_layer = _model.layers[2]
    # Call attention layer to return scores
    _, att_scores = attention_layer(embedded, embedded, return_attention_scores=True)
    extractor = tf.keras.models.Model(inputs=inputs, outputs=[_model.output, att_scores])
    return extractor

extractor_model = build_extractor(model)

# --- UI ---
st.write("Enter a news article snippet below to classify its category and visualize the Self-Attention mechanism.")

user_input = st.text_area("News Article Text:", "Apple launches new AI-powered iPhone with incredible features.", height=150)

if st.button("Classify Article"):
    if user_input.strip() == "":
        st.error("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            # 1. Preprocess
            cleaned_text = preprocess_text(user_input)
            tokens = cleaned_text.split()
            
            # 2. Tokenize & Pad
            seq = tokenizer.texts_to_sequences([cleaned_text])
            max_len = model.input_shape[1] # typically 100 based on our notebook
            padded_seq = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
            
            # 3. Predict & Get Attention
            preds, att_scores = extractor_model.predict(padded_seq)
            
            # 4. Decode Prediction
            pred_class_idx = np.argmax(preds[0])
            confidence = preds[0][pred_class_idx]
            predicted_category = inv_label_mapping.get(pred_class_idx, "Unknown")
            
            st.success(f"**Predicted Category:** {predicted_category} (Confidence: {confidence*100:.2f}%)")
            
            # 5. Attention Processing
            st.markdown("### 🧠 Self-Attention Insights")
            
            num_tokens = min(len(tokens), max_len)
            if num_tokens > 0:
                # att_scores shape: (1, num_heads, seq_len, seq_len)
                # Average across heads
                mean_att_scores = att_scores[0].mean(axis=0)
                
                # Slice to actual tokens
                token_att_scores = mean_att_scores[:num_tokens, :num_tokens]
                display_tokens = tokens[:num_tokens]
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.write("**Top Influential Words**")
                    word_importance = token_att_scores.sum(axis=0)
                    importance_df = pd.DataFrame({
                        'Word': display_tokens,
                        'Importance': word_importance
                    }).sort_values(by='Importance', ascending=False)
                    
                    st.dataframe(importance_df.head(10), use_container_width=True)
                    
                with col2:
                    st.write("**Word-to-Word Attention Heatmap**")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(token_att_scores, xticklabels=display_tokens, yticklabels=display_tokens, cmap='Blues', annot=False, ax=ax)
                    plt.xticks(rotation=45, ha='right')
                    plt.yticks(rotation=0)
                    st.pyplot(fig)
            else:
                st.warning("Not enough valid text to generate attention heatmap.")
