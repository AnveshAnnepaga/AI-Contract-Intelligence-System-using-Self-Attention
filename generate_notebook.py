import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# AI News Article Classification using Self-Attention\n",
    "\n",
    "## Business Problem\n",
    "A news agency receives thousands of articles every day.\n",
    "The company wants an AI system that:\n",
    "- Reads news articles\n",
    "- Understands important words using Self-Attention\n",
    "- Classifies article category\n",
    "- Shows which words influenced the prediction"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import re\n",
    "import string\n",
    "import time\n",
    "import pickle\n",
    "import numpy as np\n",
    "\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "plt.rcParams['figure.figsize'] = (10, 6)\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 1: Data Exploration\n",
    "Answering key questions and visualizing the dataset."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "df = pd.read_csv('bbc-text.csv')\n",
    "\n",
    "df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))\n",
    "\n",
    "print(\"--- Data Exploration Questions ---\")\n",
    "print(f\"Total articles? : {len(df)}\")\n",
    "print(f\"Number of categories? : {df['category'].nunique()}\")\n",
    "\n",
    "print(\"\\nCategory distribution?\")\n",
    "display(df['category'].value_counts())\n",
    "\n",
    "print(f\"\\nAverage article length? : {df['word_count'].mean():.2f} words\")\n",
    "print(f\"Longest article? : {df['word_count'].max()} words\")\n",
    "print(f\"Shortest article? : {df['word_count'].min()} words\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Count Plot\n",
    "plt.figure(figsize=(10, 5))\n",
    "sns.countplot(data=df, x='category', order=df['category'].value_counts().index, palette='viridis')\n",
    "plt.title('Count Plot: Category Distribution')\n",
    "plt.show()\n",
    "\n",
    "# 2. Pie Chart\n",
    "plt.figure(figsize=(8, 8))\n",
    "category_counts = df['category'].value_counts()\n",
    "plt.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', startangle=140)\n",
    "plt.title('Pie Chart: Category Distribution')\n",
    "plt.show()\n",
    "\n",
    "# 3. Histogram\n",
    "plt.figure(figsize=(10, 5))\n",
    "sns.histplot(df['word_count'], bins=50, kde=True, color='teal')\n",
    "plt.title('Histogram: Article Word Count Distribution')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 2: Text Preprocessing\n",
    "Perform Lower Case, Remove Punctuation, Remove Special Characters, Tokenization, and Padding."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from tensorflow.keras.preprocessing.text import Tokenizer\n",
    "from tensorflow.keras.preprocessing.sequence import pad_sequences\n",
    "\n",
    "def preprocess_text(text):\n",
    "    text = str(text).lower()\n",
    "    text = re.sub(f\"[{re.escape(string.punctuation)}]\", \" \", text)\n",
    "    text = re.sub(r\"[^a-z\\s]\", \"\", text)\n",
    "    text = re.sub(r\"\\s+\", \" \", text).strip()\n",
    "    return text\n",
    "\n",
    "df['clean_text'] = df['text'].apply(preprocess_text)\n",
    "\n",
    "# Tokenization\n",
    "tokenizer = Tokenizer()\n",
    "tokenizer.fit_on_texts(df['clean_text'])\n",
    "vocab_size = len(tokenizer.word_index) + 1\n",
    "\n",
    "seqs = tokenizer.texts_to_sequences(df['clean_text'])\n",
    "\n",
    "# Padding\n",
    "max_len = 100\n",
    "padded_seqs = pad_sequences(seqs, maxlen=max_len, padding='post', truncating='post')\n",
    "\n",
    "print(\"Sample of padded tokens:\")\n",
    "print(padded_seqs[0])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 3: Label Encoding\n",
    "Convert labels: Business -> 0, Politics -> 1, Sport -> 2, Tech -> 3, Entertainment -> 4"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "label_mapping = {\n",
    "    'business': 0,\n",
    "    'politics': 1,\n",
    "    'sport': 2,\n",
    "    'tech': 3,\n",
    "    'entertainment': 4\n",
    "}\n",
    "\n",
    "df['encoded_category'] = df['category'].map(label_mapping)\n",
    "display(df[['category', 'encoded_category']].drop_duplicates())"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 4: Baseline Model (LSTM)\n",
    "Embedding -> LSTM -> Dense -> Classification"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.model_selection import train_test_split\n",
    "from tensorflow.keras.models import Sequential, Model\n",
    "from tensorflow.keras.layers import Embedding, LSTM, Dense, Input, GlobalAveragePooling1D, MultiHeadAttention\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(padded_seqs, df['encoded_category'], test_size=0.2, random_state=42)\n",
    "\n",
    "lstm_model = Sequential([\n",
    "    Embedding(input_dim=vocab_size, output_dim=64, input_length=max_len),\n",
    "    LSTM(64),\n",
    "    Dense(32, activation='relu'),\n",
    "    Dense(5, activation='softmax')\n",
    "])\n",
    "\n",
    "lstm_model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])\n",
    "\n",
    "print(\"--- Training Baseline LSTM Model ---\")\n",
    "start_time = time.time()\n",
    "lstm_model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test), batch_size=32)\n",
    "lstm_time = time.time() - start_time\n",
    "\n",
    "lstm_loss, lstm_acc = lstm_model.evaluate(X_test, y_test, verbose=0)\n",
    "print(f\"\\nLSTM Training Time: {lstm_time:.2f}s\")\n",
    "print(f\"LSTM Accuracy: {lstm_acc:.4f}\")\n",
    "print(f\"LSTM Loss: {lstm_loss:.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 5: Self-Attention Model\n",
    "Input -> Embedding -> MultiHeadAttention -> GlobalAveragePooling1D -> Dense -> Output"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "inputs = Input(shape=(max_len,))\n",
    "embedding_layer = Embedding(input_dim=vocab_size, output_dim=64)\n",
    "embedded = embedding_layer(inputs)\n",
    "\n",
    "attention_layer = MultiHeadAttention(num_heads=4, key_dim=64)\n",
    "attention_out = attention_layer(embedded, embedded)\n",
    "\n",
    "pooled_out = GlobalAveragePooling1D()(attention_out)\n",
    "dense_out = Dense(32, activation='relu')(pooled_out)\n",
    "outputs = Dense(5, activation='softmax')(dense_out)\n",
    "\n",
    "attention_model = Model(inputs=inputs, outputs=outputs)\n",
    "attention_model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])\n",
    "\n",
    "print(\"--- Training Self-Attention Model ---\")\n",
    "start_time = time.time()\n",
    "attention_model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test), batch_size=32)\n",
    "att_time = time.time() - start_time\n",
    "\n",
    "att_loss, att_acc = attention_model.evaluate(X_test, y_test, verbose=0)\n",
    "print(f\"\\nSelf-Attention Training Time: {att_time:.2f}s\")\n",
    "print(f\"Self-Attention Accuracy: {att_acc:.4f}\")\n",
    "print(f\"Self-Attention Loss: {att_loss:.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 6: Compare Models\n",
    "Compare Accuracy, Loss, and Training Time."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "comparison_df = pd.DataFrame({\n",
    "    'Metric': ['Accuracy', 'Loss', 'Training Time (s)'],\n",
    "    'LSTM': [f\"{lstm_acc:.4f}\", f\"{lstm_loss:.4f}\", f\"{lstm_time:.2f}\"],\n",
    "    'Self-Attention': [f\"{att_acc:.4f}\", f\"{att_loss:.4f}\", f\"{att_time:.2f}\"]\n",
    "})\n",
    "display(comparison_df)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Why Self-Attention performs better?\n",
    "\n",
    "*Students should write their explanation here. (e.g. Self-attention captures global dependencies between all words directly without vanishing gradients, and can be parallelized better than recurrent networks like LSTM, often resulting in faster training times and superior accuracy for text.)*"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 7: Extract Attention Scores & Task 8: Attention Heatmap\n",
    "Identify which words received the highest attention and visualize relationships."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# To extract attention scores, we build a new model using the trained layers from Task 5\n",
    "att_scores_output = attention_layer(embedded, embedded, return_attention_scores=True)[1]\n",
    "extractor_model = Model(inputs=inputs, outputs=[outputs, att_scores_output])\n",
    "\n",
    "example_news = \"Apple launches new AI-powered iPhone.\"\n",
    "cleaned_example = preprocess_text(example_news)\n",
    "example_seq = tokenizer.texts_to_sequences([cleaned_example])\n",
    "padded_example_seq = pad_sequences(example_seq, maxlen=max_len, padding='post', truncating='post')\n",
    "\n",
    "# Predict to get attention scores\n",
    "_, att_scores = extractor_model.predict(padded_example_seq)\n",
    "\n",
    "# att_scores shape is (1, num_heads, max_len, max_len)\n",
    "# We average across all 4 heads\n",
    "mean_att_scores = att_scores[0].mean(axis=0) \n",
    "\n",
    "example_tokens = cleaned_example.split()\n",
    "num_tokens = len(example_tokens)\n",
    "\n",
    "# Slice the attention matrix to just the actual words (ignore padding)\n",
    "token_att_scores = mean_att_scores[:num_tokens, :num_tokens]\n",
    "\n",
    "# Calculate importance of each word (Sum of attention received)\n",
    "word_importance = token_att_scores.sum(axis=0) \n",
    "\n",
    "importance_df = pd.DataFrame({'Word': example_tokens, 'Attention Score': word_importance})\n",
    "importance_df = importance_df.sort_values(by='Attention Score', ascending=False)\n",
    "\n",
    "print(\"--- Task 7: Highest Attention Words ---\")\n",
    "display(importance_df)\n",
    "\n",
    "print(\"\\n--- Task 8: Attention Heatmap ---\")\n",
    "plt.figure(figsize=(8, 6))\n",
    "sns.heatmap(token_att_scores, xticklabels=example_tokens, yticklabels=example_tokens, cmap='Blues', annot=True, fmt='.2f')\n",
    "plt.title(\"Word-to-Word Attention Heatmap\")\n",
    "plt.xlabel(\"Key Words\")\n",
    "plt.ylabel(\"Query Words\")\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Task 9: Save Model\n",
    "Save the compiled model, tokenizer, and label encoder."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Save Model\n",
    "attention_model.save('model.h5')\n",
    "\n",
    "# Save Tokenizer\n",
    "with open('tokenizer.pkl', 'wb') as f:\n",
    "    pickle.dump(tokenizer, f)\n",
    "\n",
    "# Save Label Encoder mapping\n",
    "with open('label_encoder.pkl', 'wb') as f:\n",
    "    pickle.dump(label_mapping, f)\n",
    "\n",
    "print(\"Task 9 Completed: Saved model.h5, tokenizer.pkl, and label_encoder.pkl successfully.\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.9.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("Contract_Intelligence_EDA.ipynb", "w", encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)
