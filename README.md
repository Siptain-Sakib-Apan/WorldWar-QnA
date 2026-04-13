---
title: WorldWar QnA
emoji: 🐨
colorFrom: green
colorTo: pink
sdk: gradio
sdk_version: 6.12.0
app_file: app.py
pinned: false
short_description: A small Chat bot that has context of Wikipedia World War
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

# 📄 World War Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about World War history — with memory of previous questions in the conversation.

## 🚀 Live Demo
👉 [Try it on Hugging Face Spaces](https://huggingface.co/spaces/KrayonKnight/WorldWar-QnA)

## 🛠️ How It Works

1. **Chunking** — The document is split into paragraphs
2. **Embedding** — Each chunk is embedded using `sentence-transformers/all-MiniLM-L6-v2`
3. **Retrieval** — When a question is asked, cosine similarity (via PyTorch) finds the top 3 most relevant chunks
4. **Generation** — The retrieved chunks + question are passed to `Qwen2.5-7B-Instruct` via HuggingFace Inference API
5. **Memory** — Previous conversation turns are included in each LLM call for multi-turn chat

## 🧰 Tech Stack

| Component | Tool |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Similarity Search | PyTorch cosine similarity |
| LLM | `Qwen/Qwen2.5-7B-Instruct` via HF Inference API |
| UI | Gradio `ChatInterface` |
| Deployment | Hugging Face Spaces |

## 📦 Run Locally

```bash
git clone https://huggingface.co/spaces/KrayonKnight/WorldWar-QnA
cd WorldWar-QnA
pip install -r requirements.txt
```

Add your HuggingFace token as an environment variable:
```bash
export HF_TOKEN=your_token_here
```

Then run:
```bash
python app.py
```

## 📁 Project Structure