import os
from transformers import pipeline
from huggingface_hub import InferenceClient
import torch
import torch.nn.functional as F
import gradio as gr

with  open("World_war.txt", "r", encoding="utf-8") as f:
    text = f.read()
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]


embedder = pipeline("feature-extraction", model="sentence-transformers/all-MiniLM-L6-v2")

def get_embedding(text):
    output=embedder(text)
    tensor = torch.tensor(output[0])
    embedding = tensor.mean(dim=0)
    return F.normalize(embedding, dim=0)

chunk_embeddings = [get_embedding(chunk) for chunk in chunks]


def search(question,chunks,chunk_embeddings,top_k=3):
    question_embedding = get_embedding(question)
    similarities=[
        F.cosine_similarity(question_embedding.unsqueeze(0), chunk_emb.unsqueeze(0)).item()
        for chunk_emb in chunk_embeddings
    ]
    top_indices = sorted(range(len(similarities)), key = lambda i: similarities[i],reverse=True)[:top_k]
    return [chunks[i] for i in top_indices]

client = InferenceClient(
    model="Qwen/Qwen2.5-7B-Instruct",
    token=os.environ.get("HF_TOKEN")
)

def chat(question, history):
    messages = [{"role": "system", "content": "Answer using only the context. If unsure, say I don't know"}]

    for turn in history:
        if isinstance(turn, dict):
            messages.append({"role": turn["role"], "content": turn["content"]})
        else:
            messages.append({"role": "user", "content": turn[0]})
            messages.append({"role": "assistant", "content": turn[1]})

    relevant_chunks = search(question, chunks, chunk_embeddings, top_k=3)
    context = "\n\n".join(relevant_chunks)
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    response = client.chat_completion(messages=messages, max_tokens=300)
    return response.choices[0].message.content

demo = gr.ChatInterface(
    fn=chat,
    title="World War Q&A",
    description="Ask anything about the World War, I remember previous questions 😁"
)
demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)