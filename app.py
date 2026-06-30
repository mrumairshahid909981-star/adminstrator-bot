from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import pandas as pd
import numpy as np
import re
import warnings
import gradio as gr

#  Suppress warnings 
warnings.filterwarnings("ignore", category=FutureWarning)

#  Load dataset 
file_path = r"C:\users\multi spot laptops\OneDrive\Desktop\destop\download\final_data (1).csv"
df = pd.read_csv(file_path)
df.rename(columns={'input': 'question', 'output': 'answer'}, inplace=True)

#  Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['question'] = df['question'].apply(clean_text)
df['answer'] = df['answer'].astype(str)


#  Load embedding model
print(" Loading embedding model: multi-qa-mpnet-base-dot-v1")
model = SentenceTransformer('multi-qa-mpnet-base-dot-v1')

#  Encode dataset 
print(" Encoding dataset questions...")
X_train = model.encode(df['question'].tolist(), show_progress_bar=True)

#  BM25 Keyword Retriever 
bm25_corpus = [q.split() for q in df['question'].tolist()]
bm25 = BM25Okapi(bm25_corpus)

#  Set Alpha
alpha = 0.8  # 80% semantic + 20% keyword

#  Retrieval function
def hybrid_retrieval(user_input, top_k=3):
    user_input_clean = clean_text(user_input)
    user_vec = model.encode([user_input_clean])
    
    # Semantic similarity
    semantic_scores = cosine_similarity(user_vec, X_train)[0]
    
    # BM25 keyword matching
    bm25_scores = np.array(bm25.get_scores(user_input_clean.split()))
    bm25_scores = bm25_scores / (bm25_scores.max() + 1e-8)
    
    # Combine both
    combined_scores = alpha * semantic_scores + (1 - alpha) * bm25_scores
    
    # Get top indices
    top_indices = combined_scores.argsort()[-top_k:][::-1]
    
    return top_indices, combined_scores

#  Chatbot logic
def chatbot_response(user_input):
    if not user_input.strip():
        return "Please enter a valid question.", []
    
    top_indices, combined_scores = hybrid_retrieval(user_input, top_k=4)
    best_idx = top_indices[0]
    
    best_answer = df.iloc[best_idx]['answer']
    best_question = df.iloc[best_idx]['question']
    confidence = combined_scores[best_idx]
    
    # Suggested related questions
    suggestions = [df.iloc[idx]['question'] for idx in top_indices[1:]]
    
    response_text = f"**Answer:** {best_answer}\n\n(Matched Question: _{best_question}_ | Confidence: {confidence:.2f})"
    return response_text, suggestions

# Build Gradio Interface 
def chatbot_ui(user_input):
    answer, suggestions = chatbot_response(user_input)
    suggestion_text = "\n".join([f"- {q}" for q in suggestions])
    if suggestion_text:
        suggestion_text = f"**You might also ask:**\n{suggestion_text}"
    return answer, suggestion_text

#  Gradio UI Setup 
with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo")) as demo:
    gr.Markdown("## University FAQ Chatbot")
    gr.Markdown("Ask a question related to university admissions, programs, or courses.")
    
    user_input = gr.Textbox(label="Enter your question", placeholder="e.g., What is your querey?")
    submit_btn = gr.Button(" Get Answer")
    answer_box = gr.Markdown(label="Answer")
    suggestion_box = gr.Markdown(label="Suggestions")
    
    submit_btn.click(fn=chatbot_ui, inputs=user_input, outputs=[answer_box, suggestion_box])

#  Launch App 
demo.launch(share= True)
