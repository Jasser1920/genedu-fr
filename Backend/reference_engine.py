"""
reference_engine.py
Génère des réponses de référence (gold standard) pour l'évaluation automatique.
Ces réponses servent de vérité terrain pour calculer BLEU, ROUGE, BERTScore.
"""

import os
from groq import Groq
from rag import graph_rag_retrieve
import json
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_reference_answer(question: str, context_docs: list, level: str) -> str:
    """
    Génère une réponse de référence (gold standard) pédagogique
    basée UNIQUEMENT sur le contexte RAG fourni.
    
    Cette réponse représente la qualité maximale attendue d'un enseignant expert.
    """
    context = "\n".join([f"- {d['doc_text']}" for d in context_docs[:3]]) if context_docs else "No context available"
    
    prompt = f"""You are an expert teacher writing a MODEL ANSWER (gold standard).
    
    STRICT RULES:
    - Base your answer ONLY on the provided context
    - Answer must be pedagogically perfect for a {level} student
    - Structure: Definition → Explanation → Example
    - Maximum 150 words
    - Clear, concise, no hallucination
    - If context lacks information, say "Information not available in context"
    
    Context:
    {context}
    
    Question: {question}
    
    Model Answer:"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3  # Low temp for consistency and determinism
    )
    return response.choices[0].message.content.strip()


def generate_reference_quiz(topic: str, context_docs: list, level: str, language: str = "en"):
    """
    Génère un quiz de référence (gold standard) basé sur le contexte.
    Les distracteurs doivent être plausibles mais clairement incorrects.
    """
    context = "\n".join([f"- {d['doc_text']}" for d in context_docs[:3]]) if context_docs else "No context available"
    
    prompt = f"""You are an expert teacher creating a MODEL QUIZ (gold standard).
    
    STRICT RULES:
    - Questions MUST be answerable from the provided context ONLY
    - 5 high-quality MCQs
    - 4 choices each, 1 correct answer
    - Distractors must be plausible but clearly wrong based on context
    - Return ONLY valid JSON
    
    Context:
    {context}
    
    Topic: {topic}
    Level: {level}
    Language: {language}
    
    Format:
    [
      {{
        "question": "...",
        "choices": ["...", "...", "...", "..."],
        "answer": "...",
        "distractor_quality": "high/medium/low"
      }}
    ]
    
    Model Quiz:"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    text = response.choices[0].message.content.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    
    try:
        return json.loads(text)
    except:
        print("❌ Reference Quiz JSON ERROR:", text)
        return []