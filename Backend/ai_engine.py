import os
from groq import Groq
import json
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ============================================================
# FONCTIONS ORIGINALES (conservées pour compatibilité)
# ============================================================

def generate_answer(question, level, background, language="auto"):
    """
    FONCTION ORIGINALE - Conservée pour ne pas casser l'interface existante
    """
    lang_instruction = ""

    if language == "ar":
        lang_instruction = "Respond ONLY in Arabic. Do NOT use English."
    elif language == "fr":
        lang_instruction = "Réponds UNIQUEMENT en français. N'utilise pas l'anglais."
    elif language == "en":
        lang_instruction = "Respond ONLY in English."
    else:
        lang_instruction = "Respond in the SAME language as the question."
        
    prompt = f"""
    You are an AI tutor.
    {lang_instruction}
    Explain the following topic for a {level} learner.
    Background: {background}

    Language rules:
    - If language = "auto": respond in SAME language as the question
    - Otherwise: respond strictly in {language}
    Rules:
    - Keep the answer clear and concise
    - Do NOT use symbols like ** or markdown
    - Maximum 150 words
    - Adapt your explanation based on student level:
    
        - beginner → simple words + examples
        - intermediate → moderate explanation + some details
        - advanced → technical explanation + deeper concepts
    
    Student level: {level}
    Background: {background}
    - Structure the answer like this:

    <b>Definition:<b>
    ...
    
    <b>Explanation:<b>
    ...
    
    <b>Example:<b>
    ...
    
    <b>Question:<b>
    {question}
    """
   
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


def generate_quiz_ai(topic, level, language="en"):
    """
    FONCTION ORIGINALE - Conservée pour compatibilité
    """
    prompt = f"""
Generate 5 high-quality multiple-choice questions about:{topic}

Level: {level}
Language: {language}

Rules:
- Questions must be diverse and cover different concepts
- Each question has 4 choices
- Only 1 correct answer
- No repetition
- Clear educational style
- Return ONLY valid JSON

Format:
[
  {{
    "question": "...",
    "choices": ["...", "...", "...", "..."],
    "answer": "..."
  }}
]
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.choices[0].message.content.strip()

    # تنظيف
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except:
        print("❌ JSON ERROR:", text)
        return []


# ============================================================
# NOUVELLES FONCTIONS ÉVALUABLES (pour l'évaluation automatique)
# ============================================================

def generate_answer_evaluable(question, level, background, language="auto", context_docs=None):
    """
    NOUVEAU: Version évaluable avec structure contrôlée et traçabilité RAG
    """
    lang_instruction = ""
    if language == "ar":
        lang_instruction = "Respond ONLY in Arabic. Do NOT use English."
    elif language == "fr":
        lang_instruction = "Réponds UNIQUEMENT en français. N'utilise pas l'anglais."
    elif language == "en":
        lang_instruction = "Respond ONLY in English."
    else:
        lang_instruction = "Respond in the SAME language as the question."
    
    # Ajouter contexte RAG si disponible
    context_section = ""
    if context_docs:
        ctx = "\n".join([f"- {d['doc_text']}" for d in context_docs[:3]])
        context_section = f"""
        Context from knowledge base:
        {ctx}
        
        IMPORTANT: Base your answer on the context above. If the context doesn't contain the answer, say "I don't have enough information in the course materials."
        """
    
    prompt = f"""You are an AI tutor for personalized learning.
    {lang_instruction}
    
    {context_section}
    
    Explain the following topic for a {level} learner.
    Background: {background}
    
    STRICT RULES:
    - Keep the answer clear and concise (max 150 words)
    - Do NOT use markdown symbols like ** or ##
    - Adapt complexity to student level:
        * beginner → simple words + concrete examples
        * intermediate → moderate detail + some technical terms
        * advanced → technical + deeper concepts + connections
    
    STRUCTURE (mandatory):
    Definition: [1-2 sentences defining the concept]
    Explanation: [2-3 sentences explaining how it works]
    Example: [1 concrete example]
    
    Question: {question}
    """
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content.strip()


def generate_quiz_evaluable(topic, level, language="en", context_docs=None):
    """
    NOUVEAU: Version évaluable avec métadonnées de qualité
    """
    context_section = ""
    if context_docs:
        ctx = "\n".join([f"- {d['doc_text']}" for d in context_docs[:3]])
        context_section = f"""
        Based ONLY on this context:
        {ctx}
        """
    
    prompt = f"""Generate 5 high-quality multiple-choice questions about: {topic}
    {context_section}
    
    Level: {level}
    Language: {language}
    
    STRICT RULES:
    - Questions must be diverse and cover different concepts
    - Each question has exactly 4 choices
    - Only 1 correct answer
    - Distractors (wrong answers) must be PLAUSIBLE but clearly incorrect
    - Return ONLY valid JSON
    
    QUALITY CRITERIA:
    - Distractors should reflect common misconceptions
    - Questions should test understanding, not just memorization
    - Include one "application" question (apply concept to new scenario)
    
    Format:
    [
      {{
        "question": "...",
        "choices": ["...", "...", "...", "..."],
        "answer": "...",
        "question_type": "factual|conceptual|application",
        "distractor_quality": "high|medium|low"
      }}
    ]
    """
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    
    text = response.choices[0].message.content.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    
    try:
        return json.loads(text)
    except:
        print("❌ JSON ERROR:", text)
        return []