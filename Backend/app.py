from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from ai_engine import generate_answer, generate_quiz_ai, generate_answer_evaluable, generate_quiz_evaluable
from typing import Optional, List
from evaluate import EvaluationRequest, evaluate_quiz
from langdetect import detect
from pdf_engine import extract_pdf_text
from fastapi.staticfiles import StaticFiles

# ============================================================
# NOUVEAUX IMPORTS pour l'évaluation automatique
# ============================================================
from rag import graph_rag_retrieve
from reference_engine import generate_reference_answer, generate_reference_quiz
from metrics_engine import evaluate_all_metrics
from experiment_pipeline import run_full_experiment
import json

USER_LEVEL_STATE = "beginner"  
USER_PROFILE = {
    "level": "beginner",
    "score_history": [],
    "weak_topics": []
}
LAST_QUIZ = None

app = FastAPI(title="GAI Personalized Learning API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

def detect_language(text):
    try:
        return detect(text)
    except:
        return "en"


class AskRequest(BaseModel):
    question: str
    level: str = "beginner"
    background: str | None = None
    goal: str = "answer"
    language: str = "auto"

class QuizAnswer(BaseModel):
    question: str
    selected: str

class QuizSubmission(BaseModel):
    level: str
    answers: List[QuizAnswer]

class TranslateRequest(BaseModel):
    text: str
    target_language: str

class ImageRequest(BaseModel):
    prompt: str

class EvaluateAutoRequest(BaseModel):
    question: str
    level: str = "beginner"
    topic: Optional[str] = None
    use_rag: bool = True

import re

# ===== gen-diagram =====
@app.post("/generate-diagram")
async def generate_diagram(data: dict):

    user_input = data.get("prompt")
    diagram_type = data.get("type", "auto")

    # ===== TYPE HANDLING =====
    if diagram_type == "sequence":
        first_line = "sequenceDiagram"
        extra_rules = """
- Use ONLY valid sequenceDiagram syntax
- Example:
  User->>API: Request
  API->>DB: Query
- NO brackets []
- NO flowchart syntax
"""

    elif diagram_type == "architecture":
        first_line = "flowchart LR"
        extra_rules = """
- Create a SYSTEM ARCHITECTURE diagram
- Use subgraphs:
  Client Layer
  Application Layer
  AI Layer
  Data Layer
- Show clear layers and connections
"""

    elif diagram_type == "flowchart":
        first_line = "flowchart LR"
        extra_rules = """
- Create a detailed flowchart
- Use multiple steps and decisions
- Add loops if needed
"""

    else:  # 🤖 AUTO
        first_line = "flowchart LR"
        extra_rules = """
- Choose the BEST diagram style based on topic
- If topic is system → architecture
- If topic is process → flowchart
- Use subgraphs if relevant
"""

    # ===== GENERATION =====
    try:
         diagram = generate_answer(
            question=f"""
You are a senior software architect.

Generate a UNIQUE Mermaid diagram.

STRICT:
- Output ONLY Mermaid code
- First line: {first_line}
- Minimum 8-12 nodes
- Different structure EACH time
- Adapt to topic

STYLE:
- Use meaningful names (no generic A B C)
- Add parallel flows or loops
- Avoid repeating same structure
- Use icons inside nodes (👤 💻 ⚙️ 🤖 🗄️ ☁️)

{extra_rules}

Topic:
{user_input}
""",
        level="advanced",
        background="technical"
    )

    except Exception as e:
        if "rate_limit" in str(e):
            return {
                "error": "⚠️ API limit reached, try again in 1 minute"
            }
        else:
            raise HTTPException(status_code=500, detail=str(e))

    
    # ===== CLEAN =====
    diagram = diagram.strip()
    diagram = diagram.replace("```mermaid", "").replace("```", "").strip()


    # ===== FIX BAD OUTPUT =====
    if "<" in diagram or "Definition" in diagram:
        diagram = f"""{first_line}
User --> System --> Database
"""

    # ===== ENSURE VALID START =====
    if not diagram.startswith("flowchart") and not diagram.startswith("sequenceDiagram"):
        diagram = f"{first_line}\n" + diagram

    print("FINAL DIAGRAM:\n", diagram)

    return {"diagram": diagram}
    
# ===== explain-diagram =====
@app.post("/explain-diagram")
async def explain_diagram(data: dict):

    diagram = data.get("diagram")

    explanation = generate_answer(
        question=f"""
You are an expert teacher.

Explain the following diagram step by step.

RULES:
- Explain flow from start to end
- Use simple clear sentences
- No Definition / Example / Question format
- Just explain how system works
- Use paragraphs with line breaks

Diagram:
{diagram}
""",
        level="advanced",
        background="education"
    )

    return {"explanation": explanation}

# ===== PDF Upload =====
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    content = await file.read()

    with open("temp.pdf", "wb") as f:
        f.write(content)

    text = extract_pdf_text("temp.pdf")

    level_detect = generate_answer(
        question=f"""
    Classify this content level:
    {text[:1000]}
    
    Answer ONLY one word:
    beginner OR intermediate OR advanced
    """,
        level="advanced",
        background="analysis"
    ).lower().strip()
    
    summary = generate_answer(
        question=f"""
    Summarize this content clearly:
    
    {text[:2000]}
    
    Format EXACTLY:

    <b> 1. Main Idea <b>
    ....
    
    <b> 2. Key Concepts <b>
    ....
    
    <b> 3. Important Details <b>
    ....
    
    <b> 4. Conclusion <b>
    """,
        level=level_detect,
        background="education"
    )

    quiz = generate_quiz_ai(
        topic=text,
        level=level_detect,
    )

    return {
        "summary": summary,
        "quiz": quiz
    }
    
from fastapi import HTTPException
import traceback

@app.post("/ask")
def ask(request: AskRequest):

    global USER_PROFILE, LAST_QUIZ

    level_to_use = request.level.strip() if request.level else USER_PROFILE["level"]

    # ===== Language Detection =====
    detected_lang = detect_language(request.question)
    lang = request.language if request.language != "auto" else detect_language(request.question)

    print("LEVEL:", level_to_use)
    print("LANG:", lang)

    # ===== QUIZ =====
    if request.goal == "quiz":

        quiz_questions = generate_quiz_ai(
            topic=request.question,
            level=level_to_use,
            language=lang
        )

        LAST_QUIZ = quiz_questions
        print("QUIZ:", quiz_questions)

        return {
            "type": "quiz",
            "level": level_to_use,
            "language": lang,
            "questions": quiz_questions
        }

    # ===== ANSWER =====
    answer = generate_answer(
        question=request.question,
        level=level_to_use,
        background=request.background or "general",
        language=lang
    )

    return {
        "type": "answer",
        "level": level_to_use,
        "language": lang,
        "content": answer
    }


# ===== AI FEEDBACK FUNCTION =====
def generate_feedback(score, percentage, level):

    if percentage < 40:
        return "⚠️ You need to strengthen your basics. Focus on simple concepts and practice more."
    
    elif percentage < 75:
        return "👍 Good progress! You understand the basics, but you can improve with more practice."
    
    else:
        return "🔥 Excellent work! You are ready for more advanced topics."


# ===== EVALUATE =====
@app.post("/evaluate")
def evaluate(payload: EvaluationRequest):
    print("RECEIVED:", payload)
    global LAST_QUIZ, USER_PROFILE

    if LAST_QUIZ is None:
        return {"error": "No quiz available. Please request a quiz first."}

    score = 0
    total = len(payload.answers)

    for user_answer in payload.answers:
        for q in LAST_QUIZ:
            if q["question"] == user_answer.question:
                if q["answer"] == user_answer.selected:
                    score += 1

    percentage = round(score / total * 100, 2)

    # ===== ADAPTIVE SYSTEM =====

    USER_PROFILE["score_history"].append(percentage)
    
    avg = sum(USER_PROFILE["score_history"]) / len(USER_PROFILE["score_history"])
    
    if percentage <= 40:
        current_level = "beginner"
    elif percentage <= 75:
        current_level = "intermediate"
    else:
        current_level = "advanced"
    
    USER_PROFILE["level"] = current_level
    
    # feedback
    feedback = generate_feedback(score, percentage, current_level)
    
    # response
    return {
        "score": score,
        "total": total,
        "percentage": percentage,
        "level": current_level,      
        "feedback": feedback,
        "avg_score": round(avg, 2)   
    }

@app.get("/")
def root():
    return {"status": "Backend is running 🚀"}


@app.post("/translate")
def translate(req: TranslateRequest):

    prompt = f"""
You are a professional translator.

Translate the following JSON into {req.target_language}.

STRICT RULES:
- Only return the translated text
- Do NOT add explanations
- Do NOT add examples
- Do NOT add titles
- Do NOT change structure
- Keep JSON format EXACTLY the same
- Only translate text values
- Do NOT change keys

JSON:
{req.text}
"""

    translated = generate_answer(
        question=prompt,
        level="beginner",
        background="translation"
    )

    return {"translated": translated}


# ============================================================
# NOUVELLES ROUTES POUR L'ÉVALUATION AUTOMATIQUE
# ============================================================

@app.post("/evaluate-automatic")
async def evaluate_automatic(data: EvaluateAutoRequest):
    """
    Évaluation automatique d'une question unique.
    Compare la réponse de l'assistant avec une référence gold standard.
    """
    try:
        # RAG
        context_docs = graph_rag_retrieve(data.question, top_k=5) if data.use_rag else []
        context_text = "\n".join([d['doc_text'] for d in context_docs]) if context_docs else ""
        
        # Génération réponse assistant (système GenEdu)
        assistant_answer = generate_answer_evaluable(
            data.question, data.level, "general", 
            context_docs=context_docs if data.use_rag else None
        )
        
        # Génération réponse de référence (gold standard)
        reference_answer = generate_reference_answer(
            data.question, context_docs, data.level
        ) if data.use_rag else "No RAG context available"
        
        # Calcul des métriques
        metrics = evaluate_all_metrics(reference_answer, assistant_answer, context_text)
        
        return {
            "status": "success",
            "question": data.question,
            "level": data.level,
            "use_rag": data.use_rag,
            "assistant_answer": assistant_answer,
            "reference_answer": reference_answer,
            "metrics": metrics,
            "rag_context_preview": context_text[:300] if context_text else "No context"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/evaluate-automatic-quiz")
async def evaluate_automatic_quiz(data: dict):
    """
    Évaluation automatique d'un quiz.
    Compare le quiz généré avec un quiz de référence.
    """
    try:
        topic = data.get("topic", "")
        level = data.get("level", "beginner")
        
        # RAG
        context_docs = graph_rag_retrieve(topic, top_k=5)
        
        # Quiz assistant
        assistant_quiz = generate_quiz_evaluable(topic, level, context_docs=context_docs)
        
        # Quiz référence
        reference_quiz = generate_reference_quiz(topic, context_docs, level)
        
        # Comparaison simple (nombre de questions identiques)
        matching = 0
        total = min(len(assistant_quiz), len(reference_quiz))
        
        for aq, rq in zip(assistant_quiz, reference_quiz):
            if aq.get("answer") == rq.get("answer"):
                matching += 1
        
        accuracy = round(matching / max(total, 1), 4) if total > 0 else 0
        
        return {
            "status": "success",
            "topic": topic,
            "level": level,
            "assistant_quiz": assistant_quiz,
            "reference_quiz": reference_quiz,
            "comparison": {
                "matching_answers": matching,
                "total_questions": total,
                "accuracy": accuracy
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/run-experiment")
async def run_experiment():
    """
    Lance le pipeline expérimental complet (30-50 questions).
    Génère les CSV et le rapport JSON.
    """
    try:
        eval_df, report = run_full_experiment()
        return {
            "status": "success",
            "message": "Experiment completed successfully",
            "report": report,
            "files_generated": [
                "generation_results.csv",
                "evaluation_results.csv",
                "experiment_report.json"
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/experiment-report")
async def get_experiment_report():
    """
    Récupère le dernier rapport d'expérimentation généré.
    """
    try:
        with open("experiment_report.json", "r", encoding="utf-8") as f:
            report = json.load(f)
        return report
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No experiment report found. Run /run-experiment first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))