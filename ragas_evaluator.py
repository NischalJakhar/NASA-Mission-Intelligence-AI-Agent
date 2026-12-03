import math
import os
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                              reference: Optional[str] = None,
                              reference_contexts: Optional[List[str]] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics

    Always computes response_relevancy and faithfulness.
    If a reference answer is given: also bleu_score and rouge_score.
    If reference contexts are given: also context_precision.
    Never raises: problems are returned as {"error": "..."}.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    # Validate inputs (rubric: clear error message, no crashes)
    if not isinstance(question, str) or not question.strip():
        return {"error": "Cannot evaluate: the question is empty."}
    if not isinstance(answer, str) or not answer.strip():
        return {"error": "Cannot evaluate: the answer is empty."}
    if isinstance(contexts, str):
        contexts = [contexts]
    if not isinstance(contexts, list):
        return {"error": "Cannot evaluate: contexts must be a list of strings."}
    contexts = [c for c in contexts if isinstance(c, str) and c.strip()]

    # chat.py stores the sidebar key in CHROMA_OPENAI_API_KEY
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
    if not api_key:
        return {"error": "Cannot evaluate: no OpenAI API key found."}

    # TODO: Create evaluator LLM with model gpt-4.1-mini
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4.1-mini", api_key=api_key, temperature=0))

    # TODO: Create evaluator_embeddings with model text-embedding-3-small
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key))

    # TODO: Define an instance for each metric to evaluate
    metrics = {
        "response_relevancy": ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    }
    if contexts:                                   # faithfulness needs context to check against
        metrics["faithfulness"] = Faithfulness(llm=evaluator_llm)
    if reference:                                  # need an expected answer
        metrics["bleu_score"] = BleuScore()
        metrics["rouge_score"] = RougeScore()
    if reference_contexts and contexts:            # need the "correct" passages
        metrics["context_precision"] = NonLLMContextPrecisionWithReference()

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
        reference=reference,
        reference_contexts=reference_contexts,
    )

    # TODO: Evaluate the response using the metrics
    # One metric at a time, so a single failure doesn't lose the other scores.
    scores, problems = {}, []
    for name, metric in metrics.items():
        try:
            value = float(metric.single_turn_score(sample))
            if math.isnan(value):
                problems.append(f"{name} returned no score")
            else:
                scores[name] = round(min(1.0, max(0.0, value)), 4)   # keep in 0..1 for st.progress
        except Exception as e:
            problems.append(f"{name} failed: {str(e)[:150]}")

    # TODO: Return the evaluation results
    if not scores:
        return {"error": "; ".join(problems) or "No metrics could be computed."}
    if problems:
        scores["warnings"] = "; ".join(problems)   # chat.py only displays numbers, so this is ignored there
    return scores