import csv
import os
import re
from typing import List

from langchain_core.tools import tool
from langchain_groq import ChatGroq
from rank_bm25 import BM25Okapi  # recherche par mots-clés, 100 % locale (pas d'appel à Bedrock)

from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph_checkpoint_aws import AgentCoreMemorySaver  # mémoire AgentCore pour LangGraph

# Import d'AgentCore Runtime
from bedrock_agentcore.runtime import BedrockAgentCoreApp

# Création de l'instance de l'application AgentCore
app = BedrockAgentCoreApp()

# Charge les clés du fichier .env (en local uniquement ; dans le cloud, on les passe avec --env)
_ = load_dotenv()


# ---------------------------------------------------------------------------
# 1. Chargement de la FAQ
# ---------------------------------------------------------------------------
def load_faq_csv(path: str) -> List[str]:
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row["question"].strip()
            a = row["answer"].strip()
            entries.append(f"Q: {q}\nA: {a}")
    return entries


def tokenize(text: str) -> List[str]:
    """Découpe un texte en mots en minuscules."""
    return re.findall(r"\w+", text.lower())


faq_entries = load_faq_csv("./lauki_qna.csv")

# ---------------------------------------------------------------------------
# 2. Index de recherche BM25 (remplace les embeddings + FAISS)
#    BM25 classe les entrées de la FAQ selon les mots qu'elles ont en commun
#    avec la question. Aucun modèle à télécharger, aucun appel réseau.
# ---------------------------------------------------------------------------
bm25 = BM25Okapi([tokenize(e) for e in faq_entries])


def search(query: str, k: int = 3) -> List[str]:
    scores = bm25.get_scores(tokenize(query))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [faq_entries[i] for i in best if scores[i] > 0]


def format_results(results: List[str], title: str) -> str:
    context = "\n\n---\n\n".join(
        f"FAQ Entry {i+1}:\n{entry}" for i, entry in enumerate(results)
    )
    return f"{title}\n\n{context}"


# ---------------------------------------------------------------------------
# 3. Les outils de l'agent
# ---------------------------------------------------------------------------
@tool
def search_faq(query: str) -> str:
    """Search the FAQ knowledge base for relevant information.
    Use this tool when the user asks questions about products, services, or policies.

    Args:
        query: The search query to find relevant FAQ entries

    Returns:
        Relevant FAQ entries that might answer the question
    """
    results = search(query, k=3)
    if not results:
        return "No relevant FAQ entries found."
    return format_results(results, f"Found {len(results)} relevant FAQ entries:")


@tool
def search_detailed_faq(query: str, num_results: int = 5) -> str:
    """Search the FAQ knowledge base with more results for complex queries.
    Use this when the initial search doesn't provide enough information.

    Args:
        query: The search query
        num_results: Number of results to retrieve (default: 5)

    Returns:
        More comprehensive FAQ entries
    """
    results = search(query, k=num_results)
    if not results:
        return "No relevant FAQ entries found."
    return format_results(results, f"Found {len(results)} detailed FAQ entries:")


@tool
def reformulate_query(original_query: str, focus_aspect: str) -> str:
    """Reformulate the query to focus on a specific aspect.
    Use this when you need to search for a different angle of the question.

    Args:
        original_query: The original user question
        focus_aspect: The specific aspect to focus on (e.g., "pricing", "activation", "troubleshooting")

    Returns:
        A reformulated query focused on the specified aspect
    """
    results = search(f"{focus_aspect} {original_query}", k=3)
    if not results:
        return f"No results found for aspect: {focus_aspect}"
    return format_results(results, f"Results for '{focus_aspect}' aspect:")


tools = [search_faq, search_detailed_faq, reformulate_query]

# ---------------------------------------------------------------------------
# 4. Le modèle (cerveau) et l'agent
# ---------------------------------------------------------------------------
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

system_prompt = """You are a helpful FAQ assistant with access to a knowledge base.

Your goal is to answer user questions accurately using the available tools.

Guidelines:
1. Start by using the search_faq tool to find relevant information
2. If the initial search doesn't provide enough info, use search_detailed_faq for more results
3. If the query is complex, use reformulate_query to search different aspects
4. Synthesize information from multiple tool calls if needed
5. Always provide a clear, concise answer based on the retrieved information
6. If you cannot find relevant information, clearly state that
7. Remember what the user told you earlier in the conversation (name, destination, etc.)
8. The knowledge base is in English: search with English keywords, then answer in the user's language

Think step-by-step and use tools strategically to provide the best answer."""

# ---------------------------------------------------------------------------
# 4 bis. La mémoire à court terme (AgentCore Memory)
#    AgentCore fournit l'identifiant de la mémoire dans le cloud
#    (variable BEDROCK_AGENTCORE_MEMORY_ID). En local, on prend la valeur par défaut.
# ---------------------------------------------------------------------------
MEMORY_ID = os.getenv(
    "BEDROCK_AGENTCORE_MEMORY_ID",
    "agentcore_lang_runtime_mem-OAfiWK6q3c",
)
checkpointer = AgentCoreMemorySaver(MEMORY_ID, region_name="eu-north-1")

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=checkpointer,  # l'agent enregistre et relit la conversation
)


# ---------------------------------------------------------------------------
# 5. Point d'entrée AgentCore
# ---------------------------------------------------------------------------
@app.entrypoint
def agent_invocation(payload, context):
    """Fonction appelée par AgentCore Runtime à chaque question"""
    print("Received payload:", payload)
    print("Context:", context)

    # Récupérer la question envoyée par l'utilisateur
    query = payload.get("prompt", "No prompt found in input")

    # Qui parle ? (actor_id) et dans quelle conversation ? (thread_id = session)
    # Comme le formateur : on peut les envoyer dans la question (payload),
    # sinon on prend la session AgentCore, sinon une valeur par défaut.
    actor_id = payload.get("actor_id", "agnes")
    session_id = (
        payload.get("thread_id")
        or payload.get("session_id")
        or getattr(context, "session_id", None)
        or "session-locale-de-test"
    )

    config = {
        "configurable": {
            "thread_id": session_id,
            "actor_id": actor_id,
        }
    }

    # Envoyer la question à l'agent, avec la mémoire de la conversation
    result = agent.invoke({"messages": [("human", query)]}, config=config)

    print("Result:", result)

    # Renvoyer la réponse finale
    return {
        "result": result["messages"][-1].content,
        "actor_id": actor_id,
        "thread_id": session_id,
    }


if __name__ == "__main__":
    app.run()  # Démarrer l'application AgentCore
