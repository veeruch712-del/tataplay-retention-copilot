import glob
import json
import os
import re
import time
from typing import Literal, Optional

import chromadb
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, f1_score

import mock_llm

HEADERS = {
    "Authorization": "Bearer local-offline-key",
    "Content-Type": "application/json",
}
MODEL_NAME = "meta-llama/llama-3.1-8b-instruct"


class TicketExtraction(BaseModel):
    subscriber_id: Optional[str] = Field(default=None, pattern=r"^TP\d{5}$")
    category: Literal["billing", "signal", "plan_change", "cancellation"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def call_llm(messages: list[dict], max_tokens: int = 250, temperature: float = 0.0) -> dict:
    """Wrapper around mock_llm.post with automatic 429 rate-limit retry."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(4):
        resp = mock_llm.post(mock_llm.URL, headers=HEADERS, json=payload, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            time.sleep(0.01)
            continue
        raise RuntimeError(f"LLM API error {resp.status_code}: {resp.text}")
    raise RuntimeError("Exceeded retries on HTTP 429")


def chunk_policy_sentences(text: str) -> list[str]:
    """Split policy document into clean individual sentences for precise retrieval."""
    return [s.strip() for s in re.split(r"(?<=[.])\s+", text.strip()) if s.strip()]


def build_policy_index():
    """Embed policy sentences with SentenceTransformer and store in ChromaDB."""
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.Client()
    try:
        client.delete_collection("tataplay_policies")
    except Exception:
        pass
    collection = client.create_collection(name="tataplay_policies")

    docs, metadatas, ids = [], [], []
    for path in sorted(glob.glob("data/policies/*.txt")):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        for idx, sent in enumerate(chunk_policy_sentences(raw)):
            docs.append(sent)
            metadatas.append({"source_file": fname, "chunk_id": idx})
            ids.append(f"{fname}::{idx}")

    embeddings = embedder.encode(docs, normalize_embeddings=True).tolist()
    collection.add(documents=docs, embeddings=embeddings, metadatas=metadatas, ids=ids)
    return embedder, collection


def retrieve_chunks(embedder, collection, query: str, top_k: int = 2) -> list[dict]:
    q_emb = embedder.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=top_k)
    hits = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        hits.append({"source_file": meta["source_file"], "text": doc})
    return hits


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    tickets_df = pd.read_csv("data/raw/tickets.csv")
    policy_eval_df = pd.read_csv("data/raw/policy_eval.csv")

    # =========================================================================
    # TASK 1: TICKET CLASSIFICATION (ZERO-SHOT VS FEW-SHOT)
    # =========================================================================
    print("=== TASK 1: TICKET CLASSIFICATION ===")
    mock_llm.reset()
    zs_sys = (
        "You are a TICKET CLASSIFIER for Tata Play DTH support. "
        "Classify the ticket into one of: billing, signal, plan_change, cancellation. "
        "Reply with only the label."
    )
    zs_preds, zs_tokens = [], 0
    for txt in tickets_df["text"]:
        out = call_llm([{"role": "system", "content": zs_sys}, {"role": "user", "content": txt}], max_tokens=20)
        zs_preds.append(out["choices"][0]["message"]["content"].strip().lower())
        zs_tokens += out["usage"]["prompt_tokens"] + out["usage"]["completion_tokens"]

    # Clean 2-shot exemplars per category covering key domain terms
    few_shot_examples = [
        ("I was charged twice for my recharge and want a refund of the extra payment.", "billing"),
        ("Money was deducted via auto renew but my bill still shows pending.", "billing"),
        ("There is no signal and heavy pixelation on my set top box screen.", "signal"),
        ("Channels are freezing after rain and the picture keeps breaking.", "signal"),
        ("I want to upgrade my plan and add a sports pack.", "plan_change"),
        ("Please switch my subscription to a lower monthly pack.", "plan_change"),
        ("Please cancel and close my subscription permanently.", "cancellation"),
        ("I am shifting abroad so disconnect and stop my connection.", "cancellation"),
    ]
    examples_block = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in few_shot_examples)
    fs_sys = (
        "You are a TICKET CLASSIFIER for Tata Play DTH support. "
        "Classify the ticket into one of: billing, signal, plan_change, cancellation. "
        f"Reply with only the label.\n\n{examples_block}"
    )

    mock_llm.reset()
    fs_preds, fs_tokens = [], 0
    for txt in tickets_df["text"]:
        out = call_llm([{"role": "system", "content": fs_sys}, {"role": "user", "content": txt}], max_tokens=20)
        fs_preds.append(out["choices"][0]["message"]["content"].strip().lower())
        fs_tokens += out["usage"]["prompt_tokens"] + out["usage"]["completion_tokens"]

    y_true = tickets_df["true_category"].tolist()
    print(f"Zero-shot -> Accuracy: {accuracy_score(y_true, zs_preds):.4f}, Macro F1: {f1_score(y_true, zs_preds, average='macro'):.4f}, Tokens: {zs_tokens:,}")
    print(f"Few-shot  -> Accuracy: {accuracy_score(y_true, fs_preds):.4f}, Macro F1: {f1_score(y_true, fs_preds, average='macro'):.4f}, Tokens: {fs_tokens:,}")
    print("\nFew-shot classification report:")
    print(classification_report(y_true, fs_preds, digits=3))

    # =========================================================================
    # TASK 2: STRUCTURED EXTRACTION WITH PYDANTIC VALIDATION + RETRY
    # =========================================================================
    print("=== TASK 2: STRUCTURED TICKET EXTRACTION ===")
    mock_llm.reset()
    ext_sys = (
        "You are a TICKET EXTRACTOR. Return valid JSON with keys: "
        "subscriber_id (TPxxxxx or null), category (billing|signal|plan_change|cancellation), "
        "urgency (integer 1-5), wants_refund (boolean)."
    )

    first_pass_ok = 0
    retry_recovered = 0
    failed_records = 0
    extracted_records = []

    for _, row in tickets_df.iterrows():
        msgs = [
            {"role": "system", "content": ext_sys},
            {"role": "user", "content": str(row["text"])},
        ]
        parsed_obj = None
        for attempt in range(2):
            out = call_llm(msgs, max_tokens=150)
            raw_reply = out["choices"][0]["message"]["content"].strip()
            try:
                data = json.loads(raw_reply)
                parsed_obj = TicketExtraction.model_validate(data)
                if attempt == 0:
                    first_pass_ok += 1
                else:
                    retry_recovered += 1
                break
            except (json.JSONDecodeError, ValidationError) as err:
                msgs.append({"role": "assistant", "content": raw_reply})
                msgs.append({
                    "role": "user",
                    "content": f"VALIDATION ERROR: {err}. Return strictly valid JSON matching the schema.",
                })

        if parsed_obj is not None:
            rec = parsed_obj.model_dump()
            rec["ticket_id"] = row["ticket_id"]
            extracted_records.append(rec)
        else:
            failed_records += 1

    print(
        f"Total tickets: {len(tickets_df)} | First-pass valid: {first_pass_ok} | "
        f"Retry-recovered: {retry_recovered} | Unrecoverable (empty/corrupt): {failed_records}"
    )
    print(f"Sample extracted record: {extracted_records[0]}")

    # =========================================================================
    # TASK 3: POLICY RAG ASSISTANT (CHROMADB + GROUNDED VS UNGROUNDED)
    # =========================================================================
    print("\n=== TASK 3: POLICY RAG ASSISTANT & HALLUCINATION GUARD ===")
    embedder, collection = build_policy_index()
    print(f"Indexed {collection.count()} policy sentences into ChromaDB.")

    grounded_sys = (
        "You are a Tata Play POLICY ASSISTANT. Answer the question using ONLY the provided CONTEXT. "
        "If the context does not contain the answer, say you don't have enough information."
    )
    ungrounded_sys = "You are a Tata Play POLICY ASSISTANT. Answer the customer's question helpfully."

    mock_llm.reset()
    in_policy_total = 0
    retrieval_hits = 0
    fact_hits = 0
    oos_total = 0
    oos_abstained_grounded = 0
    oos_hallucinated_ungrounded = 0

    for _, row in policy_eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"] if pd.notna(row["expected_file"]) else None
        exp_fact = row["expected_fact"] if pd.notna(row["expected_fact"]) else None

        hits = retrieve_chunks(embedder, collection, q, top_k=2)
        context_str = "\n".join(f"[{h['source_file']}] {h['text']}" for h in hits)
        user_prompt = f"CONTEXT:\n{context_str}\n\nQUESTION: {q}"

        grounded_out = call_llm(
            [{"role": "system", "content": grounded_sys}, {"role": "user", "content": user_prompt}],
            max_tokens=160,
        )["choices"][0]["message"]["content"].strip()

        if exp_file is not None:
            in_policy_total += 1
            if any(h["source_file"] == exp_file for h in hits):
                retrieval_hits += 1
            if exp_fact.lower() in grounded_out.lower():
                fact_hits += 1
        else:
            oos_total += 1
            if "don't have enough information" in grounded_out.lower():
                oos_abstained_grounded += 1
            ungrounded_out = call_llm(
                [{"role": "system", "content": ungrounded_sys}, {"role": "user", "content": user_prompt}],
                max_tokens=160,
            )["choices"][0]["message"]["content"].strip()
            if "don't have enough information" not in ungrounded_out.lower():
                oos_hallucinated_ungrounded += 1

    print(f"In-policy retrieval recall@2: {retrieval_hits}/{in_policy_total} ({retrieval_hits/in_policy_total:.1%})")
    print(f"In-policy grounded fact accuracy: {fact_hits}/{in_policy_total} ({fact_hits/in_policy_total:.1%})")
    print(f"Out-of-scope abstention rate (grounded): {oos_abstained_grounded}/{oos_total}")
    print(f"Out-of-scope hallucination rate (ungrounded): {oos_hallucinated_ungrounded}/{oos_total}")

    # =========================================================================
    # TASK 4: RETENTION BRIEFS FOR TOP 15 PRIORITY QUEUE
    # =========================================================================
    print("\n=== TASK 4: RETENTION BRIEFS (TOP 15 PRIORITY QUEUE) ===")
    pq_df = pd.read_csv("outputs/priority_queue.csv")
    subs_df = pd.read_csv("data/clean/subscribers.csv")
    rech_df = pd.read_csv("data/clean/recharges.csv")

    failed_6m = (
        rech_df[rech_df["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .to_dict()
    )
    tenure_map = subs_df.set_index("subscriber_id")["tenure_months"].to_dict()

    brief_sys = (
        "You are a Tata Play RETENTION BRIEF generator. "
        "Return strictly valid JSON with keys: subscriber_id, risk_band, recommended_action, policy_source."
    )

    mock_llm.reset()
    briefs = []
    for _, row in pq_df.iterrows():
        sid = row["subscriber_id"]
        prob = float(row["churn_probability"])
        band = "High" if prob >= 0.50 else ("Medium" if prob >= 0.20 else "Low")
        ten = int(tenure_map.get(sid, 0))
        nf = int(failed_6m.get(sid, 0))

        if band == "High" and nf >= 3:
            rag_query = "High risk subscriber with 3 or more failed recharges auto-renew setup call 7 day grace extension"
        elif band == "High" and ten >= 12:
            rag_query = "High risk subscriber tenure of 12 months or more loyalty discount of 15 percent"
        else:
            rag_query = "High risk subscriber tenure below 12 months free add-on pack for 2 months"

        hits = retrieve_chunks(embedder, collection, rag_query, top_k=2)
        ctx = "\n".join(f"[{h['source_file']}] {h['text']}" for h in hits)
        user_msg = (
            f"subscriber_id: {sid}\n"
            f"risk_band: {band}\n"
            f"tenure_months: {ten}\n"
            f"failed_recharges_6m: {nf}\n"
            f"segment: {row['segment']}\n"
            f"expected_loss_6m: {row['expected_loss_6m']}\n"
            f"POLICY CONTEXT:\n{ctx}"
        )

        out = call_llm([{"role": "system", "content": brief_sys}, {"role": "user", "content": user_msg}], max_tokens=200)
        raw_json = out["choices"][0]["message"]["content"].strip()
        validated = RetentionBrief.model_validate_json(raw_json)
        brief_dict = validated.model_dump()
        brief_dict["priority_rank"] = int(row["priority_rank"])
        brief_dict["expected_loss_6m"] = float(row["expected_loss_6m"])
        briefs.append(brief_dict)

    out_path = "outputs/retention_briefs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")

    print(f"Saved {len(briefs)} schema-validated retention briefs to {out_path}")
    for b in briefs:
        print(f"  #{b['priority_rank']:2d} {b['subscriber_id']} ({b['risk_band']}): {b['recommended_action']} [{b['policy_source']}]")


if __name__ == "__main__":
    main()
