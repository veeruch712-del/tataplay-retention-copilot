import glob
import json
import os
import sqlite3
import time
from typing import Literal, Optional

import chromadb
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer

import mock_llm

URL = mock_llm.URL
HEADERS = {
    "Authorization": "Bearer local-offline-key",
    "Content-Type": "application/json",
}
MODEL_NAME = "openai/gpt-4o-mini"

CALL_STATS = {"total_http_calls": 0, "rate_limited_429": 0}


def reset_client_and_mock() -> None:
    mock_llm.reset()
    CALL_STATS["total_http_calls"] = 0
    CALL_STATS["rate_limited_429"] = 0


# =============================================================================
# TASK 1: RELIABLE CLIENT (call_llm)
# =============================================================================
def call_llm(
    messages: list[dict],
    max_tokens: int = 250,
    temperature: float = 0.0,
    headers: Optional[dict] = None,
    url: str = URL,
    return_meta: bool = False,
):
    """Calls mock_llm (or live endpoint when LLM_MODE=live) with exponential backoff on HTTP 429."""
    mode = os.getenv("LLM_MODE", "mock").lower()
    if mode == "live":
        api_key = os.getenv("LLM_API_KEY", "")
        if not api_key:
            raise RuntimeError("LLM_MODE=live requires LLM_API_KEY in environment.")
        active_headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    else:
        active_headers = HEADERS if headers is None else headers

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(4):
        CALL_STATS["total_http_calls"] += 1
        resp = mock_llm.post(url, headers=active_headers, json=payload, timeout=15)
        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            if return_meta:
                return {"text": text, "finish_reason": finish_reason, "usage": body.get("usage", {})}
            return text
        if resp.status_code == 429:
            CALL_STATS["rate_limited_429"] += 1
            if attempt < 3:
                time.sleep(0.05 * (2**attempt))
                continue
            raise RuntimeError("HTTP 429: Rate limit exceeded after 3 retries.")
        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"HTTP {resp.status_code} client error: {resp.text}")
        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")
    raise RuntimeError("Failed after retries.")


# =============================================================================
# TASK 3: PYDANTIC SCHEMA (TicketRecord) & TASK 5 (RetentionBrief)
# =============================================================================
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = Field(default=None, pattern=r"^TP\d{5}$")
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start += size - overlap
    return chunks


def build_policy_collection(embedder: SentenceTransformer, name: str, size: int = 400, overlap: int = 60):
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    docs, metas, ids = [], [], []
    for path in sorted(glob.glob("data/policies/*.txt")):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        for idx, ch in enumerate(chunk_text(raw, size=size, overlap=overlap)):
            docs.append(ch)
            metas.append({"source_file": fname, "chunk_id": idx})
            ids.append(f"{fname}::{idx}")
    embs = embedder.encode(docs, normalize_embeddings=True).tolist()
    col.add(documents=docs, embeddings=embs, metadatas=metas, ids=ids)
    return col


def build_part_b_features(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    """Rebuilds the exact Part B feature table as of 2026-03-31."""
    cutoff = pd.Timestamp("2026-03-31")
    rech = rech_df.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    succ = rech[rech["status"] == "success"]
    fail = rech[rech["status"] == "failed"]

    n_succ = succ.groupby("subscriber_id").size().rename("n_success_6m")
    n_fail = fail.groupby("subscriber_id").size().rename("n_failed_6m")
    last_succ = succ.groupby("subscriber_id")["recharge_date"].max()
    recency = (cutoff - last_succ).dt.days.rename("recency_days")

    df = subs_df.merge(n_succ, on="subscriber_id", how="left")
    df = df.merge(n_fail, on="subscriber_id", how="left")
    df = df.merge(recency, on="subscriber_id", how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    return df


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    tickets_df = pd.read_csv("data/raw/tickets.csv")
    few_shot_df = pd.read_csv("data/raw/few_shot_examples.csv")
    policy_eval_df = pd.read_csv("data/raw/policy_eval.csv")

    # =========================================================================
    # TASK 1: CLIENT DEMONSTRATIONS
    # =========================================================================
    print("=== PART D TASK 1: CALL_LLM DEMONSTRATIONS ===")
    reset_client_and_mock()
    try:
        call_llm([{"role": "user", "content": "hi"}], headers={"Content-Type": "application/json"})
    except RuntimeError as e:
        print(f"1. Missing Authorization header -> {e}")

    reset_client_and_mock()
    try:
        call_llm([{"role": "user", "content": "hi"}], url="https://api.mock.local/v1/wrong")
    except RuntimeError as e:
        print(f"2. Wrong URL -> {e}")

    reset_client_and_mock()
    trunc = call_llm(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain Tata Play DTH plans in detail."},
        ],
        max_tokens=3,
        return_meta=True,
    )
    print(f"3. max_tokens=3 -> text={trunc['text']!r}, finish_reason={trunc['finish_reason']!r}")

    reset_client_and_mock()
    mem_reply = call_llm(
        [
            {"role": "user", "content": "Hi, my name is Veeru."},
            {"role": "assistant", "content": "Hello Veeru! How can I help you today?"},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    print(f"4. Multi-turn memory test ('What is my name?') -> {mem_reply}")

    reset_client_and_mock()
    for i in range(30):
        call_llm([{"role": "user", "content": f"ping {i}"}], max_tokens=10)
    print(
        f"5. 30 calls rate-limit test -> total_http_calls={CALL_STATS['total_http_calls']}, "
        f"rate_limited_429={CALL_STATS['rate_limited_429']}"
    )

    # =========================================================================
    # TASK 2: PROMPTS & TICKET CLASSIFIER (146 READABLE TICKETS)
    # =========================================================================
    print("\n=== PART D TASK 2: TICKET CLASSIFICATION (3 PROMPTS) ===")
    valid_labels = {"billing", "signal", "plan_change", "cancellation"}
    readable_mask = tickets_df["text"].fillna("").str.strip().str.len() > 3
    readable_df = tickets_df[readable_mask].copy()
    print(f"Total tickets: {len(tickets_df)} | Readable tickets: {len(readable_df)}")

    weak_sys = "Read the customer message and help categorize it."
    strong_zs_sys = (
        "You are a TICKET CLASSIFIER for Tata Play DTH support. "
        "Classify the ticket into exactly one of: billing, signal, plan_change, cancellation. "
        "Reply with only the label."
    )

    ex_col = "text" if "text" in few_shot_df.columns else few_shot_df.columns[0]
    lbl_col = "label" if "label" in few_shot_df.columns else few_shot_df.columns[-1]
    ex_block = "\n\n".join(f"Ticket: {r[ex_col]}\nLabel: {r[lbl_col]}" for _, r in few_shot_df.iterrows())
    few_shot_sys = f"{strong_zs_sys}\n\n{ex_block}"

    prompt_results = {}
    for pname, sys_prompt in [("Weak", weak_sys), ("Zero-shot", strong_zs_sys), ("Few-shot", few_shot_sys)]:
        reset_client_and_mock()
        preds, valid_cnt, correct_cnt = [], 0, 0
        for _, row in readable_df.iterrows():
            out = (
                call_llm([{"role": "system", "content": sys_prompt}, {"role": "user", "content": str(row["text"])}], max_tokens=20)
                .strip()
                .lower()
            )
            preds.append(out)
            if out in valid_labels:
                valid_cnt += 1
                if out == row["true_category"]:
                    correct_cnt += 1
        prompt_results[pname] = preds
        acc_str = f"{correct_cnt}/{len(readable_df)} ({correct_cnt/len(readable_df):.2%})" if valid_cnt else "n/a"
        print(
            f"{pname:10s} -> Valid labels: {valid_cnt}/{len(readable_df)} | Correct: {acc_str} | "
            f"429 retries: {CALL_STATS['rate_limited_429']}"
        )

    cls_out = readable_df[["ticket_id", "text", "true_category"]].copy()
    cls_out["weak_pred"] = prompt_results["Weak"]
    cls_out["zero_shot_pred"] = prompt_results["Zero-shot"]
    cls_out["few_shot_pred"] = prompt_results["Few-shot"]
    cls_out.to_csv("outputs/ticket_classification.csv", index=False)
    print(f"Saved outputs/ticket_classification.csv ({len(cls_out)} rows)")

    # =========================================================================
    # TASK 3: PYDANTIC VALIDATION DEMOS & STRUCTURED EXTRACTION (150 TICKETS)
    # =========================================================================
    print("\n=== PART D TASK 3: PYDANTIC DEMOS & STRUCTURED EXTRACTION ===")
    demo1 = TicketRecord(subscriber_id="TP00123", category="billing", urgency="3", wants_refund=False)
    print(f"Demo 1 ('3' coerced to int): urgency={demo1.urgency!r} (type={type(demo1.urgency).__name__})")

    for label, bad_payload in [
        ("Demo 2 (urgency=9)", {"subscriber_id": "TP00123", "category": "billing", "urgency": 9, "wants_refund": False}),
        ("Demo 3 (category='refund')", {"subscriber_id": "TP00123", "category": "refund", "urgency": 3, "wants_refund": True}),
    ]:
        try:
            TicketRecord.model_validate(bad_payload)
        except ValidationError as ve:
            err = ve.errors()[0]
            print(f"{label} -> field={err['loc'][0]!r}, error_type={err['type']!r}")

    ext_sys = (
        "You are a TICKET EXTRACTOR. Extract JSON with keys: "
        "subscriber_id (TPxxxxx or null), category (billing|signal|plan_change|cancellation|other), "
        "urgency (1-5), wants_refund (boolean)."
    )
    reset_client_and_mock()
    first_pass_ok, retry_ok, manual_rev, first_fail_total = 0, 0, 0, 0
    extractions = []

    for _, row in tickets_df.iterrows():
        msgs = [{"role": "system", "content": ext_sys}, {"role": "user", "content": str(row["text"])}]
        parsed = None
        for attempt in range(3):
            raw = call_llm(msgs, max_tokens=150).strip()
            try:
                parsed = TicketRecord.model_validate_json(raw)
                if attempt == 0:
                    first_pass_ok += 1
                else:
                    retry_ok += 1
                break
            except (ValidationError, ValueError) as err:
                if attempt == 0:
                    first_fail_total += 1
                msgs.append({"role": "assistant", "content": raw})
                msgs.append({"role": "user", "content": f"VALIDATION ERROR: {err}. Return valid JSON."})

        if parsed is not None:
            rec = parsed.model_dump()
            rec["ticket_id"] = row["ticket_id"]
            rec["status"] = "valid"
            extractions.append(rec)
        else:
            manual_rev += 1
            extractions.append({"ticket_id": row["ticket_id"], "status": "manual_review", "raw_text": str(row["text"])})

    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
        for item in extractions:
            f.write(json.dumps(item) + "\n")
    print(
        f"Extraction summary -> First-pass valid: {first_pass_ok} | Valid after retry: {retry_ok} | "
        f"manual_review: {manual_rev} | First-attempt failures: {first_fail_total} | "
        f"429 recovered: {CALL_STATS['rate_limited_429']}"
    )

    # =========================================================================
    # TASK 4: POLICY ASSISTANT (CHUNKING 400/60 vs 200/30, THRESHOLD & FALLBACK)
    # =========================================================================
    print("\n=== PART D TASK 4: POLICY RAG & CHUNK-SIZE COMPARISON ===")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    col_400 = build_policy_collection(embedder, "policies_400_60", size=400, overlap=60)
    col_200 = build_policy_collection(embedder, "policies_200_30", size=200, overlap=30)
    print(f"Chunk counts -> size=400, overlap=60: {col_400.count()} chunks | size=200, overlap=30: {col_200.count()} chunks")

    ans_sims, unans_sims = [], []
    hits_400, hits_200 = 0, 0
    for _, row in policy_eval_df.iterrows():
        q_emb = embedder.encode([row["question"]], normalize_embeddings=True).tolist()
        r400 = col_400.query(query_embeddings=q_emb, n_results=3)
        r200 = col_200.query(query_embeddings=q_emb, n_results=3)
        top_sim = 1.0 - float(r400["distances"][0][0])
        exp_file = row["expected_file"] if pd.notna(row["expected_file"]) else None
        exp_fact = row["expected_fact"] if pd.notna(row["expected_fact"]) else None
        if exp_file is not None:
            ans_sims.append(top_sim)
            if any(m["source_file"] == exp_file for m in r400["metadatas"][0]):
                hits_400 += 1
            if any(exp_fact.lower() in d.lower() for d in r200["documents"][0]):
                hits_200 += 1
        else:
            unans_sims.append(top_sim)

    threshold = 0.32
    margin = min(ans_sims) - max(unans_sims)
    print(f"Answerable top-1 cosine similarity range: {min(ans_sims):.3f} to {max(ans_sims):.3f}")
    print(f"Unanswerable top-1 cosine similarities: {[round(s, 3) for s in unans_sims]}")
    print(f"Chosen threshold: {threshold:.2f} | Margin: {margin:.3f}")
    print(f"Top-3 file recall (400/60): {hits_400}/12 | Top-3 fact recall (200/30): {hits_200}/12")

    fallback_sentence = "I do not have enough information in the Tata Play policy documents to answer that question."
    grounded_sys = (
        "You are a Tata Play POLICY ASSISTANT. Answer using ONLY the provided CONTEXT. "
        f"If the context does not answer the question, reply with: {fallback_sentence}"
    )
    ungrounded_sys = "You are a Tata Play POLICY ASSISTANT. Answer the customer's question."

    reset_client_and_mock()
    rag_rows = []
    for _, row in policy_eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"] if pd.notna(row["expected_file"]) else ""
        exp_fact = row["expected_fact"] if pd.notna(row["expected_fact"]) else ""
        q_emb = embedder.encode([q], normalize_embeddings=True).tolist()
        res = col_400.query(query_embeddings=q_emb, n_results=3)
        top_sim = 1.0 - float(res["distances"][0][0])
        top_files = [m["source_file"] for m in res["metadatas"][0]]
        ctx = "\n".join(f"[{m['source_file']}] {d}" for m, d in zip(res["metadatas"][0], res["documents"][0]))

        if top_sim < threshold:
            grounded_ans = fallback_sentence
            llm_called = False
        else:
            grounded_ans = call_llm(
                [{"role": "system", "content": grounded_sys}, {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {q}"}],
                max_tokens=160,
            ).strip()
            llm_called = True

        ungrounded_ans = call_llm(
            [{"role": "system", "content": ungrounded_sys}, {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {q}"}],
            max_tokens=160,
        ).strip()

        rag_rows.append(
            {
                "question": q,
                "expected_file": exp_file,
                "expected_fact": exp_fact,
                "top1_similarity": round(top_sim, 4),
                "retrieved_files": "|".join(top_files),
                "above_threshold": llm_called,
                "grounded_answer": grounded_ans,
                "ungrounded_answer": ungrounded_ans,
            }
        )

    rag_df = pd.DataFrame(rag_rows)
    rag_df.to_csv("outputs/rag_eval.csv", index=False)
    print(f"Saved outputs/rag_eval.csv ({len(rag_df)} rows)")

    # =========================================================================
    # TASK 5: RETENTION BRIEFS FOR TOP 15 PRIORITY SUBSCRIBERS
    # =========================================================================
    print("\n=== PART D TASK 5: RETENTION BRIEFS (TOP 15) ===")
    prio_df = pd.read_csv("outputs/retention_priority.csv")
    subs_clean = pd.read_csv("data/clean/subscribers.csv")
    rech_clean = pd.read_csv("data/clean/recharges.csv")
    churn_artifact = joblib.load("outputs/churn_model.joblib")
    churn_model = churn_artifact["model"] if isinstance(churn_artifact, dict) else churn_artifact

    conn = sqlite3.connect("data/tataplay.db")
    sql_df = pd.read_sql_query(
        """
        SELECT s.subscriber_id,
               s.tenure_months,
               COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_recharges_6m
        FROM subscribers s
        LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
        GROUP BY s.subscriber_id, s.tenure_months
        """,
        conn,
    )
    conn.close()
    sql_lookup = sql_df.set_index("subscriber_id").to_dict(orient="index")

    full_feat_df = build_part_b_features(subs_clean, rech_clean).set_index("subscriber_id")
    drop_cols = [c for c in ["subscriber_id", "churned", "closure_request_logged", "next_cycle_recharge_inr"] if c in full_feat_df.columns]

    brief_sys = (
        "You are a Tata Play RETENTION BRIEF generator. "
        "Return valid JSON with keys: subscriber_id, risk_band, recommended_action, policy_source."
    )

    reset_client_and_mock()
    briefs = []
    for _, row in prio_df.iterrows():
        sid = row["subscriber_id"]
        saved_prob = float(row["churn_probability"])

        X_one = full_feat_df.loc[[sid]].drop(columns=drop_cols)
        recomputed_prob = float(churn_model.predict_proba(X_one)[0, 1])
        assert np.isclose(saved_prob, recomputed_prob, atol=1e-5), f"Prob mismatch for {sid}: {saved_prob} vs {recomputed_prob}"

        ten = int(sql_lookup[sid]["tenure_months"])
        nf = int(sql_lookup[sid]["failed_recharges_6m"])
        band = "High" if recomputed_prob >= 0.40 else ("Medium" if recomputed_prob >= 0.20 else "Low")

        if band == "High" and nf >= 3:
            rq = "High risk subscriber 3 or more failed recharges auto-renew setup call 7-day grace extension"
        elif band == "High" and ten >= 12:
            rq = "High risk subscriber tenure 12 months or more 15% loyalty discount next three recharges"
        elif band == "High":
            rq = "High risk subscriber tenure under 12 months free add-on pack for 2 months"
        else:
            rq = "Medium or Low risk subscriber no retention offer"

        q_emb = embedder.encode([rq], normalize_embeddings=True).tolist()
        res = col_400.query(query_embeddings=q_emb, n_results=3)
        ctx = "\n".join(f"[{m['source_file']}] {d}" for m, d in zip(res["metadatas"][0], res["documents"][0]))

        user_msg = (
            f"subscriber_id: {sid}\n"
            f"risk_band: {band}\n"
            f"tenure_months: {ten}\n"
            f"failed_recharges_6m: {nf}\n"
            f"POLICY CONTEXT:\n{ctx}"
        )
        raw_brief = call_llm([{"role": "system", "content": brief_sys}, {"role": "user", "content": user_msg}], max_tokens=200).strip()
        validated = RetentionBrief.model_validate_json(raw_brief)

        assert validated.subscriber_id == sid
        assert validated.risk_band == band
        act_low = validated.recommended_action.lower()
        if band == "High" and nf >= 3:
            assert "auto-renew" in act_low or "grace" in act_low
        elif band == "High" and ten >= 12:
            assert "15" in act_low or "loyalty" in act_low
        elif band == "High":
            assert "add-on" in act_low or "2 months" in act_low

        b_dict = validated.model_dump()
        b_dict["priority_rank"] = int(row["priority_rank"])
        b_dict["churn_probability"] = round(recomputed_prob, 6)
        b_dict["revenue_at_risk_inr"] = round(float(row["revenue_at_risk_inr"]), 2)
        briefs.append(b_dict)

    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")
    print(f"Saved and verified {len(briefs)} briefs in outputs/retention_briefs.jsonl")
    for b in briefs[:5]:
        print(f"  #{b['priority_rank']:2d} {b['subscriber_id']} ({b['risk_band']}): {b['recommended_action']} [{b['policy_source']}]")


if __name__ == "__main__":
    main()
