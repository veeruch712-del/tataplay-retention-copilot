# Tata Play Subscriber Retention & Policy Copilot

End-to-end subscriber analytics, churn prediction, revenue-at-risk segmentation, and policy-grounded retention brief generation pipeline.

## Project Structure
- generate_data.py: Deterministic synthetic dataset generator (subscribers, recharges, tickets, policy_eval, and 5 policy documents).
- mock_llm.py: Deterministic offline chat-completion endpoint (TICKET CLASSIFIER, TICKET EXTRACTOR, POLICY ASSISTANT, RETENTION BRIEF).
- part_a.py & sql/queries.sql: Data audit, cleaning, SQLite loading, and analytical SQL queries.
- part_b.py: Leakage audit, preprocessing pipeline, depth sweep, 5-fold CV hyperparameter tuning, business-cost threshold selection, and test evaluation.
- part_c.py: K-Means subscriber segmentation, Ridge monthly spend regression, 6-month revenue-at-risk scoring, and top-15 priority queue.
- part_d.py: Zero-shot vs. few-shot ticket classification, Pydantic schema extraction with validation retries, ChromaDB + all-MiniLM-L6-v2 policy RAG evaluation, and top-15 retention brief generation.

## How to Run

1. Create and activate a virtual environment:
   python -m venv venv
   source venv/bin/activate

2. Install dependencies:
   pip install -r requirements.txt

3. Generate raw datasets and policy files:
   python generate_data.py

4. Run Part A (data cleaning and SQL analytics):
   python part_a.py

5. Run Part B (churn classification, cost optimization, and model export):
   python part_b.py

6. Run Part C (subscriber segmentation, spend prediction, and priority queue):
   python part_c.py

7. Run Part D (ticket NLP, policy RAG evaluation, and retention briefs):
   python part_d.py
