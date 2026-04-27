# Live demo script

1. Start with the dashboard metrics and explain that the project has two CSV datasets and a markdown financial knowledge base.
2. Run a data question:
   - How many international transactions are in the dataset?
3. Run an ML question:
   - Predict if this transaction is fraudulent: $1,250 purchase at electronics store, international, 3am, from a 2-month-old account
4. Run a knowledge question:
   - Explain the KYC procedures for high-risk customers
5. Close with production evolution:
   - Databricks Delta tables for structured data.
   - MLflow for model tracking and registry.
   - Databricks Vector Search or FAISS/Chroma for RAG.
   - FastAPI or Databricks Model Serving for APIs.
   - Audit logging, PII masking, and human-in-the-loop review.
