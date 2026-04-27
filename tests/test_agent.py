from src.agent import answer


def test_hybrid_investigation():
    response = answer("Which transactions look suspicious and why? Show me the top 5 with explanations")
    assert response.intent == "hybrid_investigation"
    assert "fraud_model" in response.tools_used
    assert "knowledge_retriever" in response.tools_used


def test_fraud_prediction():
    response = answer("Predict if this transaction is fraudulent: $1,250 purchase at electronics store, international, 3am, from a 2-month-old account")
    assert "Fraud prediction" in response.answer
    assert "fraud probability" in response.answer


def test_knowledge_retrieval():
    response = answer("What are the key components of PCI DSS compliance?")
    assert response.intent == "knowledge_retrieval"
    assert "Source:" in response.answer
