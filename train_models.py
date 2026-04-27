from src.modeling import train_all
from src.rag import build_rag_index
from src.reporting import write_data_insights


if __name__ == "__main__":
    metrics = train_all()
    build_rag_index()
    write_data_insights(metrics)
    print("Training completed. Metrics:")
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name}")
        for key, value in model_metrics.items():
            print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print("\nGenerated reports/metrics.json and reports/data_insights.md")
